# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import types
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import psutil
import pytest
from fastapi.testclient import TestClient

from server.app import create_app
from server.common.processes import run_supervised, terminate_tree
from server.configurations.settings import AdsmodConfig, DatabaseConfig, UserSettings
from server.services import deep_learning_runner as runner
from server.services.deep_learning import (
    DeepLearningManager,
    DeepLearningOperationError,
    DependencyLock,
    _Failure,
    _NvidiaInfo,
    _Stopped,
)
from server.services.training import TrainingService

LOCK_PATH = Path(runner.__file__).resolve().parents[1] / "uv.lock"
LOCKED = runner.load_lock_packages(LOCK_PATH)
EXCLUSIVE = runner.exclusive_packages(LOCKED)


###############################################################################
def _config(directory: Path) -> AdsmodConfig:
    return AdsmodConfig.assemble(
        database=DatabaseConfig(embedded_database=True, sqlite_path="core.db"),
        storage_root=directory,
        settings=UserSettings(),
    )


# -----------------------------------------------------------------------------
def _add_package(site: Path, name: str, version: str | None = None) -> None:
    version = version or LOCKED[name]["version"]
    module = name.replace("-", "_")
    info = site / f"{module}-{version}.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    top = "sklearn" if name == "scikit-learn" else module
    (site / top).mkdir(exist_ok=True)
    (site / top / "__init__.py").write_text("", encoding="utf-8")
    (site / top / "_core.cp314-win_amd64.pyd").write_bytes(b"binary")
    (info / "RECORD").write_text(
        f"{top}/__init__.py,,\n{top}/_core.cp314-win_amd64.pyd,,6\n{info.name}/RECORD,,\n",
        encoding="utf-8",
    )


# -----------------------------------------------------------------------------
def _remove_package(site: Path, name: str) -> None:
    for info in site.glob(f"{name.replace('-', '_')}-*.dist-info"):
        if not (info / "RECORD").exists():
            raise _Failure("uv_failed", f"Cannot uninstall {name}; RECORD not found")
        shutil.rmtree(info)
        shutil.rmtree(site / ("sklearn" if name == "scikit-learn" else name))


# -----------------------------------------------------------------------------
def _half_write(site: Path, name: str) -> None:
    """What stopping uv midway leaves: files, and a dist-info without RECORD."""
    _add_package(site, name)
    next(site.glob(f"{name.replace('-', '_')}-*.dist-info/RECORD")).unlink()


###############################################################################
class FakeEnvironment:
    """Scripted replacement for the uv commands and the verification probe."""

    def __init__(self, manager: DeepLearningManager, site: Path) -> None:
        self.manager = manager
        self.site = site
        self.commands: list[list[str]] = []
        self.sync_failure: _Failure | None = None
        self.uninstall_failure: _Failure | None = None
        self.block_sync = False
        self.sync_started = threading.Event()
        self.installs = ["torch", "keras", "scikit-learn", "sympy"]

    # -------------------------------------------------------------------------
    def command(
        self,
        task: Any,
        log: Any,
        command: list[str],
        *,
        timeout: float,
        cwd: Path | None = None,
        parse: Callable[[str], None] | None = None,
        stoppable: Callable[[], bool] | None = None,
    ) -> list[str]:
        self.commands.append(command)
        log.raw(" ".join(command))
        if "sync" in command:
            self.sync_started.set()
            if self.block_sync and stoppable is None:
                while not task.stop.is_set():
                    time.sleep(0.01)
                raise _Stopped
            if self.sync_failure is not None and stoppable is None:
                raise self.sync_failure
            for name in self.installs:
                _add_package(self.site, name)
        elif "uninstall" in command:
            if self.uninstall_failure is not None and stoppable is None:
                names = command[command.index("--python") + 2 :]
                _remove_package(self.site, names[0])
                raise self.uninstall_failure
            for name in command[command.index("--python") + 2 :]:
                _remove_package(self.site, name)
        return []

    # -------------------------------------------------------------------------
    def probe(self, task: Any, log: Any = None) -> dict[str, Any]:
        return {
            "fingerprint": self.manager.fingerprint(self.manager.scan_installed()),
            "gpu": self.manager._gpu_signature(),
            "completed_at": runner.utc_now(),
            "ok": True,
            "error": None,
            "versions": {},
            "torch_cuda": "13.0",
            "cuda_available": True,
            "cuda_error": None,
            "devices": ["Test GPU"],
        }


# -----------------------------------------------------------------------------
@pytest.fixture
def environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[FakeEnvironment]:
    site = tmp_path / "site-packages"
    site.mkdir()
    _add_package(site, "numpy")
    manager = DeepLearningManager(_config(tmp_path / "data"), is_busy=lambda: False)
    manager.site_packages = site
    manager.profile_path = tmp_path / "venv" / ".adsmod-dependency-state.json"
    manager.dependency_lock = DependencyLock(tmp_path / "dependencies.lock")
    fake = FakeEnvironment(manager, site)
    monkeypatch.setattr(manager, "_uv_executable", lambda: "uv")
    monkeypatch.setattr(manager, "_nvidia", lambda **_: _NvidiaInfo())
    monkeypatch.setattr(manager, "_command", fake.command)
    monkeypatch.setattr(manager, "_probe", fake.probe)
    monkeypatch.setattr(manager, "_dry_run", lambda uv, reinstall: (set(), set(), 0))
    monkeypatch.setattr(manager, "_indexes_reachable", lambda names: [])
    yield fake
    manager.shutdown(5)


# -----------------------------------------------------------------------------
def _settle(manager: DeepLearningManager, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while manager._task is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert manager._task is None, "the deep learning task did not finish"


# -----------------------------------------------------------------------------
def _install_complete(fake: FakeEnvironment) -> None:
    for name in fake.installs:
        _add_package(fake.site, name)
    fake.manager.verify()
    _settle(fake.manager)


###############################################################################
# Lock-file analysis and uv output
###############################################################################
def test_exclusive_packages_never_include_core_or_dev_dependencies() -> None:
    assert {"torch", "keras", "scikit-learn", "sympy", "h5py"} <= EXCLUSIVE
    assert not {"numpy", "scipy", "pydantic", "fastapi", "pandas"} & EXCLUSIVE
    assert not {"pytest", "ruff", "typing-extensions", runner.ROOT_PACKAGE} & EXCLUSIVE
    root = LOCKED[runner.ROOT_PACKAGE]
    core = {runner.normalize(item["name"]) for item in root["dependencies"]}
    dev = {runner.normalize(item["name"]) for item in root["dev-dependencies"]["dev"]}
    assert (core | dev).isdisjoint(EXCLUSIVE)


###############################################################################
def test_dry_run_output_is_parsed_into_changes_and_downloads() -> None:
    output = (
        "Resolved 95 packages in 3ms\nWould download 2 packages\n"
        "Would uninstall 1 package\nWould install 2 packages\n"
        " - numpy==2.4.0\n + numpy==2.5.2\n + torch==2.10.0+cu130\n"
    )
    assert runner.parse_dry_run(output) == ({"numpy", "torch"}, {"numpy"}, 2)


###############################################################################
@pytest.mark.parametrize(
    ("output", "code"),
    [
        ("error: Failed to download `torch`: error sending request", "network"),
        ("error: failed to write file (os error 112)", "disk_full"),
        ("error: failed to remove file: Access is denied. (os error 5)", "file_locked"),
        ("  x No solution found when resolving dependencies", "resolution"),
        ("something unexpected", "uv_failed"),
    ],
)
def test_uv_failures_are_classified_with_actionable_hints(
    output: str, code: str
) -> None:
    assert runner.classify(output) == code
    assert code in runner.HINTS


###############################################################################
# Supervised commands
###############################################################################
def test_supervised_command_stops_its_whole_tree_on_request(tmp_path: Path) -> None:
    script = tmp_path / "tree.py"
    script.write_text(
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    lines: list[str] = []
    pids: list[int | None] = []
    started = time.monotonic()
    result = run_supervised(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env={**os.environ},
        timeout=60,
        should_stop=lambda: bool(lines),
        on_line=lines.append,
        on_start=pids.append,
    )
    assert result.stopped and not result.timed_out
    assert time.monotonic() - started < 15
    assert pids[-1] is None
    assert (
        not psutil.pid_exists(pids[0]) or psutil.Process(pids[0]).status() == "zombie"
    )
    assert not psutil.pid_exists(int(lines[0]))


###############################################################################
def test_supervised_command_terminated_from_outside_counts_as_stopped(
    tmp_path: Path,
) -> None:
    stop = threading.Event()

    def kill_on_start(pid: int | None) -> None:
        if pid is not None:
            stop.set()
            terminate_tree(pid)

    result = run_supervised(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        cwd=tmp_path,
        env={**os.environ},
        timeout=60,
        should_stop=stop.is_set,
        on_line=lambda line: None,
        on_start=kill_on_start,
    )
    assert result.stopped and result.returncode != 0


###############################################################################
def test_supervised_command_is_killed_at_its_timeout(tmp_path: Path) -> None:
    result = run_supervised(
        [
            sys.executable,
            "-c",
            "import time; print('working', flush=True); time.sleep(60)",
        ],
        cwd=tmp_path,
        env={**os.environ},
        timeout=1.0,
        should_stop=lambda: False,
        on_line=lambda line: None,
    )
    assert result.timed_out and not result.stopped


###############################################################################
# Cross-process lock
###############################################################################
def test_dependency_lock_is_exclusive_and_recovers_from_a_dead_holder(
    tmp_path: Path,
) -> None:
    path = tmp_path / "dependencies.lock"
    # A leftover file from a process that no longer exists never blocks.
    path.write_text(json.dumps({"pid": 2_000_000_000, "owner": "gone"}), "utf-8")
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time; sys.path.insert(0, sys.argv[1]);"
            "from server.services.deep_learning import DependencyLock;"
            "from pathlib import Path;"
            "lock = DependencyLock(Path(sys.argv[2]));"
            "print(lock.acquire('ADSMOD install'), flush=True); time.sleep(60)",
            str(Path(runner.__file__).resolve().parents[2]),
            str(path),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "True"
        lock = DependencyLock(path)
        assert not lock.acquire("second instance")
        assert "ADSMOD install" in lock.holder()
    finally:
        holder.kill()
        holder.wait()
    assert lock.acquire("after the holder died")
    lock.release()


###############################################################################
# Fingerprint and status
###############################################################################
def test_fingerprint_scan_is_fast_and_tracks_package_changes(
    environment: FakeEnvironment,
) -> None:
    manager = environment.manager
    for index in range(300):
        info = environment.site / f"package_{index}-1.0.dist-info"
        info.mkdir()
    started = time.perf_counter()
    installed = manager.scan_installed()
    assert time.perf_counter() - started < 0.5
    assert installed["numpy"].version == LOCKED["numpy"]["version"]
    before = manager.fingerprint(installed)
    _add_package(environment.site, "torch")
    assert manager.fingerprint(manager.scan_installed()) != before


###############################################################################
def test_verification_is_persisted_and_reused_until_packages_change(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = environment.manager
    _install_complete(environment)
    assert manager.status().status == "installed"
    # Working packages keep the launcher from removing them on its next sync.
    profile = json.loads(manager.profile_path.read_text("utf-8"))
    assert profile["featureSet"] == runner.PROFILE_ML
    restarted = DeepLearningManager(manager.config, is_busy=lambda: False)
    restarted.site_packages = manager.site_packages
    probes: list[int] = []
    monkeypatch.setattr(restarted, "_probe", lambda *a, **k: probes.append(1) or {})
    monkeypatch.setattr(restarted, "_nvidia", lambda **_: _NvidiaInfo())
    restarted.start()
    status = restarted.status()
    assert status.status == "installed" and status.verification.current
    assert probes == [] and restarted._task is None
    assert restarted.devices() == (True, ("Test GPU",))
    _remove_package(environment.site, "keras")
    assert restarted.status().status == "failed"
    assert "keras" in (restarted.status().reason or "")


###############################################################################
def test_version_drift_from_the_lock_is_reported_incompatible(
    environment: FakeEnvironment,
) -> None:
    for name in environment.installs:
        _add_package(environment.site, name)
    _remove_package(environment.site, "keras")
    _add_package(environment.site, "keras", "3.0.0")
    status = environment.manager.status()
    assert status.status == "incompatible"
    assert "keras 3.0.0" in (status.reason or "")
    assert status.actions.repair.allowed


###############################################################################
def test_actions_follow_the_environment_state(environment: FakeEnvironment) -> None:
    manager = environment.manager
    missing = manager.status()
    assert missing.status == "not_installed"
    assert missing.actions.install.allowed
    assert not missing.actions.repair.allowed and not missing.actions.uninstall.allowed
    assert not missing.actions.verify.allowed and not missing.actions.cancel.allowed

    _install_complete(environment)
    installed = manager.status()
    assert installed.status == "installed" and installed.available
    assert not installed.actions.install.allowed
    assert installed.actions.repair.allowed and installed.actions.uninstall.allowed
    assert installed.actions.verify.allowed

    manager.is_busy = lambda: True
    busy = manager.status()
    assert not busy.actions.uninstall.allowed
    assert "training" in (busy.actions.uninstall.reason or "")
    assert busy.actions.verify.allowed


###############################################################################
def test_restart_is_required_only_for_loaded_binary_ml_modules(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_complete(environment)
    manager = environment.manager
    pure = types.ModuleType("fake_sklearn_pure")
    pure.__file__ = str(environment.site / "sklearn" / "__init__.py")
    monkeypatch.setitem(sys.modules, "fake_sklearn_pure", pure)
    core = types.ModuleType("fake_numpy_binary")
    core.__file__ = str(environment.site / "numpy" / "_core.cp314-win_amd64.pyd")
    monkeypatch.setitem(sys.modules, "fake_numpy_binary", core)
    assert manager.status().restart_required is False

    binary = types.ModuleType("fake_sklearn_binary")
    binary.__file__ = str(environment.site / "sklearn" / "_core.cp314-win_amd64.pyd")
    monkeypatch.setitem(sys.modules, "fake_sklearn_binary", binary)
    status = manager.status()
    assert status.restart_required is True
    assert not status.actions.uninstall.allowed
    assert "Restart ADSMOD" in (status.actions.repair.reason or "")
    with pytest.raises(DeepLearningOperationError) as refused:
        manager.begin("uninstall")
    assert refused.value.status_code == 409


###############################################################################
# Operations
###############################################################################
def test_install_runs_in_process_and_records_the_launcher_profile(
    environment: FakeEnvironment,
) -> None:
    manager = environment.manager
    assert not manager.profile_path.exists()
    manager.begin("install")
    with pytest.raises(DeepLearningOperationError):
        manager.begin("install")
    _settle(manager)
    status = manager.status()
    assert status.status == "installed"
    assert status.operation is not None and status.operation.status == "succeeded"
    assert Path(status.operation.log_path).is_file()
    profile = json.loads(manager.profile_path.read_text("utf-8"))
    assert profile["featureSet"] == runner.PROFILE_ML
    assert manager.dependency_lock.is_free()


###############################################################################
def test_failed_install_removes_only_what_it_added(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = environment.manager
    _add_package(environment.site, "joblib")  # already present, must survive
    environment.sync_failure = _Failure("network", "uv exited with code 2")
    original = environment.command

    def partial(task: Any, log: Any, command: list[str], **kwargs: Any) -> list[str]:
        if "sync" in command:
            _add_package(environment.site, "torch")  # half-finished change
        return original(task, log, command, **kwargs)

    monkeypatch.setattr(manager, "_command", partial)
    manager.begin("install")
    _settle(manager)
    installed = manager.scan_installed()
    assert "torch" not in installed
    assert {"joblib", "numpy"} <= installed.keys()
    status = manager.status()
    assert status.status == "not_installed"
    assert status.operation.status == "failed"
    assert status.operation.error.code == "network"
    assert "restored" in status.operation.error.hint
    assert not manager.profile_path.exists()
    assert manager.dependency_lock.is_free()


###############################################################################
def test_cancel_stops_the_install_and_rolls_back(environment: FakeEnvironment) -> None:
    manager = environment.manager
    with pytest.raises(DeepLearningOperationError):
        manager.cancel()
    environment.block_sync = True
    manager.begin("install")
    assert environment.sync_started.wait(5)
    assert manager.status().actions.cancel.allowed
    manager.cancel()
    _settle(manager)
    status = manager.status()
    assert status.operation.status == "cancelled"
    assert status.status == "not_installed"
    assert manager.dependency_lock.is_free()


###############################################################################
def test_failed_uninstall_restores_the_removed_packages(
    environment: FakeEnvironment,
) -> None:
    _install_complete(environment)
    manager = environment.manager
    environment.uninstall_failure = _Failure("file_locked", "Access is denied.")
    manager.begin("uninstall")
    _settle(manager)
    status = manager.status()
    assert status.operation.status == "failed"
    assert status.operation.error.code == "file_locked"
    # The rollback sync put every removed package back.
    assert not {"torch", "keras", "scikit-learn"} - manager.scan_installed().keys()
    assert any("sync" in command for command in environment.commands[-1:])
    profile = json.loads(manager.profile_path.read_text("utf-8"))
    assert profile["featureSet"] == runner.PROFILE_ML


###############################################################################
def test_core_drift_refuses_the_operation(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = environment.manager
    monkeypatch.setattr(
        manager, "_dry_run", lambda uv, reinstall: ({"torch", "numpy"}, {"numpy"}, 1)
    )
    plan = manager.plan("install")
    assert not plan.allowed
    core = next(check for check in plan.checks if check.name == "Core packages")
    assert core.status == "blocked" and "numpy" in core.detail
    with pytest.raises(DeepLearningOperationError) as refused:
        manager.begin("install")
    assert refused.value.status_code == 409
    assert manager.status().operation is None


###############################################################################
@pytest.mark.parametrize(
    ("installation", "allowed"), [("Standard", True), ("Development", False)]
)
def test_packages_shared_with_dev_tools_are_core_only_in_development(
    environment: FakeEnvironment,
    monkeypatch: pytest.MonkeyPatch,
    installation: str,
    allowed: bool,
) -> None:
    """A standard install lacks `packaging` and `pygments` until ML adds them."""
    manager = environment.manager
    runner.write_json_atomic(manager.profile_path, {"installationType": installation})
    added = {"torch", "packaging", "pygments"}
    monkeypatch.setattr(manager, "_dry_run", lambda uv, reinstall: (added, set(), 1))
    plan = manager.plan("install")
    assert plan.allowed is allowed
    assert ("packaging" in plan.packages) is allowed


###############################################################################
def test_an_unexpected_rollback_error_still_ends_the_operation(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = environment.manager
    environment.sync_failure = _Failure("network", "offline")

    def broken(*_: Any, **__: Any) -> None:
        raise OSError("cannot start uv")

    monkeypatch.setattr(manager, "_set_phase", broken)
    monkeypatch.setattr(manager, "_rollback", broken)
    manager.begin("install")
    _settle(manager)
    operation = manager.status().operation
    assert operation is not None and operation.status == "failed"
    assert manager.dependency_lock.is_free()


###############################################################################
def test_a_blocked_action_is_refused_without_asking_uv(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = environment.manager

    def unexpected(*_: Any) -> Any:
        raise AssertionError("uv would wait for the running operation")

    monkeypatch.setattr(manager, "_dry_run", unexpected)
    launcher = DependencyLock(manager.dependency_lock.path)
    assert launcher.acquire("ADSMOD launcher")
    try:
        plan = manager.plan("install")
        assert not plan.allowed
        assert (plan.packages, plan.download_bytes) == ([], None)
        with pytest.raises(DeepLearningOperationError):
            manager.begin("install")
    finally:
        launcher.release()


###############################################################################
def test_a_request_during_another_preflight_is_refused_at_once(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = environment.manager
    second: list[str] = []

    def dry_run(*_: Any) -> Any:
        with pytest.raises(DeepLearningOperationError) as refused:
            manager.begin("install")
        second.append(refused.value.detail)
        return set(), set(), 0

    monkeypatch.setattr(manager, "_dry_run", dry_run)
    manager.begin("install")
    _settle(manager)
    assert second == ["Another deep learning operation is starting."]


###############################################################################
def test_leftovers_of_a_killed_uninstall_are_removed_at_the_next_start(
    environment: FakeEnvironment,
) -> None:
    manager, site = environment.manager, environment.site
    (site / "foreign").mkdir()
    foreign = manager._foreign_entries(None)
    (site / "torch").mkdir()  # its record is already gone
    log_path = manager._new_log_path("uninstall", "killed")
    manager._state["operation"] = {
        "id": "killed",
        "action": "uninstall",
        "status": "running",
        "phase": "removing",
        "owner_pid": None,
        "log_path": str(log_path),
        "foreign_entries": foreign,
        "warnings": [],
    }

    manager._check_stored_result()

    assert not (site / "torch").exists()
    assert (site / "foreign").exists()
    assert manager._state["operation"]["status"] == "interrupted"
    assert manager.dependency_lock.is_free()

    # The cleanup happens once: what the user adds later is not a leftover.
    (site / "added_later").mkdir()
    manager._check_stored_result()
    assert (site / "added_later").exists()
    assert "added_later" in manager._foreign_entries(manager._state["operation"])


###############################################################################
def test_a_held_dependency_lock_refuses_the_operation(
    environment: FakeEnvironment,
) -> None:
    manager = environment.manager
    launcher = DependencyLock(manager.dependency_lock.path)
    assert launcher.acquire("ADSMOD launcher")
    try:
        with pytest.raises(DeepLearningOperationError) as refused:
            manager.begin("install")
        assert "ADSMOD launcher" in refused.value.detail
    finally:
        launcher.release()


###############################################################################
def test_shutdown_interrupts_and_the_next_start_reconciles(
    environment: FakeEnvironment,
) -> None:
    manager = environment.manager
    environment.block_sync = True
    manager.begin("install")
    assert environment.sync_started.wait(5)
    manager.shutdown(5)
    assert manager._task is None
    persisted = json.loads(manager.state_path.read_text("utf-8"))
    assert persisted["operation"]["status"] == "interrupted"
    assert manager.dependency_lock.is_free()

    # A process killed outright leaves "running" behind; the next start fixes it.
    persisted["operation"].update(status="running", owner_pid=2_000_000_000)
    runner.write_json_atomic(manager.state_path, persisted)
    restarted = DeepLearningManager(manager.config, is_busy=lambda: False)
    restarted.site_packages = manager.site_packages
    restarted.start()
    operation = restarted.status().operation
    assert operation.status == "interrupted"
    assert operation.error.code == "interrupted"


###############################################################################
# Training routes and devices
###############################################################################
def test_only_training_routes_that_start_work_require_deep_learning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(DeepLearningManager, "scan_installed", lambda self: {})
    with TestClient(create_app(_config(tmp_path))) as client:
        assert client.get("/api/v1/training/status").status_code == 200
        assert client.get("/api/v1/training/jobs").status_code == 200
        assert client.post("/api/v1/training/stop").status_code == 200
        assert client.get("/api/v1/training/configuration").status_code == 200
        started = client.post("/api/v1/training/start", json={})
        assert started.status_code == 503
        assert "Settings" in started.json()["detail"]
        assert client.post("/api/v1/training/build-dataset", json={}).status_code in {
            422,
            503,
        }


###############################################################################
def test_training_device_choice_is_validated_with_a_visible_fallback() -> None:
    def service(cuda: bool, devices: tuple[str, ...]) -> Any:
        return types.SimpleNamespace(devices=lambda: (cuda, devices))

    resolve = TrainingService.resolve_device
    assert resolve(service(True, ("GPU",)), False, 0) == ("cpu", None)
    assert resolve(service(True, ("GPU",)), True, 0) == ("cuda:0", None)
    device, notice = resolve(service(False, ()), True, 0)
    assert device == "cpu" and "runs on the CPU" in (notice or "")
    with pytest.raises(ValueError, match="GPU 3 does not exist"):
        resolve(service(True, ("GPU",)), True, 3)


###############################################################################
def test_cpu_training_hides_every_gpu_before_torch_loads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from server.models.training import manager as training_manager

    calls: list[dict[str, Any]] = []
    fake = types.ModuleType("server.models.training.process")
    fake.run_training_process = lambda *args, **kwargs: calls.append(kwargs)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "server.models.training.process", fake)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    training_manager.run_training_process(None, device="cpu")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    assert calls[-1]["device"] == "cpu"


###############################################################################
# Isolation of the core from deep learning metadata
###############################################################################
def test_unreadable_metadata_never_breaks_startup_or_status(
    environment: FakeEnvironment, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_complete(environment)
    state_path = environment.manager.state_path
    for operation in ("junk", {"id": "x"}, {"id": "x", "action": "install"}):
        state_path.write_text(
            json.dumps(
                {"schema_version": 2, "operation": operation, "verification": [1]}
            ),
            "utf-8",
        )
        manager = DeepLearningManager(environment.manager.config, is_busy=lambda: False)
        manager.site_packages = environment.site
        monkeypatch.setattr(manager, "_nvidia", lambda **_: _NvidiaInfo())
        monkeypatch.setattr(manager, "_maybe_auto_verify", lambda snapshot: False)
        manager.uv_lock_path = tmp_path / "uv.lock"
        manager.uv_lock_path.write_text("version = [", "utf-8")
        manager.start()
        status = manager.status()
        assert status.operation is None and status.status == "verifying"
        assert "unreadable" in (status.actions.repair.reason or "")
        assert manager.availability()[0] is False


###############################################################################
def test_a_failing_deep_learning_startup_keeps_the_core_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_: DeepLearningManager) -> None:
        raise RuntimeError("broken environment")

    monkeypatch.setattr(DeepLearningManager, "start", broken)
    with TestClient(create_app(_config(tmp_path))) as client:
        assert client.get("/health/ready").status_code == 200


###############################################################################
# Supervision and state under failure
###############################################################################
def test_output_is_drained_when_a_line_cannot_be_recorded(tmp_path: Path) -> None:
    def broken(_: str) -> None:
        raise OSError(28, "No space left on device")

    # Far more output than a pipe buffer holds: an undrained pipe would block.
    result = run_supervised(
        [sys.executable, "-c", "[print('x' * 1000) for _ in range(2000)]"],
        cwd=tmp_path,
        env={**os.environ},
        timeout=30,
        should_stop=lambda: False,
        on_line=broken,
    )
    assert result.returncode == 0 and not result.timed_out


###############################################################################
def test_an_unwritable_state_file_does_not_stop_an_operation(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    write = runner.write_json_atomic

    def full_disk(path: Path, payload: dict[str, Any]) -> None:
        if path.name == "state.json":
            raise OSError(28, "No space left on device")
        write(path, payload)

    monkeypatch.setattr(runner, "write_json_atomic", full_disk)
    environment.manager.begin("install")
    _settle(environment.manager)
    status = environment.manager.status()
    assert status.status == "installed" and status.operation.status == "succeeded"


###############################################################################
def test_an_operation_that_cannot_start_leaves_no_running_record(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = environment.manager
    monkeypatch.setattr(
        manager, "_start_task", lambda *a: (_ for _ in ()).throw(RuntimeError("thread"))
    )
    with pytest.raises(RuntimeError):
        manager.begin("install")
    assert manager.status().operation is None
    assert manager.dependency_lock.is_free()


###############################################################################
def test_an_operation_whose_process_died_is_closed_without_a_restart(
    environment: FakeEnvironment,
) -> None:
    manager = environment.manager
    owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        manager._state["operation"] = {
            "id": "other",
            "action": "install",
            "status": "running",
            "phase": "installing",
            "started_at": runner.utc_now(),
            "owner_pid": owner.pid,
            "owner_created": psutil.Process(owner.pid).create_time(),
        }
        manager.start()
        assert manager.status().operation.status == "running"
    finally:
        owner.kill()
        owner.wait()
    assert manager.status().operation.status == "interrupted"


###############################################################################
def test_concurrent_plans_do_not_refuse_each_other(
    environment: FakeEnvironment,
) -> None:
    with ThreadPoolExecutor(8) as pool:
        plans = list(pool.map(environment.manager.plan, ["install"] * 64))
    assert all(plan.allowed for plan in plans)


###############################################################################
def test_user_uv_settings_cannot_change_a_locked_sync(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    dropped = ("UV_FROZEN", "UV_INDEX_URL", "UV_EXCLUDE_NEWER", "UV_PYTHON")
    kept = ("UV_CACHE_DIR", "UV_HTTP_TIMEOUT", "UV_NATIVE_TLS", "HTTPS_PROXY")
    for name in (*dropped, *kept, "UV_PROJECT_ENVIRONMENT"):
        monkeypatch.setenv(name, "value")
    child = environment.manager._child_env()
    assert not set(dropped) & child.keys()
    assert all(child[name] == "value" for name in kept)
    assert child["UV_PROJECT_ENVIRONMENT"] == str(environment.manager.venv_dir)


###############################################################################
# Half-written packages
###############################################################################
def test_a_stored_verification_is_withdrawn_when_package_files_are_gone(
    environment: FakeEnvironment,
) -> None:
    _install_complete(environment)
    (environment.site / "torch" / "_core.cp314-win_amd64.pyd").unlink()
    environment.manager._check_stored_result()
    status = environment.manager.status()
    assert status.status == "failed" and not status.available
    assert "torch" in (status.reason or "") and "Repair" in (status.reason or "")
    assert status.actions.repair.allowed


###############################################################################
def test_verification_rejects_damaged_files_before_importing_them(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = environment.manager
    _install_complete(environment)
    (environment.site / "sympy" / "__init__.py").unlink()
    monkeypatch.setattr(manager, "_run_probe", lambda *a, **k: {"ok": True})
    record = DeepLearningManager._probe(manager, types.SimpleNamespace())  # type: ignore[arg-type]
    assert record["ok"] is False and "sympy" in record["error"]


###############################################################################
def test_a_cancelled_install_leaves_nothing_behind(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = environment.manager
    (environment.site / "user_module").mkdir()  # there before: never touched
    original = environment.command

    def stopped(task: Any, log: Any, command: list[str], **kwargs: Any) -> list[str]:
        if "sync" in command:
            _add_package(environment.site, "sympy")
            _half_write(environment.site, "keras")
            (environment.site / "torch").mkdir()  # no dist-info written yet
            raise _Stopped
        return original(task, log, command, **kwargs)

    monkeypatch.setattr(manager, "_command", stopped)
    manager.begin("install")
    _settle(manager)
    assert manager.status().operation.status == "cancelled"
    assert {path.name.partition("-")[0] for path in environment.site.iterdir()} == {
        "numpy",
        "user_module",
    }


###############################################################################
@pytest.mark.parametrize("action", ["repair", "uninstall"])
def test_cancelling_midway_reinstalls_the_half_written_package(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    manager = environment.manager
    _install_complete(environment)
    original = environment.command

    def stopped(task: Any, log: Any, command: list[str], **kwargs: Any) -> list[str]:
        if kwargs.get("stoppable") is None:
            _half_write(environment.site, "torch")
            raise _Stopped
        return original(task, log, command, **kwargs)

    monkeypatch.setattr(manager, "_command", stopped)
    manager.begin(action)  # type: ignore[arg-type]
    _settle(manager)
    rollback = environment.commands[-1]
    assert rollback[rollback.index("--reinstall-package") + 1] == "torch"
    assert manager._damaged_packages(manager.scan_installed()) == []
    assert "restored" in manager.status().operation.error.hint
    profile = json.loads(manager.profile_path.read_text("utf-8"))
    assert profile["featureSet"] == runner.PROFILE_ML


###############################################################################
def test_a_rollback_that_leaves_damage_is_not_reported_as_restored(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = environment.manager
    _install_complete(environment)

    def stopped(task: Any, log: Any, command: list[str], **kwargs: Any) -> list[str]:
        _half_write(environment.site, "torch")
        if kwargs.get("stoppable") is None:
            raise _Stopped
        return []

    monkeypatch.setattr(manager, "_command", stopped)
    manager.begin("repair")
    _settle(manager)
    error = manager.status().operation.error
    assert error.hint == runner.HINTS["rollback_failed"]


###############################################################################
def test_install_replaces_what_an_interrupted_operation_half_wrote(
    environment: FakeEnvironment,
) -> None:
    _half_write(environment.site, "torch")
    manager = environment.manager
    assert manager.status().actions.install.allowed
    manager.begin("install")
    _settle(manager)
    sync = environment.commands[0]
    assert sync[sync.index("--reinstall-package") + 1] == "torch"
    assert manager.status().status == "installed"


###############################################################################
def test_uninstall_removes_half_written_and_transitive_packages(
    environment: FakeEnvironment,
) -> None:
    manager = environment.manager
    (environment.site / "user_module").mkdir()
    _add_package(environment.site, "sympy")
    _half_write(environment.site, "torch")
    (environment.site / "functorch").mkdir()
    # The interrupted operation knew that `functorch` was not there before.
    manager._state["operation"] = {
        "id": "old",
        "action": "install",
        "status": "interrupted",
        "started_at": runner.utc_now(),
        "foreign_entries": ["user_module"],
    }
    manager.begin("uninstall")
    _settle(manager)
    assert manager.status().operation.status == "succeeded"
    assert {path.name.partition("-")[0] for path in environment.site.iterdir()} == {
        "numpy",
        "user_module",
    }
    assert not manager.status().actions.uninstall.allowed


###############################################################################
@pytest.mark.parametrize("tools", [False, True])
def test_uninstall_keeps_shared_packages_only_for_development_tools(
    environment: FakeEnvironment, tools: bool
) -> None:
    for name in ("packaging", "pygments", *(["pytest"] if tools else [])):
        _add_package(environment.site, name)
    _install_complete(environment)
    environment.manager.begin("uninstall")
    _settle(environment.manager)
    left = environment.manager.scan_installed().keys()
    assert ({"packaging", "pygments"} <= left) is tools
    assert "numpy" in left and "torch" not in left


###############################################################################
def test_a_gpu_change_repeats_the_verification_once_while_available(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = environment.manager
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    _install_complete(environment)
    probes: list[bool] = []

    def probe(*_: Any, **__: Any) -> dict[str, Any]:
        probes.append(manager.availability()[0])
        return {**environment.probe(None), "cuda_available": False, "devices": []}

    monkeypatch.setattr(manager, "_probe", probe)
    manager._check_stored_result()
    assert manager._task is None and probes == []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    for _ in range(2):
        manager._check_stored_result()
        _settle(manager)
    assert probes == [True]
    assert manager.devices() == (False, ())


###############################################################################
def test_download_progress_names_the_largest_pending_package_first(
    environment: FakeEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = environment.manager
    seen: list[str | None] = []
    original = environment.command

    def downloading(task: Any, log: Any, command: list[str], **kwargs: Any) -> Any:
        if "sync" in command:
            for line in (
                "Downloading torch (1.7GiB)",
                "Downloading keras (1.4MiB)",
                " Downloaded keras",
            ):
                manager._set_line(line)
                kwargs["parse"](line)
                seen.append(manager.status().operation.last_line)
        return original(task, log, command, **kwargs)

    monkeypatch.setattr(manager, "_command", downloading)
    manager.begin("install")
    _settle(manager)
    assert seen == [
        "Downloading torch (1.7GiB)",
        "Downloading torch (1.7GiB), keras (1.4MiB)",
        "Downloading torch (1.7GiB)",
    ]


###############################################################################
@pytest.mark.parametrize("action", ["repair", "uninstall"])
def test_a_second_record_of_a_package_does_not_block_operations(
    environment: FakeEnvironment, action: str
) -> None:
    """uv refuses to uninstall a package that has two dist-info directories."""
    manager = environment.manager
    _install_complete(environment)
    (environment.site / "keras-3.0.0.dist-info").mkdir()
    (environment.site / "numpy-0.1.dist-info").mkdir()  # not a managed package
    manager.begin(action)  # type: ignore[arg-type]
    _settle(manager)
    operation = manager.status().operation
    assert operation.status == "succeeded", operation.error
    assert not (environment.site / "keras-3.0.0.dist-info").exists()
    assert (environment.site / "numpy-0.1.dist-info").exists()
