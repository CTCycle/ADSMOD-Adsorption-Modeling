# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""Real console-signal shutdown of the backend process (Windows).

Each test starts ``python -m server.cli`` against a throwaway storage root,
delivers a genuine console Ctrl+C or Ctrl+Break through
``console_ctrl_helper.py`` and then checks the exit, the log, leftover
processes, the port and the persisted state.
"""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import psutil
import pytest

APP_DIR = Path(__file__).resolve().parents[2]
HELPER = Path(__file__).with_name("console_ctrl_helper.py")
EXIT_BUDGET_SECONDS = 25.0

pytestmark = pytest.mark.skipif(
    sys.platform != "win32", reason="Uses Windows console control events"
)


###############################################################################
def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


###############################################################################
def port_is_free(port: int) -> bool:
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


###############################################################################
class BackendRun:
    """One backend process plus the hidden console helper that signals it."""

    live: list[BackendRun] = []

    # -------------------------------------------------------------------------
    def __init__(self, root: Path, port: int) -> None:
        BackendRun.live.append(self)
        self.root = root
        self.port = port
        self.log = root / f"backend-{time.monotonic_ns()}.log"
        self.trigger = root / f"trigger-{time.monotonic_ns()}"
        self.result = root / f"result-{time.monotonic_ns()}.json"
        self.helper: subprocess.Popen[bytes] | None = None

    # -------------------------------------------------------------------------
    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    # -------------------------------------------------------------------------
    def start(self, *, event: str = "ctrl_c", signals: int = 1) -> None:
        environment = {
            **os.environ,
            "ADSMOD_STORAGE_ROOT": str(self.root / "storage"),
            "ADSMOD_HOST": "127.0.0.1",
            "ADSMOD_BACKEND_PORT": str(self.port),
            "ADSMOD_FRONTEND_PORT": str(free_port()),
            "PYTHONUNBUFFERED": "1",
        }
        spec = {
            "python": sys.executable,
            "cwd": str(APP_DIR),
            "env": environment,
            "log": str(self.log),
            "trigger": str(self.trigger),
            "result": str(self.result),
            "event": event,
            "signals": signals,
            "gap": 0.3,
            "timeout": EXIT_BUDGET_SECONDS + 15,
        }
        spec_path = self.root / f"spec-{time.monotonic_ns()}.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 0  # SW_HIDE
        self.helper = subprocess.Popen(  # noqa: S603
            [sys.executable, str(HELPER), str(spec_path)],
            creationflags=subprocess.CREATE_NEW_CONSOLE,
            startupinfo=startup,
        )

    # -------------------------------------------------------------------------
    def request(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> tuple[int, Any]:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(
            f"{self.url}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
                return response.status, json.loads(response.read() or b"null")
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"null")

    # -------------------------------------------------------------------------
    def wait_ready(self, timeout: float = 120.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if self.request("GET", "/health/ready")[0] == 200:
                    return
            except (OSError, ValueError):
                pass
            assert not self.result.exists(), f"Backend exited early:\n{self.output()}"
            time.sleep(0.25)
        raise AssertionError(f"Backend was not ready in time:\n{self.output()}")

    # -------------------------------------------------------------------------
    def pid(self) -> int:
        pid_file = self.result.with_suffix(".pid")
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if pid_file.exists() and pid_file.stat().st_size:
                break
            time.sleep(0.05)
        return int(pid_file.read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    def wait_initializing(self, timeout: float = 30.0) -> None:
        """Wait until ``main`` runs its slow imports.

        ``main`` handles signals before it imports pydantic. An earlier signal
        would interrupt Python's own startup, which ADSMOD cannot handle. In
        some virtual environments ``python.exe`` only launches the interpreter,
        which is then a child process.
        """
        process = psutil.Process(self.pid())
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for candidate in [process, *process.children(recursive=True)]:
                try:
                    maps = candidate.memory_maps()
                except psutil.Error:
                    continue
                if any("_pydantic_core" in item.path for item in maps):
                    return
            time.sleep(0.02)
        raise AssertionError(f"Initialization did not begin:\n{self.output()}")

    # -------------------------------------------------------------------------
    def descendants(self) -> list[psutil.Process]:
        try:
            return psutil.Process(self.pid()).children(recursive=True)
        except psutil.NoSuchProcess:
            return []

    # -------------------------------------------------------------------------
    def stop(self) -> dict[str, Any]:
        """Send the signal(s) and return the helper's result."""
        self.trigger.write_text("go", encoding="utf-8")
        assert self.helper is not None
        self.helper.wait(timeout=EXIT_BUDGET_SECONDS + 30)
        return json.loads(self.result.read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    def import_csv(self, name: str, content: str, *, timeout: float = 120.0) -> None:
        """Import a CSV through the preview, validate and commit API calls."""
        files = {"file": (f"{name}.csv", content.encode(), "text/csv")}
        with httpx.Client(base_url=self.url, timeout=timeout) as client:
            preview = client.post("/api/v1/datasets/import/preview", files=files)
            preview.raise_for_status()
            columns = preview.json()["columns"]
            mapping = {
                "dataset_name": name,
                "structure": preview.json()["detected_structure"],
                "column_roles": {c["name"]: c["proposed_role"] for c in columns},
                "grouping_columns": preview.json().get("proposed_grouping_columns")
                or [
                    c["name"]
                    for c in columns
                    if c["proposed_role"] in {"experiment_id", "experiment_name"}
                ],
                "pressure_basis": preview.json().get("proposed_pressure_basis")
                or "absolute",
                "unit_overrides": {
                    c["proposed_role"]: c["detected_unit"]
                    for c in columns
                    if c.get("detected_unit")
                    and c["proposed_role"] in {"pressure", "uptake", "temperature"}
                },
                "decimal_separator": ".",
                "duplicate_policy": "reject",
            }
            response = client.post(
                "/api/v1/datasets/import/commit",
                files=files,
                data={"mapping": json.dumps(mapping)},
            )
            assert response.is_success, response.text
            self.dataset_id = int(response.json()["dataset"]["id"])

    # -------------------------------------------------------------------------
    def database_file(self) -> Path:
        return next((self.root / "storage").rglob("*.db"))

    # -------------------------------------------------------------------------
    def output(self) -> str:
        return self.log.read_text(encoding="utf-8", errors="replace")


###############################################################################
@pytest.fixture(autouse=True)
def reap_backends() -> Iterator[None]:
    """Never leave a backend behind if an assertion failed mid-test."""
    BackendRun.live.clear()
    yield
    for run in BackendRun.live:
        pid_file = run.result.with_suffix(".pid")
        if pid_file.exists() and not run.result.exists():
            subprocess.run(
                ["taskkill", "/PID", pid_file.read_text(), "/T", "/F"],
                capture_output=True,
                check=False,
            )
        if run.helper is not None and run.helper.poll() is None:
            run.helper.kill()


###############################################################################
@pytest.fixture
def backend_run(tmp_path: Path) -> BackendRun:
    return BackendRun(tmp_path, free_port())


###############################################################################
def assert_clean_shutdown(
    run: BackendRun, outcome: dict[str, Any], *, work_may_be_abandoned: bool = False
) -> None:
    output = run.output()
    assert not outcome["hung"], output
    # 4 = shutdown finished, but a request thread was abandoned at the deadline.
    assert outcome["exit_code"] in ({0, 4} if work_may_be_abandoned else {0}), output
    assert outcome["seconds"] < EXIT_BUDGET_SECONDS, output
    assert "Traceback" not in output, output
    assert "KeyboardInterrupt" not in output, output
    assert "CancelledError" not in output, output
    assert port_is_free(run.port), "The port is still occupied after shutdown."


###############################################################################
def test_ctrl_c_while_idle_exits_gracefully_and_releases_everything(
    backend_run: BackendRun,
) -> None:
    backend_run.start()
    backend_run.wait_ready()
    outcome = backend_run.stop()

    assert_clean_shutdown(backend_run, outcome)
    output = backend_run.output()
    assert "Shutdown requested (SIGINT)" in output
    assert "Shutdown complete" in output
    assert not psutil.pid_exists(outcome["pid"])


###############################################################################
def test_ctrl_c_during_initialization_never_leaves_a_traceback(
    backend_run: BackendRun,
) -> None:
    backend_run.start()
    backend_run.wait_initializing()
    outcome = backend_run.stop()

    assert_clean_shutdown(backend_run, outcome)
    assert "Interrupted during initialization (SIGINT)" in backend_run.output()


###############################################################################
def test_repeated_signals_are_tolerated_and_cleanup_still_completes(
    backend_run: BackendRun,
) -> None:
    backend_run.start(signals=4)
    backend_run.wait_ready()
    outcome = backend_run.stop()

    assert_clean_shutdown(backend_run, outcome)
    assert backend_run.output().count("Shutdown complete") == 1


###############################################################################
def test_ctrl_break_is_handled_like_ctrl_c(backend_run: BackendRun) -> None:
    backend_run.start(event="ctrl_break")
    backend_run.wait_ready()
    outcome = backend_run.stop()

    assert_clean_shutdown(backend_run, outcome)
    assert "Shutdown requested (SIGBREAK)" in backend_run.output()


###############################################################################
def test_repeated_start_and_shutdown_cycles_keep_the_same_storage(
    tmp_path: Path,
) -> None:
    port = free_port()
    for _ in range(3):
        run = BackendRun(tmp_path, port)
        run.start()
        run.wait_ready()
        outcome = run.stop()
        assert_clean_shutdown(run, outcome)


###############################################################################
def adsorption_csv(experiments: int, points: int = 8) -> str:
    lines = [
        "experiment,adsorbent,adsorbate,temperature [K],pressure [bar],uptake [mol/kg]"
    ]
    for index in range(experiments):
        saturation = 1.0 + (index % 7) * 0.5
        for point in range(1, points + 1):
            pressure = point * 0.4
            uptake = saturation * pressure / (1 + pressure)
            lines.append(
                f"E{index},Adsorbent {index % 5},CO2,298.15,{pressure},{uptake:.6f}"
            )
    return "\n".join(lines) + "\n"


###############################################################################
def restart_and_list_sessions(run: BackendRun) -> list[dict[str, Any]]:
    """Start a fresh backend on the same storage, list sessions, then stop it."""
    again = BackendRun(run.root, free_port())
    again.start()
    again.wait_ready()
    status, payload = again.request("GET", "/api/v1/fitting/sessions")
    assert status == 200, payload
    sessions = payload["items"]
    assert_clean_shutdown(again, again.stop())
    return sessions


###############################################################################
def test_ctrl_c_during_a_fitting_session_cancels_it_and_restart_is_consistent(
    backend_run: BackendRun,
) -> None:
    backend_run.start(signals=3)
    backend_run.wait_ready()
    backend_run.import_csv("shutdown_fit", adsorption_csv(250))
    status, started = backend_run.request(
        "POST",
        "/api/v1/fitting/sessions",
        {
            "name": "interrupted",
            "dataset_id": backend_run.dataset_id,
            "models": ["langmuir", "freundlich"],
            "optimizer": "trf",
            "max_evaluations": 5000,
        },
    )
    assert status in {200, 202}, started
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        _, job = backend_run.request("GET", f"/api/v1/fitting/jobs/{started['job_id']}")
        if job["status"] == "running":
            break
        time.sleep(0.1)
    assert job["status"] == "running", job
    time.sleep(1.0)  # the fit is genuinely in progress

    outcome = backend_run.stop()
    assert_clean_shutdown(backend_run, outcome)
    assert "Shutdown complete" in backend_run.output()

    sessions = restart_and_list_sessions(backend_run)
    interrupted = [item for item in sessions if item["name"] == "interrupted"]
    assert interrupted, sessions
    assert all(item["status"] != "running" for item in sessions), sessions


###############################################################################
def test_ctrl_c_during_a_large_import_leaves_the_database_consistent(
    backend_run: BackendRun,
) -> None:
    rows = 60_000
    backend_run.start()
    backend_run.wait_ready()
    failures: list[Exception] = []

    def commit() -> None:
        try:
            backend_run.import_csv(
                "shutdown_import", adsorption_csv(rows // 8), timeout=90
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(exc)  # the connection may be cut by the shutdown

    importer = threading.Thread(target=commit)
    importer.start()
    time.sleep(1.5)  # the request is in flight
    outcome = backend_run.stop()
    importer.join(timeout=60)

    assert_clean_shutdown(backend_run, outcome, work_may_be_abandoned=True)
    connection = sqlite3.connect(backend_run.database_file())
    try:
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        stored = connection.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
    finally:
        connection.close()
    # The import is atomic: nothing, or every row, never a partial dataset. An
    # empty database is only acceptable if the shutdown itself cut the request.
    assert stored in {0, rows}, f"{stored} observations stored ({failures})"
    if stored == 0:
        assert failures, "The import neither stored data nor reported an interruption."
    sessions = restart_and_list_sessions(backend_run)
    assert sessions == []
