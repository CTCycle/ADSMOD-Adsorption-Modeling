# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""Single source of truth for the optional deep learning packages.

Availability is derived from the real environment: the ``*.dist-info``
directories of the virtual environment, their versions against ``uv.lock`` and
a verification probe that runs in a child process (the API process never
imports torch or keras). The probe result is persisted together with the
fingerprint of the installed packages and reused until they change.

Install, repair and uninstall run uv as supervised children on a worker thread
while ADSMOD keeps running: one operation at a time, a cross-process lock
shared with the launcher, per-command timeouts, cancel, one log per operation,
and a rollback that only undoes what the failed operation changed.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, NamedTuple

import psutil

from server.common.path import resolve_storage_root
from server.common.processes import NO_CONSOLE, run_supervised, terminate_tree
from server.common.utils.logger import logger
from server.configurations.bootstrap import REPOSITORY_ROOT
from server.configurations.settings import AdsmodConfig
from server.domain.deep_learning import (
    DeepLearningAction,
    DeepLearningActions,
    DeepLearningActionState,
    DeepLearningCheck,
    DeepLearningEnvironment,
    DeepLearningError,
    DeepLearningOperation,
    DeepLearningPlanResponse,
    DeepLearningStatusName,
    DeepLearningStatusResponse,
    DeepLearningVerification,
)
from server.services import deep_learning_runner as runner

MIN_FREE_BYTES = 8 * 1024**3
ESTIMATED_WHEEL_BYTES = 3 * 1024**3
NVIDIA_CACHE_SECONDS = 300.0
PROBE_TIMEOUT_SECONDS = 300.0
DRY_RUN_TIMEOUT_SECONDS = 180.0
SYNC_TIMEOUT_SECONDS = 2 * 3600.0
UNINSTALL_TIMEOUT_SECONDS = 1800.0
CORE_CHECK_TIMEOUT_SECONDS = 300.0
NETWORK_CHECK_TIMEOUT_SECONDS = 4.0
LOG_HISTORY = 10
LOG_TAIL_LINES = 80
STATE_SCHEMA_VERSION = 2
MIN_DRIVER_CUDA = (13, 0)
DEEP_LEARNING_PACKAGES = runner.OPTIONAL_PACKAGES
RUNNER_PATH = Path(runner.__file__).resolve()
DEPENDENCY_LOCK_PATH = REPOSITORY_ROOT / "runtimes" / "dependencies.lock"
LOCK_BYTE_OFFSET = 1 << 20
BINARY_SUFFIXES = (".pyd", ".dll", ".so")
# uv settings that describe this machine (cache, network, certificates). Every
# other UV_* variable can redirect or invalidate a sync that uv.lock defines.
UV_KEPT_VARIABLES = (
    "UV_CACHE_DIR",
    "UV_CONCURRENT_",
    "UV_HTTP_",
    "UV_INSECURE_HOST",
    "UV_LINK_MODE",
    "UV_NATIVE_TLS",
    "UV_OFFLINE",
    "UV_SYSTEM_CERTS",
)
ACTION_LABELS = {"install": "Install", "repair": "Repair", "uninstall": "Uninstall"}


###############################################################################
class DeepLearningOperationError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


###############################################################################
class _Stopped(Exception):
    """The running step was stopped by Cancel or by application shutdown."""


###############################################################################
class _Failure(Exception):
    def __init__(self, code: str, summary: str) -> None:
        super().__init__(summary)
        self.code = code
        self.summary = summary


###############################################################################
class Installed(NamedTuple):
    version: str
    modified: int
    directory: str


###############################################################################
@dataclass(frozen=True)
class _LockInfo:
    modified: int
    packages: dict[str, dict[str, Any]]
    exclusive: frozenset[str]
    shared: frozenset[str]  # used by deep learning and the development tools
    development: frozenset[str]  # used only by the development tools


###############################################################################
@dataclass(frozen=True)
class _Before:
    """The environment an operation started from, for its rollback."""

    installed: frozenset[str]
    damaged: frozenset[str]
    complete: bool
    feature_set: str


###############################################################################
@dataclass
class _NvidiaInfo:
    gpu_names: list[str] = field(default_factory=list)
    driver_version: str | None = None
    cuda_level: str | None = None


###############################################################################
@dataclass
class _Task:
    """Work that currently owns the deep learning environment."""

    kind: Literal["operation", "verification"]
    started_at: str
    stop: threading.Event = field(default_factory=threading.Event)
    reason: Literal["cancelled", "interrupted"] = "cancelled"
    cancellable: bool = True
    pid: int | None = None
    thread: threading.Thread | None = None


###############################################################################
@dataclass
class _Snapshot:
    installed: dict[str, Installed]
    fingerprint: str
    missing: list[str]
    mismatches: list[str]
    verification: dict[str, Any] | None
    current: bool
    task: _Task | None
    operation: dict[str, Any] | None


###############################################################################
class DependencyLock:
    """Cross-process lock shared with the launcher's dependency sync.

    The operating system releases it when its holder exits, even after a hard
    kill, so a lock file left behind by a dead process never blocks anyone. The
    launcher holds the file open without sharing; this process locks one byte
    well past the owner record, which stays readable for diagnostics.
    """

    # -------------------------------------------------------------------------
    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd: int | None = None

    # -------------------------------------------------------------------------
    def acquire(self, owner: str) -> bool:
        if self._fd is not None:
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0))
        except OSError:
            return False
        try:
            self._lock(fd, release=False)
        except OSError:
            os.close(fd)
            return False
        record = {"pid": os.getpid(), "owner": owner, "since": runner.utc_now()}
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, json.dumps(record).encode("utf-8"))
        self._fd = fd
        return True

    # -------------------------------------------------------------------------
    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            self._lock(fd, release=True)
        except OSError:
            pass
        os.close(fd)

    # -------------------------------------------------------------------------
    def holder(self) -> str:
        """Describe who holds the lock, for an actionable refusal message."""
        try:
            record = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        except PermissionError:
            return "the launcher is syncing dependencies"
        except OSError, ValueError:
            record = {}
        owner = record.get("owner") if isinstance(record, dict) else None
        pid = record.get("pid") if isinstance(record, dict) else None
        if owner:
            return f"{owner} (process {pid}) is changing dependencies"
        return "another process is changing dependencies"

    # -------------------------------------------------------------------------
    def is_free(self) -> bool:
        if self._fd is not None:
            return False
        if not self.acquire("ADSMOD availability check"):
            return False
        self.release()
        return True

    # -------------------------------------------------------------------------
    @staticmethod
    def _lock(fd: int, *, release: bool) -> None:
        if sys.platform == "win32":
            import msvcrt  # noqa: PLC0415

            os.lseek(fd, LOCK_BYTE_OFFSET, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK if release else msvcrt.LK_NBLCK, 1)
            return
        import fcntl  # noqa: PLC0415

        fcntl.flock(fd, fcntl.LOCK_UN if release else fcntl.LOCK_EX | fcntl.LOCK_NB)


###############################################################################
class _OperationLog:
    # -------------------------------------------------------------------------
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._handle = path.open("a", encoding="utf-8", errors="replace")
        self._lock = threading.Lock()

    # -------------------------------------------------------------------------
    def raw(self, line: str) -> None:
        with self._lock:
            if not self._handle.closed:
                # The log is a convenience: a full disk must not stop the operation.
                with contextlib.suppress(OSError):
                    self._handle.write(line + "\n")
                    self._handle.flush()

    # -------------------------------------------------------------------------
    def note(self, message: str) -> None:
        self.raw(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")

    # -------------------------------------------------------------------------
    def close(self) -> None:
        with self._lock, contextlib.suppress(OSError):
            self._handle.close()


###############################################################################
class DeepLearningManager:
    def __init__(self, config: AdsmodConfig, *, is_busy: Callable[[], bool]) -> None:
        self.config = config
        self.is_busy = is_busy
        self.directory = resolve_storage_root(config) / "deep_learning"
        self.state_path = self.directory / "state.json"
        self.logs_dir = self.directory / "logs"
        self.venv_dir = Path(sys.prefix)
        self.venv_python = Path(sys.executable)
        self.site_packages = Path(sysconfig.get_paths()["purelib"])
        self.profile_path = self.venv_dir / ".adsmod-dependency-state.json"
        self.project_dir = RUNNER_PATH.parents[1]
        self.uv_lock_path = self.project_dir / "uv.lock"
        self.dependency_lock = DependencyLock(DEPENDENCY_LOCK_PATH)
        self.stopping = False
        self._guard = threading.RLock()
        self._preflight = threading.Lock()
        self._state = self._load_state()
        self._task: _Task | None = None
        self._skipped_fingerprint: str | None = None
        self._lock_info: _LockInfo | None = None
        self._bad_lock: int | None = None
        self._top_levels: tuple[str, dict[str, str]] | None = None
        self._nvidia_cache: tuple[float, _NvidiaInfo] | None = None

    ###########################################################################
    # Persisted state
    ###########################################################################
    def _load_state(self) -> dict[str, Any]:
        state = runner.read_json(self.state_path) or {}
        if state.get("schema_version") != STATE_SCHEMA_VERSION:
            return {"operation": None, "verification": None}
        operation, verification = state.get("operation"), state.get("verification")
        try:
            self._operation_model(operation)
        except AttributeError, KeyError, TypeError, ValueError:
            logger.warning("Ignored an unreadable deep learning operation record.")
            operation = None
        if not (
            isinstance(verification, dict)
            and isinstance(verification.get("devices", []), list)
        ):
            verification = None
        return {"operation": operation or None, "verification": verification}

    # -------------------------------------------------------------------------
    def _persist(self) -> None:
        with self._guard:
            payload = {"schema_version": STATE_SCHEMA_VERSION, **self._state}
            try:
                runner.write_json_atomic(self.state_path, payload)
            except OSError:
                # A full disk must not stop an operation, least of all its rollback.
                logger.warning(
                    "The deep learning state could not be saved.", exc_info=True
                )

    # -------------------------------------------------------------------------
    @staticmethod
    def _owner_alive(operation: dict[str, Any]) -> bool:
        pid = operation.get("owner_pid")
        if not isinstance(pid, int) or pid == os.getpid():
            return False
        try:
            process = psutil.Process(pid)
            return (
                abs(process.create_time() - float(operation.get("owner_created", 0)))
                < 2.0
            )
        except psutil.Error, ValueError:
            return False

    # -------------------------------------------------------------------------
    def start(self) -> None:
        """Reconcile an operation a previous process left running, then verify."""
        threading.Thread(
            target=self._check_stored_result, name="adsmod-dl-startup", daemon=True
        ).start()
        self._maybe_auto_verify(self._snapshot())

    # -------------------------------------------------------------------------
    def _check_stored_result(self) -> None:
        """Recheck a stored verification against package files and the GPU.

        Damaged files withdraw it. A different driver, GPU or GPU visibility
        only repeats it once, and deep learning stays available meanwhile.
        """
        self._clear_interrupted_leftovers()
        gpu = self._gpu_signature()
        installed = self.scan_installed()
        try:
            damaged = self._damaged_packages(installed)
        except OSError:
            logger.warning("Deep learning files could not be checked.", exc_info=True)
            return
        with self._guard:
            snapshot = self._snapshot()
            if (
                snapshot.task is not None
                or not snapshot.current
                or not (snapshot.verification or {}).get("ok")
                or snapshot.fingerprint != self.fingerprint(installed)
            ):
                return
            if damaged:
                self._state["verification"].update(
                    ok=False, error=self._damage_message(damaged)
                )
                self._persist()
            elif self._state["verification"].get("gpu") != gpu and not self.stopping:
                self._start_task("verification", self._run_verification)

    # -------------------------------------------------------------------------
    def _clear_interrupted_leftovers(self) -> None:
        """Run the cleanup that a stopped or killed operation could not.

        Waiting for the next operation is not enough: after an uninstall there
        may be none, and only Install would be offered.
        """
        self._reconcile_owner()
        with self._guard:
            operation = self._state.get("operation")
            if (
                self._task is not None
                or not operation
                or operation.get("status") != "interrupted"
                or not isinstance(operation.get("foreign_entries"), list)
                or not self.dependency_lock.acquire("ADSMOD cleanup")
            ):
                return
        # The lock keeps a new operation out while large folders are deleted.
        try:
            log = _OperationLog(Path(operation["log_path"]))
            try:
                self._remove_leftovers(log)
            finally:
                log.close()
            with self._guard:
                # Once only: entries added from now on are not leftovers.
                operation["foreign_entries"] = None
                self._persist()
        except OSError:
            logger.warning("Deep learning leftovers remain.", exc_info=True)
        finally:
            self.dependency_lock.release()

    # -------------------------------------------------------------------------
    def _gpu_signature(self, *, force: bool = False) -> dict[str, Any]:
        """What decides whether PyTorch can use a GPU besides the packages."""
        nvidia = self._nvidia(force=force)
        return {
            "names": nvidia.gpu_names,
            "driver": nvidia.driver_version,
            "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }

    # -------------------------------------------------------------------------
    def _reconcile_owner(self) -> None:
        """Close a "running" operation whose process no longer exists."""
        with self._guard:
            operation = self._state.get("operation")
            if (
                self._task is None
                and operation
                and operation.get("status") == "running"
                and not self._owner_alive(operation)
            ):
                self._finish_interrupted(operation)
                self._persist()

    # -------------------------------------------------------------------------
    @staticmethod
    def _finish_interrupted(operation: dict[str, Any]) -> None:
        action = ACTION_LABELS.get(str(operation.get("action")), "operation").lower()
        operation.update(
            status="interrupted",
            finished_at=runner.utc_now(),
            progress=None,
            error={
                "code": "interrupted",
                "summary": f"ADSMOD stopped during the {action} ({operation.get('phase')}).",
                "hint": runner.HINTS["interrupted"],
            },
        )

    ###########################################################################
    # Environment inspection
    ###########################################################################
    def scan_installed(self) -> dict[str, Installed]:
        """Installed distributions from their ``*.dist-info`` directory names."""
        installed: dict[str, Installed] = {}
        try:
            entries = os.scandir(self.site_packages)
        except OSError:
            return installed
        with entries:
            for entry in entries:
                if not entry.name.endswith(".dist-info"):
                    continue
                name, _, version = entry.name[: -len(".dist-info")].partition("-")
                if not version:
                    continue
                try:
                    modified = entry.stat().st_mtime_ns
                except OSError:
                    modified = 0
                installed[runner.normalize(name)] = Installed(
                    version, modified, entry.name
                )
        return installed

    # -------------------------------------------------------------------------
    @staticmethod
    def fingerprint(installed: dict[str, Installed]) -> str:
        items = sorted(
            (name, item.version, item.modified) for name, item in installed.items()
        )
        return hashlib.sha256(json.dumps(items).encode("utf-8")).hexdigest()[:20]

    # -------------------------------------------------------------------------
    def lock_info(self) -> _LockInfo | None:
        try:
            modified = self.uv_lock_path.stat().st_mtime_ns
        except OSError:
            return None
        cached = self._lock_info
        if cached is not None and cached.modified == modified:
            return cached
        if self._bad_lock == modified:
            return None
        try:
            packages = runner.load_lock_packages(self.uv_lock_path)
            exclusive = frozenset(runner.exclusive_packages(packages))
            optional = runner.optional_packages(packages)
            core = runner.core_packages(packages, development=False)
            tools = runner.core_packages(packages, development=True) - core
        except AttributeError, KeyError, OSError, TypeError, ValueError:
            # Only package changes need the lock file; the core does not.
            logger.warning("uv.lock could not be read.", exc_info=True)
            self._bad_lock = modified
            return None
        info = _LockInfo(
            modified,
            packages,
            exclusive,
            shared=frozenset(tools & optional),
            development=frozenset(tools - optional),
        )
        self._lock_info = info
        return info

    # -------------------------------------------------------------------------
    def _damaged_packages(self, installed: dict[str, Installed]) -> list[str]:
        """Deep learning packages an interrupted change left half written."""
        lock = self.lock_info()
        return sorted(
            name
            for name in (lock.exclusive if lock else frozenset()) & installed.keys()
            if runner.is_damaged(self.site_packages / installed[name].directory)
        )

    # -------------------------------------------------------------------------
    @staticmethod
    def _damage_message(damaged: list[str]) -> str:
        return f"Files are missing or damaged: {', '.join(damaged)}. Use Repair."

    # -------------------------------------------------------------------------
    def _removable(self, installed: dict[str, Installed]) -> list[str]:
        """Packages an uninstall removes.

        Those shared with the development tools go too, unless any of those
        tools is installed.
        """
        lock = self.lock_info()
        if lock is None:
            return []
        names = lock.exclusive
        if not lock.development & installed.keys():
            names = names | lock.shared
        return sorted(names & installed.keys())

    # -------------------------------------------------------------------------
    def _foreign_entries(self, previous: dict[str, Any] | None) -> list[str]:
        """Unowned site-packages entries that no deep learning change created.

        An operation removes any other unowned entry it leaves behind, such as
        the multi-gigabyte directory of a half-written package. An interrupted
        operation had no chance to do that, so its successor uses its list.
        """
        if previous and previous.get("status") == "interrupted":
            known = previous.get("foreign_entries")
            if isinstance(known, list):
                return known
        lock = self.lock_info()
        packages = lock.exclusive | lock.shared if lock else frozenset()
        return sorted(
            name
            for name in runner.unowned_entries(self.site_packages)
            if runner.normalize(name.partition("-")[0]) not in packages
        )

    # -------------------------------------------------------------------------
    def _remove_leftovers(self, log: _OperationLog) -> None:
        """Delete what the running operation left without an owning package."""
        with self._guard:
            known = self._state["operation"]["foreign_entries"]
        for name in sorted(runner.unowned_entries(self.site_packages) - set(known)):
            path = self.site_packages / name
            log.note(f"Removing the leftover {name}.")
            for attempt in range(runner.FILE_RETRIES):
                try:
                    if path.is_dir() and not path.is_symlink():
                        shutil.rmtree(path)
                    else:
                        path.unlink()
                    break
                except FileNotFoundError:
                    break
                except OSError as exc:
                    # Antivirus and indexing briefly hold files just written.
                    if attempt == runner.FILE_RETRIES - 1:
                        log.note(f"Could not remove {name}: {exc}")
                        with self._guard:
                            self._state["operation"]["warnings"].append(
                                f"Could not remove {path}; delete it to free its disk space."
                            )
                    else:
                        time.sleep(0.5)

    # -------------------------------------------------------------------------
    def _drop_duplicate_records(self, log: _OperationLog) -> None:
        """Keep one ``dist-info`` per package; uv cannot uninstall one with two.

        Stopping an update midway can leave the record of the replaced version.
        """
        lock = self.lock_info()
        if lock is None:
            return
        found: dict[str, list[str]] = {}
        for path in sorted(self.site_packages.glob("*-*.dist-info")):
            name = runner.normalize(path.name.partition("-")[0])
            if name in lock.exclusive:
                found.setdefault(name, []).append(path.name)
        for name, directories in found.items():
            expected = f"-{lock.packages[name].get('version')}.dist-info"
            keep = next(
                (item for item in directories if item.endswith(expected)),
                directories[-1],
            )
            for directory in directories:
                if directory != keep:
                    log.note(f"Removing the outdated record {directory}.")
                    shutil.rmtree(self.site_packages / directory)

    # -------------------------------------------------------------------------
    def _snapshot(self) -> _Snapshot:
        installed = self.scan_installed()
        fingerprint = self.fingerprint(installed)
        lock = self.lock_info()
        mismatches: list[str] = []
        if lock is not None:
            for name in sorted(lock.exclusive & installed.keys()):
                expected = lock.packages[name].get("version")
                if expected and installed[name].version != expected:
                    mismatches.append(
                        f"{name} {installed[name].version} (expected {expected})"
                    )
        with self._guard:
            self._reconcile_owner()
            verification = self._state.get("verification")
            operation = self._state.get("operation")
            return _Snapshot(
                installed=installed,
                fingerprint=fingerprint,
                missing=[
                    name for name in DEEP_LEARNING_PACKAGES if name not in installed
                ],
                mismatches=mismatches,
                verification=dict(verification) if verification else None,
                current=bool(verification)
                and verification.get("fingerprint") == fingerprint,
                task=self._task,
                operation=dict(operation) if operation else None,
            )

    # -------------------------------------------------------------------------
    def _exclusive_top_levels(self, snapshot: _Snapshot) -> dict[str, str]:
        """Top-level import paths of the installed ML-only distributions."""
        cached = self._top_levels
        if cached is not None and cached[0] == snapshot.fingerprint:
            return cached[1]
        lock = self.lock_info()
        tops: dict[str, str] = {}
        for name in sorted(
            (lock.exclusive if lock else set()) & snapshot.installed.keys()
        ):
            directory = self.site_packages / snapshot.installed[name].directory
            try:
                record = (directory / "RECORD").read_text(
                    encoding="utf-8", errors="replace"
                )
            except OSError:
                continue
            for line in record.splitlines():
                top = line.split(",", 1)[0].split("/", 1)[0]
                if (
                    top
                    and not top.endswith(".dist-info")
                    and top not in {"..", "__pycache__"}
                ):
                    tops.setdefault(os.path.normcase(top), name)
        self._top_levels = (snapshot.fingerprint, tops)
        return tops

    # -------------------------------------------------------------------------
    def _loaded_binaries(self, snapshot: _Snapshot) -> list[str]:
        """ML-only distributions with a binary module loaded in this process.

        Windows cannot replace or delete a loaded extension module, so changing
        such a package needs a restart first. Pure-Python imports do not count.
        """
        tops = self._exclusive_top_levels(snapshot)
        if not tops:
            return []
        root = os.path.normcase(str(self.site_packages)) + os.sep
        loaded: set[str] = set()
        for module in list(sys.modules.values()):
            path = getattr(module, "__file__", None)
            if not isinstance(path, str) or not path.lower().endswith(BINARY_SUFFIXES):
                continue
            path = os.path.normcase(os.path.abspath(path))
            if path.startswith(root):
                owner = tops.get(path[len(root) :].split(os.sep, 1)[0])
                if owner is not None:
                    loaded.add(owner)
        return sorted(loaded)

    # -------------------------------------------------------------------------
    def _files_in_use(self, names: set[str]) -> list[str]:
        """Binary files of these distributions that another process has loaded."""
        snapshot = self._snapshot()
        tops = {
            top
            for top, owner in self._exclusive_top_levels(snapshot).items()
            if owner in names
        }
        busy: list[str] = []
        for top in sorted(tops):
            root = self.site_packages / top
            candidates = (
                [(str(root.parent), [root.name])]
                if root.is_file()
                else [(directory, files) for directory, _, files in os.walk(root)]
            )
            for directory, files in candidates:
                for file in files:
                    if not file.lower().endswith(BINARY_SUFFIXES):
                        continue
                    path = Path(directory) / file
                    try:
                        with path.open("r+b"):
                            pass
                    except PermissionError:
                        busy.append(str(path.relative_to(self.site_packages)))
                        if len(busy) >= 5:
                            return busy
                    except OSError:
                        continue
        return busy

    # -------------------------------------------------------------------------
    def _nvidia(self, *, force: bool = False) -> _NvidiaInfo:
        now = time.monotonic()
        cached = self._nvidia_cache
        if not force and cached is not None and now - cached[0] < NVIDIA_CACHE_SECONDS:
            return cached[1]
        info = _NvidiaInfo()
        executable = shutil.which("nvidia-smi")
        if executable is not None:
            try:
                query = subprocess.run(  # noqa: S603
                    [
                        executable,
                        "--query-gpu=name,driver_version",
                        "--format=csv,noheader",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                    creationflags=NO_CONSOLE,
                )
                for line in query.stdout.splitlines():
                    name, _, driver = line.partition(",")
                    if name.strip():
                        info.gpu_names.append(name.strip())
                        info.driver_version = (
                            info.driver_version or driver.strip() or None
                        )
                summary = subprocess.run(  # noqa: S603
                    [executable],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                    creationflags=NO_CONSOLE,
                )
                match = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", summary.stdout)
                info.cuda_level = match.group(1) if match else None
            except OSError, subprocess.SubprocessError:
                logger.warning(
                    "nvidia-smi could not be queried for deep learning diagnostics."
                )
        self._nvidia_cache = (now, info)
        return info

    # -------------------------------------------------------------------------
    @staticmethod
    def platform_supported() -> bool:
        return sys.platform == "win32" and platform.machine().upper() in {
            "AMD64",
            "X86_64",
        }

    # -------------------------------------------------------------------------
    def _uv_executable(self) -> str | None:
        bundled = REPOSITORY_ROOT / "runtimes" / "uv" / "uv.exe"
        if bundled.is_file():
            return str(bundled)
        return shutil.which("uv")

    ###########################################################################
    # Status
    ###########################################################################
    def _derive(self, snapshot: _Snapshot) -> tuple[DeepLearningStatusName, str | None]:
        task = snapshot.task
        if task is not None and task.kind == "operation" and snapshot.operation:
            label = ACTION_LABELS[snapshot.operation["action"]]
            return "installing", f"{label} is running."
        if not self.platform_supported():
            return (
                "incompatible",
                "Deep learning packages are only available for Windows x64.",
            )
        if len(snapshot.missing) == len(DEEP_LEARNING_PACKAGES):
            return "not_installed", None
        if snapshot.missing:
            return (
                "failed",
                f"Incomplete installation: missing {', '.join(snapshot.missing)}.",
            )
        if snapshot.mismatches:
            return (
                "incompatible",
                "Installed versions differ from uv.lock: "
                + ", ".join(snapshot.mismatches)
                + ". Use Repair.",
            )
        if snapshot.current and snapshot.verification:
            if snapshot.verification.get("ok"):
                return "installed", None
            return "failed", str(
                snapshot.verification.get("error") or "Verification failed."
            )
        if task is None and snapshot.fingerprint == self._skipped_fingerprint:
            return (
                "failed",
                "Verification was cancelled; use Verify to check the packages.",
            )
        return "verifying", "Verifying the installed packages."

    # -------------------------------------------------------------------------
    def _action_states(
        self, snapshot: _Snapshot, loaded: list[str]
    ) -> dict[str, DeepLearningActionState]:
        def state(reason: str | None) -> DeepLearningActionState:
            return DeepLearningActionState(allowed=reason is None, reason=reason)

        task = snapshot.task
        present = len(snapshot.missing) < len(DEEP_LEARNING_PACKAGES)
        lock = self.lock_info()
        removable = lock is not None and bool(
            lock.exclusive & snapshot.installed.keys()
        )
        common: str | None = None
        if self.stopping:
            common = "ADSMOD is shutting down."
        elif task is not None and task.kind == "operation":
            common = "Another deep learning operation is running."
        elif task is not None:
            common = "Verification is running; wait for it or cancel it."
        tooling: str | None = None
        if self._uv_executable() is None:
            tooling = "uv was not found; run the launcher setup first."
        elif lock is None:
            tooling = "uv.lock is missing or unreadable; run the launcher setup first."
        busy = (
            "Wait for the running dataset build or training to finish."
            if common is None and self.is_busy()
            else None
        )
        unsupported = (
            None if self.platform_supported() else "Only available for Windows x64."
        )
        restart = (
            f"Restart ADSMOD first: {', '.join(loaded)} is loaded in this process "
            "(a dataset was built), and Windows cannot replace loaded files."
            if loaded
            else None
        )
        complete = not snapshot.missing
        if task is None:
            cancel = "Nothing is running."
        elif not task.cancellable:
            cancel = (
                "Restoring the previous environment; this step cannot be cancelled."
            )
        else:
            cancel = None
        return {
            "install": state(
                common
                or unsupported
                or tooling
                or busy
                or ("Already installed; use Repair to reinstall." if complete else None)
            ),
            "repair": state(
                common
                or unsupported
                or tooling
                or busy
                or (None if present else "Nothing to repair; use Install.")
                or restart
            ),
            "uninstall": state(
                common
                or tooling
                or busy
                or (None if removable else "Nothing to uninstall.")
                or restart
            ),
            "verify": state(
                common or (None if complete else "Install the packages first.")
            ),
            "cancel": state(cancel),
        }

    # -------------------------------------------------------------------------
    def _maybe_auto_verify(self, snapshot: _Snapshot) -> bool:
        """Verify a complete installation whose fingerprint has no result yet."""
        if (
            snapshot.current
            or snapshot.missing
            or snapshot.mismatches
            or snapshot.task is not None
            or self.stopping
            or not self.platform_supported()
            or snapshot.fingerprint == self._skipped_fingerprint
        ):
            return False
        with self._guard:
            if self._task is not None or self.stopping:
                return False
            self._start_task("verification", self._run_verification)
        return True

    # -------------------------------------------------------------------------
    def status(self) -> DeepLearningStatusResponse:
        snapshot = self._snapshot()
        if self._maybe_auto_verify(snapshot):
            snapshot = self._snapshot()
        name, reason = self._derive(snapshot)
        loaded = self._loaded_binaries(snapshot)
        verification = snapshot.verification if snapshot.current else None
        nvidia = self._nvidia()
        warnings: list[str] = []
        if (
            name == "installed"
            and verification
            and not verification.get("cuda_available")
            and nvidia.gpu_names
        ):
            warnings.append(
                "An NVIDIA GPU was detected but PyTorch cannot use it "
                f"({verification.get('cuda_error') or 'CUDA unavailable'}); training runs on the CPU. "
                "Update the NVIDIA driver (ADSMOD never changes drivers)."
            )
        versions = {
            package: snapshot.installed[package].version
            if package in snapshot.installed
            else None
            for package in DEEP_LEARNING_PACKAGES
        }
        task = snapshot.task
        recorded = snapshot.verification
        return DeepLearningStatusResponse(
            status=name,
            available=name == "installed",
            reason=reason,
            restart_required=bool(loaded),
            warnings=warnings,
            actions=DeepLearningActions(**self._action_states(snapshot, loaded)),
            operation=self._operation_model(snapshot.operation),
            verification=DeepLearningVerification(
                running=task is not None and task.kind == "verification",
                started_at=task.started_at
                if task is not None and task.kind == "verification"
                else None,
                completed_at=recorded.get("completed_at") if recorded else None,
                current=snapshot.current,
                ok=recorded.get("ok") if recorded else None,
                error=recorded.get("error") if recorded else None,
                cuda_available=recorded.get("cuda_available") if recorded else None,
                cuda_error=recorded.get("cuda_error") if recorded else None,
            )
            if recorded or task is not None
            else None,
            environment=DeepLearningEnvironment(
                python_version=platform.python_version(),
                platform=f"{sys.platform}/{platform.machine()}",
                torch_version=versions["torch"],
                keras_version=versions["keras"],
                scikit_learn_version=versions["scikit-learn"],
                torch_cuda=verification.get("torch_cuda") if verification else None,
                driver_cuda=nvidia.cuda_level,
                driver_version=nvidia.driver_version,
                cuda_available=verification.get("cuda_available")
                if verification
                else None,
                devices=list(verification.get("devices", [])) if verification else [],
                gpu_names=nvidia.gpu_names,
            ),
        )

    # -------------------------------------------------------------------------
    @staticmethod
    def _operation_model(
        operation: dict[str, Any] | None,
    ) -> DeepLearningOperation | None:
        if not operation:
            return None
        error = operation.get("error")
        return DeepLearningOperation(
            id=str(operation["id"]),
            action=operation["action"],
            status=operation["status"],
            phase=str(operation.get("phase") or ""),
            progress=operation.get("progress"),
            last_line=operation.get("last_line"),
            started_at=str(operation["started_at"]),
            finished_at=operation.get("finished_at"),
            error=DeepLearningError(**error) if error else None,
            warnings=list(operation.get("warnings", [])),
            log_path=str(operation.get("log_path") or ""),
        )

    # -------------------------------------------------------------------------
    def availability(self) -> tuple[bool, str | None]:
        """Cheap check used by the request guard and the capabilities endpoint."""
        name, reason = self._derive(self._snapshot())
        return name == "installed", reason

    # -------------------------------------------------------------------------
    def devices(self) -> tuple[bool, tuple[str, ...]]:
        """CUDA availability and device names from the current verification."""
        snapshot = self._snapshot()
        verification = snapshot.verification if snapshot.current else None
        if not verification:
            return False, ()
        return bool(verification.get("cuda_available")), tuple(
            str(name) for name in verification.get("devices", ())
        )

    ###########################################################################
    # Preflight
    ###########################################################################
    def _child_env(self) -> dict[str, str]:
        environment = {
            key: value
            for key, value in os.environ.items()
            if key not in {"PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"}
            and (not key.startswith("UV_") or key.startswith(UV_KEPT_VARIABLES))
        }
        environment["UV_PROJECT_ENVIRONMENT"] = str(self.venv_dir)
        environment.setdefault(
            "UV_CACHE_DIR", str(REPOSITORY_ROOT / "runtimes" / "cache" / "uv")
        )
        environment["UV_NO_PROGRESS"] = "1"
        environment["NO_COLOR"] = "1"
        environment["PYTHONIOENCODING"] = "utf-8"
        return environment

    # -------------------------------------------------------------------------
    def _installation_type(self) -> str:
        state = runner.read_json(self.profile_path) or {}
        return (
            "Development"
            if state.get("installationType") == "Development"
            else "Standard"
        )

    # -------------------------------------------------------------------------
    def _sync_command(
        self, uv: str, *, reinstall: list[str] | None = None, dry_run: bool = False
    ) -> list[str]:
        command = [
            uv,
            "sync",
            "--locked",
            "--inexact",
            "--extra",
            runner.EXTRA_NAME,
            "--python",
            str(Path(sys.base_prefix) / "python.exe"),
            *(
                ["--group", "dev"]
                if self._installation_type() == "Development"
                else ["--no-dev"]
            ),
        ]
        for name in reinstall or ():
            command += ["--reinstall-package", name]
        if dry_run:
            command.append("--dry-run")
        return command

    # -------------------------------------------------------------------------
    def _dry_run(self, uv: str, reinstall: list[str]) -> tuple[set[str], set[str], int]:
        lines: list[str] = []
        result = run_supervised(
            self._sync_command(uv, reinstall=reinstall, dry_run=True),
            cwd=self.project_dir,
            env=self._child_env(),
            timeout=DRY_RUN_TIMEOUT_SECONDS,
            should_stop=lambda: self.stopping,
            on_line=lines.append,
        )
        if result.returncode != 0:
            raise RuntimeError(runner.summarize(lines, result.returncode))
        return runner.parse_dry_run("\n".join(lines))

    # -------------------------------------------------------------------------
    def _download_size(self, names: list[str]) -> tuple[int | None, bool]:
        lock = self.lock_info()
        total, estimated = 0, False
        for name in names:
            package = lock.packages.get(name) if lock else None
            wheel = runner.wheel_for_windows(package) if package else None
            if wheel is None:
                continue
            size = wheel.get("size") or self._head_size(str(wheel.get("url", "")))
            if size is None:
                size, estimated = ESTIMATED_WHEEL_BYTES, True
            total += int(size)
        return (total or None), estimated

    # -------------------------------------------------------------------------
    @staticmethod
    def _head_size(url: str) -> int | None:
        if not url.startswith("https://"):
            return None
        try:
            request = urllib.request.Request(url, method="HEAD")  # noqa: S310
            with urllib.request.urlopen(
                request, timeout=NETWORK_CHECK_TIMEOUT_SECONDS
            ) as response:  # noqa: S310
                length = response.headers.get("Content-Length")
            return int(length) if length else None
        except urllib.error.URLError, OSError, ValueError:
            return None

    # -------------------------------------------------------------------------
    def _indexes_reachable(self, names: list[str]) -> list[str]:
        """Package indexes, among those the planned packages come from, that fail."""
        lock = self.lock_info()
        registries = sorted(
            {
                str(lock.packages[name].get("source", {}).get("registry"))
                for name in names
                if lock
                and name in lock.packages
                and lock.packages[name].get("source", {}).get("registry")
            }
        )
        unreachable: list[str] = []
        for registry in registries:
            try:
                request = urllib.request.Request(
                    registry.rstrip("/") + "/", method="HEAD"
                )  # noqa: S310
                with urllib.request.urlopen(
                    request, timeout=NETWORK_CHECK_TIMEOUT_SECONDS
                ):  # noqa: S310
                    pass
            except urllib.error.HTTPError:
                continue  # the server answered, so the network path works
            except urllib.error.URLError, OSError, ValueError:
                unreachable.append(registry)
        return unreachable

    # -------------------------------------------------------------------------
    def plan(self, action: DeepLearningAction) -> DeepLearningPlanResponse:
        snapshot = self._snapshot()
        loaded = self._loaded_binaries(snapshot)
        checks: list[DeepLearningCheck] = []

        def add(name: str, status: str, detail: str) -> None:
            checks.append(DeepLearningCheck(name=name, status=status, detail=detail))  # type: ignore[arg-type]

        add("Python", "ok", f"CPython {platform.python_version()} in {self.venv_dir}.")
        state = self._action_states(snapshot, loaded)[action]
        add(
            "Availability",
            "ok" if state.allowed else "blocked",
            state.reason or f"{ACTION_LABELS[action]} can start.",
        )
        with self._guard:  # the check takes the lock for a moment
            lock_free = self.dependency_lock.is_free()
        add(
            "Dependency lock",
            "ok" if lock_free else "blocked",
            "No other process is changing dependencies."
            if lock_free
            else f"Wait: {self.dependency_lock.holder()}.",
        )
        # A blocked action gets no dry run: during an operation uv waits for
        # that operation's environment lock until it times out.
        ready = state.allowed and lock_free
        lock = self.lock_info()
        uv = self._uv_executable()
        installed_exclusive = sorted(
            (lock.exclusive if lock else set()) & snapshot.installed.keys()
        )
        packages: list[str] = (
            self._removable(snapshot.installed)
            if ready or action == "uninstall"
            else []
        )
        # A half-written package looks installed to uv, so it must be named.
        replaced = (
            installed_exclusive
            if action == "repair"
            else self._damaged_packages(snapshot.installed)
        )
        downloads = 0
        if action != "uninstall" and uv and lock and ready:
            free = shutil.disk_usage(self.venv_dir).free
            add(
                "Disk space",
                "ok" if free >= MIN_FREE_BYTES else "blocked",
                f"{free / 1024**3:.1f} GB free; about {MIN_FREE_BYTES // 1024**3} GB required.",
            )
            try:
                added, removed, downloads = self._dry_run(uv, replaced)
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                add(
                    "Dependency plan",
                    "blocked",
                    f"uv could not compute the change: {exc}",
                )
                added, removed = set(), set()
            # A standard installation also adds packages that deep learning
            # shares with the development tools; those are not core drift.
            changed = (added | removed) - {runner.ROOT_PACKAGE}
            core = sorted(
                changed
                & runner.core_packages(
                    lock.packages,
                    development=self._installation_type() == "Development",
                )
                | changed - lock.packages.keys()
            )
            add(
                "Core packages",
                "blocked" if core else "ok",
                f"The environment differs from uv.lock for core packages ({', '.join(core)}). "
                + runner.HINTS["core_drift"]
                if core
                else "Only deep learning packages change.",
            )
            packages = sorted(changed - set(core))
            if downloads:
                unreachable = self._indexes_reachable(packages)
                add(
                    "Network",
                    "warning" if unreachable else "ok",
                    f"Not reachable: {', '.join(unreachable)}; the download will fail without internet access."
                    if unreachable
                    else "Package indexes are reachable.",
                )
            nvidia = self._nvidia()
            level = tuple(
                int(part)
                for part in (nvidia.cuda_level or "0").split(".")[:2]
                if part.isdigit()
            )
            if not nvidia.gpu_names:
                add(
                    "GPU",
                    "warning",
                    "No NVIDIA GPU detected; training will run on the CPU.",
                )
            elif level < MIN_DRIVER_CUDA:
                add(
                    "GPU",
                    "warning",
                    f"{nvidia.gpu_names[0]}: the driver supports CUDA {nvidia.cuda_level or 'unknown'}; 13.0 is "
                    "required for GPU training. Update the NVIDIA driver (ADSMOD never changes drivers); CPU training still works.",
                )
            else:
                add(
                    "GPU",
                    "ok",
                    f"{nvidia.gpu_names[0]}, driver {nvidia.driver_version} (CUDA {nvidia.cuda_level}). "
                    "PyTorch confirms GPU use after installation.",
                )
        changing = replaced if action == "install" else installed_exclusive
        if changing and state.allowed:
            busy = self._files_in_use(set(changing))
            add(
                "Files in use",
                "blocked" if busy else "ok",
                f"Another program has these files open: {', '.join(busy)}. Close it (training, another ADSMOD, a terminal) and retry."
                if busy
                else "No package file is in use.",
            )
        size, estimated = (None, False)
        if action != "uninstall" and downloads:
            size, estimated = self._download_size(packages)
        elif action != "uninstall" and ready:
            size = 0
        return DeepLearningPlanResponse(
            action=action,
            allowed=not any(check.status == "blocked" for check in checks),
            checks=checks,
            packages=packages,
            download_bytes=size,
            download_estimated=estimated,
        )

    ###########################################################################
    # Task control
    ###########################################################################
    def _start_task(
        self,
        kind: Literal["operation", "verification"],
        target: Callable[..., None],
        *args: Any,
    ) -> _Task:
        task = _Task(kind=kind, started_at=runner.utc_now())
        task.thread = threading.Thread(
            target=target, args=(task, *args), name=f"adsmod-dl-{kind}", daemon=True
        )
        self._task = task
        task.thread.start()
        return task

    # -------------------------------------------------------------------------
    def _end_task(self, task: _Task) -> None:
        with self._guard:
            if self._task is task:
                self._task = None

    # -------------------------------------------------------------------------
    def begin(self, action: DeepLearningAction) -> str:
        """Run the preflight and start the operation on a worker thread."""
        # One preflight at a time: parallel dry runs would queue behind each other.
        if not self._preflight.acquire(blocking=False):
            raise DeepLearningOperationError(
                409, "Another deep learning operation is starting."
            )
        try:
            return self._begin(action)
        finally:
            self._preflight.release()

    # -------------------------------------------------------------------------
    def _begin(self, action: DeepLearningAction) -> str:
        plan = self.plan(action)
        if not plan.allowed:
            raise DeepLearningOperationError(
                409,
                "; ".join(
                    f"{check.name}: {check.detail}"
                    for check in plan.checks
                    if check.status == "blocked"
                ),
            )
        with self._guard:
            snapshot = self._snapshot()
            state = self._action_states(snapshot, self._loaded_binaries(snapshot))[
                action
            ]
            if not state.allowed:
                raise DeepLearningOperationError(
                    409, state.reason or "Not allowed now."
                )
            if not self.dependency_lock.acquire(f"ADSMOD {action}"):
                raise DeepLearningOperationError(
                    409, f"Wait: {self.dependency_lock.holder()}."
                )
            operation_id = uuid.uuid4().hex[:12]
            previous = self._state.get("operation")
            try:
                log_path = self._new_log_path(action, operation_id)
                me = psutil.Process()
                operation = {
                    "id": operation_id,
                    "action": action,
                    "status": "running",
                    "phase": "starting",
                    "progress": None,
                    "last_line": None,
                    "started_at": runner.utc_now(),
                    "finished_at": None,
                    "error": None,
                    "warnings": [],
                    "log_path": str(log_path),
                    "owner_pid": me.pid,
                    "owner_created": me.create_time(),
                    "foreign_entries": self._foreign_entries(previous),
                }
                self._state["operation"] = operation
                self._persist()
                self._start_task(
                    "operation",
                    self._run_operation,
                    operation,
                    list(plan.packages),
                )
            except BaseException:
                self._state["operation"] = previous
                self._persist()
                self.dependency_lock.release()
                raise
        return operation_id

    # -------------------------------------------------------------------------
    def verify(self) -> None:
        with self._guard:
            snapshot = self._snapshot()
            state = self._action_states(snapshot, [])["verify"]
            if not state.allowed:
                raise DeepLearningOperationError(
                    409, state.reason or "Not allowed now."
                )
            self._skipped_fingerprint = None
            self._start_task("verification", self._run_verification)

    # -------------------------------------------------------------------------
    def cancel(self) -> None:
        with self._guard:
            task = self._task
            if task is None:
                raise DeepLearningOperationError(409, "Nothing is running.")
            if self.stopping:
                raise DeepLearningOperationError(409, "ADSMOD is shutting down.")
            if not task.cancellable:
                raise DeepLearningOperationError(
                    409,
                    "Restoring the previous environment; this step cannot be cancelled.",
                )
            task.reason = "cancelled"
            task.stop.set()

    # -------------------------------------------------------------------------
    def shutdown(self, timeout: float) -> None:
        """Stop running work for application shutdown; record it as interrupted."""
        with self._guard:
            self.stopping = True
            task = self._task
            if task is None:
                return
            task.reason = "interrupted"
            task.stop.set()
            pid = task.pid
        terminate_tree(pid, grace_seconds=1.0)
        if task.thread is not None:
            task.thread.join(timeout)
        with self._guard:
            operation = self._state.get("operation")
            if (
                task.kind == "operation"
                and operation
                and operation.get("status") == "running"
            ):
                self._finish_interrupted(operation)
                self._persist()
                self.dependency_lock.release()

    ###########################################################################
    # Workers
    ###########################################################################
    def _set_phase(
        self,
        phase: str,
        progress: float | None = None,
        *,
        log: _OperationLog | None = None,
    ) -> None:
        with self._guard:
            operation = self._state.get("operation")
            if operation:
                operation.update(phase=phase, progress=progress)
                self._persist()
        if log is not None:
            log.note(f"Phase: {phase}")

    # -------------------------------------------------------------------------
    def _set_line(self, line: str) -> None:
        if not line.strip():
            return
        with self._guard:
            operation = self._state.get("operation")
            if operation and operation.get("status") == "running":
                operation["last_line"] = line.strip()[:300]

    # -------------------------------------------------------------------------
    def _set_pid(self, task: _Task, pid: int | None) -> None:
        task.pid = pid

    # -------------------------------------------------------------------------
    def _command(
        self,
        task: _Task,
        log: _OperationLog,
        command: list[str],
        *,
        timeout: float,
        cwd: Path | None = None,
        parse: Callable[[str], None] | None = None,
        stoppable: Callable[[], bool] | None = None,
    ) -> list[str]:
        """Run one supervised command; raise on stop, timeout or failure."""
        if task.stop.is_set() and stoppable is None:
            raise _Stopped
        log.note("$ " + " ".join(command))
        tail: deque[str] = deque(maxlen=LOG_TAIL_LINES)

        def on_line(line: str) -> None:
            log.raw(line)
            tail.append(line)
            self._set_line(line)
            if parse is not None:
                parse(line)

        result = run_supervised(
            command,
            cwd=cwd or self.project_dir,
            env=self._child_env(),
            timeout=timeout,
            should_stop=stoppable or task.stop.is_set,
            on_line=on_line,
            on_start=lambda pid: self._set_pid(task, pid),
        )
        if result.stopped:
            log.note("Stopped.")
            raise _Stopped
        if result.timed_out:
            raise _Failure(
                "timeout",
                f"'{Path(command[0]).stem} {command[1]}' did not finish within {int(timeout // 60)} min.",
            )
        if result.returncode != 0:
            lines = list(tail)
            raise _Failure(
                runner.classify("\n".join(lines)),
                runner.summarize(lines, result.returncode),
            )
        return list(tail)

    # -------------------------------------------------------------------------
    def _probe(self, task: _Task, log: _OperationLog | None = None) -> dict[str, Any]:
        """CPU verification with every GPU hidden, then CUDA on its own."""
        installed = self.scan_installed()
        fingerprint = self.fingerprint(installed)
        gpu = self._gpu_signature(force=True)
        # An import can succeed with files missing that training needs later.
        damaged = self._damaged_packages(installed)
        cpu = (
            {"ok": False, "error": self._damage_message(damaged)}
            if damaged
            else self._run_probe(task, [], hide_gpu=True, log=log)
        )
        record: dict[str, Any] = {
            "fingerprint": fingerprint,
            "gpu": gpu,
            "completed_at": None,
            "ok": bool(cpu.get("ok")),
            "error": cpu.get("error"),
            "versions": cpu.get("versions", {}),
            "torch_cuda": cpu.get("torch_cuda"),
            "cuda_available": False,
            "cuda_error": None,
            "devices": [],
        }
        if record["ok"]:
            cuda = self._run_probe(task, ["--cuda"], hide_gpu=False, log=log)
            record.update(
                cuda_available=bool(cuda.get("cuda_available")),
                cuda_error=cuda.get("error"),
                devices=list(cuda.get("devices", [])),
            )
        record["completed_at"] = runner.utc_now()
        return record

    # -------------------------------------------------------------------------
    def _run_probe(
        self,
        task: _Task,
        arguments: list[str],
        *,
        hide_gpu: bool,
        log: _OperationLog | None,
    ) -> dict[str, Any]:
        environment = self._child_env()
        if hide_gpu:
            environment["CUDA_VISIBLE_DEVICES"] = "-1"
        lines: list[str] = []

        def on_line(line: str) -> None:
            lines.append(line)
            if log is not None:
                log.raw(line)

        result = run_supervised(
            [str(self.venv_python), "-I", str(RUNNER_PATH), "probe", *arguments],
            cwd=self.project_dir,
            env=environment,
            timeout=PROBE_TIMEOUT_SECONDS,
            should_stop=task.stop.is_set,
            on_line=on_line,
            on_start=lambda pid: self._set_pid(task, pid),
        )
        if result.stopped:
            raise _Stopped
        if result.timed_out:
            return {
                "ok": False,
                "error": f"The check timed out after {int(PROBE_TIMEOUT_SECONDS)} s.",
            }
        payload = runner.parse_probe_output(lines)
        if payload is None:
            detail = [line for line in lines if line.strip()]
            return {
                "ok": False,
                "error": detail[-1]
                if detail
                else f"The check exited with code {result.returncode}.",
            }
        return payload

    # -------------------------------------------------------------------------
    def _run_verification(self, task: _Task) -> None:
        fingerprint = self.fingerprint(self.scan_installed())
        try:
            record = self._probe(task)
            with self._guard:
                self._state["verification"] = record
                self._persist()
            if not record["ok"]:
                logger.warning(
                    "Deep learning verification failed: %s", record.get("error")
                )
            elif (runner.read_json(self.profile_path) or {}).get(
                "featureSet"
            ) != runner.PROFILE_ML:
                # Working packages left by an interrupted install: keep them
                # in the launcher's syncs instead of letting it remove them.
                self._write_profile(runner.PROFILE_ML)
        except _Stopped:
            if task.reason == "cancelled":
                self._skipped_fingerprint = fingerprint
        except Exception as exc:  # noqa: BLE001
            logger.warning("Deep learning verification could not run.", exc_info=True)
            # Recorded as a failure so it is not retried on every status poll.
            with self._guard:
                self._state["verification"] = {
                    "fingerprint": fingerprint,
                    "completed_at": runner.utc_now(),
                    "ok": False,
                    "error": f"The verification could not run: {exc}",
                }
                self._persist()
        finally:
            self._end_task(task)

    # -------------------------------------------------------------------------
    def _new_log_path(self, action: str, operation_id: str) -> Path:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(self.logs_dir.glob("*.log"))
        for stale in existing[: max(0, len(existing) - (LOG_HISTORY - 1))]:
            stale.unlink(missing_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return self.logs_dir / f"{stamp}-{action}-{operation_id}.log"

    # -------------------------------------------------------------------------
    def _write_profile(
        self, feature_set: str, log: _OperationLog | None = None
    ) -> None:
        """Record the feature set for the launcher, creating its file if needed."""
        state = runner.read_json(self.profile_path) or {"schemaVersion": 1}
        state["featureSet"] = feature_set
        runner.write_json_atomic(self.profile_path, state)
        if log is not None:
            log.note(f"Launcher profile set to {feature_set}.")

    # -------------------------------------------------------------------------
    def _install(
        self,
        task: _Task,
        log: _OperationLog,
        *,
        repair: bool,
        packages: list[str],
    ) -> None:
        uv = self._uv_executable()
        assert uv is not None
        self._drop_duplicate_records(log)
        reinstall = (
            packages if repair else self._damaged_packages(self.scan_installed())
        )
        # uv reports no byte counts here, and a package count would stall while
        # PyTorch (about 95% of the bytes) downloads, so name what is pending.
        self._set_phase("downloading", log=log)
        pending: list[str] = []

        def parse(line: str) -> None:
            text = line.strip()
            verb, _, rest = text.partition(" ")
            if verb == "Downloading":
                pending.append(rest)
                # Largest first: it is what the user is waiting for.
                pending.sort(key=runner.announced_size, reverse=True)
            elif verb == "Downloaded":
                pending[:] = [item for item in pending if item.split(" ")[0] != rest]
            if verb in {"Downloading", "Downloaded"} and pending:
                self._set_line(f"Downloading {', '.join(pending)}")
            elif text.lower().startswith(("prepared ", "uninstalled ", "installed ")):
                self._set_phase("installing")

        self._command(
            task,
            log,
            self._sync_command(uv, reinstall=reinstall),
            timeout=SYNC_TIMEOUT_SECONDS,
            parse=parse,
        )
        self._set_phase("verifying", log=log)
        record = self._probe(task, log)
        with self._guard:
            self._state["verification"] = record
            self._persist()
        if not record["ok"]:
            raise _Failure("validation", f"Verification failed: {record.get('error')}")
        if not record["cuda_available"] and self._nvidia().gpu_names:
            with self._guard:
                self._state["operation"]["warnings"].append(
                    f"PyTorch cannot use the NVIDIA GPU ({record.get('cuda_error')}); training runs on the CPU."
                )
        self._write_profile(runner.PROFILE_ML, log)

    # -------------------------------------------------------------------------
    def _uninstall(self, task: _Task, log: _OperationLog) -> None:
        uv = self._uv_executable()
        assert uv is not None
        self._drop_duplicate_records(log)
        installed = self.scan_installed()
        packages = self._removable(installed)
        # Recorded first: if ADSMOD stops halfway, the launcher must not
        # reinstall what the user asked to remove.
        self._write_profile(runner.PROFILE_BASE, log)
        self._set_phase("removing", log=log)
        log.note(f"Removing {len(packages)} deep learning packages.")
        targets = self._with_record(packages, installed)
        if targets:
            self._command(
                task,
                log,
                [uv, "pip", "uninstall", "--python", str(self.venv_python), *targets],
                timeout=UNINSTALL_TIMEOUT_SECONDS,
            )
        self._remove_leftovers(log)
        self._set_phase("validating", log=log)
        self._command(
            task,
            log,
            [str(self.venv_python), "-c", "import server.app"],
            timeout=CORE_CHECK_TIMEOUT_SECONDS,
            cwd=self.project_dir.parent,
        )

    # -------------------------------------------------------------------------
    def _with_record(
        self, names: list[str], installed: dict[str, Installed]
    ) -> list[str]:
        """Packages uv can uninstall; it refuses those without a RECORD."""
        return [
            name
            for name in names
            if runner.read_record(self.site_packages / installed[name].directory)
            is not None
        ]

    # -------------------------------------------------------------------------
    def _rollback(
        self, task: _Task, log: _OperationLog, action: str, before: _Before
    ) -> bool:
        """Undo what the operation changed; never touches packages it did not."""
        task.cancellable = False
        self._set_phase("rolling back", log=log)
        only_shutdown = lambda: task.reason == "interrupted" and task.stop.is_set()  # noqa: E731
        uv = self._uv_executable()
        assert uv is not None
        try:
            now = self.scan_installed()
            if action == "install":
                added = self._with_record(sorted(now.keys() - before.installed), now)
                if added:
                    log.note(
                        f"Removing packages this install added: {', '.join(added)}"
                    )
                    self._command(
                        task,
                        log,
                        [
                            uv,
                            "pip",
                            "uninstall",
                            "--python",
                            str(self.venv_python),
                            *added,
                        ],
                        timeout=UNINSTALL_TIMEOUT_SECONDS,
                        stoppable=only_shutdown,
                    )
                self._remove_leftovers(log)
                return True
            damaged = self._damaged_packages(now)
            if before.installed - now.keys() or set(damaged) - before.damaged:
                if not before.complete:
                    log.note("The installation was incomplete before; not restored.")
                    return False
                log.note("Restoring the deep learning packages from the uv cache.")
                self._command(
                    task,
                    log,
                    self._sync_command(uv, reinstall=damaged),
                    timeout=SYNC_TIMEOUT_SECONDS,
                    stoppable=only_shutdown,
                )
                damaged = self._damaged_packages(self.scan_installed())
                if damaged:
                    log.note(self._damage_message(damaged))
                    return False
            if action == "uninstall":
                self._write_profile(before.feature_set, log)
            return True
        except _Stopped:
            raise
        except Exception as exc:  # noqa: BLE001
            summary = exc.summary if isinstance(exc, _Failure) else str(exc)
            log.note(f"Rollback failed: {summary}")
            return False

    # -------------------------------------------------------------------------
    def _run_operation(
        self,
        task: _Task,
        operation: dict[str, Any],
        packages: list[str],
    ) -> None:
        try:
            self._perform_operation(task, operation, packages)
        except Exception as exc:  # noqa: BLE001
            # Anything unforeseen must not leave the operation "running".
            logger.exception("Deep learning %s aborted.", operation["action"])
            with self._guard:
                self._state["operation"].update(
                    status="failed",
                    finished_at=runner.utc_now(),
                    error={
                        "code": "uv_failed",
                        "summary": f"{type(exc).__name__}: {exc}",
                        "hint": runner.HINTS["uv_failed"],
                    },
                    progress=None,
                )
                self._persist()
        finally:
            self.dependency_lock.release()
            self._end_task(task)

    # -------------------------------------------------------------------------
    def _perform_operation(
        self,
        task: _Task,
        operation: dict[str, Any],
        packages: list[str],
    ) -> None:
        action = operation["action"]
        log = _OperationLog(Path(operation["log_path"]))
        log.note(f"{ACTION_LABELS[action]} started (operation {operation['id']}).")
        installed = self.scan_installed()
        complete = all(name in installed for name in DEEP_LEARNING_PACKAGES)
        before = _Before(
            installed=frozenset(installed),
            damaged=frozenset(self._damaged_packages(installed)),
            complete=complete,
            feature_set=(runner.read_json(self.profile_path) or {}).get("featureSet")
            or (runner.PROFILE_ML if complete else runner.PROFILE_BASE),
        )
        status, error = "succeeded", None
        try:
            try:
                if action == "uninstall":
                    self._uninstall(task, log)
                else:
                    self._install(
                        task,
                        log,
                        repair=action == "repair",
                        packages=packages,
                    )
            except _Stopped:
                if task.reason == "interrupted":
                    raise
                restored = self._rollback(task, log, action, before)
                status = "cancelled"
                error = {
                    "code": "cancelled",
                    "summary": f"{ACTION_LABELS[action]} was cancelled.",
                    "hint": runner.HINTS["cancelled"]
                    if restored
                    else runner.HINTS["rollback_failed"],
                }
            except Exception as exc:  # noqa: BLE001
                failure = (
                    exc
                    if isinstance(exc, _Failure)
                    else _Failure("uv_failed", f"{type(exc).__name__}: {exc}")
                )
                if not isinstance(exc, _Failure):
                    logger.warning(
                        "Deep learning %s failed unexpectedly.", action, exc_info=True
                    )
                log.note(f"Failed [{failure.code}]: {failure.summary}")
                restored = self._rollback(task, log, action, before)
                status = "failed"
                hint = runner.HINTS.get(failure.code, runner.HINTS["uv_failed"])
                error = {
                    "code": failure.code,
                    "summary": failure.summary,
                    "hint": hint
                    + (
                        " The previous environment was restored."
                        if restored
                        else " " + runner.HINTS["rollback_failed"]
                    ),
                }
        except _Stopped:
            log.note("Interrupted by application shutdown.")
            with self._guard:
                self._finish_interrupted(self._state["operation"])
                self._persist()
        else:
            log.note(f"Finished: {status}.")
            with self._guard:
                self._state["operation"].update(
                    status=status,
                    finished_at=runner.utc_now(),
                    error=error,
                    progress=None,
                )
                self._persist()
        finally:
            log.close()

    ###########################################################################
    # Log
    ###########################################################################
    def log_tail(self, lines: int) -> tuple[str | None, list[str]]:
        with self._guard:
            operation = self._state.get("operation")
            path = operation.get("log_path") if operation else None
        if not path:
            return None, []
        try:
            content = (
                Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
            )
        except OSError:
            return path, []
        return path, content[-lines:]


__all__ = ["DependencyLock", "DeepLearningManager", "DeepLearningOperationError"]
