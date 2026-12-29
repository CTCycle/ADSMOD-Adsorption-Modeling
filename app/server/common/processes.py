# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""Process-tree helpers shared by job supervision and application shutdown."""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import psutil

from server.common.utils.logger import logger

JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
# Supervised helpers get no console, so a console Ctrl+C aimed at the backend
# cannot interrupt them; the backend alone decides when they stop.
NO_CONSOLE = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SUPERVISION_POLL_SECONDS = 0.2


###############################################################################
def terminate_tree(pid: int | None, *, grace_seconds: float = 2.0) -> None:
    """Terminate a process and all of its descendants; tolerate vanished processes."""
    if pid is None or pid == os.getpid():
        return
    try:
        root = psutil.Process(pid)
        processes = [*root.children(recursive=True), root]
    except psutil.NoSuchProcess:
        return
    except psutil.Error as exc:
        logger.warning("Could not inspect process %s: %s", pid, exc)
        return

    _apply(processes, psutil.Process.terminate)
    _, alive = psutil.wait_procs(processes, timeout=grace_seconds)
    if alive:
        _apply(alive, psutil.Process.kill)
        psutil.wait_procs(alive, timeout=grace_seconds)


###############################################################################
def _apply(processes: list[psutil.Process], action: Callable[..., None]) -> None:
    for process in processes:
        try:
            action(process)
        except psutil.NoSuchProcess:
            continue
        except psutil.Error as exc:
            logger.warning("Could not stop process %s: %s", process.pid, exc)


###############################################################################
@dataclass
class SupervisedResult:
    returncode: int | None
    stopped: bool = False
    timed_out: bool = False


###############################################################################
def run_supervised(
    command: list[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout: float,
    should_stop: Callable[[], bool],
    on_line: Callable[[str], None],
    on_start: Callable[[int | None], None] | None = None,
) -> SupervisedResult:
    """Run a console-less command, streaming its output line by line.

    The whole process tree is terminated when ``should_stop`` turns true or the
    timeout expires; the result says which of the two ended it.
    """
    process = subprocess.Popen(  # noqa: S603
        command,
        cwd=cwd,
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=NO_CONSOLE,
    )
    if on_start is not None:
        on_start(process.pid)

    def pump() -> None:
        # Keep draining whatever happens to a line: a full pipe would block the
        # command until its timeout.
        assert process.stdout is not None
        reported = False
        for line in process.stdout:
            try:
                on_line(line.rstrip())
            except Exception:  # noqa: BLE001
                if not reported:
                    logger.warning("Command output was not recorded.", exc_info=True)
                    reported = True

    reader = threading.Thread(target=pump, name="adsmod-process-output", daemon=True)
    reader.start()
    result = SupervisedResult(returncode=None)
    deadline = time.monotonic() + timeout
    try:
        while process.poll() is None:
            if should_stop() or time.monotonic() > deadline:
                result.timed_out = not should_stop()
                terminate_tree(process.pid)
                break
            time.sleep(SUPERVISION_POLL_SECONDS)
        result.returncode = process.wait()
        # A tree terminated from outside (shutdown, cancel) exits before the
        # next poll; it was still stopped, not a failure of the command.
        result.stopped = (
            result.returncode != 0 and not result.timed_out and should_stop()
        )
    finally:
        if process.poll() is None:
            terminate_tree(process.pid)
        reader.join(timeout=5)
        if on_start is not None:
            on_start(None)
    return result


###############################################################################
def attach_kill_on_close_job() -> bool:
    """Put this process in a Windows job that kills every descendant when it exits.

    Child processes (dependency commands, probes, training workers) inherit the job, so
    none of them can outlive the backend even after a hard kill. Returns False
    where the job cannot be created or assigned; shutdown then relies on the
    explicit process-tree termination alone.
    """
    if sys.platform != "win32":
        return False
    from ctypes import wintypes  # noqa: PLC0415

    class BasicLimit(ctypes.Structure):
        _fields_ = (
            ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
            ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        )

    class IoCounters(ctypes.Structure):
        _fields_ = tuple(
            (name, ctypes.c_ulonglong)
            for name in (
                "ReadOperationCount",
                "WriteOperationCount",
                "OtherOperationCount",
                "ReadTransferCount",
                "WriteTransferCount",
                "OtherTransferCount",
            )
        )

    class ExtendedLimit(ctypes.Structure):
        _fields_ = (
            ("BasicLimitInformation", BasicLimit),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        )

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    kernel32.SetInformationJobObject.argtypes = (
        wintypes.HANDLE,
        ctypes.c_int,
        wintypes.LPVOID,
        wintypes.DWORD,
    )
    kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    handle = kernel32.CreateJobObjectW(None, None)
    if not handle:
        logger.debug("Job object unavailable (error %s).", ctypes.get_last_error())
        return False
    limits = ExtendedLimit()
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(
        handle,
        JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
        ctypes.byref(limits),
        ctypes.sizeof(limits),
    ) or not kernel32.AssignProcessToJobObject(handle, kernel32.GetCurrentProcess()):
        logger.debug("Job object not applied (error %s).", ctypes.get_last_error())
        kernel32.CloseHandle(handle)
        return False
    # The handle is intentionally never closed: it closes when this process
    # exits, and Windows then kills everything still in the job.
    return True


__all__ = [
    "NO_CONSOLE",
    "SupervisedResult",
    "attach_kill_on_close_job",
    "run_supervised",
    "terminate_tree",
]
