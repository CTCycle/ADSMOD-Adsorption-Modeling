# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""Process-tree helpers shared by job supervision and application shutdown."""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Callable

import psutil

from server.common.utils.logger import logger

JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x0800
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000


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
def attach_kill_on_close_job() -> bool:
    """Put this process in a Windows job that kills every descendant when it exits.

    Child processes (installers, probes, training workers) inherit the job, so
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
    # Breakaway stays allowed only so the detached dependency installer, which
    # must outlive this process, can leave the job.
    limits.BasicLimitInformation.LimitFlags = (
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK
    )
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


__all__ = ["attach_kill_on_close_job", "terminate_tree"]
