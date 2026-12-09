# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""Run the backend in this console and send it a real console Ctrl+C or Ctrl+Break.

Windows only, stdlib only. Start it with ``CREATE_NEW_CONSOLE`` so it owns a
console of its own: the event generated here then reaches exactly the backend
and its children, the way a user pressing Ctrl+C in the launcher console does.

Usage: ``python console_ctrl_helper.py <spec.json>``. The spec holds the
interpreter, working directory, environment, backend log path, a trigger file
that starts the signalling, the result path, the event name, the number of
signals and the gap between them. An optional ``command`` replaces the default
``python -m server.cli`` (for example to drive the launcher). The result JSON reports the backend PID, its
exit code and the seconds it needed to exit.
"""

from __future__ import annotations

import ctypes
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

CTRL_EVENTS = {"ctrl_c": 0, "ctrl_break": 1}
POLL_SECONDS = 0.05


###############################################################################
def terminate_tree(pid: int) -> None:
    subprocess.run(
        ["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False
    )


###############################################################################
def main(spec_path: str) -> int:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    result_path = Path(spec["result"])
    trigger = Path(spec["trigger"])
    # The "ignore Ctrl+C" attribute is inherited from the parent chain (a test
    # runner or IDE may set it); clear it so the backend starts with Ctrl+C on.
    ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
    with Path(spec["log"]).open("ab") as log:
        backend = subprocess.Popen(  # noqa: S603
            spec.get("command") or [spec["python"], "-m", "server.cli"],
            cwd=spec["cwd"],
            env=spec["env"],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        result_path.with_suffix(".pid").write_text(str(backend.pid), encoding="utf-8")
        while not trigger.exists() and backend.poll() is None:
            time.sleep(POLL_SECONDS)
        sent_at = time.monotonic()
        exit_code: int | None = backend.poll()
        hung = False
        if exit_code is None:
            # Ignoring Ctrl+C is set only now, so the backend started above did
            # not inherit it; this process must survive its own event.
            ctypes.windll.kernel32.SetConsoleCtrlHandler(None, True)
            signal.signal(signal.SIGBREAK, signal.SIG_IGN)
            for index in range(int(spec.get("signals", 1))):
                ctypes.windll.kernel32.GenerateConsoleCtrlEvent(
                    CTRL_EVENTS[spec.get("event", "ctrl_c")], 0
                )
                if index + 1 < int(spec.get("signals", 1)):
                    time.sleep(float(spec.get("gap", 0.5)))
            try:
                exit_code = backend.wait(timeout=float(spec.get("timeout", 45)))
            except subprocess.TimeoutExpired:
                hung = True
                terminate_tree(backend.pid)
                exit_code = backend.wait(timeout=10)
        result_path.write_text(
            json.dumps(
                {
                    "pid": backend.pid,
                    "exit_code": exit_code,
                    "seconds": round(time.monotonic() - sent_at, 2),
                    "hung": hung,
                }
            ),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
