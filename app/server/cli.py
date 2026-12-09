# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""Process entry point: ``python -m server.cli``.

Only the standard library is imported at module level. ``main`` installs its
first signal handler before the slow imports (FastAPI, uvicorn, the ML-free
service stack), so Ctrl+C during initialization exits quietly.
"""

from __future__ import annotations

import signal
import sys
from types import FrameType

# Fitting runs in a CPU-bound worker thread, and sqlite3 releases the GIL for
# every fetched row. At the default 5 ms switch interval a request reading
# thousands of rows during a fit waits up to 5 ms per row (seconds to a minute
# in total). A 0.1 ms interval keeps such reads responsive; it only applies
# when another thread is waiting, so the fit itself is not measurably slower.
GIL_SWITCH_INTERVAL_SECONDS = 1e-4
EARLY_SIGNALS = tuple(
    getattr(signal, name)
    for name in ("SIGINT", "SIGTERM", "SIGBREAK")
    if hasattr(signal, name)
)


###############################################################################
def exit_before_start(sig: int, frame: FrameType | None) -> None:
    """Leave quietly when interrupted before the server owns the signals.

    Imports and application creation open no port, database transaction or
    child process, so there is nothing to clean up yet.
    """
    sys.stderr.write(
        f"INFO - Interrupted during initialization ({signal.Signals(sig).name}); "
        "nothing was started.\n"
    )
    raise SystemExit(0)


###############################################################################
def main() -> None:
    for sig in EARLY_SIGNALS:
        signal.signal(sig, exit_before_start)
    from .common.processes import attach_kill_on_close_job  # noqa: PLC0415
    from .serving import run_server  # noqa: PLC0415

    attach_kill_on_close_job()
    sys.setswitchinterval(GIL_SWITCH_INTERVAL_SECONDS)
    exit_code = run_server()
    if exit_code:
        sys.exit(exit_code)


if __name__ == "__main__":
    main()
