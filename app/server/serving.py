# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

"""The uvicorn server that hosts ADSMOD and its signal handling."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import signal
import socket
import sys
import threading
from collections.abc import Generator
from ctypes import wintypes
from types import FrameType
from typing import TYPE_CHECKING

import uvicorn
from uvicorn.server import HANDLED_SIGNALS

from .common.utils.logger import logger, uvicorn_logging_config

if TYPE_CHECKING:
    from fastapi import FastAPI

# In-flight requests get this long to finish before the application lifespan
# shutdown (which stops jobs and releases the database) begins.
GRACEFUL_REQUEST_TIMEOUT_SECONDS = 5
STARTUP_FAILURE_EXIT_CODE = 3
ABANDONED_WORK_EXIT_CODE = 4
# Upper bound for the whole shutdown (request drain plus the application
# lifespan budget), then for worker threads that outlive the lifespan.
SHUTDOWN_WATCHDOG_SECONDS = 22.0
WORKER_THREAD_GRACE_SECONDS = 5.0
# Windows ends a process about 5 s after a console-close event.
CONSOLE_CLOSE_WAIT_SECONDS = 4.5
CONSOLE_EVENT_NAMES = {2: "console closed", 5: "user logoff", 6: "system shutdown"}


###############################################################################
class AdsmodServer(uvicorn.Server):
    """uvicorn server whose shutdown always runs the application lifespan.

    Stock uvicorn re-raises the captured signal once it has shut down, which
    surfaces as a ``KeyboardInterrupt`` traceback when the server is not started
    through ``uvicorn.run``. A signal that arrives while the application is
    still starting also skips the lifespan shutdown, and a second Ctrl+C forces
    the process out without any cleanup. Here every signal only records the
    request; the exit happens on the next main-loop tick, after startup, through
    the regular graceful path, and repeated signals are ignored.
    """

    # -------------------------------------------------------------------------
    def __init__(self, config: uvicorn.Config, application: FastAPI) -> None:
        super().__init__(config)
        self.application = application
        self.shutdown_requested = False
        self._watchdog: threading.Timer | None = None

    # -------------------------------------------------------------------------
    def request_exit(self, reason: str) -> None:
        if self.shutdown_requested:
            logger.info("Shutdown already in progress; ignoring %s.", reason)
            return
        self.shutdown_requested = True
        self.application.state.stopping = True
        logger.info("Shutdown requested (%s).", reason)

    # -------------------------------------------------------------------------
    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        self.request_exit(signal.Signals(sig).name)

    # -------------------------------------------------------------------------
    async def on_tick(self, counter: int) -> bool:
        # ``should_exit`` is only set here, never from the signal handler, so a
        # request made during startup cannot make uvicorn skip its shutdown.
        if self.shutdown_requested:
            self.should_exit = True
        return await super().on_tick(counter)

    # -------------------------------------------------------------------------
    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        # asyncio.run waits for every worker thread before the process can exit,
        # so a request thread that outlives the lifespan (a long import) would
        # hold it for minutes. The watchdog bounds that wait; the database is
        # transactional, so abandoning such a thread cannot corrupt it.
        self.arm_exit_watchdog(SHUTDOWN_WATCHDOG_SECONDS)
        await super().shutdown(sockets)
        self.arm_exit_watchdog(WORKER_THREAD_GRACE_SECONDS)

    # -------------------------------------------------------------------------
    def arm_exit_watchdog(self, seconds: float) -> None:
        if self._watchdog is not None:
            self._watchdog.cancel()
        self._watchdog = threading.Timer(seconds, abandon_unfinished_work)
        self._watchdog.daemon = True
        self._watchdog.start()

    # -------------------------------------------------------------------------
    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None, None, None]:
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        original_handlers = {
            sig: signal.signal(sig, self.handle_exit) for sig in HANDLED_SIGNALS
        }
        try:
            yield
        finally:
            for sig, handler in original_handlers.items():
                signal.signal(sig, handler)


###############################################################################
def abandon_unfinished_work() -> None:
    """Exit now: shutdown finished but worker threads still hold the process open."""
    stuck = sorted(
        thread.name
        for thread in threading.enumerate()
        if thread is not threading.main_thread() and not thread.daemon
    )
    logger.warning(
        "Exiting with %d worker thread(s) still running (%s); in-flight database "
        "transactions are rolled back by SQLite on the next start.",
        len(stuck),
        ", ".join(stuck) or "none",
    )
    logging.shutdown()
    os._exit(ABANDONED_WORK_EXIT_CODE)


###############################################################################
def install_console_close_handler(server: AdsmodServer) -> object | None:
    """Request shutdown when Windows closes the console, and wait for it to finish.

    Closing the window, logging off and system shutdown do not raise a Python
    signal. The returned callback must stay referenced for the process lifetime.
    """
    if sys.platform != "win32":
        return None
    handler_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

    def handler(ctrl_type: int) -> bool:
        reason = CONSOLE_EVENT_NAMES.get(ctrl_type)
        if reason is None:
            return False  # Ctrl+C and Ctrl+Break are handled as signals.
        server.request_exit(reason)
        server.application.state.shutdown_complete.wait(CONSOLE_CLOSE_WAIT_SECONDS)
        return True

    callback = handler_type(handler)
    if not ctypes.windll.kernel32.SetConsoleCtrlHandler(callback, True):
        return None
    return callback


###############################################################################
def release_console_close_handler(callback: object | None) -> None:
    if callback is not None:
        ctypes.windll.kernel32.SetConsoleCtrlHandler(callback, False)


###############################################################################
def run_server() -> int:
    # Imported here so main() can guard the (slow) import phase from signals.
    from .app import create_app  # noqa: PLC0415
    from .configurations.runtime import load_runtime_configuration  # noqa: PLC0415

    runtime = load_runtime_configuration()
    application = create_app(runtime.config, settings_store=runtime.settings_store)
    configuration = runtime.config.runtime
    server = AdsmodServer(
        uvicorn.Config(
            application,
            host=configuration.host,
            port=configuration.backend_port,
            log_config=uvicorn_logging_config(),
            timeout_graceful_shutdown=GRACEFUL_REQUEST_TIMEOUT_SECONDS,
        ),
        application,
    )
    # Same graceful path as Ctrl+C: the lifespan stops jobs and the database.
    application.state.request_shutdown = lambda: server.request_exit(
        "dependency installer"
    )
    # Kept referenced while the server runs, or the callback would be collected.
    console_callback = install_console_close_handler(server)
    try:
        server.run()
    finally:
        # Cleanup is finished: signals that still arrive before the process
        # exits must neither raise in the main thread nor call into a
        # finalizing interpreter.
        release_console_close_handler(console_callback)
        for sig in HANDLED_SIGNALS:
            signal.signal(sig, signal.SIG_IGN)
    if not server.started and not server.shutdown_requested:
        return STARTUP_FAILURE_EXIT_CODE
    return 0
