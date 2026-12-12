# Copyright © 2023 Thomas Virdis
# Licensed under the MIT License.

from __future__ import annotations
import multiprocessing
import subprocess
import sys
import threading
import time
import pytest
import importlib
import os
from types import SimpleNamespace
from typing import Any
from server.models.training.state import TrainingState
from server.services import training
from server.services.jobs import JobManager, ServiceShuttingDown


# Core jobs


###############################################################################
def _successful_thread_job() -> dict[str, str]:
    return {"value": "thread"}


###############################################################################
def _failing_thread_job() -> dict[str, str]:
    raise RuntimeError("thread failed")


###############################################################################
def _cancellable_thread_job(
    finished_event: threading.Event, stop_event: threading.Event
) -> dict[str, str]:
    try:
        stop_event.wait(timeout=10)
        raise RuntimeError("runner interrupted")
    finally:
        finished_event.set()


###############################################################################
def _successful_process_job(stop_event: Any) -> dict[str, str]:
    del stop_event
    return {"value": "process"}


###############################################################################
def _cancellable_process_job(stop_event: Any) -> dict[str, str]:
    while not stop_event.is_set():
        time.sleep(0.01)
    return {"value": "cancelled"}


###############################################################################
def _wait_for_terminal(manager: JobManager, job_id: str) -> dict[str, Any]:
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        status = manager.get_job_status(job_id)
        if status and status["status"] in {"completed", "failed", "cancelled"}:
            return status
        time.sleep(0.02)
    raise AssertionError(f"Job {job_id} did not reach a terminal state.")


###############################################################################
def _wait_for_cleanup(manager: JobManager, job_id: str) -> None:
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        with manager.lock:
            clean = (
                job_id not in manager.threads
                and job_id not in manager.thread_stop_events
                and job_id not in manager.processes
                and job_id not in manager.job_configs
            )
        if clean:
            return
        time.sleep(0.02)
    raise AssertionError(f"Execution bookkeeping for {job_id} was not released.")


###############################################################################
def test_thread_success_releases_execution_bookkeeping() -> None:
    manager = JobManager()
    job_id = manager.start_job("test", _successful_thread_job)

    status = _wait_for_terminal(manager, job_id)
    _wait_for_cleanup(manager, job_id)

    assert status["status"] == "completed"
    assert status["result"] == {"value": "thread"}
    assert job_id in manager.jobs


###############################################################################
def test_repeated_terminal_jobs_do_not_leave_stale_execution_bookkeeping() -> None:
    manager = JobManager()

    for runner in (_successful_thread_job, _failing_thread_job, _successful_thread_job):
        job_id = manager.start_job("repeated-test", runner)
        status = _wait_for_terminal(manager, job_id)
        _wait_for_cleanup(manager, job_id)
        assert status["status"] in {"completed", "failed"}

    with manager.lock:
        assert manager.threads == {}
        assert manager.thread_stop_events == {}
        assert manager.processes == {}
        assert manager.job_configs == {}
    assert not manager.is_job_running("repeated-test")
    assert len(manager.list_jobs("repeated-test")) == 3


###############################################################################
def test_finished_jobs_are_pruned_to_retention_limit_but_running_jobs_are_kept(
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    monkeypatch.setattr(JobManager, "MAX_FINISHED_JOBS", 2)
    manager = JobManager()
    release = threading.Event()

    def blocked(stop_event: threading.Event) -> dict[str, str]:
        release.wait(timeout=10)
        return {}

    running_id = manager.start_job("prune", blocked)
    finished_ids = []
    for _ in range(4):
        job_id = manager.start_job("prune", _successful_thread_job)
        _wait_for_terminal(manager, job_id)
        _wait_for_cleanup(manager, job_id)
        finished_ids.append(job_id)
    manager.start_job("prune", _successful_thread_job)

    assert manager.get_job_status(running_id) is not None
    assert manager.get_job_status(finished_ids[0]) is None
    assert manager.get_job_status(finished_ids[-1]) is not None
    release.set()


###############################################################################
def test_thread_exception_releases_execution_bookkeeping() -> None:
    manager = JobManager()
    job_id = manager.start_job("test", _failing_thread_job)

    status = _wait_for_terminal(manager, job_id)
    _wait_for_cleanup(manager, job_id)

    assert status["status"] == "failed"
    assert status["error"] == "thread failed"
    assert job_id in manager.jobs


###############################################################################
def test_thread_cancellation_signals_runner_and_preserves_cancelled_status() -> None:
    manager = JobManager()
    finished_event = threading.Event()
    job_id = manager.start_job("test", _cancellable_thread_job, args=(finished_event,))

    assert manager.cancel_job(job_id) is True

    status = _wait_for_terminal(manager, job_id)
    _wait_for_cleanup(manager, job_id)

    assert status["status"] == "cancelled"
    assert finished_event.is_set()
    assert not manager.is_job_running("test")


###############################################################################
def test_process_start_failure_is_failed_and_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    context = multiprocessing.get_context("spawn")
    process_type = type(context.Process(target=_successful_process_job, args=(None,)))

    def fail_start(process: Any) -> None:
        del process
        raise RuntimeError("process start failed")

    monkeypatch.setattr(process_type, "start", fail_start)
    manager = JobManager()
    job_id = manager.start_job("test", _successful_process_job, run_mode="process")

    status = _wait_for_terminal(manager, job_id)
    _wait_for_cleanup(manager, job_id)

    assert status["status"] == "failed"
    assert status["error"] == "process start failed"
    assert manager.processes == {}
    assert job_id in manager.jobs


###############################################################################
def test_process_monitor_failure_is_failed_and_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_monitor(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise RuntimeError("process monitor failed")

    manager = JobManager()
    monkeypatch.setattr(manager, "consume_process_messages", fail_monitor)
    job_id = manager.start_job("test", _cancellable_process_job, run_mode="process")

    status = _wait_for_terminal(manager, job_id)
    _wait_for_cleanup(manager, job_id)

    assert status["status"] == "failed"
    assert status["error"] == "process monitor failed"
    assert manager.processes == {}


###############################################################################
def test_process_cancellation_preserves_cancelled_status() -> None:
    manager = JobManager()
    job_id = manager.start_job("test", _cancellable_process_job, run_mode="process")

    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        with manager.lock:
            if job_id in manager.processes:
                break
        time.sleep(0.02)
    assert manager.cancel_job(job_id) is True

    status = _wait_for_terminal(manager, job_id)
    _wait_for_cleanup(manager, job_id)

    assert status["status"] == "cancelled"
    assert manager.processes == {}


# Training stop
###############################################################################
@pytest.mark.parametrize(
    ("all_epochs", "expected"), [(True, "completed"), (False, "cancelled")]
)
def test_stop_after_the_last_training_epoch_records_completion(
    monkeypatch: pytest.MonkeyPatch, all_epochs: bool, expected: str
) -> None:
    manager = JobManager()
    recorded: list[str] = []
    training_manager = SimpleNamespace(
        state=TrainingState(),
        handle_job_completion=lambda _job, status, _result, _error: recorded.append(
            status
        ),
    )
    worker = SimpleNamespace(
        process=None,
        start=lambda **_kwargs: None,
        is_alive=lambda: False,
        cleanup=lambda: None,
    )
    monkeypatch.setattr(training, "ProcessWorker", lambda: worker)
    runner = training.TrainingJobRunner(
        SimpleNamespace(worker=None, finish_session=lambda: None),
        manager,
        training_manager,
        config=SimpleNamespace(
            application=SimpleNamespace(jobs=SimpleNamespace(polling_interval=1.0))
        ),
        process_context={},
    )

    def monitor(job_id: str, _worker: Any, stop_timeout_seconds: float) -> dict:
        # The stop lands after the worker has already produced its result.
        assert manager.cancel_job(job_id)
        return {"success": True, "all_epochs": all_epochs}

    monkeypatch.setattr(runner, "monitor_training_process", monitor)
    job_id = manager.start_job(
        "training",
        runner.run_process_job,
        kwargs={"process_kwargs": {"stop_timeout_seconds": 5.0}},
    )
    _wait_for_cleanup(manager, job_id)

    assert manager.get_job_status(job_id)["status"] == expected
    assert recorded == [expected]


# Ml runtime backend


###############################################################################
def test_ml_bootstrap_configures_torch_backend_before_keras_import(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv("KERAS_BACKEND", raising=False)
    bootstrap = importlib.import_module("server.services.ml_bootstrap")
    importlib.reload(bootstrap)
    bootstrap.configure_environment()
    assert os.environ["KERAS_BACKEND"] == "torch"
    assert os.environ["MPLBACKEND"] == "Agg"


###############################################################################
def test_shutdown_refuses_new_jobs_and_cancels_active_ones() -> None:
    manager = JobManager()
    finished = threading.Event()
    job_id = manager.start_job(
        "closing",
        _cancellable_thread_job,
        kwargs={"finished_event": finished},
    )

    manager.begin_shutdown()

    with pytest.raises(ServiceShuttingDown):
        manager.start_job("late", _successful_thread_job)
    manager.wait_stopped(5)
    assert finished.wait(timeout=2)
    assert manager.get_job_status(job_id)["status"] == "cancelled"
    assert manager.threads == {}


###############################################################################
def test_wait_stopped_kills_a_registered_child_that_outlives_the_deadline() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    manager = JobManager()
    release = threading.Event()

    def runner(stop_event: threading.Event) -> dict[str, str]:
        # A job that ignores its stop event until its child dies, like a
        # training monitor waiting on a worker process.
        while child.poll() is None and not release.is_set():
            time.sleep(0.02)
        return {}

    try:
        job_id = manager.start_job("child", runner)
        manager.register_child(job_id, child.pid)
        manager.begin_shutdown()
        manager.wait_stopped(0.3)

        assert child.wait(timeout=5) is not None
        assert manager.threads == {}
    finally:
        release.set()
        child.kill()
