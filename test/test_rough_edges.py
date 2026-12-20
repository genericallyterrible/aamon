"""Rough edges: surprising but current behaviour, pinned so any change is
deliberate. Each test says why it is surprising.
"""

from __future__ import annotations

import concurrent.futures
import gc
import threading
import weakref
from concurrent.futures import CancelledError, Future

import pytest
from harness import (
    TIMEOUT,
    Flaky,
    Gate,
    MakeType,
    Recorder,
    assert_join_error,
    check_history,
    finish,
    join_failed,
    started,
    wait_until,
)

from aamon.service import (
    FailureBehavior,
    State,
    background,
)


def test_waiting_on_own_future_inside_task_cannot_complete(make: MakeType):
    """Waiting on a future of the same service from a task deadlocks; with a
    timeout it fails, and the inner task runs after the outer one."""
    svc = make()

    def outer() -> tuple[str, Future] | None:
        inner = svc.echo("inner")
        try:
            inner.result(timeout=0.1)
        except concurrent.futures.TimeoutError:
            return "timed out", inner

    result = svc.call(outer).result(TIMEOUT)
    assert result is not None
    message, inner = result
    assert message == "timed out"
    assert inner.result(TIMEOUT) == "inner"


@pytest.mark.parametrize("where", ["task", "setup", "teardown"])
def test_join_on_the_worker_fails_the_service(make: MakeType, where: str):
    """join() on the worker would deadlock. It fails the service at once: no
    retry, and queued tasks are cancelled. From setup or teardown, `join`
    raises `ServiceError` from the error."""
    entered, release = threading.Event(), threading.Event()

    class Joiner(Recorder):
        def setup(self):
            super().setup()
            entered.set()
            assert release.wait(TIMEOUT)
            if where == "setup":
                self.join()

        def teardown(self):
            super().teardown()
            if where == "teardown":  # reached after Flaky's first failure
                self.join()

    svc = make(
        Joiner,
        backoff=0,
        max_failures=3,
        failure_behavior=FailureBehavior.STRICT,
    )
    future = svc.call(svc.join if where == "task" else Flaky(1))
    assert entered.wait(TIMEOUT)
    queued = svc.echo(1)  # too late for the first round
    release.set()
    error = future.exception(TIMEOUT)
    assert_join_error(error)
    if where == "task":  # the task's error is its own: join does not raise
        assert svc.join(TIMEOUT)
    else:
        assert join_failed(svc) is error
    assert queued.cancelled()
    status = svc.status
    assert status.state is State.FAILED
    assert status.error is error
    assert status.lifetime_failures == (0 if where == "setup" else 1)  # no retry
    check_history(svc.statuses, status)


def test_caller_cancelled_future_is_skipped(make: MakeType):
    svc = make()
    gate = Gate()
    ran = []
    svc.hold(gate)
    gate.wait_started()
    skipped = svc.call(ran.append, "skipped")
    kept = svc.call(ran.append, "kept")
    assert skipped.cancel()
    gate.release.set()
    kept.result(TIMEOUT)
    assert ran == ["kept"]
    assert svc.status.completed == 2


def test_caller_can_cancel_running_future(make: MakeType):
    """The turn still finishes, and its result is thrown away."""
    svc = make()
    gate = Gate()
    running = svc.hold(gate)
    gate.wait_started()
    assert running.cancel() is True
    gate.release.set()
    assert svc.echo(1).result(TIMEOUT) == 1
    with pytest.raises(CancelledError):
        running.result(TIMEOUT)
    assert svc.status.completed == 2


def test_done_callbacks_run_on_worker_thread(make: MakeType):
    """Rough edge: a slow done-callback holds up the worker."""
    svc = make()
    gate = Gate()
    future = svc.hold(gate)
    gate.wait_started()
    threads: list[threading.Thread] = []
    future.add_done_callback(lambda f: threads.append(threading.current_thread()))
    gate.release.set()
    future.result(TIMEOUT)
    wait_until(lambda: bool(threads), message="callback")
    assert threads == [svc._worker]


def test_arguments_are_bound_by_reference(make: MakeType):
    """Rough edge: arguments are not copied. A change made after the call,
    or by an earlier failed attempt, is seen by the task."""
    svc = make(backoff=0, max_failures=3)
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    items = []
    attempts = iter([True, False])

    def task(target):
        target.append("attempt")
        if next(attempts):
            raise ValueError("retry me")
        return list(target)

    future = svc.call(task, items)
    items.append("changed after the call")
    gate.release.set()
    assert future.result(TIMEOUT) == ["changed after the call", "attempt", "attempt"]


def test_background_requires_a_service():
    class NotAService:
        @background  # pyright: ignore[reportCallIssue, reportArgumentType]
        def method(self):
            return 1

    with pytest.raises(AttributeError, match="_submit"):
        NotAService().method()


def test_service_is_collectable_after_join():
    svc = started(Recorder())
    svc.echo(1).result(TIMEOUT)
    finish(svc)
    ref = weakref.ref(svc)
    del svc
    gc.collect()
    assert ref() is None
