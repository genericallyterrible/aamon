"""Regressions: tests for bugs that have been fixed.

Record a newly found bug as an ``xfail(strict=True)`` test of the *desired*
behaviour; fixing it makes the test XPASS, which fails the run until the marker
is removed.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future

import pytest
from harness import (
    SLACK,
    TIMEOUT,
    Boom,
    Flaky,
    MakeType,
    Recorder,
    check_history,
    fast_enough,
    finish,
    wait_until,
)

import aamon.service as service_module
from aamon.service import (
    State,
)


def test_idle_status_never_has_retry_at(make: MakeType):
    """Regression (bug 1): aborting during a backoff could report IDLE with a
    stale retry_at."""
    svc = make(backoff=10, max_failures=5)
    future = svc.call(Flaky(5))
    wait_until(lambda: svc.status.state is State.BACKOFF, message="backoff")
    svc.stop(drain=False)
    assert isinstance(future.exception(TIMEOUT), ValueError)
    assert svc.join(TIMEOUT)
    stale = [
        s for s in svc.statuses if s.state is State.IDLE and s.retry_at is not None
    ]
    assert not stale


def test_retry_starts_at_retry_at_despite_teardown(make: MakeType):
    """Regression (bug 2): teardown's time counts towards the backoff, so the
    retry starts at retry_at, not teardown's duration later."""
    backoff, teardown = 0.8, 0.4

    def measure() -> float:
        slow = iter([teardown])
        svc = make(
            backoff=backoff,
            max_failures=3,
            teardown_hook=lambda: time.sleep(next(slow, 0)),
        )
        flaky = Flaky(1)
        assert svc.call(flaky).result(TIMEOUT) == "ok"
        wait_until(
            lambda: any(s.state is State.BACKOFF for s in svc.statuses),
            message="the backoff status",
        )
        retry_at = next(s.retry_at for s in svc.statuses if s.state is State.BACKOFF)
        assert retry_at is not None
        # retry_at is set after the failure, so it is the full backoff from it.
        assert retry_at - flaky.call_times[0] >= backoff - SLACK
        assert flaky.call_times[1] >= retry_at - SLACK  # never early
        return flaky.call_times[1] - retry_at

    # Teardown's time added on top of retry_at would be a delay of `teardown`.
    fast_enough(measure, limit=teardown / 2)


def test_teardown_longer_than_backoff_retries_as_soon_as_it_ends(make: MakeType):
    backoff, teardown = 0.4, 0.6

    def measure() -> float:
        slow = iter([teardown])
        ended: list[float] = []

        def teardown_hook():
            time.sleep(next(slow, 0))
            ended.append(time.monotonic())

        svc = make(backoff=backoff, max_failures=3, teardown_hook=teardown_hook)
        flaky = Flaky(1)
        assert svc.call(flaky).result(TIMEOUT) == "ok"
        assert flaky.call_times[1] - flaky.call_times[0] >= teardown - SLACK
        assert flaky.call_times[1] >= ended[0]  # not before teardown is done
        return flaky.call_times[1] - ended[0]

    # With the backoff added on top of teardown, the delay would be `backoff`.
    fast_enough(measure, limit=backoff / 2)


def test_base_exception_in_final_teardown_is_reported(
    make: MakeType, thread_exceptions
):
    """Regression (bug 3): this used to end STOPPED with no error."""
    error = Boom()
    calls = iter([None, error])

    def teardown_hook():
        e = next(calls, None)
        if e is not None:
            raise e

    svc = make(backoff=0, teardown_hook=teardown_hook)
    svc.call(Flaky(1)).result(TIMEOUT)  # first teardown, after the failure, is fine
    assert svc.join(0.01) is False
    finish(svc)
    assert [a.exc_value for a in thread_exceptions] == [error]  # it did escape
    assert svc.status.state is State.FAILED
    assert svc.status.error is error
    check_history(svc.statuses, svc.status)


def test_teardown_crash_after_task_crash_reports_the_later_error(
    make: MakeType, thread_exceptions
):
    """If a crash is followed by another from teardown, status.error is the
    one that escaped the thread, with the first kept as its __context__."""
    first, second = Boom("task"), Boom("teardown")

    def teardown_hook():
        raise second

    def task():
        raise first

    svc = make(teardown_hook=teardown_hook)
    svc.warm_up().result(TIMEOUT)  # so the crash path has something to tear down
    assert svc.call(task).exception(TIMEOUT) is first
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.FAILED
    assert svc.status.error is second
    assert second.__context__ is first
    assert [a.exc_value for a in thread_exceptions] == [second]


def test_thread_start_failure_fails_the_service(monkeypatch):
    """The service ends FAILED, and futures queued while it was starting are
    cancelled."""
    queued: list[Future] = []

    class FailingThread(threading.Thread):
        def start(self):
            queued.extend(svc.echo(i) for i in range(3))
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(service_module, "Thread", FailingThread)
    svc = Recorder()
    with pytest.raises(RuntimeError, match="can't start") as raised:
        svc.start()
    assert svc.status.state is State.FAILED
    assert svc.status.stopping and svc.status.retry_at is None
    assert svc.status.error is raised.value
    assert svc.status.completed == 0
    assert len(queued) == 3 and all(f.cancelled() for f in queued)
    with pytest.raises(RuntimeError, match="already started"):
        svc.start()
    # join() raises for a thread that never started.
    with pytest.raises(RuntimeError, match="before it is started"):
        svc.join(0)  # rough edge: pinned so a fix shows up here
    svc.stop()  # stopping an already-finished service is still a no-op
    svc.cancel()
