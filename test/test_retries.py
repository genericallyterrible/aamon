"""Retries, backoff and failure behavior."""

from __future__ import annotations

import asyncio
import itertools
import logging
import threading
import time
from concurrent.futures import CancelledError

import pytest
from harness import (
    SLACK,
    TIMEOUT,
    Boom,
    EventedService,
    Flaky,
    Gate,
    MakeType,
    Recorder,
    assert_join_error,
    brief,
    check_history,
    fast_enough,
    finish,
    fixed_clock,
    flush,
    join_failed,
    wait_for_events,
    wait_until,
)

import aamon.service as service_module
from aamon.service import (
    FailureBehavior,
    Service,
    ServiceError,
    State,
    Unrecoverable,
    background,
)

# ---------------------------------------------------------------------------
# Retries and backoff
# ---------------------------------------------------------------------------


def test_retries_until_success(make: MakeType):
    svc = make(backoff=0, max_failures=3)
    flaky = Flaky(2)
    assert svc.call(flaky).result(TIMEOUT) == "ok"
    assert flaky.calls == 3
    wait_for_events(svc, ["setup", "teardown", "setup", "teardown", "setup"])
    status = svc.status
    assert (
        status.completed,
        status.consecutive_failures,
        status.lifetime_failures,
    ) == (1, 0, 2)
    assert status.error is None


def test_gives_up_after_max_failures(make: MakeType):
    svc = make(backoff=0, max_failures=3, failure_behavior=FailureBehavior.STRICT)
    gate = Gate()
    flaky = Flaky(10)
    busy = Gate()
    svc.hold(busy)  # so that both are queued before the first attempt
    busy.wait_started()
    failing = svc.call(flaky)
    queued = svc.echo("never")
    busy.release.set()
    assert failing.exception(TIMEOUT) is flaky.errors[-1]  # the last error
    assert flaky.calls == 3
    assert svc.join(TIMEOUT)
    assert queued.cancelled()
    status = svc.status
    assert status.state is State.FAILED
    assert status.stopping
    assert status.error is flaky.errors[-1]
    assert (status.consecutive_failures, status.lifetime_failures) == (3, 3)
    with pytest.raises(ServiceError) as info:
        svc.hold(gate)
    assert info.value.__cause__ is flaky.errors[-1]


def test_setup_failure_counts_as_an_attempt_and_tears_down(make: MakeType):
    failures = iter([ValueError("setup 1")])

    def setup_hook():
        error = next(failures, None)
        if error:
            raise error

    svc = make(backoff=0, max_failures=2, setup_hook=setup_hook)
    calls = []
    assert svc.call(calls.append, 1).result(TIMEOUT) is None
    assert calls == [1]  # the task itself ran once
    assert svc.events == [
        "setup",
        "teardown",
        "setup",
    ]  # teardown copes with partial setup
    assert svc.status.lifetime_failures == 1


def test_setup_failing_every_time_fails_a_strict_service(make: MakeType):
    def setup_hook():
        raise ValueError("no connection")

    svc = make(
        backoff=0,
        max_failures=2,
        failure_behavior=FailureBehavior.STRICT,
        setup_hook=setup_hook,
    )
    future = svc.echo(1)
    error = join_failed(svc)  # no task is to blame, so `join` reports it
    assert isinstance(error, ValueError) and str(error) == "no connection"
    assert future.cancelled()
    assert svc.status.state is State.FAILED
    assert svc.status.error is error
    with pytest.raises(ServiceError):
        svc.echo(2)
    wait_for_events(svc, ["setup", "teardown", "setup", "teardown"])


@pytest.mark.parametrize(
    "behavior", [FailureBehavior.FORGIVING, FailureBehavior.BREAKER]
)
def test_setup_failing_for_a_while_only_costs_the_waiting_tasks(
    make: MakeType, behavior
):
    """A short outage while reconnecting must not end a long-lived service."""
    setup = Flaky(2)
    svc = make(backoff=0, max_failures=2, failure_behavior=behavior, setup_hook=setup)
    assert svc.echo(1).exception(TIMEOUT) is setup.errors[-1]
    assert svc.status.state is not State.FAILED
    assert svc.echo(2).result(TIMEOUT) == 2  # setup works again
    assert finish(svc).state is State.STOPPED  # and `join` has nothing to raise


def test_breaker_gives_up_on_setup_after_one_failure_once_tripped(make: MakeType):
    setup = Flaky(3)
    svc = make(
        backoff=0,
        max_failures=2,
        failure_behavior=FailureBehavior.BREAKER,
        setup_hook=setup,
    )
    assert svc.echo(1).exception(TIMEOUT) is setup.errors[1]  # two attempts
    assert svc.echo(2).exception(TIMEOUT) is setup.errors[2]  # just one
    assert setup.calls == 3
    assert svc.echo(3).result(TIMEOUT) == 3  # it recovered, and so reset


def test_teardown_exception_is_logged_and_retry_continues(make: MakeType, caplog):
    def teardown_hook():
        raise ValueError("teardown broke")

    svc = make(backoff=0, max_failures=3, teardown_hook=teardown_hook)
    with caplog.at_level(logging.ERROR, logger=service_module.__name__):
        assert svc.call(Flaky(1)).result(TIMEOUT) == "ok"
        finish(svc)
    messages = [r.getMessage() for r in caplog.records]
    assert messages.count("teardown failed") == 2  # after the failure, and at stop
    assert svc.status.state is State.STOPPED


def test_each_failed_attempt_is_logged(make: MakeType, caplog):
    svc = make(backoff=0, max_failures=4)
    with caplog.at_level(logging.ERROR, logger=service_module.__name__):
        svc.call(Flaky(3)).result(TIMEOUT)
    records = [r for r in caplog.records if r.getMessage() == "task failed"]
    assert len(records) == 3
    assert all(r.exc_info and r.exc_info[0] is ValueError for r in records)


def test_lifetime_failures_accumulate_and_consecutive_resets(make: MakeType):
    svc = make(backoff=0, max_failures=3)
    svc.call(Flaky(2)).result(TIMEOUT)
    svc.call(Flaky(1)).result(TIMEOUT)
    status = svc.status
    assert (
        status.completed,
        status.consecutive_failures,
        status.lifetime_failures,
    ) == (2, 0, 3)


def test_retry_status_sequence(make: MakeType):
    svc = make(backoff=0, max_failures=3)
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    svc.call(Flaky(1)).result(TIMEOUT)
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    final = finish(svc)
    check_history(svc.statuses, final)
    assert [brief(s) for s in svc.statuses] == [
        ("pending", False, 0, 0, 0, None, False),
        ("idle", False, 0, 0, 0, None, False),
        ("working", False, 0, 0, 0, None, False),
        ("backoff", False, 0, 1, 1, "ValueError", True),
        ("working", False, 0, 1, 1, "ValueError", False),  # error kept while retrying
        ("working", False, 1, 0, 1, None, False),
        ("idle", False, 1, 0, 1, None, False),
        ("idle", True, 1, 0, 1, None, False),
        ("stopped", True, 1, 0, 1, None, False),
    ]


def test_give_up_status_sequence(make: MakeType):
    svc = make(backoff=0, max_failures=2, failure_behavior=FailureBehavior.STRICT)
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    svc.call(Flaky(5)).exception(TIMEOUT)
    assert svc.join(TIMEOUT)
    check_history(svc.statuses, svc.status)
    assert [brief(s) for s in svc.statuses] == [
        ("pending", False, 0, 0, 0, None, False),
        ("idle", False, 0, 0, 0, None, False),
        ("working", False, 0, 0, 0, None, False),
        ("backoff", False, 0, 1, 1, "ValueError", True),
        ("working", False, 0, 1, 1, "ValueError", False),
        # The last failure never enters BACKOFF: it stays WORKING, then stops.
        ("working", False, 0, 2, 2, "ValueError", False),
        ("working", True, 0, 2, 2, "ValueError", False),
        ("failed", True, 0, 2, 2, "ValueError", False),
    ]


def test_max_failures_one_never_backs_off(make: MakeType):
    svc = make(max_failures=1, failure_behavior=FailureBehavior.STRICT)
    svc.call(Flaky(1)).exception(TIMEOUT)
    assert svc.join(TIMEOUT)
    assert State.BACKOFF not in {s.state for s in svc.statuses}
    assert svc.status.state is State.FAILED


@pytest.mark.parametrize(
    "backoff, max_backoff, expected",
    [
        (0.5, 30.0, [0.5, 1, 2, 4, 8, 16, 30, 30]),
        (1, 1, [1, 1, 1]),
        (100, 2, [2, 2, 2]),
        (0, 30, [0, 0, 0]),
        (3, 10, [3, 6, 10, 10]),
    ],
)
def test_backoff_delays(
    monkeypatch, backoff: float, max_backoff: float, expected: list[float]
):
    now = fixed_clock(monkeypatch)
    svc = Recorder(backoff=backoff, max_backoff=max_backoff, max_failures=100)
    svc.cancel()  # never started; aborting makes each backoff wait return at once
    for failures, delay in enumerate(expected, start=1):
        svc._handle_failure(ValueError(), failures)
        assert svc.status.retry_at == pytest.approx(now + delay)


def test_retries_wait_for_backoff(make: MakeType):
    svc = make(backoff=0.05, max_failures=3)
    flaky = Flaky(2)
    svc.call(flaky).result(TIMEOUT)
    gaps = [b - a for a, b in itertools.pairwise(flaky.call_times)]
    assert gaps[0] >= 0.05 - SLACK
    assert gaps[1] >= 0.1 - SLACK  # doubled


def test_retry_at_while_backing_off(make: MakeType):
    svc = make(backoff=10, max_failures=2)
    svc.call(Flaky(5))
    wait_until(lambda: svc.status.state is State.BACKOFF, message="backoff")
    assert svc.status.retry_in is not None
    assert 9 < svc.status.retry_in <= 10
    assert "retry 1/2 in" in str(svc.status)


def test_stop_with_drain_does_not_interrupt_backoff(make: MakeType):
    backoff = 1.0  # long enough to be seen, however busy the test thread is
    svc = make(backoff=backoff, max_failures=3)
    flaky = Flaky(1)
    future = svc.call(flaky)
    wait_until(lambda: svc.status.state is State.BACKOFF, message="backoff")
    svc.stop()
    assert future.result(TIMEOUT) == "ok"
    assert flaky.calls == 2
    # The retry came after the whole wait, not when stop was called.
    assert flaky.call_times[1] - flaky.call_times[0] >= backoff - SLACK
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.STOPPED


@pytest.mark.parametrize("how", ["stop_no_drain", "cancel"])
def test_abort_during_backoff_fails_future_with_last_error(make: MakeType, how: str):
    """Rough edge: the future gets the task's error, not CancelledError, and
    the service ends STOPPED (not FAILED) with that error still in status."""
    svc = make(backoff=10, max_failures=5)
    flaky = Flaky(5)
    future = svc.call(flaky)
    wait_until(lambda: svc.status.state is State.BACKOFF, message="backoff")
    svc.stop(drain=False) if how == "stop_no_drain" else svc.cancel()
    assert future.exception(TIMEOUT) is flaky.errors[0]
    assert svc.join(TIMEOUT)  # did not sit out the backoff of 10 seconds
    status = svc.status
    assert status.state is State.STOPPED
    assert status.error is flaky.errors[0]
    assert status.consecutive_failures == 1


def test_parameters_are_read_only(make: MakeType):
    """The parameters are read-only, so they can't drift from `Status`."""
    svc = make(backoff=0, max_failures=5)
    for name in (
        "max_failures",
        "failure_behavior",
        "backoff",
        "max_backoff",
        "daemon",
    ):
        with pytest.raises(AttributeError):
            setattr(svc, name, 1)
    assert svc.max_failures == svc.status.max_failures == 5


def test_task_raising_futures_cancelled_error_is_retried(make: MakeType):
    """Rough edge: concurrent.futures.CancelledError is an Exception, so a
    task that hits it (say, waiting on a cancelled future) is retried."""
    svc = make(backoff=0, max_failures=2)
    flaky = Flaky(1, exc_type=CancelledError)
    assert svc.call(flaky).result(TIMEOUT) == "ok"
    assert flaky.calls == 2


def test_attempts_are_counted_per_task():
    calls = []
    with EventedService(
        max_failures=3, failure_behavior=FailureBehavior.FORGIVING
    ) as svc:
        bad = svc.flaky(0.01, calls, failures=99)
        good = [svc.wait(0.01, n) for n in range(5)]
        with pytest.raises(ValueError):
            bad.result(TIMEOUT)  # pyright: ignore[reportUnusedCoroutine]
        assert [f.result(TIMEOUT) for f in good] == list(range(5))
    assert len(calls) == 3


# ---------------------------------------------------------------------------
# Failure behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("behavior", list(FailureBehavior))
@pytest.mark.parametrize("as_string", [False, True])
def test_failure_behavior_is_stored_and_reported(
    make: MakeType, behavior: FailureBehavior, as_string: bool
):
    svc = make(failure_behavior=behavior.value if as_string else behavior)
    assert svc.failure_behavior is behavior
    assert svc.status.failure_behavior is behavior
    final = finish(svc)
    assert final.failure_behavior is behavior
    check_history(svc.statuses, final)


def test_failure_behavior_defaults_to_forgiving(make: MakeType):
    svc = make()
    assert svc.failure_behavior is FailureBehavior.FORGIVING
    assert svc.status.failure_behavior is FailureBehavior.FORGIVING


def test_explicit_strict_gives_up_on_all_work(make: MakeType):
    svc = make(backoff=0, max_failures=2, failure_behavior=FailureBehavior.STRICT)
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    flaky = Flaky(10)
    failing = svc.call(flaky)
    queued = svc.echo("never")
    gate.release.set()
    assert failing.exception(TIMEOUT) is flaky.errors[-1]
    assert svc.join(TIMEOUT)
    assert queued.cancelled()
    assert svc.status.state is State.FAILED
    with pytest.raises(ServiceError):
        svc.echo(1)


def test_forgiving_fails_only_that_task(make: MakeType):
    svc = make(backoff=0, max_failures=3, failure_behavior=FailureBehavior.FORGIVING)
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    flaky = Flaky(10)
    failing = svc.call(flaky)
    queued = svc.echo("next")
    gate.release.set()
    assert failing.exception(TIMEOUT) is flaky.errors[-1]  # the last error
    assert flaky.calls == 3
    assert queued.result(TIMEOUT) == "next"
    assert svc.status.accepting
    assert svc.echo("later").result(TIMEOUT) == "later"
    final = finish(svc)
    assert final.state is State.STOPPED
    assert (final.completed, final.lifetime_failures) == (3, 3)
    assert final.consecutive_failures == 0
    assert final.error is None
    check_history(svc.statuses, final)


def test_forgiving_tears_down_and_sets_up_again(make: MakeType):
    svc = make(backoff=0, max_failures=2, failure_behavior=FailureBehavior.FORGIVING)
    assert isinstance(svc.call(Flaky(10)).exception(TIMEOUT), ValueError)
    wait_for_events(svc, ["setup", "teardown", "setup", "teardown"])
    assert svc.echo(1).result(TIMEOUT) == 1
    wait_for_events(svc, ["setup", "teardown", "setup", "teardown", "setup"])


def test_forgiving_give_up_status_sequence(make: MakeType):
    svc = make(backoff=0, max_failures=2, failure_behavior=FailureBehavior.FORGIVING)
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    svc.call(Flaky(5)).exception(TIMEOUT)
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    final = finish(svc)
    check_history(svc.statuses, final)
    assert [brief(s) for s in svc.statuses] == [
        ("pending", False, 0, 0, 0, None, False),
        ("idle", False, 0, 0, 0, None, False),
        ("working", False, 0, 0, 0, None, False),
        ("backoff", False, 0, 1, 1, "ValueError", True),
        ("working", False, 0, 1, 1, "ValueError", False),
        ("working", False, 0, 2, 2, "ValueError", False),
        # Unlike STRICT, the service goes back to waiting for work.
        ("idle", False, 0, 2, 2, "ValueError", False),
        ("idle", True, 0, 2, 2, "ValueError", False),
        ("stopped", True, 0, 2, 2, "ValueError", False),
    ]


def test_forgiving_gives_each_task_all_its_attempts(make: MakeType):
    """The attempt count and the backoff start over for the next task."""
    svc = make(backoff=0, max_failures=3, failure_behavior=FailureBehavior.FORGIVING)
    first, second = Flaky(10), Flaky(2)
    failing = svc.call(first)
    recovering = svc.call(second)
    assert failing.exception(TIMEOUT) is first.errors[-1]
    assert recovering.result(TIMEOUT) == "ok"
    assert (first.calls, second.calls) == (3, 3)
    final = finish(svc)
    assert [
        (s.consecutive_failures, s.lifetime_failures)
        for s in svc.statuses
        if s.state is State.BACKOFF
    ] == [(1, 1), (2, 2), (1, 4), (2, 5)]
    assert (final.completed, final.consecutive_failures) == (1, 0)


def test_forgiving_new_task_resets_the_count_but_keeps_the_error(make: MakeType):
    svc = make(backoff=0, max_failures=2, failure_behavior=FailureBehavior.FORGIVING)
    flaky = Flaky(10)
    svc.call(flaky)
    seen = svc.call(lambda: svc.status).result(TIMEOUT)  # as the next task runs
    assert seen.state is State.WORKING
    assert (seen.consecutive_failures, seen.lifetime_failures) == (0, 2)
    assert seen.error is flaky.errors[-1]


@pytest.mark.parametrize("max_failures", [1, 2])
def test_forgiving_does_not_wait_after_the_last_attempt(
    make: MakeType, max_failures: int
):
    backoff = 0.5

    def measure() -> float:
        svc = make(
            backoff=backoff,
            max_failures=max_failures,
            failure_behavior=FailureBehavior.FORGIVING,
        )
        flaky = Flaky(10)
        busy = Gate()
        svc.hold(busy)  # so that both are queued before the first attempt
        busy.wait_started()
        failing = svc.call(flaky)
        following = svc.call(time.monotonic)
        busy.release.set()
        assert failing.exception(TIMEOUT) is flaky.errors[-1]
        started = following.result(TIMEOUT)
        finish(svc)
        # Every attempt but the last is followed by a wait, and nothing else is.
        waits = [s for s in svc.statuses if s.state is State.BACKOFF]
        assert len(waits) == max_failures - 1
        return started - flaky.call_times[-1]

    # A wait after the last attempt would be at least the backoff.
    fast_enough(measure, limit=backoff / 2)


def test_forgiving_drain_runs_everything_after_a_failed_task(make: MakeType):
    svc = make(backoff=0, max_failures=2, failure_behavior=FailureBehavior.FORGIVING)
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    flaky = Flaky(10)
    failing = svc.call(flaky)
    parent = svc.call(lambda: svc.echo("follow-up"))
    svc.stop()
    gate.release.set()
    assert failing.exception(TIMEOUT) is flaky.errors[-1]
    assert parent.result(TIMEOUT).result(TIMEOUT) == "follow-up"
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.STOPPED


@pytest.mark.parametrize("how", ["stop_no_drain", "cancel"])
def test_forgiving_abort_during_backoff_cancels_the_rest(make: MakeType, how: str):
    svc = make(backoff=10, max_failures=5, failure_behavior=FailureBehavior.FORGIVING)
    flaky = Flaky(5)
    future = svc.call(flaky)
    queued = svc.echo(1)
    wait_until(lambda: svc.status.state is State.BACKOFF, message="backoff")
    svc.stop(drain=False) if how == "stop_no_drain" else svc.cancel()
    assert future.exception(TIMEOUT) is flaky.errors[0]
    assert svc.join(TIMEOUT)
    assert queued.cancelled()
    assert flaky.calls == 1
    assert svc.status.state is State.STOPPED


def test_forgiving_cancel_interrupts_the_task_and_stops(make: MakeType):
    """FORGIVING is about failures: cancellation still stops everything."""
    svc = make(failure_behavior=FailureBehavior.FORGIVING)
    gate = Gate()
    running = svc.hold_async(gate)
    gate.wait_started()
    svc.cancel()
    with pytest.raises(CancelledError):
        running.result(TIMEOUT)
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.STOPPED


def test_forgiving_carries_on_after_join_in_a_task(make: MakeType):
    """The task fails at once, and failure_behavior applies."""
    svc = make(failure_behavior=FailureBehavior.FORGIVING)
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    joining = svc.call(svc.join)
    queued = svc.echo(1)
    gate.release.set()
    assert_join_error(joining.exception(TIMEOUT))
    assert queued.result(TIMEOUT) == 1
    assert svc.status.lifetime_failures == 1
    assert finish(svc).state is State.STOPPED


def test_forgiving_still_crashes_on_base_exception(make: MakeType):
    svc = make(failure_behavior=FailureBehavior.FORGIVING)
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    error = Boom()

    def task():
        raise error

    crashing = svc.call(task)
    queued = svc.echo(1)
    gate.release.set()
    assert crashing.exception(TIMEOUT) is error
    assert join_failed(svc) is error
    assert queued.cancelled()
    assert svc.status.state is State.FAILED


def test_failure_lets_others_finish_before_teardown():
    calls: list[float] = []
    gate = threading.Event()
    with EventedService() as svc:
        other = svc.wait_for(gate, "other")  # runs until the test says so
        bad = svc.flaky(0.02, calls)
        wait_until(lambda: svc.status.state is State.BACKOFF, message="backoff")
        late = svc.wait(0, "late")
        assert not other.done()  # recovery waits for it, however long it takes
        gate.set()
        assert bad.result(TIMEOUT) == "ok"
        assert other.result(TIMEOUT) == "other"
        assert late.result(TIMEOUT) == "late"
    events = svc.events
    assert events.index("end other") < events.index("teardown")
    assert events.index("teardown") < events.index("start late")
    assert events.count("start other") == 1
    assert events.count("setup") == events.count("teardown") == 2


def test_simultaneous_failures_share_one_teardown():
    a: list[float] = []
    b: list[float] = []
    busy = Gate()

    class S(EventedService):
        @background
        def block(self):
            busy.started.set()
            assert busy.release.wait(TIMEOUT)

    with S() as svc:
        svc.block()  # so that both start in the same round
        busy.wait_started()
        futures = [svc.flaky(0.02, a), svc.flaky(0.03, b)]
        busy.release.set()
        assert [f.result(TIMEOUT) for f in futures] == ["ok", "ok"]
    assert svc.events.count("teardown") == 2  # one recovery, one on stop
    assert svc.status.lifetime_failures == 2


def test_strict_give_up_lets_running_tasks_succeed():
    gate = threading.Event()
    svc = EventedService(max_failures=1, failure_behavior=FailureBehavior.STRICT)
    svc.start()
    try:
        running = svc.wait_for(gate, "running")
        wait_until(lambda: "start running" in svc.events, message="the running task")
        bad = svc.flaky(0.01, [], failures=99)
        with pytest.raises(ValueError):
            bad.result(TIMEOUT)  # pyright: ignore[reportUnusedCoroutine]
        assert not running.done()  # only the gate can end it
    except BaseException:
        svc.cancel()  # do not leave the thread running when the test failed
        raise
    finally:
        gate.set()
    assert running.result(TIMEOUT) == "running"
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.FAILED


@pytest.mark.parametrize("yields", [0, 1, 2, 5])
def test_nothing_starts_after_a_failure_until_teardown(yields):
    gate = threading.Event()

    class S(EventedService):
        @background
        async def fail_after_yielding(self):
            for _ in range(yields):
                await asyncio.sleep(0)
            self.events.append("raise")
            raise ValueError

    with S(max_failures=1, failure_behavior=FailureBehavior.FORGIVING) as svc:
        try:
            svc.wait_for(gate, "holds the round open")
            wait_until(lambda: "start holds the round open" in svc.events)
            svc.fail_after_yielding()
            later = [svc.plain(n) for n in range(10)]
            wait_until(lambda: svc.status.lifetime_failures == 1, message="failure")
            flush(svc)  # whatever would start now has started
        finally:
            gate.set()
        for future in later:
            future.result(TIMEOUT)
    events = svc.events
    between = events[events.index("raise") : events.index("teardown")]
    assert not [e for e in between if e.startswith("plain")]


def test_abort_during_recovery_cancels_queued_tasks_at_once():
    release = threading.Event()

    class S(EventedService):
        @background
        async def until_released(self):
            while not release.is_set():
                await asyncio.sleep(0.01)

    svc = S()
    svc.start()
    try:
        running = svc.until_released()
        svc.flaky(0.01, [])
        wait_until(lambda: svc.status.lifetime_failures == 1, message="the failure")
        queued = svc.plain(1)
        svc.stop(drain=False)
        wait_until(queued.cancelled, message="the queued task to be cancelled")
    except BaseException:
        svc.cancel()  # do not leave the thread running when the test failed
        raise
    finally:
        release.set()
    assert svc.join(TIMEOUT)
    assert running.result(0) is None


def test_failed_child_does_not_hang_an_awaiting_parent():
    class S(Service):
        @background
        def child(self):
            raise Unrecoverable(ValueError("x"))

        @background
        async def parent(self):
            try:
                return await self.child()
            except ValueError:
                return "handled"

    svc = S(failure_behavior=FailureBehavior.FORGIVING)
    svc.start()
    assert svc.parent().result(TIMEOUT) == "handled"
    finish(svc)


def test_old_setup_failures_do_not_count_against_new_tasks():
    second = threading.Event()
    proceed = threading.Event()

    class S(Service):
        calls = 0

        def setup(self):
            self.calls += 1
            if self.calls == 2:  # hold the second attempt, to cancel during it
                second.set()
                assert proceed.wait(TIMEOUT)
            if self.calls <= 3:
                raise OSError("blip")

        @background
        def work(self):
            return self.calls

    with S(max_failures=3, backoff=0) as svc:
        try:
            first = svc.work()
            assert second.wait(TIMEOUT)  # failed once, and is about to again
            first.cancel()
        finally:
            proceed.set()
        wait_until(lambda: svc.status.state is State.IDLE, message="first dropped")
        # Two failures of the old task plus one of this one would be the third.
        assert svc.work().result(TIMEOUT) == 4
    assert svc.status.state is not State.FAILED


# ---------------------------------------------------------------------------
# FailureBehavior.BREAKER
# ---------------------------------------------------------------------------


def test_breaker_gives_up_after_one_failure_until_a_task_succeeds(make: MakeType):
    svc = make(backoff=0, max_failures=3, failure_behavior=FailureBehavior.BREAKER)
    first, second, fine, recovered = Flaky(10), Flaky(10), Flaky(0), Flaky(1)
    futures = [svc.call(f) for f in (first, second, fine, recovered)]
    assert futures[0].exception(TIMEOUT) is first.errors[-1]
    assert futures[1].exception(TIMEOUT) is second.errors[-1]  # not cancelled
    assert futures[2].result(TIMEOUT) == "ok"
    assert futures[3].result(TIMEOUT) == "ok"  # the success reset the breaker
    assert (first.calls, second.calls, fine.calls, recovered.calls) == (3, 1, 1, 2)
    assert svc.status.accepting  # the service carries on, as FORGIVING does
    assert finish(svc).state is State.STOPPED


def test_breaker_is_not_tripped_by_an_unrecoverable_error(make: MakeType):
    svc = make(backoff=0, max_failures=3, failure_behavior=FailureBehavior.BREAKER)

    def fatal():
        raise Unrecoverable(ValueError("this task only"))

    bad, flaky = svc.call(fatal), Flaky(2)
    assert isinstance(bad.exception(TIMEOUT), ValueError)
    assert svc.call(flaky).result(TIMEOUT) == "ok"
    assert flaky.calls == 3  # it kept its full retry schedule
