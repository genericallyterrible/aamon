"""Directives that a task returns: `REQUEUE` and `CANCEL`."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import time
from concurrent.futures import CancelledError

import pytest
from harness import (
    TIMEOUT,
    Boom,
    Flaky,
    Gate,
    MakeType,
    Poller,
    check_history,
    fake_clock,
    finish,
    join_failed,
    wait_until,
)

from aamon.service import (
    CANCEL,
    REQUEUE,
    FailureBehavior,
    PollingService,
    State,
    Unrecoverable,
    background,
)

# ---------------------------------------------------------------------------
# REQUEUE
# ---------------------------------------------------------------------------


def test_plain_service_requeue_runs_the_task_again(make: MakeType):
    svc = make()
    replies = iter([REQUEUE, REQUEUE, "done"])
    assert svc.call(lambda: next(replies)).result(TIMEOUT) == "done"
    assert svc.events == ["setup"]  # not a failure, so nothing is torn down
    assert svc.status.completed == 1  # only the turn that returned counts


def test_plain_service_requeue_goes_to_the_back_of_the_queue(make: MakeType):
    svc = make()
    gate = Gate()
    order = []
    replies = iter([REQUEUE, "done"])

    def requeued():
        order.append("a")
        return next(replies)

    holding = svc.hold(gate)
    gate.wait_started()
    first = svc.call(requeued)
    second = svc.call(order.append, "b")
    gate.release.set()
    holding.result(TIMEOUT)
    assert (first.result(TIMEOUT), second.result(TIMEOUT)) == ("done", None)
    assert order == ["a", "b", "a"]


def test_requeue_until_done(make: MakeType):
    svc = make(Poller, interval=0.01)
    replies = iter([REQUEUE, REQUEUE, "done"])
    assert svc.call(lambda: next(replies)).result(TIMEOUT) == "done"
    assert "teardown" not in svc.events  # not a failure, so nothing is torn down
    assert svc.status.completed == 1  # only the turn that returned counts
    assert svc.status.lifetime_failures == 0


def test_requeue_status_sequence(make: MakeType):
    svc = make(Poller, interval=0.2)
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    replies = iter([REQUEUE, "done"])
    svc.call(lambda: next(replies)).result(TIMEOUT)
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    final = finish(svc)
    check_history(svc.statuses, final)
    assert [(s.state.value, s.completed) for s in svc.statuses] == [
        ("pending", 0),
        ("idle", 0),
        ("working", 0),
        ("waiting", 0),
        ("working", 0),
        ("working", 1),
        ("idle", 1),
        ("idle", 1),  # stopping
        ("stopped", 1),
    ]


def test_requeue_starts_the_failure_count_over(make: MakeType):
    svc = make(Poller, backoff=0, max_failures=2, interval=0.01)
    replies = iter([ValueError(), REQUEUE, ValueError(), "done"])

    def task():
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    assert svc.call(task).result(TIMEOUT) == "done"
    assert svc.status.lifetime_failures == 2
    assert svc.status.accepting


def test_requeue_clears_the_error(make: MakeType):
    svc = make(Poller, backoff=0, interval=60)
    flaky = Flaky(1, result=REQUEUE)
    svc.call(flaky)
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    status = svc.status
    assert status.error is None
    assert (status.completed, status.consecutive_failures) == (0, 0)
    assert status.lifetime_failures == 1


def test_scheduled_round_runs_requeued_tasks_before_new_ones(
    make: MakeType, monkeypatch: pytest.MonkeyPatch
):
    clock = fake_clock(monkeypatch)
    svc = make(Poller, interval=60)
    order = []
    replies = iter([REQUEUE, "done"])

    def requeued():
        order.append("requeued")
        return next(replies)

    first = svc.call(requeued)
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    new = svc.call(order.append, "new")
    clock.advance(61)  # the scheduled round is now overdue
    gate.release.set()
    first.result(TIMEOUT)
    new.result(TIMEOUT)
    assert order == ["requeued", "requeued", "new"]


@pytest.mark.parametrize("interval", [60, threading.TIMEOUT_MAX])
@pytest.mark.parametrize("reply", ["done", REQUEUE], ids=["done", "requeue"])
def test_drain_gives_requeued_tasks_one_last_turn_at_once(
    make: MakeType, interval: float, reply
):
    svc = make(Poller, interval=interval)
    replies = iter([REQUEUE, reply])
    future = svc.call(lambda: next(replies))
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    assert finish(svc).state is State.STOPPED
    if reply is REQUEUE:
        assert future.cancelled()
    else:
        assert future.result(0) == "done"


@pytest.mark.parametrize("drain, turns", [(True, 2), (False, 1)])
def test_stop_while_a_task_that_requeues_is_running(
    make: MakeType, drain: bool, turns: int
):
    """A draining stop() mid-round still leaves the task its last round."""
    svc = make(Poller, interval=60)
    gate = Gate()
    calls = []

    def task():
        calls.append(1)
        gate.started.set()
        assert gate.release.wait(TIMEOUT)
        return REQUEUE

    future = svc.call(task)
    gate.wait_started()
    svc.stop(drain=drain)
    gate.release.set()
    assert svc.join(TIMEOUT)
    assert len(calls) == turns
    assert future.cancelled()
    assert svc.status.completed == 0


@pytest.mark.parametrize("how", ["stop_no_drain", "cancel"])
def test_abort_cancels_requeued_tasks(make: MakeType, how: str):
    svc = make(Poller, interval=60)
    calls = []
    future = svc.call(lambda: calls.append(1) or REQUEUE)
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    svc.stop(drain=False) if how == "stop_no_drain" else svc.cancel()
    assert svc.join(TIMEOUT)
    assert future.cancelled()
    assert len(calls) == 1


def test_caller_can_cancel_a_requeued_task(
    make: MakeType, monkeypatch: pytest.MonkeyPatch
):
    clock = fake_clock(monkeypatch)
    svc = make(Poller, interval=60)  # no tick comes before the test says so
    calls = []
    future = svc.call(lambda: calls.append(1) or REQUEUE)
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    assert future.cancel()
    clock.advance(61)  # the round that would run it again is due
    assert svc.echo("next").result(TIMEOUT) == "next"  # and this makes it happen
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    assert len(calls) == 1


def test_requeue_cancel_and_unrecoverable():
    class S(PollingService):
        turns = 0

        @background
        async def requeue(self):
            self.turns += 1
            return REQUEUE if self.turns < 3 else self.turns

        @background
        async def drop(self):
            return CANCEL

        @background
        async def fatal(self):
            raise Unrecoverable(KeyError("no"))

        @background
        async def self_cancelled(self):
            raise asyncio.CancelledError

    with S(interval=0.01, failure_behavior=FailureBehavior.FORGIVING) as svc:
        assert svc.requeue().result(TIMEOUT) == 3
        dropped = svc.drop()
        fatal = svc.fatal()
        own = svc.self_cancelled()
        assert type(fatal.exception(TIMEOUT)) is KeyError
    assert dropped.cancelled() and own.cancelled()


# ---------------------------------------------------------------------------
# CANCEL
# ---------------------------------------------------------------------------


def test_cancel_directive_cancels_the_future(make: MakeType):
    svc = make()
    calls = []
    future = svc.call(lambda: calls.append(1) or CANCEL)
    done, _ = concurrent.futures.wait([future], TIMEOUT)
    assert done == {future}, "waiters must be woken"
    assert future.cancelled()
    with pytest.raises(CancelledError):
        future.result(0)
    assert calls == [1]
    assert svc.events == ["setup"]  # not a failure, so nothing is torn down
    assert svc.status.completed == 0  # nothing was completed
    assert svc.status.lifetime_failures == 0
    assert svc.status.error is None


def test_cancel_directive_runs_done_callbacks(make: MakeType):
    svc = make()
    gate = Gate()
    seen = []
    holding = svc.hold(gate)
    gate.wait_started()
    future = svc.call(lambda: CANCEL)
    future.add_done_callback(lambda f: seen.append(f.cancelled()))
    gate.release.set()
    holding.result(TIMEOUT)
    wait_until(lambda: seen == [True], message="done callback")


def test_cancel_directive_is_neither_retried_nor_requeued(make: MakeType):
    svc = make()
    calls = []
    future = svc.call(lambda: calls.append(1) or CANCEL)
    assert concurrent.futures.wait([future], TIMEOUT).done
    wait_until(lambda: svc.status.state is State.IDLE, message="nothing left to do")
    time.sleep(0.1)  # several scheduled rounds
    assert calls == [1]
    assert svc.status.state is State.IDLE


def test_cancel_directive_status_sequence(make: MakeType):
    svc = make()
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    future = svc.call(lambda: CANCEL)
    assert concurrent.futures.wait([future], TIMEOUT).done
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    final = finish(svc)
    check_history(svc.statuses, final)
    assert [(s.state.value, s.stopping, s.completed) for s in svc.statuses] == [
        ("pending", False, 0),
        ("idle", False, 0),
        ("working", False, 0),
        ("idle", False, 0),
        ("idle", True, 0),
        ("stopped", True, 0),
    ]


def test_cancel_directive_clears_the_error(make: MakeType):
    svc = make(backoff=0)
    flaky = Flaky(1, result=CANCEL)
    future = svc.call(flaky)
    assert concurrent.futures.wait([future], TIMEOUT).done
    assert future.cancelled()
    assert flaky.calls == 2
    status = svc.status
    assert status.error is None
    assert (status.completed, status.consecutive_failures) == (0, 0)
    assert status.lifetime_failures == 1


def test_cancel_directive_leaves_other_tasks_alone(make: MakeType):
    svc = make()
    gate = Gate()
    holding = svc.hold(gate)
    gate.wait_started()
    cancelled = svc.call(lambda: CANCEL)
    after = svc.echo("after")
    gate.release.set()
    assert holding.result(TIMEOUT) == "held"
    assert after.result(TIMEOUT) == "after"
    assert cancelled.cancelled()
    assert svc.status.accepting
    final = finish(svc)
    assert final.state is State.STOPPED
    assert final.completed == 2  # the cancelled task is not one of them
    check_history(svc.statuses, final)


def test_cancel_directive_after_requeue(make: MakeType):
    svc = make(Poller, interval=0.01)
    replies = iter([REQUEUE, REQUEUE, CANCEL])
    calls = []

    def task():
        calls.append(1)
        return next(replies)

    future = svc.call(task)
    assert concurrent.futures.wait([future], TIMEOUT).done
    assert future.cancelled()
    assert len(calls) == 3
    assert svc.status.completed == 0


def test_cancel_directive_in_the_final_round_of_a_drain(make: MakeType):
    svc = make(Poller, interval=60)
    replies = iter([REQUEUE, CANCEL])
    future = svc.call(lambda: next(replies))
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    final = finish(svc)
    assert final.state is State.STOPPED
    assert future.cancelled()
    assert final.completed == 0
    check_history(svc.statuses, final)


def test_cancel_directive_after_the_caller_cancelled_the_future(make: MakeType):
    """Cancelling twice must not upset the future or the worker."""
    svc = make()
    gate = Gate()
    future = svc.call(lambda: gate.release.wait(TIMEOUT) and CANCEL)
    wait_until(lambda: svc.status.state is State.WORKING, message="working")
    assert future.cancel()
    gate.release.set()
    assert svc.echo(1).result(TIMEOUT) == 1
    assert future.cancelled()
    assert svc.status.state is not State.FAILED


@pytest.mark.parametrize("behavior", list(FailureBehavior))
def test_cancel_directive_is_not_a_failure_for_either_behavior(
    make: MakeType, behavior: FailureBehavior
):
    svc = make(failure_behavior=behavior)
    cancelled = svc.call(lambda: CANCEL)
    assert svc.echo(1).result(TIMEOUT) == 1
    final = finish(svc)
    assert cancelled.cancelled()
    assert final.state is State.STOPPED
    assert (final.completed, final.lifetime_failures) == (1, 0)


def test_base_exception_in_done_callback_of_a_cancelled_task_crashes_with_that_error(
    make: MakeType,
):
    """The callback's error is what the crash reports, and the tasks still
    queued are cancelled."""
    svc = make()
    gate = Gate()
    error = Boom()

    def callback(f):
        raise error

    future = svc.call(lambda: gate.release.wait(TIMEOUT) and CANCEL)
    queued = svc.echo(1)
    future.add_done_callback(callback)
    gate.release.set()
    assert join_failed(svc) is error
    assert future.cancelled()
    assert queued.cancelled()
    assert svc.status.state is State.FAILED
    assert svc.status.error is error


def test_unrecoverable_in_done_callback_of_a_cancelled_task_fails_the_service(
    make: MakeType,
):
    svc = make()
    gate = Gate()
    error = OSError("fatal in callback")

    def callback(f):
        raise Unrecoverable(error)

    future = svc.call(lambda: gate.release.wait(TIMEOUT) and CANCEL)
    queued = svc.echo(1)
    future.add_done_callback(callback)
    gate.release.set()
    assert join_failed(svc) is error
    assert future.cancelled()
    assert queued.cancelled()
    assert svc.status.state is State.FAILED
    assert svc.status.error is error
