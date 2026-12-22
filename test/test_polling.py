"""`PollingService`: shared polls and the interval between ticks."""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import threading
import time
import weakref

import pytest
from harness import (
    SLACK,
    TIMEOUT,
    Flaky,
    Gate,
    MakeType,
    Poller,
    assert_join_error,
    fake_clock,
    finish,
    flush,
    join_failed,
    wait_for_events,
    wait_until,
)

from aamon.service import (
    CANCEL,
    REQUEUE,
    FailureBehavior,
    PollingService,
    Service,
    State,
    background,
)

# ---------------------------------------------------------------------------
# Interval
# ---------------------------------------------------------------------------


def test_zero_interval_does_not_starve_new_tasks(make: MakeType):
    svc = make(Poller, interval=0)
    calls = []
    spinning = svc.call(lambda: calls.append(1) or REQUEUE)
    wait_until(lambda: len(calls) >= 100, message="repeated turns")
    assert svc.echo(1).result(TIMEOUT) == 1
    finish(svc)
    assert spinning.cancelled()


# ---------------------------------------------------------------------------
# PollingService
# ---------------------------------------------------------------------------


def test_polling_service_api():
    public = {name for name in dir(PollingService) if not name.startswith("_")}
    assert public == {name for name in dir(Service) if not name.startswith("_")} | {
        "poll",
        "interval",
    }
    params = inspect.signature(PollingService.__init__).parameters
    base = inspect.signature(Service.__init__).parameters
    assert set(params) == set(base) | {"interval"}
    assert params["interval"].default == 5.0
    assert params["daemon"].default is False
    assert PollingService().interval == 5.0


def test_poll_runs_after_setup_and_before_tasks(make: MakeType):
    svc = make(Poller)
    svc.call(lambda: svc.events.append("task")).result(TIMEOUT)
    assert svc.events == ["setup", "poll", "task"]


def test_no_polling_without_tasks(make: MakeType):
    svc = make(Poller, interval=0.01)
    time.sleep(0.05)
    assert svc.events == []
    svc.echo(1).result(TIMEOUT)
    time.sleep(0.05)
    assert svc.events == ["setup", "poll"]


def test_new_tasks_share_the_latest_poll(make: MakeType):
    svc = make(Poller, interval=60)  # so that no pause can make the poll too old
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    futures = [svc.echo(i) for i in range(3)]
    gate.release.set()
    assert [f.result(TIMEOUT) for f in futures] == [0, 1, 2]
    assert svc.events == ["setup", "poll"]  # new tasks never wait for a tick


def test_new_task_runs_at_once_on_the_old_poll(make: MakeType):
    polled = []
    svc = make(Poller, interval=60, poll_hook=lambda: polled.append(time.monotonic()))
    svc.echo(1).result(TIMEOUT)
    seen = svc.call(lambda: polled[-1]).result(TIMEOUT)  # not 60 s later
    assert polled == [seen]


def test_new_task_after_the_deadline_polls_first(
    make: MakeType, monkeypatch: pytest.MonkeyPatch
):
    """Idle time must not make the state older than `interval`."""
    clock = fake_clock(monkeypatch)
    interval = 60
    polled = []
    svc = make(Poller, interval=interval, poll_hook=lambda: polled.append(1))
    svc.echo(1).result(TIMEOUT)
    clock.advance(3 * interval)  # no task is held, so nothing ticked meanwhile
    svc.echo(2).result(TIMEOUT)
    assert len(polled) == 2


def test_forgiving_polls_again_after_giving_up_on_a_round(make: MakeType):
    poll = Flaky(2)
    svc = make(Poller, backoff=0, max_failures=2, interval=0.01, poll_hook=poll)
    assert svc.echo(1).exception(TIMEOUT) is poll.errors[-1]
    assert svc.echo(2).result(TIMEOUT) == 2
    assert poll.calls == 3


def test_requeued_task_after_the_deadline_is_polled_for_at_once(
    make: MakeType, monkeypatch: pytest.MonkeyPatch
):
    clock = fake_clock(monkeypatch)
    interval = 60
    svc = make(Poller, interval=interval)
    runs = []

    def task():
        runs.append(1)
        if len(runs) == 1:
            clock.advance(2 * interval)  # the next tick is now overdue
            return REQUEUE
        return "done"

    assert svc.call(task).result(TIMEOUT) == "done"
    finish(svc)
    # Waiting for a round that is already due would show as WAITING.
    assert State.WAITING not in [s.state for s in svc.statuses]
    wait_for_events(svc, ["setup", "poll", "poll", "teardown"])


def test_task_requeues_until_the_polled_state_is_done(make: MakeType):
    replies = iter(["running", "running", "finished"])
    states = []
    svc = make(Poller, interval=0.01, poll_hook=lambda: states.append(next(replies)))
    future = svc.call(lambda: REQUEUE if states[-1] == "running" else states[-1])
    assert future.result(TIMEOUT) == "finished"
    assert svc.events == ["setup", "poll", "poll", "poll"]


def test_task_cancels_when_the_polled_state_says_it_is_gone(make: MakeType):
    replies = iter(["running", "gone"])
    states = []
    svc = make(Poller, interval=0.01, poll_hook=lambda: states.append(next(replies)))
    future = svc.call(lambda: REQUEUE if states[-1] == "running" else CANCEL)
    assert concurrent.futures.wait([future], TIMEOUT).done
    assert future.cancelled()
    assert svc.events == ["setup", "poll", "poll"]
    assert svc.status.completed == 0


def test_poll_failure_is_retried_after_a_fresh_setup(make: MakeType):
    svc = make(Poller, backoff=0, poll_hook=Flaky(1))
    assert svc.echo(1).result(TIMEOUT) == 1
    wait_for_events(svc, ["setup", "poll", "teardown", "setup", "poll"])
    assert svc.status.lifetime_failures == 1


def test_poll_failing_every_time_fails_a_strict_service(make: MakeType):
    poll = Flaky(10)
    svc = make(
        Poller,
        backoff=0,
        max_failures=2,
        failure_behavior=FailureBehavior.STRICT,
        poll_hook=poll,
    )
    future = svc.echo(1)
    assert join_failed(svc) is poll.errors[-1]  # no task is to blame
    assert future.cancelled()
    assert svc.status.state is State.FAILED
    assert poll.calls == 2


def test_task_failure_polls_again_without_waiting(make: MakeType):
    svc = make(Poller, backoff=0, interval=60)
    assert svc.call(Flaky(1)).result(TIMEOUT) == "ok"
    wait_for_events(svc, ["setup", "poll", "teardown", "setup", "poll"])


@pytest.mark.parametrize("drain", [True, False])
def test_stopping_between_polls(make: MakeType, drain: bool):
    """Draining polls once more without waiting. Aborting does not poll."""
    svc = make(Poller, interval=60)
    runs = []

    def task():
        runs.append(1)
        return REQUEUE if len(runs) == 1 else "done"

    waiting = svc.call(task)  # requeued, so it waits for the next tick
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    finish(svc, drain=drain)
    if drain:
        assert waiting.result(0) == "done"
    else:
        assert waiting.cancelled()
    assert svc.events.count("poll") == (2 if drain else 1)


def test_cancel_interrupts_poll(make: MakeType):
    started_polling = threading.Event()

    class SlowPoller(Poller):
        async def poll(self):
            super().poll()
            started_polling.set()
            await asyncio.sleep(60)

    svc = make(SlowPoller)
    future = svc.echo(1)
    assert started_polling.wait(TIMEOUT)
    svc.cancel()
    assert svc.join(TIMEOUT)
    assert future.cancelled()
    wait_for_events(svc, ["setup", "poll", "teardown"])


def test_join_in_poll_fails_the_service(make: MakeType):
    svc = make(Poller, poll_hook=lambda: svc.join())
    error = svc.echo(1).exception(TIMEOUT)
    assert_join_error(error)
    assert join_failed(svc) is error
    assert svc.status.state is State.FAILED


def test_async_poll_releases_waiting_tasks():
    class S(PollingService):
        polls = 0

        async def poll(self):
            await asyncio.sleep(0.01)
            self.polls += 1

        @background
        async def until(self, n):
            await asyncio.sleep(0.05)
            return n if self.polls >= n else REQUEUE

    with S(interval=0.02) as svc:
        assert svc.until(3).result(TIMEOUT) == 3


def test_polling_new_tasks_share_the_latest_poll():
    class S(PollingService):
        polls = 0

        def poll(self) -> None:
            self.polls += 1

        @background
        def seen(self) -> int:
            return self.polls

    with S(interval=60) as svc:  # so that no pause can make the poll too old
        svc.seen().result(TIMEOUT)
        futures = [svc.seen() for _ in range(5)]
        assert [f.result(TIMEOUT) for f in futures] == [1] * 5


def test_cancelled_requeued_task_is_let_go_at_once():
    """It must not keep the service waiting, or hold its arguments, until a tick."""

    class Payload:
        pass

    class S(PollingService):
        @background
        def again(self, payload: Payload):
            return REQUEUE

    with S(interval=60) as svc:
        payload = Payload()
        ref = weakref.ref(payload)
        future = svc.again(payload)
        del payload
        wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
        assert future.cancel()
        done, _ = concurrent.futures.wait([future], timeout=TIMEOUT)
        assert done, "wait() was not woken until the next tick"
        wait_until(lambda: svc.status.state is State.IDLE, message="idle")
        wait_until(lambda: ref() is None, message="the arguments to be released")
        assert future.cancelled()


def test_cancelling_one_requeued_task_leaves_the_others(
    make: MakeType, monkeypatch: pytest.MonkeyPatch
):
    clock = fake_clock(monkeypatch)
    svc = make(Poller, interval=60)
    runs: dict[str, int] = {}

    def again(name: str):
        runs[name] = runs.get(name, 0) + 1
        return REQUEUE if runs[name] == 1 else name

    first, second = svc.call(again, "first"), svc.call(again, "second")
    wait_until(lambda: len(runs) == 2, message="both to run once")
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    assert first.cancel()
    flush(svc)  # the cancelled one has been let go, and the other is still held
    assert svc.status.state is State.WAITING
    clock.advance(61)
    assert svc.echo("next").result(TIMEOUT) == "next"  # the tick is due
    assert second.result(TIMEOUT) == "second"
    assert first.cancelled()
    assert runs == {"first": 1, "second": 2}


def test_cancelling_a_requeued_task_does_not_cut_a_backoff_short(make: MakeType):
    backoff = 1.0
    svc = make(Poller, interval=60, backoff=backoff, max_failures=3)
    held = svc.call(lambda: REQUEUE)
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    flaky = Flaky(1)
    future = svc.call(flaky)
    wait_until(lambda: svc.status.state is State.BACKOFF, message="backoff")
    assert held.cancel()  # wakes the scheduler, which must not end the wait
    flush(svc)
    assert future.result(TIMEOUT) == "ok"
    assert flaky.call_times[1] - flaky.call_times[0] >= backoff - SLACK
