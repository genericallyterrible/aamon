"""Construction, starting, entering, stopping and cancelling."""

from __future__ import annotations

import asyncio
import math
import threading
import time
from concurrent.futures import CancelledError, Future

import pytest
from harness import (
    TIMEOUT,
    EventedService,
    Gate,
    MakeType,
    Poller,
    Recorder,
    finish,
    flush,
    started,
    wait_for_events,
    wait_until,
)

from aamon.service import (
    Service,
    ServiceError,
    State,
    background,
)

# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"max_failures": 0}, "max_failures"),
        ({"max_failures": -1}, "max_failures"),
        ({"failure_behavior": "lenient"}, "FailureBehavior"),
        ({"failure_behavior": None}, "FailureBehavior"),
        ({"backoff": -0.1}, "backoff"),
        ({"backoff": math.inf}, "backoff"),
        ({"backoff": math.nan}, "backoff"),
        ({"max_backoff": -1}, "max_backoff"),
        ({"max_backoff": math.inf}, "max_backoff"),
        ({"max_backoff": math.nan}, "max_backoff"),
    ],
)
def test_invalid_arguments_raise_before_threads_start(kwargs, message):
    before = threading.active_count()
    with pytest.raises(ValueError, match=message):
        Recorder(**kwargs)
    assert threading.active_count() == before


@pytest.mark.parametrize("interval", [-1, math.inf, math.nan])
def test_invalid_interval_raises_before_threads_start(interval):
    before = threading.active_count()
    with pytest.raises(ValueError, match="interval"):
        Poller(interval=interval)
    assert threading.active_count() == before


def test_plain_service_takes_no_interval():
    with pytest.raises(TypeError):
        Recorder(interval=1)  # type: ignore[call-arg]


def test_arguments_are_keyword_only():
    before = threading.active_count()
    with pytest.raises(TypeError):
        Service(3)  # type: ignore[misc]
    assert threading.active_count() == before


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_failures": 1},
        {"backoff": 0},
        {"max_backoff": 0},
        {"max_backoff": threading.TIMEOUT_MAX},
        {"backoff": 100, "max_backoff": 0.01},
    ],
)
def test_boundary_arguments_are_accepted(make: MakeType, kwargs):
    svc = make(**kwargs)
    assert svc.echo(1).result(TIMEOUT) == 1


@pytest.mark.parametrize("interval", [0, threading.TIMEOUT_MAX])
def test_boundary_intervals_are_accepted(make: MakeType, interval):
    svc = make(Poller, interval=interval)
    assert svc.echo(1).result(TIMEOUT) == 1


def test_base_service_is_usable_without_overrides():
    class Plain(Service):
        @background
        def one(self):
            return 1

    with Plain() as svc:
        assert svc.one().result(TIMEOUT) == 1
    assert svc.status.state is State.STOPPED
    assert svc.status.completed == 1


def test_constructor_starts_no_threads():
    before = threading.active_count()
    svc = Recorder()
    assert threading.active_count() == before
    assert svc.status.state is State.PENDING


def test_multilevel_subclass_starts_threads_once(make: MakeType):
    class Middle(Recorder):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.middle = True

    class Leaf(Middle):
        def __init__(self):
            super().__init__(max_failures=2)
            self.leaf = True

    svc = make(Leaf)  # starting a thread twice would raise RuntimeError
    assert svc.echo(1).result(TIMEOUT) == 1
    assert svc.max_failures == 2


def test_subclass_init_failure_after_super_starts_no_threads():
    class Broken(Recorder):
        def __init__(self):
            super().__init__()
            raise RuntimeError("nope")

    before = threading.active_count()
    with pytest.raises(RuntimeError, match="nope"):
        Broken()
    assert threading.active_count() == before


def test_queuing_before_start_raises():
    svc = Recorder()
    with pytest.raises(RuntimeError, match="before queuing tasks"):
        svc.echo(1)


# ---------------------------------------------------------------------------
# Starting and entering
# ---------------------------------------------------------------------------


def test_start_twice_raises(make: MakeType):
    svc = make()
    with pytest.raises(RuntimeError, match="already started"):
        svc.start()
    assert svc.echo(1).result(TIMEOUT) == 1  # the service is unharmed


def test_with_block_accepts_a_started_service():
    svc = started(Recorder())
    with svc as entered:
        assert entered is svc
        assert svc.echo(1).result(TIMEOUT) == 1
    assert svc.status.state is State.STOPPED


def test_with_block_cannot_be_nested():
    with Recorder() as svc:
        with pytest.raises(RuntimeError, match="already used"), svc:
            pytest.fail("entered twice")
        assert svc.status.accepting
        assert svc.echo(1).result(TIMEOUT) == 1
    assert svc.status.state is State.STOPPED


def test_with_block_cannot_be_reused():
    with Recorder() as svc:
        pass
    with pytest.raises(RuntimeError, match="already used"), svc:
        pytest.fail("entered again")


@pytest.mark.parametrize(
    "methods",
    [["start"], ["__enter__"], ["start", "__enter__"]],
    ids=["start", "enter", "mixed"],
)
def test_concurrent_start_and_enter(monkeypatch, methods: list[str]):
    """One caller wins each of start and `with`. Losers raise only once the
    threads are running."""
    svc = Recorder()
    real_start = svc._worker.start

    def slow_start():
        time.sleep(0.05)  # hold the winner inside start()
        real_start()

    monkeypatch.setattr(svc._worker, "start", slow_start)
    barrier = threading.Barrier(8)
    won: list[str] = []
    lost: list[bool] = []  # whether the worker was running when each caller lost

    def call(method):
        barrier.wait(TIMEOUT)
        try:
            getattr(svc, method)()
        except RuntimeError:
            lost.append(svc._worker.is_alive())
        else:
            won.append(method)

    threads = [
        threading.Thread(target=call, args=(methods[i % len(methods)],))
        for i in range(8)
    ]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(TIMEOUT)
        # In the mixed case, `with` also succeeds if start() got there first.
        for method in methods:
            assert won.count(method) <= 1
        assert won
        assert len(won) + len(lost) == 8
        assert all(lost)
        assert svc.status.accepting
        assert svc.echo(1).result(TIMEOUT) == 1
    finally:
        finish(svc)


def test_exit_interrupted_while_draining_cancels_the_service(
    make: MakeType, monkeypatch
):
    """Ctrl+C during the drain at the end of a ``with`` block must not leave the
    service running."""
    svc = make()
    gate = Gate()
    real_join = svc.join
    interrupted = []

    def join(*args, **kwargs):
        if not interrupted:
            interrupted.append(True)
            raise KeyboardInterrupt
        return real_join(*args, **kwargs)

    monkeypatch.setattr(svc, "join", join)
    running = svc.hold_async(gate)
    with pytest.raises(KeyboardInterrupt), svc:
        gate.wait_started()
    with pytest.raises(CancelledError):
        running.result(TIMEOUT)
    assert svc.join(TIMEOUT)


# ---------------------------------------------------------------------------
# Stopping
# ---------------------------------------------------------------------------


def test_stop_drains_queue(make: MakeType):
    svc = make()
    gate = Gate()
    first = svc.hold(gate)
    gate.wait_started()
    rest = [svc.echo(i) for i in range(5)]
    svc.stop()
    assert svc.status.stopping and not svc.status.accepting
    gate.release.set()
    assert first.result(TIMEOUT) == "held"
    assert [f.result(TIMEOUT) for f in rest] == list(range(5))
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.STOPPED
    assert svc.status.completed == 6


def test_stop_without_drain_finishes_current_and_cancels_rest(make: MakeType):
    svc = make()
    gate = Gate()
    first = svc.hold(gate)
    gate.wait_started()
    rest = [svc.echo(i) for i in range(5)]
    svc.stop(drain=False)
    gate.release.set()  # stop() lets the running task finish
    assert first.result(TIMEOUT) == "held"
    assert svc.join(TIMEOUT)
    assert all(f.cancelled() for f in rest)
    assert svc.status.completed == 1


def test_submit_after_stop_raises_service_error(make: MakeType):
    svc = make()
    svc.stop()
    assert not svc.status.accepting
    with pytest.raises(ServiceError):
        svc.echo(1)
    assert svc.join(TIMEOUT)
    with pytest.raises(ServiceError):
        svc.warm_up()


def test_stop_and_cancel_are_idempotent_and_safe_after_finish(make: MakeType):
    svc = make()
    svc.echo(1).result(TIMEOUT)
    for _ in range(3):
        svc.stop()
    assert svc.join(TIMEOUT)
    count = len(svc.statuses)
    final = svc.status
    svc.stop()
    svc.stop(drain=False)
    svc.cancel()
    assert svc.join(TIMEOUT)
    assert svc.status is final
    assert len(svc.statuses) == count


def test_no_drain_is_sticky(make: MakeType):
    svc = make()
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    queued = svc.echo(1)
    svc.stop(drain=False)
    svc.stop(drain=True)  # does not undo the abort
    gate.release.set()
    assert svc.join(TIMEOUT)
    assert queued.cancelled()


def test_stop_from_inside_task_still_drains(make: MakeType):
    svc = make()
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    stopper = svc.call(svc.stop)
    after = svc.echo("after")
    gate.release.set()
    stopper.result(TIMEOUT)
    assert after.result(TIMEOUT) == "after"
    assert svc.join(TIMEOUT)


def test_follow_ups_queued_during_drain_run_after_queue(make: MakeType):
    svc = make()
    order = []
    gate = Gate()

    def leaf():
        order.append("leaf")

    def follow_up():
        order.append("follow-up")
        return svc.call(leaf)  # a follow-up of a follow-up

    def parent():
        order.append("parent")
        return svc.call(follow_up)

    svc.hold(gate)
    gate.wait_started()
    parent_future = svc.call(parent)
    queued = svc.call(order.append, "queued")
    svc.stop()
    gate.release.set()
    follow_up_future = parent_future.result(TIMEOUT)
    leaf_future = follow_up_future.result(TIMEOUT)
    leaf_future.result(TIMEOUT)
    queued.result(TIMEOUT)
    assert svc.join(TIMEOUT)
    assert order == ["parent", "queued", "follow-up", "leaf"]
    assert not svc.status.accepting  # accepting refers to outside callers only


def test_helper_thread_of_a_task_cannot_queue_follow_ups(make: MakeType):
    """Only the worker thread itself can queue while draining."""
    svc = make()
    gate = Gate()
    errors = []

    def task():
        def helper():
            try:
                svc.echo(1)
            except ServiceError as e:
                errors.append(e)

        t = threading.Thread(target=helper)
        t.start()
        t.join(TIMEOUT)

    svc.hold(gate)
    gate.wait_started()
    future = svc.call(task)
    svc.stop()
    gate.release.set()
    future.result(TIMEOUT)
    assert len(errors) == 1


def test_follow_up_after_abort_fails_the_task(make: MakeType):
    """Rough edge: ServiceError is an Exception, so a task whose follow-up is
    refused counts as a failure and its future holds ServiceError."""
    svc = make(backoff=0)
    gate = Gate()

    def task():
        gate.started.set()
        assert gate.release.wait(TIMEOUT)
        svc.echo(1)

    future = svc.call(task)
    gate.wait_started()
    svc.stop(drain=False)
    gate.release.set()
    assert isinstance(future.exception(TIMEOUT), ServiceError)
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.STOPPED
    assert isinstance(svc.status.error, ServiceError)
    assert svc.status.lifetime_failures == 1


def test_context_manager_drains_on_normal_exit():
    with Recorder() as svc:
        futures = [svc.echo(i) for i in range(10)]
    assert [f.result(0) for f in futures] == list(range(10))
    assert svc.status.state is State.STOPPED
    assert not svc._worker.is_alive()


def test_context_manager_cancels_when_block_raises():
    gate = Gate()
    # Collected in a list: pytest.raises may swallow the error, so names bound
    # inside the block are "possibly unbound" after it.
    futures: list[Future] = []
    with pytest.raises(KeyError), Recorder() as svc:
        futures.append(svc.hold_async(gate))
        gate.wait_started()
        raise KeyError("boom")
    with pytest.raises(CancelledError):
        futures[0].result(0)
    assert svc.status.state is State.STOPPED


def test_join_timeout_returns_false_while_task_runs(make: MakeType):
    svc = make()
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    svc.stop()
    assert svc.join(0.05) is False  # not until the task is done
    gate.release.set()
    assert svc.join(TIMEOUT) is True


def test_join_before_stop_times_out(make: MakeType):
    svc = make()
    assert svc.join(0.05) is False


@pytest.mark.parametrize("drain", [True, False])
def test_stop_waits_for_running_tasks(drain):
    gate = threading.Event()
    with EventedService() as svc:
        future = svc.wait_for(gate, "a")
        wait_until(lambda: "start a" in svc.events, message="the task")
        try:
            svc.stop(drain=drain)
            wait_until(lambda: svc.status.stopping, message="stopping")
            assert not future.done()  # held by the gate, so only stop could end it
        finally:
            gate.set()
        assert svc.join(TIMEOUT)
        assert future.result(0) == "a"


def test_leftover_subtasks_are_cancelled_on_stop():
    seen = []

    class S(Service):
        @background
        async def spawn(self):
            async def forever():
                try:
                    await asyncio.sleep(60)
                finally:
                    seen.append("cancelled")

            self.child = asyncio.create_task(forever())
            await asyncio.sleep(0)

    with S() as svc:
        svc.spawn().result(TIMEOUT)  # pyright: ignore[reportUnusedCoroutine]
    assert seen == ["cancelled"]


@pytest.mark.parametrize("stop_method", ["cancel", "stop"])
def test_stopping_again_does_not_interrupt_async_cleanup(stop_method: str):
    cleaned: list[bool] = []
    started = threading.Event()
    cleaning = threading.Event()
    finish_cleaning = threading.Event()

    class S(Service):
        @background
        async def hold(self):
            try:
                started.set()
                await asyncio.sleep(60)
            finally:
                cleaning.set()
                while not finish_cleaning.is_set():
                    await asyncio.sleep(0.001)
                cleaned.append(True)

    svc = S()
    svc.start()
    try:
        svc.hold()
        assert started.wait(TIMEOUT)
        svc.cancel()
        assert cleaning.wait(TIMEOUT)  # the cleanup is under way
        getattr(svc, stop_method)()
        flush(svc)  # an interruption, if there were one, has happened by now
    finally:
        finish_cleaning.set()
        svc.cancel()
    assert svc.join(TIMEOUT)
    assert cleaned == [True]


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


def test_cancel_interrupts_an_awaiting_task_promptly(make: MakeType):
    svc = make()
    started = threading.Event()

    async def task() -> None:
        started.set()
        await asyncio.sleep(60)

    future = svc.call(task)
    assert started.wait(TIMEOUT)
    svc.cancel()
    with pytest.raises(CancelledError):
        future.result(TIMEOUT)  # pyright: ignore[reportUnusedCoroutine]
    assert svc.join(TIMEOUT)


def test_cancel_cancels_every_awaiting_future(make: MakeType):
    svc = make()
    gates = [Gate(), Gate()]
    futures = [svc.hold_async(g) for g in gates]
    for g in gates:
        g.wait_started()
    svc.cancel()
    assert svc.join(TIMEOUT)
    assert all(f.cancelled() for f in futures)


def test_cancel_lets_a_def_task_finish(make: MakeType):
    """A ``def`` task has no await for the cancellation to land on."""
    svc = make()
    gate = Gate()
    running = svc.hold(gate)
    queued = svc.echo(1)
    gate.wait_started()
    svc.cancel()
    gate.release.set()
    assert running.result(TIMEOUT) == "held"
    assert svc.join(TIMEOUT)
    assert queued.cancelled()


def test_task_that_swallows_cancellation_completes(make: MakeType):
    svc = make()
    gate = Gate()

    async def task():
        try:
            gate.started.set()
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            return "cleaned up"

    future = svc.call(task)
    gate.wait_started()
    svc.cancel()
    assert future.result(TIMEOUT) == "cleaned up"
    assert svc.join(TIMEOUT)


def test_task_that_reraises_cancellation_after_cleanup(make: MakeType):
    svc = make()
    gate = Gate()
    cleaned = []

    async def task():
        try:
            gate.started.set()
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cleaned.append(True)
            raise

    future = svc.call(task)
    gate.wait_started()
    svc.cancel()
    with pytest.raises(CancelledError):
        future.result(TIMEOUT)  # pyright: ignore[reportUnusedCoroutine]
    assert cleaned == [True]


def test_task_that_turns_cancellation_into_an_error_is_not_retried(make: MakeType):
    svc = make(backoff=0, max_failures=5)
    gate = Gate()
    calls = []

    async def task():
        calls.append(1)
        try:
            gate.started.set()
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            raise ValueError("converted") from None

    future = svc.call(task)
    gate.wait_started()
    svc.cancel()
    with pytest.raises(ValueError, match="converted"):
        future.result(TIMEOUT)  # pyright: ignore[reportUnusedCoroutine]
    assert svc.join(TIMEOUT)
    assert calls == [1]
    assert svc.status.state is State.STOPPED


def test_cancel_during_setup_still_tears_down(make: MakeType):
    started = threading.Event()

    class SlowSetup(Recorder):
        async def setup(self):
            super().setup()
            started.set()
            await asyncio.sleep(60)

    svc = make(SlowSetup)
    future = svc.echo(1)
    assert started.wait(TIMEOUT)
    svc.cancel()
    with pytest.raises(CancelledError):
        future.result(TIMEOUT)
    assert svc.join(TIMEOUT)
    wait_for_events(svc, ["setup", "teardown"])


def test_cancel_with_no_work_stops_cleanly(make: MakeType):
    svc = make()
    svc.cancel()
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.STOPPED
    assert svc.events == []


def test_cancel_interrupts_awaits():
    svc = EventedService()
    svc.start()
    futures = [svc.wait(60, n) for n in range(3)]
    try:
        wait_until(
            lambda: sum(e.startswith("start") for e in svc.events) == 3,
            message="all three tasks to start",
        )
    finally:
        svc.cancel()
    assert svc.join(TIMEOUT)
    assert all(f.cancelled() for f in futures)
    assert svc.events[-1] == "teardown"
    assert svc.status.state is State.STOPPED


def test_cancel_interrupts_async_setup():
    entered = threading.Event()

    class S(EventedService):
        async def setup(self):
            entered.set()
            await asyncio.sleep(60)

    svc = S()
    svc.start()
    future = svc.warm_up()
    try:
        assert entered.wait(TIMEOUT)
    finally:
        svc.cancel()
    assert svc.join(TIMEOUT)
    assert future.cancelled()


def test_cancel_just_before_a_task_is_created_is_not_lost():
    class S(Service):
        @background
        async def forever(self):
            await asyncio.sleep(60)

        def _start(self, job):
            self.cancel()  # lands just before the task is created
            super()._start(job)

    svc = S()
    svc.start()
    future = svc.forever()
    assert svc.join(TIMEOUT)
    assert future.cancelled()
