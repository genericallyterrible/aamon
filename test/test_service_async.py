"""Tests for ``async def`` tasks, setup, teardown and poll."""

import asyncio
import functools
import threading
import time

import pytest

from aamon import (
    CANCEL,
    REQUEUE,
    FailureBehavior,
    PollingService,
    Service,
    State,
    Unrecoverable,
    background,
)

TIMEOUT = 5


@pytest.fixture(autouse=True)
def no_leaked_threads():
    before = set(threading.enumerate())
    yield
    deadline = time.monotonic() + TIMEOUT
    while not set(threading.enumerate()) <= before:
        assert time.monotonic() < deadline, "leaked thread"
        time.sleep(0.01)


class EventedService(Service):
    def __init__(self, **kwargs):
        kwargs.setdefault("backoff", 0.01)
        self.events = []
        super().__init__(**kwargs)

    async def setup(self):
        self.events.append("setup")

    async def teardown(self):
        await asyncio.sleep(0)
        self.events.append("teardown")

    @background
    async def wait(self, seconds, name):
        self.events.append(f"start {name}")
        await asyncio.sleep(seconds)
        self.events.append(f"end {name}")
        return name

    @background
    async def flaky(self, seconds, calls, failures=1):
        calls.append(time.monotonic())
        await asyncio.sleep(seconds)
        if len(calls) <= failures:
            raise ValueError("flaky")
        return "ok"

    @background
    def plain(self, value):
        self.events.append(f"plain {value}")
        return value


def finish(svc, **kwargs):
    svc.stop(**kwargs)
    assert svc.join(TIMEOUT)
    return svc.status


def test_tasks_overlap_and_share_one_thread():
    threads = set()

    class S(Service):
        total = 0

        @background
        async def add(self):
            threads.add(threading.current_thread())
            await asyncio.sleep(0.2)
            self.total += 1  # no lock needed

    start = time.monotonic()
    with S() as svc:
        for _ in range(500):
            svc.add()
    assert time.monotonic() - start < 2
    assert svc.total == 500
    assert len(threads) == 1
    assert svc.status.completed == 500


def test_slow_task_slips_past_later_rounds():
    with EventedService(interval=0.01) as svc:
        slow = svc.wait(0.3, "slow")
        time.sleep(0.05)
        assert svc.plain(1).result(TIMEOUT) == 1
        assert svc.wait(0.01, "fast").result(TIMEOUT) == "fast"
        assert not slow.done()
        assert slow.result(TIMEOUT) == "slow"


def test_failure_lets_others_finish_before_teardown():
    calls = []
    with EventedService() as svc:
        other = svc.wait(0.2, "other")
        bad = svc.flaky(0.02, calls)
        time.sleep(0.08)
        assert svc.status.state is State.BACKOFF
        late = svc.wait(0, "late")
        assert bad.result(TIMEOUT) == "ok"
        assert other.result(TIMEOUT) == "other"
        assert late.result(TIMEOUT) == "late"
    events = svc.events
    assert events.index("end other") < events.index("teardown")
    assert events.index("teardown") < events.index("start late")
    assert events.count("start other") == 1
    assert events.count("setup") == events.count("teardown") == 2


def test_simultaneous_failures_share_one_teardown():
    a, b = [], []
    with EventedService() as svc:
        futures = [svc.flaky(0.02, a), svc.flaky(0.03, b)]
        assert [f.result(TIMEOUT) for f in futures] == ["ok", "ok"]
    assert svc.events.count("teardown") == 2  # one recovery, one on stop
    assert svc.status.lifetime_failures == 2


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


def test_strict_give_up_lets_running_tasks_succeed():
    svc = EventedService(max_failures=1)
    svc.start()
    running = svc.wait(0.2, "running")
    bad = svc.flaky(0.01, [], failures=99)
    assert running.result(TIMEOUT) == "running"
    with pytest.raises(ValueError):
        bad.result(TIMEOUT)  # pyright: ignore[reportUnusedCoroutine]
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.FAILED


def test_cancel_interrupts_awaits():
    svc = EventedService()
    svc.start()
    futures = [svc.wait(60, n) for n in range(3)]
    time.sleep(0.05)
    svc.cancel()
    assert svc.join(TIMEOUT)
    assert all(f.cancelled() for f in futures)
    assert svc.events[-1] == "teardown"
    assert svc.status.state is State.STOPPED


@pytest.mark.parametrize("drain", [True, False])
def test_stop_waits_for_running_tasks(drain):
    svc = EventedService()
    svc.start()
    future = svc.wait(0.1, "a")
    time.sleep(0.03)
    finish(svc, drain=drain)
    assert future.result(0) == "a"


def test_cancel_interrupts_async_setup():
    class S(Service):
        async def setup(self):
            await asyncio.sleep(60)

    svc = S()
    svc.start()
    future = svc.warm_up()
    time.sleep(0.05)
    svc.cancel()
    assert svc.join(TIMEOUT)
    assert future.cancelled()


def test_requeue_cancel_and_unrecoverable():
    class S(Service):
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


def test_task_can_await_a_follow_up():
    class S(Service):
        @background
        async def child(self):
            return 1

        @background
        async def parent(self):
            return await asyncio.wrap_future(self.child()) + 1  # pyright: ignore[reportOperatorIssue]

    with S() as svc:
        assert svc.parent().result(TIMEOUT) == 2


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit, GeneratorExit])
def test_base_exception_crashes_after_others_finish(error_type, monkeypatch):
    crashed = []
    monkeypatch.setattr(threading, "excepthook", lambda a: crashed.append(a.exc_type))

    class S(EventedService):
        @background
        async def boom(self):
            raise error_type

    svc = S()
    svc.start()
    other = svc.wait(0.1, "other")
    boom = svc.boom()
    assert svc.join(TIMEOUT)
    assert isinstance(boom.exception(0), error_type)
    assert other.result(0) == "other"
    assert svc.status.state is State.FAILED
    assert svc.events[-1] == "teardown"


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


def test_cancel_before_the_event_loop_exists_is_not_lost():
    class S(Service):
        @background
        async def forever(self):
            await asyncio.sleep(60)

        checks = 0

        def checkpoint(self):
            super().checkpoint()
            self.checks += 1
            if self.checks == 2:  # the check just before the task is created
                self.cancel()

    svc = S()
    svc.start()
    future = svc.forever()
    assert svc.join(TIMEOUT)
    assert future.cancelled()


@pytest.mark.parametrize("again", ["cancel", "stop"])
def test_stopping_again_does_not_interrupt_async_cleanup(again):
    cleaned = []
    started = threading.Event()

    class S(Service):
        @background
        async def hold(self):
            try:
                started.set()
                await asyncio.sleep(60)
            finally:
                await asyncio.sleep(0.1)
                cleaned.append(True)

    svc = S()
    svc.start()
    svc.hold()
    assert started.wait(TIMEOUT)
    svc.cancel()
    time.sleep(0.02)
    getattr(svc, again)()
    assert svc.join(TIMEOUT)
    assert cleaned == [True]


def test_wrong_arguments_fail_only_that_task():
    class S(Service):
        @background
        async def echo(self, value):
            return value

    options = {"backoff": 0, "failure_behavior": FailureBehavior.FORGIVING}
    with S(**options) as svc:
        bad = svc.echo(1, 2)  # pyright: ignore[reportCallIssue]
        good = svc.echo(3)
        assert isinstance(bad.exception(TIMEOUT), TypeError)
        assert good.result(TIMEOUT) == 3


@pytest.mark.parametrize("trigger", ["unrecoverable", "cancel"])
def test_control_exceptions_from_a_task_group(trigger):
    class S(Service):
        async def child(self):
            if trigger == "unrecoverable":
                raise Unrecoverable(KeyError("no"))
            self.cancel()
            self.checkpoint()

        @background
        async def group(self):
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(self.child())

    svc = S(failure_behavior=FailureBehavior.FORGIVING)
    svc.start()
    future = svc.group()
    if trigger == "unrecoverable":
        assert isinstance(future.exception(TIMEOUT), KeyError)
    finish(svc)
    assert future.done()
    assert future.cancelled() is (trigger == "cancel")
    assert svc.status.state is State.STOPPED


@pytest.mark.parametrize("yields", [0, 1, 2, 5])
def test_nothing_starts_after_a_failure_until_teardown(yields):
    class S(EventedService):
        @background
        async def fail_after_yielding(self):
            for _ in range(yields):
                await asyncio.sleep(0)
            self.events.append("raise")
            raise ValueError

    with S(max_failures=1, failure_behavior=FailureBehavior.FORGIVING) as svc:
        svc.wait(0.05, "holds the round open")
        svc.fail_after_yielding()
        later = [svc.plain(n) for n in range(10)]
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
    running = svc.until_released()
    svc.flaky(0.01, [])
    time.sleep(0.05)
    queued = svc.plain(1)
    svc.stop(drain=False)
    try:
        wait_for = time.monotonic() + TIMEOUT
        while not queued.cancelled():
            assert time.monotonic() < wait_for, "queued task still pending"
            time.sleep(0.01)
    finally:
        release.set()
    assert svc.join(TIMEOUT)
    assert running.result(0) is None


def test_decorated_async_task_is_awaited():
    def logged(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)

        return wrapper

    class S(Service):
        @background
        @logged
        async def one(self):
            await asyncio.sleep(0)
            return 1

    with S() as svc:
        assert svc.one().result(TIMEOUT) == 1


def test_future_can_be_awaited_directly():
    class S(Service):
        @background
        def child(self):
            return 1

        @background
        async def parent(self):
            return await self.child() + 1

    with S() as svc:
        assert svc.parent().result(TIMEOUT) == 2


def test_def_tasks_never_overlap_and_keep_queue_order():
    seen = []

    class S(Service):
        @background
        def work(self, n):
            seen.append(("start", n))
            time.sleep(0.001)
            seen.append(("end", n))

    with S() as svc:
        for n in range(20):
            svc.work(n)
    assert seen == [(edge, n) for n in range(20) for edge in ("start", "end")]


def test_each_requeued_task_waits_its_own_interval():
    starts = {"a": [], "b": []}

    class S(Service):
        @background
        def twice(self, name):
            starts[name].append(time.monotonic())
            return REQUEUE if len(starts[name]) == 1 else None

    with S(interval=0.3) as svc:
        a = svc.twice("a")
        time.sleep(0.15)
        b = svc.twice("b")
        a.result(TIMEOUT)
        b.result(TIMEOUT)
    for first, second in starts.values():
        assert second - first >= 0.28


def test_polling_tasks_queued_together_share_one_poll():
    class S(PollingService):
        polls = 0

        def poll(self):
            self.polls += 1

        @background
        def seen(self):
            return self.polls

    with S(interval=0.1) as svc:
        svc.seen().result(TIMEOUT)
        futures = [svc.seen() for _ in range(5)]
        assert [f.result(TIMEOUT) for f in futures] == [2] * 5


def test_teardown_crash_during_retry_reaches_the_waiting_task(monkeypatch):
    monkeypatch.setattr(threading, "excepthook", lambda args: None)

    class Boom(BaseException):
        pass

    class S(Service):
        def teardown(self):
            raise Boom

        @background
        def fail(self):
            raise ValueError

    svc = S(backoff=0)
    svc.start()
    future = svc.fail()
    assert isinstance(future.exception(TIMEOUT), Boom)
    assert svc.join(TIMEOUT)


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
    class S(Service):
        calls = 0

        def setup(self):
            self.calls += 1
            if self.calls in (1, 2, 4):
                raise OSError("blip")

        @background
        def work(self):
            return self.calls

    svc = S(max_failures=3, backoff=0)
    svc.start()
    first = svc.work()
    time.sleep(0.01)
    first.cancel()
    assert svc.work().result(TIMEOUT) == 3
    finish(svc)
    assert svc.status.state is not State.FAILED
