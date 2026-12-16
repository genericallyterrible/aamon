"""Tests for ``async def`` tasks, setup, teardown and poll."""

import asyncio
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
