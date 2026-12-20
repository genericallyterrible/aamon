"""Running tasks: ``def`` and ``async def``, futures, arguments."""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import threading
import time
from concurrent.futures import Future

from harness import (
    TIMEOUT,
    EventedService,
    Flaky,
    Gate,
    MakeType,
    Recorder,
    finish,
    wait_for_events,
    wait_until,
)

import aamon.service as service_module
from aamon.service import (
    FailureBehavior,
    Service,
    State,
    background,
)


def test_call_returns_pending_future_immediately(make: MakeType):
    svc = make()
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    future = svc.echo(1)
    assert isinstance(future, Future)
    assert not future.done()
    gate.release.set()
    assert future.result(TIMEOUT) == 1


def test_results_args_and_kwargs(make: MakeType):
    svc = make()
    assert svc.echo("a").result(TIMEOUT) == "a"
    assert svc.echo("a", key=1).result(TIMEOUT) == ("a", {"key": 1})
    assert svc.call(lambda *a, **k: (a, k), 1, 2, x=3).result(TIMEOUT) == (
        (1, 2),
        {"x": 3},
    )


def test_tasks_run_in_fifo_order(make: MakeType):
    svc = make()
    order = []
    gate = Gate()
    svc.hold(gate)
    futures = [svc.call(order.append, i) for i in range(50)]
    gate.release.set()
    for f in futures:
        f.result(TIMEOUT)
    assert order == list(range(50))


def test_tasks_and_lifecycle_run_on_worker_thread(make: MakeType):
    threads: list[threading.Thread] = []
    svc = make(
        setup_hook=lambda: threads.append(threading.current_thread()),
        teardown_hook=lambda: threads.append(threading.current_thread()),
    )
    threads.append(svc.call(threading.current_thread).result(TIMEOUT))
    finish(svc)
    assert threads == [svc._worker] * 3


def test_tasks_run_one_at_a_time(make: MakeType):
    svc: Recorder = make()
    active: list[int] = []
    overlaps: list[int] = []

    def task():
        active.append(1)
        overlaps.append(len(active))
        time.sleep(0.001)
        active.pop()

    futures = [svc.call(task) for _ in range(30)]
    for f in futures:
        f.result(TIMEOUT)
    assert set(overlaps) == {1}


def test_setup_is_lazy_and_runs_once(make: MakeType):
    svc = make()
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    assert svc.events == []
    for i in range(5):
        svc.echo(i).result(TIMEOUT)
    assert svc.events == ["setup"]


def test_no_teardown_if_setup_never_ran(make: MakeType):
    svc = make()
    finish(svc)
    assert svc.events == []


def test_teardown_runs_once_on_stop(make: MakeType):
    svc = make()
    svc.echo(1).result(TIMEOUT)
    finish(svc)
    wait_for_events(svc, ["setup", "teardown"])


def test_warm_up_runs_setup_and_counts_as_a_completed_task(make: MakeType):
    svc = make()
    assert svc.warm_up().result(TIMEOUT) is None
    assert svc.events == ["setup"]
    assert svc.status.completed == 1  # warm_up is a task like any other
    assert svc.warm_up().result(TIMEOUT) is None
    assert svc.events == ["setup"]  # setup already in effect
    assert svc.status.completed == 2


def test_setup_is_back_in_effect_after_a_recovered_failure(make: MakeType):
    """A retry sets up again before it runs, so while the service is alive,
    setup is in effect for every task after the first. warm_up() therefore
    only ever runs setup if no task has run yet."""
    svc = make(backoff=0, max_failures=3)
    assert svc.call(Flaky(1)).result(TIMEOUT) == "ok"
    wait_for_events(svc, ["setup", "teardown", "setup"])
    svc.warm_up().result(TIMEOUT)
    wait_for_events(svc, ["setup", "teardown", "setup"])


def test_status_returns_to_idle_after_work(make: MakeType):
    svc = make()
    svc.echo(1).result(TIMEOUT)
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    assert svc.status.completed == 1
    assert svc.status.accepting


def test_status_snapshot_does_not_change(make: MakeType):
    svc = make()
    snapshot = svc.status
    before = dataclasses.astuple(snapshot)
    svc.echo(1).result(TIMEOUT)
    assert dataclasses.astuple(snapshot) == before
    assert svc.status is not snapshot


def test_tasks_overlap_and_share_one_thread():
    count = 500
    threads: set[threading.Thread] = set()
    gave_up: list[bool] = []

    class S(Service):
        total = 0
        arrived = 0

        async def setup(self):
            self.everyone = asyncio.Event()

        @background
        async def add(self):
            threads.add(threading.current_thread())
            self.arrived += 1  # no lock needed
            if self.arrived == count:
                self.everyone.set()
            # Nobody goes on until all are under way, which tasks that run
            # one after the other never reach.
            try:
                await asyncio.wait_for(self.everyone.wait(), TIMEOUT)
            except TimeoutError:
                gave_up.append(True)
            self.total += 1

    with S() as svc:
        for _ in range(count):
            svc.add()
    assert not gave_up, "the tasks did not overlap"
    assert svc.total == count
    assert len(threads) == 1
    assert svc.status.completed == count


def test_slow_task_slips_past_later_rounds():
    gate = threading.Event()
    with EventedService() as svc:
        try:
            slow = svc.wait_for(gate, "slow")
            wait_until(lambda: "start slow" in svc.events, message="the slow task")
            assert svc.plain(1).result(TIMEOUT) == 1
            assert svc.wait(0.01, "fast").result(TIMEOUT) == "fast"
            assert not slow.done()
        finally:
            gate.set()
        assert slow.result(TIMEOUT) == "slow"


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


def test_cancel_leaves_a_finished_future_alone():
    future: Future = Future()
    future.set_result(1)
    service_module._cancel(future)
    assert future.result(0) == 1


def test_settle_ignores_a_future_that_someone_else_started():
    future: Future = Future()
    future.set_running_or_notify_cancel()
    service_module._settle(future, 1)  # must not raise
    assert not future.done()
