"""Tests for `service`.

The suite is organised in sections:

* API surface: pins names, values, defaults and signatures, so that
  accidental changes show up as failures (drift tests).
* Behaviour: construction, tasks, retries, shutdown, cancellation,
  `on_status` and worker crashes.
* Rough edges: surprising but current behaviour, pinned so any change is
  deliberate. Each says why it is surprising.
* Races and stress: concurrent callers, shutdown under load, and invariants
  that must hold for every status history.
* Regressions: tests for bugs that have been fixed. Record a newly found
  bug as an ``xfail(strict=True)`` test of the *desired* behaviour; fixing
  it makes the test XPASS, which fails the run until the marker is removed.

Every wait has a timeout, so a deadlock fails a test instead of hanging the
run. With pytest-timeout installed, each test also has a hard limit.

Timing must not make a test flaky on a slow or noisy machine, where any thread
can be paused for a few hundred milliseconds. So:

* A delay is only ever checked from below (``>= asked - SLACK``): a pause makes
  a wait longer, never shorter.
* An upper bound is checked with `fast_enough`, which retries: a bug that adds
  a delay is slow every time, but a pause is not.
* Where possible, what the service did is checked instead of how long it took
  (statuses, arguments passed to `join`, a fixed clock from `fixed_clock`).
* Tests wait for an event, not for a sleep, before the next step.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import gc
import importlib.util
import inspect
import itertools
import logging
import math
import os
import queue
import random
import signal
import subprocess
import sys
import textwrap
import threading
import time
import traceback
import types
import weakref
from collections.abc import Callable
from concurrent.futures import CancelledError, Future
from pathlib import Path
from typing import Any, Protocol, overload

import pytest

import aamon.service as service_module
from aamon.service import (
    CANCEL,
    REQUEUE,
    Directive,
    FailureBehavior,
    PollingService,
    Service,
    ServiceCancelledException,
    State,
    Status,
    Unrecoverable,
    background,
)

TIMEOUT = 5.0
HERE = Path(__file__).resolve().parent

pytestmark = (
    [pytest.mark.timeout(60)] if importlib.util.find_spec("pytest_timeout") else []
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def wait_until(
    predicate: Callable[[], bool],
    timeout: float = TIMEOUT,
    message: str = "condition",
) -> None:
    """Poll `predicate` until it is true, failing the test on timeout."""
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            pytest.fail(f"timed out waiting for {message}")
        time.sleep(0.001)


SLACK = 0.02
"""Seconds of tolerance when a wait is checked to be at least as long as asked.
Clocks and timers can be a little coarse, and one can run slightly early."""


def fixed_clock(monkeypatch: pytest.MonkeyPatch, now: float = 1000.0) -> float:
    """Freeze the clock that `service` reads, so times can be compared exactly."""
    monkeypatch.setattr(
        service_module, "time", types.SimpleNamespace(monotonic=lambda: now)
    )
    return now


def fast_enough(measure: Callable[[], float], limit: float, attempts: int = 3) -> float:
    """Return the first measured delay under `limit`, trying up to `attempts` times.

    Use it for an upper bound on a delay. A pause on a busy machine only ever
    makes a delay longer, so one fast measurement shows that the code is not
    slow. A bug that adds a delay makes every measurement slow, and still
    fails. Put checks that must hold every time (lower bounds) in `measure`.
    """
    seen: list[float] = []
    for _ in range(attempts):
        delay = measure()
        if delay < limit:
            return delay
        seen.append(delay)
    pytest.fail(f"never under {limit}s in {attempts} attempts: {seen}")


class Gate:
    """Lets a test hold a task on the worker, then release it."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()

    def wait_started(self):
        assert self.started.wait(TIMEOUT), "task never started"


class Flaky:
    """Callable that raises for its first `failures` calls, then returns."""

    def __init__(
        self,
        failures,
        exc_type: type[Exception] = ValueError,
        result: str | Directive = "ok",
    ):
        self.failures = failures
        self.exc_type: type[Exception] = exc_type
        self.result = result
        self.errors = []
        self.calls = 0
        self.call_times = []

    def __call__(self):
        self.calls += 1
        self.call_times.append(time.monotonic())
        if self.calls <= self.failures:
            error = self.exc_type(f"failure {self.calls}")
            self.errors.append(error)
            raise error
        return self.result


class Boom(BaseException):
    """A BaseException that is not an Exception, so it crashes the worker."""


class Recorder(Service):
    """Service that records lifecycle events and every status delivered."""

    def __init__(
        self, *, setup_hook=None, teardown_hook=None, status_hook=None, **kwargs
    ):
        self.events: list[str] = []
        self.statuses: list[Status] = []
        self.status_threads = set()
        self.setup_hook = setup_hook
        self.teardown_hook = teardown_hook
        self.status_hook = status_hook
        super().__init__(**kwargs)

    def setup(self):
        self.events.append("setup")
        if self.setup_hook:
            self.setup_hook()

    def teardown(self):
        self.events.append("teardown")
        if self.teardown_hook:
            self.teardown_hook()

    def on_status(self, status):
        self.statuses.append(status)
        self.status_threads.add(threading.current_thread())
        if self.status_hook:
            self.status_hook(status)

    @overload
    @background
    def echo[T](self, value: T) -> T: ...

    @overload
    @background
    def echo[T](self, value: T, /, **kwargs) -> tuple[T, dict[str, Any]]: ...

    @background
    def echo[T](self, value: T = None, /, **kwargs) -> T | tuple[T, dict[str, Any]]:
        """Return the argument."""
        return (value, kwargs) if kwargs else value

    @background
    def call[R](self, fn: Callable[..., R], /, *args, **kwargs) -> R:
        return fn(*args, **kwargs)

    @background
    def hold(self, gate: Gate, result="held") -> str:
        """Block until the gate is released. cancel() can interrupt it."""
        gate.started.set()
        deadline = time.monotonic() + TIMEOUT
        while not gate.release.wait(0.002):
            self.checkpoint()
            if time.monotonic() > deadline:
                raise AssertionError("gate never released")
        return result


class Poller(Recorder, PollingService):
    """A Recorder that polls, and records each poll among its events."""

    def __init__(self, *, poll_hook=None, **kwargs):
        self.poll_hook = poll_hook
        super().__init__(**kwargs)

    def poll(self):
        self.events.append("poll")
        if self.poll_hook:
            self.poll_hook()


def brief(status: Status):
    """Compact, comparable view of a status (retry_at reduced to set/unset)."""
    return (
        status.state.value,
        status.stopping,
        status.completed,
        status.consecutive_failures,
        status.lifetime_failures,
        type(status.error).__name__ if status.error is not None else None,
        status.retry_at is not None,
    )


def check_history(statuses: list[Status], final: Status):
    """Assert the invariants every status history must satisfy."""
    assert statuses, "no statuses delivered"
    first = statuses[0]
    initial = Status(
        max_failures=first.max_failures, failure_behavior=first.failure_behavior
    )
    assert first == initial, "first must be initial"
    assert statuses[-1] is final, "last delivered must be the current status"
    assert final.is_finished and final.stopping and final.retry_at is None
    assert not any(s.is_finished for s in statuses[:-1]), "finished must be last"
    # PENDING can repeat (stop() before the worker's first loop flips
    # stopping), but once the worker has moved on it never comes back.
    states = [s.state for s in statuses]
    pending = sum(
        1 for _ in itertools.takewhile(lambda st: st is State.PENDING, states)
    )
    assert State.PENDING not in states[pending:]
    for a, b in itertools.pairwise(statuses):
        assert a != b, "duplicates must not be delivered"
        assert b.max_failures == a.max_failures
        assert b.failure_behavior is a.failure_behavior
        assert b.completed in (a.completed, a.completed + 1)
        assert b.lifetime_failures in (a.lifetime_failures, a.lifetime_failures + 1)
        assert b.stopping >= a.stopping, "stopping must never be undone"
    for s in statuses:
        if s.state is State.BACKOFF:
            assert s.retry_at is not None
        if s.state is State.WORKING:
            assert s.retry_at is None
        assert 0 <= s.consecutive_failures <= s.max_failures
        assert s.consecutive_failures <= s.lifetime_failures


def assert_join_error(error: BaseException | None):
    """join() on the worker raises Unrecoverable(RuntimeError). Only the
    RuntimeError is ever seen outside the worker."""
    assert type(error) is RuntimeError
    assert "own worker thread" in str(error)
    assert error.__cause__ is None, "the wrapper must not leak as a cause"


def started[T: Service](svc: T) -> T:
    """Start `svc` and return it."""
    svc.start()
    return svc


def finish(svc: Service, *, drain=True) -> Status:
    """Stop, join, and return the final status."""
    svc.stop(drain=drain)
    assert svc.join(TIMEOUT), "service did not stop"
    return svc.status


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def no_leaked_threads():
    """Fail any test that leaves service threads running."""
    before = set(threading.enumerate())
    yield
    wait_until(
        lambda: set(threading.enumerate()) <= before,
        message="service threads to exit (leaked thread)",
    )


class MakeType(Protocol):
    def __call__[T: Recorder](self, cls: type[T] = Recorder, *args, **kwargs) -> T: ...


@pytest.fixture
def make():
    """Build and start services, then cancel and join them after the test."""
    made = []

    def factory(cls=Recorder, **kwargs):
        svc = started(cls(**kwargs))
        made.append(svc)
        return svc

    yield factory
    for svc in made:
        svc.cancel()
    stuck = [svc for svc in made if not svc.join(TIMEOUT)]
    assert not stuck, f"services did not stop: {stuck}"


@pytest.fixture
def thread_exceptions(monkeypatch):
    """Collect exceptions that escape threads, instead of printing them."""
    seen = []
    monkeypatch.setattr(threading, "excepthook", seen.append)
    return seen


@pytest.fixture
def chaos():
    """Switch threads as often as possible, to shake out interleavings."""
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(old)


# ---------------------------------------------------------------------------
# API surface (drift)
# ---------------------------------------------------------------------------


def test_state_values():
    assert [s.value for s in State] == [
        "pending",
        "idle",
        "waiting",
        "working",
        "backoff",
        "stopped",
        "failed",
    ]
    assert str(State.BACKOFF) == "backoff"
    assert State("idle") is State.IDLE


def test_failure_behavior_values():
    assert [b.value for b in FailureBehavior] == ["strict", "forgiving"]
    assert str(FailureBehavior.FORGIVING) == "forgiving"
    assert FailureBehavior("strict") is FailureBehavior.STRICT


def test_status_fields_and_defaults():
    fields = [(f.name, f.default) for f in dataclasses.fields(Status)]
    assert fields == [
        ("max_failures", dataclasses.MISSING),
        ("state", State.PENDING),
        ("stopping", False),
        ("completed", 0),
        ("consecutive_failures", 0),
        ("lifetime_failures", 0),
        ("error", None),
        ("retry_at", None),
        ("failure_behavior", FailureBehavior.STRICT),
    ]


def test_status_is_frozen_and_hashable():
    status = Status(max_failures=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        status.state = State.IDLE  # type: ignore[misc]
    assert hash(status) == hash(Status(max_failures=1))


@pytest.mark.parametrize("state", list(State))
@pytest.mark.parametrize("stopping", [False, True])
def test_status_is_finished_and_accepting(state, stopping):
    status = Status(max_failures=1, state=state, stopping=stopping)
    finished = state in (State.STOPPED, State.FAILED)
    assert status.is_finished is finished
    assert status.accepting is (not stopping and not finished)


def test_status_str(monkeypatch):
    now = fixed_clock(monkeypatch)
    assert str(Status(1)) == "pending, 0 done"
    assert (
        str(Status(1, State.IDLE, stopping=True, completed=3))
        == "idle, 3 done, stopping"
    )
    assert str(Status(1, State.STOPPED, stopping=True)) == "stopped, 0 done"
    backing_off = Status(
        3,
        State.BACKOFF,
        consecutive_failures=1,
        error=ValueError("x"),
        retry_at=now + 100.4,
    )
    assert str(backing_off) == (
        "backoff, 0 done, retry 1/3 in 100s (strict), ValueError('x')"
    )
    forgiving = dataclasses.replace(
        backing_off, failure_behavior=FailureBehavior.FORGIVING
    )
    assert str(forgiving) == (
        "backoff, 0 done, retry 1/3 in 100s (forgiving), ValueError('x')"
    )


def test_status_retry_in(monkeypatch):
    now = fixed_clock(monkeypatch)
    assert Status(1).retry_in is None
    assert Status(1, retry_at=now - 10).retry_in == 0.0
    assert Status(1, retry_at=now + 10).retry_in == 10


@pytest.mark.parametrize("exc_type", [ServiceCancelledException, Unrecoverable])
def test_control_exceptions_are_not_exceptions(exc_type: type[BaseException]):
    """So ``except Exception`` in a task can't swallow them."""
    assert issubclass(exc_type, BaseException)
    assert not issubclass(exc_type, Exception)


def test_directive_values():
    assert [d.value for d in Directive] == ["requeue", "cancel"]
    assert REQUEUE is Directive.REQUEUE
    assert CANCEL is Directive.CANCEL
    assert Directive("cancel") is CANCEL


def test_unrecoverable_wraps_an_exception():
    error = ValueError("x")
    fatal = Unrecoverable(error)
    assert fatal.error is error
    assert fatal.args == (error,)


@pytest.mark.parametrize(
    "bad",
    [
        KeyboardInterrupt(),
        ServiceCancelledException(),
        Unrecoverable(ValueError()),
        "text",
        None,
    ],
    ids=["keyboard_interrupt", "cancelled", "another_wrapper", "str", "none"],
)
def test_unrecoverable_refuses_anything_but_an_exception(bad):
    """The wrapper exists to be unpacked into an Exception, so it must hold one."""
    with pytest.raises(TypeError):
        Unrecoverable(bad)  # type: ignore[arg-type]


def test_public_service_api():
    public = {name for name in dir(Service) if not name.startswith("_")}
    assert public == {
        "setup",
        "teardown",
        "on_status",
        "status",
        "start",
        "warm_up",
        "stop",
        "cancel",
        "join",
        "checkpoint",
        "sleep",
    }
    assert isinstance(inspect.getattr_static(Service, "status"), property)


def test_constructor_signature():
    params = list(inspect.signature(Service.__init__).parameters.values())[1:]
    kw = inspect.Parameter.KEYWORD_ONLY
    assert [(p.name, p.kind, p.default) for p in params] == [
        ("max_failures", kw, 5),
        ("failure_behavior", kw, FailureBehavior.STRICT),
        ("backoff", kw, 0.5),
        ("max_backoff", kw, 30.0),
        ("interval", kw, 0.5),
        ("daemon", kw, False),
    ]


def test_method_signatures():
    sig = inspect.signature
    assert list(sig(Service.start).parameters) == ["self"]
    assert list(sig(Service.stop).parameters) == ["self", "drain"]
    assert sig(Service.stop).parameters["drain"].default is True
    assert sig(Service.stop).parameters["drain"].kind is inspect.Parameter.KEYWORD_ONLY
    assert list(sig(Service.join).parameters) == ["self", "timeout"]
    assert sig(Service.join).parameters["timeout"].default is None
    assert list(sig(Service.sleep).parameters) == ["self", "seconds"]


def test_background_preserves_metadata():
    assert Recorder.echo.__name__ == "echo"
    assert Recorder.echo.__qualname__ == "Recorder.echo"
    assert Recorder.echo.__doc__ == "Return the argument."
    assert Recorder.echo.__wrapped__.__name__ == "echo"  # pyright: ignore[reportFunctionMemberAccess]


def test_thread_names_and_daemon_flag(make: MakeType):
    svc = make()
    assert svc._worker.name == "Recorder"
    assert svc._notifier.name == "Recorder-status"
    # Non-daemon by default: see test_forgetting_stop_blocks_interpreter_exit.
    assert not svc._worker.daemon
    assert not svc._notifier.daemon
    assert svc.daemon is False


@pytest.mark.parametrize("daemon", [False, True])
@pytest.mark.parametrize("cls", [Recorder, Poller])
def test_daemon_sets_both_threads(cls, daemon: bool):
    svc = cls(daemon=daemon)  # never started, so there is nothing to clean up
    assert svc.daemon is daemon
    assert svc._worker.daemon is daemon
    assert svc._notifier.daemon is daemon


def test_logger_name():
    assert service_module._logger.name == service_module.__name__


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
        ({"max_backoff": threading.TIMEOUT_MAX * 2}, "max_backoff"),
        ({"max_backoff": math.inf}, "max_backoff"),
        ({"max_backoff": math.nan}, "max_backoff"),
        ({"interval": -1}, "interval"),
        ({"interval": threading.TIMEOUT_MAX * 2}, "interval"),
        ({"interval": math.inf}, "interval"),
        ({"interval": math.nan}, "interval"),
    ],
)
def test_invalid_arguments_raise_before_threads_start(kwargs, message):
    before = threading.active_count()
    with pytest.raises(ValueError, match=message):
        Recorder(**kwargs)
    assert threading.active_count() == before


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
        {"interval": 0},
        {"interval": threading.TIMEOUT_MAX},
    ],
)
def test_boundary_arguments_are_accepted(make: MakeType, kwargs):
    svc = make(**kwargs)
    assert svc.echo(1).result(TIMEOUT) == 1


def test_base_service_is_usable_directly():
    with Service() as svc:
        assert svc.warm_up().result(TIMEOUT) is None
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
    real_start = svc._notifier.start

    def slow_start():
        time.sleep(0.05)  # hold the winner inside start()
        real_start()

    monkeypatch.setattr(svc._notifier, "start", slow_start)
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


# ---------------------------------------------------------------------------
# Running tasks
# ---------------------------------------------------------------------------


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
    assert svc.events == ["setup", "teardown"]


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
    assert svc.events == ["setup", "teardown", "setup"]
    svc.warm_up().result(TIMEOUT)
    assert svc.events == ["setup", "teardown", "setup"]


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


# ---------------------------------------------------------------------------
# Retries and backoff
# ---------------------------------------------------------------------------


def test_retries_until_success(make: MakeType):
    svc = make(backoff=0, max_failures=3)
    flaky = Flaky(2)
    assert svc.call(flaky).result(TIMEOUT) == "ok"
    assert flaky.calls == 3
    assert svc.events == ["setup", "teardown", "setup", "teardown", "setup"]
    status = svc.status
    assert (
        status.completed,
        status.consecutive_failures,
        status.lifetime_failures,
    ) == (1, 0, 2)
    assert status.error is None


def test_gives_up_after_max_failures(make: MakeType):
    svc = make(backoff=0, max_failures=3)
    gate = Gate()
    flaky = Flaky(10)
    failing = svc.call(flaky)
    queued = svc.echo("never")
    assert failing.exception(TIMEOUT) is flaky.errors[-1]  # the last error
    assert flaky.calls == 3
    assert svc.join(TIMEOUT)
    assert queued.cancelled()
    status = svc.status
    assert status.state is State.FAILED
    assert status.stopping
    assert status.error is flaky.errors[-1]
    assert (status.consecutive_failures, status.lifetime_failures) == (3, 3)
    with pytest.raises(queue.ShutDown):
        svc.hold(gate)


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


def test_setup_failing_every_time_gives_up(make: MakeType):
    def setup_hook():
        raise ValueError("no connection")

    svc = make(backoff=0, max_failures=2, setup_hook=setup_hook)
    future = svc.echo(1)
    with pytest.raises(ValueError, match="no connection"):
        future.result(TIMEOUT)
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.FAILED
    assert svc.events == ["setup", "teardown", "setup", "teardown"]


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
    svc = make(backoff=0, max_failures=2)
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
    svc = make(max_failures=1)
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
    svc = make(backoff=0.2, max_failures=3)
    flaky = Flaky(1)
    future = svc.call(flaky)
    wait_until(lambda: svc.status.state is State.BACKOFF, message="backoff")
    svc.stop()
    assert future.result(TIMEOUT) == "ok"
    assert flaky.calls == 2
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
    start = time.monotonic()
    svc.stop(drain=False) if how == "stop_no_drain" else svc.cancel()
    assert future.exception(TIMEOUT) is flaky.errors[0]
    assert svc.join(TIMEOUT)
    assert time.monotonic() - start < 2  # did not sit out the backoff
    status = svc.status
    assert status.state is State.STOPPED
    assert status.error is flaky.errors[0]
    assert status.consecutive_failures == 1


def test_changing_max_failures_after_init(make: MakeType):
    """Rough edge: the attribute is live, but Status.max_failures is not."""
    svc = make(backoff=0, max_failures=5)
    svc.max_failures = 1
    svc.call(Flaky(5)).exception(TIMEOUT)
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.FAILED
    assert svc.status.lifetime_failures == 1
    assert svc.status.max_failures == 5


def test_task_raising_futures_cancelled_error_is_retried(make: MakeType):
    """Rough edge: concurrent.futures.CancelledError is an Exception, so a
    task that hits it (say, waiting on a cancelled future) is retried."""
    svc = make(backoff=0, max_failures=2)
    flaky = Flaky(1, exc_type=CancelledError)
    assert svc.call(flaky).result(TIMEOUT) == "ok"
    assert flaky.calls == 2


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


def test_failure_behavior_defaults_to_strict(make: MakeType):
    svc = make()
    assert svc.failure_behavior is FailureBehavior.STRICT
    assert svc.status.failure_behavior is FailureBehavior.STRICT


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
    with pytest.raises(queue.ShutDown):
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
    assert svc.events == ["setup", "teardown", "setup", "teardown"]
    assert svc.echo(1).result(TIMEOUT) == 1
    assert svc.events == ["setup", "teardown", "setup", "teardown", "setup"]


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
        failing = svc.call(flaky)
        following = svc.call(time.monotonic)
        assert failing.exception(TIMEOUT) is flaky.errors[-1]
        started = following.result(TIMEOUT)
        finish(svc)
        # Every attempt but the last is followed by a wait, and nothing else is.
        waits = [s for s in svc.statuses if s.state is State.BACKOFF]
        assert len(waits) == max_failures - 1
        return started - flaky.call_times[-1]

    # A wait after the last attempt would be at least the backoff.
    fast_enough(measure, limit=backoff / 2)


def test_forgiving_survives_setup_failing_every_time(make: MakeType):
    """A setup failure is shared by every task in the round."""
    entered, release = threading.Event(), threading.Event()

    def setup_hook():
        entered.set()
        assert release.wait(TIMEOUT)
        raise ValueError("no connection")

    svc = make(
        backoff=0,
        max_failures=2,
        failure_behavior=FailureBehavior.FORGIVING,
        setup_hook=setup_hook,
    )
    futures = [svc.echo(0)]
    assert entered.wait(TIMEOUT)
    futures += [svc.echo(1), svc.echo(2)]  # these two form the next round
    release.set()
    for future in futures:
        with pytest.raises(ValueError, match="no connection"):
            future.result(TIMEOUT)
    assert svc.status.accepting
    assert svc.status.lifetime_failures == 4  # two rounds of two attempts
    assert svc.events == ["setup", "teardown"] * 4
    assert finish(svc).state is State.STOPPED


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
    running = svc.hold(gate)
    queued = svc.echo(1)
    gate.wait_started()
    svc.cancel()
    with pytest.raises(CancelledError):
        running.result(TIMEOUT)
    assert svc.join(TIMEOUT)
    assert queued.cancelled()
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


def test_forgiving_still_crashes_on_base_exception(make: MakeType, thread_exceptions):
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
    assert svc.join(TIMEOUT)
    assert queued.cancelled()
    assert svc.status.state is State.FAILED
    assert [args.exc_value for args in thread_exceptions] == [error]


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
    gate.release.set()  # stop() doesn't interrupt checkpoint(), only cancel() does
    assert first.result(TIMEOUT) == "held"
    assert svc.join(TIMEOUT)
    assert all(f.cancelled() for f in rest)
    assert svc.status.completed == 1


def test_submit_after_stop_raises_shutdown(make: MakeType):
    svc = make()
    svc.stop()
    assert not svc.status.accepting
    with pytest.raises(queue.ShutDown):
        svc.echo(1)
    assert svc.join(TIMEOUT)
    with pytest.raises(queue.ShutDown):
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
            except queue.ShutDown as e:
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
    """Rough edge: ShutDown is an Exception, so a task whose follow-up is
    refused counts as a failure and its future holds ShutDown."""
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
    assert isinstance(future.exception(TIMEOUT), queue.ShutDown)
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.STOPPED
    assert isinstance(svc.status.error, queue.ShutDown)
    assert svc.status.lifetime_failures == 1


def test_context_manager_drains_on_normal_exit():
    with Recorder() as svc:
        futures = [svc.echo(i) for i in range(10)]
    assert [f.result(0) for f in futures] == list(range(10))
    assert svc.status.state is State.STOPPED
    assert not svc._worker.is_alive() and not svc._notifier.is_alive()


def test_context_manager_cancels_when_block_raises():
    gate = Gate()
    # Collected in a list: pytest.raises may swallow the error, so names bound
    # inside the block are "possibly unbound" after it.
    futures: list[Future] = []
    with pytest.raises(KeyError), Recorder() as svc:
        futures += [svc.hold(gate), svc.echo(1)]
        gate.wait_started()
        raise KeyError("boom")
    running, queued = futures
    with pytest.raises(CancelledError):
        running.result(0)
    assert queued.cancelled()
    assert svc.status.state is State.STOPPED


def test_join_timeout_returns_false_while_task_runs(make: MakeType):
    svc = make()
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    svc.stop()
    start = time.monotonic()
    assert svc.join(0.05) is False
    assert time.monotonic() - start < TIMEOUT / 2  # not until the task is done
    gate.release.set()
    assert svc.join(TIMEOUT) is True


def test_join_before_stop_times_out(make: MakeType):
    svc = make()
    assert svc.join(0.05) is False


def test_join_timeout_is_shared_between_both_threads(
    make: MakeType, monkeypatch: pytest.MonkeyPatch
):
    """The notifier gets what the worker left of the timeout, not all of it."""
    release = threading.Event()
    svc = make(status_hook=lambda s: release.wait(TIMEOUT) if s.is_finished else None)
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    svc.stop()
    real_worker_join, real_notifier_join = svc._worker.join, svc._notifier.join
    notifier_timeouts: list[float | None] = []

    def worker_join(timeout=None):
        # Only now has the clock for join() started, so the worker is waited
        # for at least 0.1s, however slow the machine is.
        threading.Timer(0.1, gate.release.set).start()
        return real_worker_join(timeout)

    def notifier_join(timeout=None):
        notifier_timeouts.append(timeout)
        return real_notifier_join(timeout)

    monkeypatch.setattr(svc._worker, "join", worker_join)
    monkeypatch.setattr(svc._notifier, "join", notifier_join)
    assert svc.join(0.3) is False  # the notifier is held by status_hook
    [left] = notifier_timeouts
    assert left is not None
    assert left < 0.3 - 0.05  # not another whole 0.3
    release.set()
    monkeypatch.undo()
    assert svc.join(TIMEOUT)


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


def test_cancel_interrupts_sleep_promptly(make: MakeType):
    svc = make()
    started = threading.Event()

    def task():
        started.set()
        svc.sleep(60)

    future = svc.call(task)
    assert started.wait(TIMEOUT)
    start = time.monotonic()
    svc.cancel()
    with pytest.raises(CancelledError):
        future.result(TIMEOUT)
    assert time.monotonic() - start < TIMEOUT / 2  # not the 60s
    assert svc.join(TIMEOUT)


def test_cancel_cancels_the_running_and_queued_futures(make: MakeType):
    svc = make()
    gate = Gate()
    running = svc.hold(gate)
    queued = svc.echo(1)
    gate.wait_started()
    svc.cancel()
    assert svc.join(TIMEOUT)
    assert running.cancelled()
    assert queued.cancelled()


def test_sleep_returns_normally_without_cancel(make: MakeType):
    svc = make()
    start = time.monotonic()
    svc.call(svc.sleep, 0.05).result(TIMEOUT)
    assert time.monotonic() - start >= 0.05 - SLACK


def test_task_that_swallows_cancellation_completes(make: MakeType):
    svc = make()
    gate = Gate()

    def task():
        try:
            gate.started.set()
            svc.sleep(60)
        except ServiceCancelledException:
            return "cleaned up"

    future = svc.call(task)
    queued = svc.echo(1)
    gate.wait_started()
    svc.cancel()
    assert future.result(TIMEOUT) == "cleaned up"
    assert svc.join(TIMEOUT)
    assert queued.cancelled()


def test_task_that_reraises_cancellation_after_cleanup(make: MakeType):
    svc = make()
    gate = Gate()
    cleaned = []

    def task():
        try:
            gate.started.set()
            svc.sleep(60)
        except ServiceCancelledException:
            cleaned.append(True)
            raise

    future = svc.call(task)
    gate.wait_started()
    svc.cancel()
    with pytest.raises(CancelledError):
        future.result(TIMEOUT)
    assert cleaned == [True]


def test_task_that_turns_cancellation_into_an_error_is_not_retried(make: MakeType):
    svc = make(backoff=0, max_failures=5)
    gate = Gate()
    calls = []

    def task():
        calls.append(1)
        try:
            gate.started.set()
            svc.sleep(60)
        except ServiceCancelledException:
            raise ValueError("converted") from None

    future = svc.call(task)
    gate.wait_started()
    svc.cancel()
    with pytest.raises(ValueError, match="converted"):
        future.result(TIMEOUT)
    assert svc.join(TIMEOUT)
    assert calls == [1]
    assert svc.status.state is State.STOPPED


def test_raising_cancelled_exception_cancels_the_whole_service(make: MakeType):
    """Rough edge: a task that raises CancelledException itself, without
    cancel() being called, cancels the service."""
    svc = make()
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()

    def task():
        raise ServiceCancelledException

    future = svc.call(task)
    queued = svc.echo(1)
    gate.release.set()
    with pytest.raises(CancelledError):
        future.result(TIMEOUT)
    assert svc.join(TIMEOUT)
    assert queued.cancelled()
    assert svc.status.stopping
    with pytest.raises(queue.ShutDown):
        svc.echo(2)


def test_cancel_during_setup_still_tears_down(make: MakeType):
    started = threading.Event()
    holder = {}

    def setup_hook():
        started.set()
        holder["svc"].sleep(60)

    svc = make(setup_hook=setup_hook)
    holder["svc"] = svc
    future = svc.echo(1)
    assert started.wait(TIMEOUT)
    svc.cancel()
    with pytest.raises(CancelledError):
        future.result(TIMEOUT)
    assert svc.join(TIMEOUT)
    assert svc.events == ["setup", "teardown"]


@pytest.mark.parametrize("cancelled", [False, True])
def test_checkpoint_and_sleep_refuse_other_threads(make: MakeType, cancelled):
    svc = make()
    if cancelled:
        svc.cancel()
    for call in (svc.checkpoint, lambda: svc.sleep(60)):
        with pytest.raises(RuntimeError, match="@background task"):
            call()


def test_checkpoint_and_sleep_refuse_on_status(make: MakeType, caplog):
    errors = []

    class Sleeper(Recorder):
        def on_status(self, status):
            super().on_status(status)
            try:
                self.checkpoint()
            except RuntimeError as e:
                errors.append(e)

    finish(make(Sleeper))
    assert errors and all("@background task" in str(e) for e in errors)


def test_checkpoint_works_in_setup(make: MakeType):
    svc = make(setup_hook=lambda: svc.checkpoint())
    assert svc.warm_up().result(TIMEOUT) is None


def test_sleep_in_teardown_raises_runtime_error_which_is_logged(make: MakeType, caplog):
    holder = {}
    errors = []

    def teardown_hook():
        try:
            holder["svc"].sleep(0)
        except RuntimeError as e:
            errors.append(e)
            raise

    svc = make(teardown_hook=teardown_hook)
    holder["svc"] = svc
    svc.warm_up().result(TIMEOUT)
    with caplog.at_level(logging.ERROR, logger=service_module.__name__):
        finish(svc)
    assert len(errors) == 1 and "teardown" in str(errors[0])
    assert any(r.getMessage() == "teardown failed" for r in caplog.records)
    assert svc.status.state is State.STOPPED


def test_cancel_with_no_work_stops_cleanly(make: MakeType):
    svc = make()
    svc.cancel()
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.STOPPED
    assert svc.events == []


# ---------------------------------------------------------------------------
# on_status
# ---------------------------------------------------------------------------


def test_initial_status_is_delivered_first(make: MakeType):
    svc = make(max_failures=7)
    final = finish(svc)
    assert svc.statuses[0] == Status(max_failures=7)
    check_history(svc.statuses, final)


def test_on_status_runs_on_its_own_thread(make: MakeType):
    svc = make()
    svc.echo(1).result(TIMEOUT)
    finish(svc)
    assert svc.status_threads == {svc._notifier}


def test_slow_on_status_does_not_block_worker(make: MakeType):
    release = threading.Event()
    svc = make(status_hook=lambda s: release.wait(TIMEOUT))
    futures = [svc.echo(i) for i in range(20)]
    assert [f.result(TIMEOUT) for f in futures] == list(range(20))
    assert svc.status.completed == 20
    assert len(svc.statuses) <= 1  # still stuck on the first delivery
    release.set()
    final = finish(svc)
    check_history(svc.statuses, final)


def test_join_waits_for_status_backlog(make: MakeType):
    release = threading.Event()
    svc = make(status_hook=lambda s: release.wait(TIMEOUT))
    svc.stop()
    wait_until(lambda: not svc._worker.is_alive(), message="worker exit")
    assert svc.join(0.05) is False  # worker is done but statuses are not
    release.set()
    assert svc.join(TIMEOUT)
    assert svc.statuses[-1] is svc.status


def test_on_status_exceptions_are_logged_and_delivery_continues(make: MakeType, caplog):
    def status_hook(status):
        raise ValueError("bad callback")

    with caplog.at_level(logging.ERROR, logger=service_module.__name__):
        svc = make(status_hook=status_hook)
        svc.echo(1).result(TIMEOUT)
        final = finish(svc)
    check_history(svc.statuses, final)
    failures = [r for r in caplog.records if r.getMessage() == "on_status failed"]
    assert len(failures) == len(svc.statuses)


def test_on_status_base_exceptions_are_swallowed_too(make: MakeType, caplog):
    """Rough edge: even KeyboardInterrupt or SystemExit raised in on_status
    is logged and ignored, so delivery survives."""

    def status_hook(status):
        raise KeyboardInterrupt

    with caplog.at_level(logging.ERROR, logger=service_module.__name__):
        svc = make(status_hook=status_hook)
        final = finish(svc)
    check_history(svc.statuses, final)


def test_join_from_on_status_raises_and_is_only_logged(make: MakeType, caplog):
    errors = []
    holder = {}

    def status_hook(status):
        if status.is_finished:
            try:
                holder["svc"].join()
            except RuntimeError as e:
                errors.append(e)
                raise

    with caplog.at_level(logging.ERROR, logger=service_module.__name__):
        svc = make(status_hook=status_hook)
        holder["svc"] = svc
        finish(svc)
    assert len(errors) == 1
    assert "would deadlock" in str(errors[0])
    assert "instead, or" in str(errors[0])
    assert any(r.getMessage() == "on_status failed" for r in caplog.records)


def test_stop_from_on_status(make: MakeType):
    holder = {}

    def status_hook(status):
        if status.completed >= 1:
            holder["svc"].stop()

    svc = make(status_hook=status_hook)
    holder["svc"] = svc
    svc.echo(1).result(TIMEOUT)
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.STOPPED


def test_on_status_can_queue_tasks(make: MakeType):
    queued = []

    class Queuer(Recorder):
        def on_status(self, status):
            super().on_status(status)
            if status.state is State.IDLE and not queued and status.accepting:
                queued.append(self.echo("from on_status"))

    make(Queuer)
    wait_until(lambda: bool(queued), message="task queued by on_status")
    assert queued[0].result(TIMEOUT) == "from on_status"


def test_on_status_after_stop_cannot_queue_and_is_logged(make: MakeType, caplog):
    holder = {}
    errors = []

    def status_hook(status):
        if status.stopping:
            try:
                holder["svc"].echo(1)
            except queue.ShutDown as e:
                errors.append(e)

    svc = make(status_hook=status_hook)
    holder["svc"] = svc
    finish(svc)
    assert errors


# ---------------------------------------------------------------------------
# Worker crashes (BaseException that is not an Exception)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_type", [Boom, KeyboardInterrupt, SystemExit, GeneratorExit]
)
def test_base_exception_in_task_crashes_worker(
    make: MakeType, thread_exceptions, exc_type: type[BaseException]
):
    svc = make()
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    error = exc_type()

    def task():
        raise error

    crashing = svc.call(task)
    queued = [svc.echo(i) for i in range(3)]
    gate.release.set()
    assert crashing.exception(TIMEOUT) is error
    assert svc.join(TIMEOUT)
    assert all(f.cancelled() for f in queued)
    status = svc.status
    assert status.state is State.FAILED
    assert status.error is error
    assert svc.events == ["setup", "teardown"]
    # Rough edge: the exception escapes the worker thread. For SystemExit the
    # default excepthook says nothing, so a sys.exit() in a task quietly
    # kills the service, not the program.
    assert [args.exc_value for args in thread_exceptions] == [error]
    assert [args.thread for args in thread_exceptions] == [svc._worker]
    with pytest.raises(queue.ShutDown):
        svc.echo(1)
    check_history(svc.statuses, status)


def test_base_exception_in_setup_crashes_worker(make: MakeType, thread_exceptions):
    error = Boom()

    def setup_hook():
        raise error

    svc = make(setup_hook=setup_hook)
    future = svc.echo(1)
    assert future.exception(TIMEOUT) is error
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.FAILED
    assert svc.events == ["setup", "teardown"]
    assert len(thread_exceptions) == 1


def test_crash_while_draining_cancels_follow_ups(make: MakeType, thread_exceptions):
    svc = make()
    gate = Gate()
    follow_ups = []

    def task():
        follow_ups.append(svc.echo("follow-up"))
        raise Boom

    svc.hold(gate)
    gate.wait_started()
    crashing = svc.call(task)
    svc.stop()
    gate.release.set()
    assert isinstance(crashing.exception(TIMEOUT), Boom)
    assert svc.join(TIMEOUT)
    assert len(follow_ups) == 1 and follow_ups[0].cancelled()
    assert svc.status.state is State.FAILED


def test_base_exception_in_teardown_during_retry_fails_service(
    make: MakeType, thread_exceptions
):
    error = Boom()

    def teardown_hook():
        raise error

    svc = make(backoff=0, teardown_hook=teardown_hook)
    future = svc.call(Flaky(1))
    # Rough edge: the future gets teardown's exception, not the task's.
    assert future.exception(TIMEOUT) is error
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.FAILED
    assert svc.status.error is error


def test_crash_during_backoff_never_reports_backoff_without_retry_at(
    make: MakeType, thread_exceptions
):
    def teardown_hook():
        raise Boom

    svc = make(backoff=0, teardown_hook=teardown_hook)
    svc.call(Flaky(1))
    assert svc.join(TIMEOUT)
    assert not [
        s for s in svc.statuses if s.state is State.BACKOFF and s.retry_at is None
    ]


def test_base_exception_in_done_callback_crashes_with_that_error(
    make: MakeType, thread_exceptions
):
    """Done-callbacks run on the worker inside set_result(), and
    concurrent.futures only catches Exception from them. The crash must
    report the callback's error, not an InvalidStateError from trying to
    set an exception on the already-finished future."""
    svc = make()
    gate = Gate()
    future = svc.hold(gate)
    queued = svc.echo(1)
    error = Boom()

    def callback(f):
        raise error

    future.add_done_callback(callback)
    gate.release.set()
    assert future.result(TIMEOUT) == "held"  # the result stands
    assert svc.join(TIMEOUT)
    assert queued.cancelled()
    assert svc.status.state is State.FAILED
    assert svc.status.error is error
    assert [a.exc_value for a in thread_exceptions] == [error]


def test_join_in_done_callback_fails_the_service_cleanly(
    make: MakeType, thread_exceptions, caplog
):
    svc = make()
    gate = Gate()
    future = svc.hold(gate)
    future.add_done_callback(lambda f: svc.join())
    with caplog.at_level(logging.ERROR, logger=service_module.__name__):
        gate.release.set()
        assert future.result(TIMEOUT) == "held"
        assert svc.join(TIMEOUT)
    assert svc.status.state is State.FAILED
    assert_join_error(svc.status.error)
    assert [a.exc_value for a in thread_exceptions] == [svc.status.error]
    assert any(
        r.exc_info and r.exc_info[1] is svc.status.error for r in caplog.records
    ), "the unwrapped error should be logged"


def test_exception_in_done_callback_is_logged_and_ignored(make: MakeType, caplog):
    """concurrent.futures logs an Exception from a callback and carries on."""
    svc = make()
    future = svc.echo(1)

    def callback(f):
        raise ValueError("callback broke")

    with caplog.at_level(logging.ERROR, logger="concurrent.futures"):
        future.add_done_callback(callback)  # may run here or on the worker
        assert future.result(TIMEOUT) == 1
        assert svc.echo(2).result(TIMEOUT) == 2
    assert svc.status.state in (State.IDLE, State.WORKING)
    assert any("callback" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("exc_type", [MemoryError, RecursionError])
def test_resource_errors_are_retried_like_any_exception(
    make: MakeType, exc_type: type[Exception]
):
    """Rough edge: they're Exception subclasses, so they're retried."""
    svc = make(backoff=0, max_failures=2)
    flaky = Flaky(1, exc_type=exc_type)
    assert svc.call(flaky).result(TIMEOUT) == "ok"
    assert flaky.calls == 2


def test_cancelled_exception_raised_by_final_teardown_fails_service(
    make: MakeType, thread_exceptions
):
    """Rough edge: sleep() is refused in teardown, but raising the exception
    directly is not, and at shutdown it is just another crash."""

    def teardown_hook():
        raise ServiceCancelledException

    svc = make(teardown_hook=teardown_hook)
    svc.warm_up().result(TIMEOUT)
    finish(svc)
    assert svc.status.state is State.FAILED
    assert isinstance(svc.status.error, ServiceCancelledException)
    assert len(thread_exceptions) == 1


# ---------------------------------------------------------------------------
# REQUEUE
# ---------------------------------------------------------------------------


def test_requeue_until_done(make: MakeType):
    svc = make(interval=0.01)
    replies = iter([REQUEUE, REQUEUE, "done"])
    assert svc.call(lambda: next(replies)).result(TIMEOUT) == "done"
    assert svc.events == ["setup"]  # not a failure, so nothing is torn down
    assert svc.status.completed == 1  # only the turn that returned counts
    assert svc.status.lifetime_failures == 0


def test_requeue_status_sequence(make: MakeType):
    svc = make(interval=0.2)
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
    svc = make(backoff=0, max_failures=2, interval=0.01)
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
    svc = make(backoff=0, interval=60)
    flaky = Flaky(1, result=REQUEUE)
    svc.call(flaky)
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    status = svc.status
    assert status.error is None
    assert (status.completed, status.consecutive_failures) == (0, 0)
    assert status.lifetime_failures == 1


def test_new_tasks_do_not_bring_a_requeued_task_forward(make: MakeType):
    svc = make(interval=60)
    calls = []
    requeued = svc.call(lambda: calls.append(1) or REQUEUE)
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    for i in range(3):
        assert svc.echo(i).result(TIMEOUT) == i
    assert len(calls) == 1
    assert not requeued.done()


def test_scheduled_round_runs_requeued_tasks_before_new_ones(make: MakeType):
    svc = make(interval=0.5)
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
    time.sleep(0.6)  # the scheduled round is now overdue
    gate.release.set()
    first.result(TIMEOUT)
    new.result(TIMEOUT)
    assert order == ["requeued", "requeued", "new"]


@pytest.mark.parametrize("interval", [60, threading.TIMEOUT_MAX])
@pytest.mark.parametrize("reply", ["done", REQUEUE], ids=["done", "requeue"])
def test_drain_gives_requeued_tasks_one_last_turn_at_once(
    make: MakeType, interval: float, reply
):
    svc = make(interval=interval)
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
    svc = make(interval=60)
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
    svc = make(interval=60)
    calls = []
    future = svc.call(lambda: calls.append(1) or REQUEUE)
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    svc.stop(drain=False) if how == "stop_no_drain" else svc.cancel()
    assert svc.join(TIMEOUT)
    assert future.cancelled()
    assert len(calls) == 1


def test_caller_can_cancel_a_requeued_task(make: MakeType):
    svc = make(interval=0.5)
    calls = []
    future = svc.call(lambda: calls.append(1) or REQUEUE)
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    assert future.cancel()
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    assert len(calls) == 1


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
    svc = make(interval=0.01)
    calls = []
    future = svc.call(lambda: calls.append(1) or CANCEL)
    assert concurrent.futures.wait([future], TIMEOUT).done
    wait_until(lambda: svc.status.state is State.IDLE, message="nothing left to do")
    time.sleep(0.1)  # several scheduled rounds
    assert calls == [1]
    assert svc.status.state is State.IDLE


def test_cancel_directive_status_sequence(make: MakeType):
    svc = make(interval=0.01)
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
    svc = make(interval=0.01)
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
    svc = make(interval=60)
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
    make: MakeType, thread_exceptions
):
    """The callback's error is what the crash reports. Unlike after a result, the
    tasks still queued get that error instead of being cancelled, as when a
    refused REQUEUE is cancelled: the job is already off the queue."""
    svc = make()
    gate = Gate()
    error = Boom()

    def callback(f):
        raise error

    future = svc.call(lambda: gate.release.wait(TIMEOUT) and CANCEL)
    queued = svc.echo(1)
    future.add_done_callback(callback)
    gate.release.set()
    assert svc.join(TIMEOUT)
    assert future.cancelled()
    assert queued.exception(TIMEOUT) is error
    assert svc.status.state is State.FAILED
    assert svc.status.error is error
    assert [a.exc_value for a in thread_exceptions] == [error]


# ---------------------------------------------------------------------------
# Unrecoverable
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("behavior", list(FailureBehavior))
def test_unrecoverable_in_a_task_is_not_retried(
    make: MakeType, behavior: FailureBehavior
):
    svc = make(backoff=0, max_failures=5, failure_behavior=behavior)
    calls = []
    error = ValueError("fatal")

    def task():
        calls.append(1)
        raise Unrecoverable(error)

    assert svc.call(task).exception(TIMEOUT) is error
    assert calls == [1]
    assert svc.status.lifetime_failures == 1
    assert error.__cause__ is None
    assert svc.events[:2] == ["setup", "teardown"]  # failures still tear down


def test_unrecoverable_gives_up_on_everything_when_strict(make: MakeType):
    svc = make(backoff=0, max_failures=5, failure_behavior=FailureBehavior.STRICT)
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    error = ValueError("fatal")

    def task():
        raise Unrecoverable(error)

    failing = svc.call(task)
    queued = svc.echo("never")
    gate.release.set()
    assert failing.exception(TIMEOUT) is error
    assert svc.join(TIMEOUT)
    assert queued.cancelled()
    assert svc.status.state is State.FAILED
    assert svc.status.error is error
    with pytest.raises(queue.ShutDown):
        svc.echo(1)


def test_unrecoverable_fails_only_that_task_when_forgiving(make: MakeType):
    svc = make(backoff=0, max_failures=5, failure_behavior=FailureBehavior.FORGIVING)
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    error = ValueError("fatal")

    def task():
        raise Unrecoverable(error)

    failing = svc.call(task)
    queued = svc.echo("next")
    gate.release.set()
    assert failing.exception(TIMEOUT) is error
    assert queued.result(TIMEOUT) == "next"
    assert svc.status.accepting
    final = finish(svc)
    assert final.state is State.STOPPED
    assert (final.completed, final.lifetime_failures) == (2, 1)
    check_history(svc.statuses, final)


def test_unrecoverable_counts_the_failures_before_it(make: MakeType):
    svc = make(backoff=0, max_failures=5, failure_behavior=FailureBehavior.FORGIVING)
    error = ValueError("fatal")
    calls = []

    def task():
        calls.append(1)
        if len(calls) < 3:
            raise KeyError(len(calls))
        raise Unrecoverable(error)

    assert svc.call(task).exception(TIMEOUT) is error
    assert len(calls) == 3
    assert svc.status.lifetime_failures == 3


def test_unrecoverable_is_not_swallowed_by_except_exception(make: MakeType):
    svc = make(backoff=0, failure_behavior=FailureBehavior.FORGIVING)
    error = ValueError("fatal")

    def task():
        try:
            raise Unrecoverable(error)
        except Exception:  # noqa: BLE001
            return "swallowed"

    assert svc.call(task).exception(TIMEOUT) is error


def unrecoverable_error(svc: Recorder, task: Callable[[], object]) -> BaseException:
    """Run `task`, which must raise Unrecoverable, and return what the future got."""
    error = svc.call(task).exception(TIMEOUT)
    assert error is not None
    return error


def test_unrecoverable_keeps_the_explicit_cause(make: MakeType):
    """``raise Unrecoverable(error) from cause`` chains as if `error` was raised."""
    svc = make(failure_behavior=FailureBehavior.FORGIVING)
    cause = KeyError("low-level")

    def task():
        raise Unrecoverable(ValueError("bad id")) from cause

    error = unrecoverable_error(svc, task)
    assert type(error) is ValueError
    assert error.__cause__ is cause
    assert error.__suppress_context__


def test_unrecoverable_from_none_suppresses_the_context(make: MakeType):
    svc = make(failure_behavior=FailureBehavior.FORGIVING)

    def task():
        try:
            raise KeyError("low-level")
        except KeyError:
            raise Unrecoverable(ValueError("bad id")) from None

    error = unrecoverable_error(svc, task)
    assert error.__cause__ is None
    assert error.__suppress_context__


def test_unrecoverable_keeps_the_implicit_context(make: MakeType):
    svc = make(failure_behavior=FailureBehavior.FORGIVING)
    handled = KeyError("low-level")

    def task():
        try:
            raise handled
        except KeyError:
            raise Unrecoverable(ValueError("bad id"))

    error = unrecoverable_error(svc, task)
    assert error.__context__ is handled
    assert error.__cause__ is None
    assert not error.__suppress_context__


def test_unrecoverable_has_a_traceback_to_the_raise(make: MakeType, caplog):
    """The error was never raised itself, so the traceback comes from the wrapper."""
    svc = make(failure_behavior=FailureBehavior.FORGIVING)

    def task_that_raises():
        raise Unrecoverable(ValueError("bad id"))

    with caplog.at_level(logging.ERROR, logger=service_module.__name__):
        error = unrecoverable_error(svc, task_that_raises)
    frames = [f.name for f in traceback.extract_tb(error.__traceback__)]
    assert frames[-1] == "task_that_raises"
    logged = [r.exc_info for r in caplog.records if r.exc_info]
    assert [info[1] for info in logged] == [error]
    assert logged[0][2] is error.__traceback__, "the log must show the traceback"


@pytest.mark.parametrize("chained", [False, True], ids=["plain", "from_itself"])
def test_unrecoverable_around_an_error_that_was_already_raised(
    make: MakeType, chained: bool
):
    """The usual way to mark a caught error as fatal. It must not end up as its
    own cause or context, and it keeps the traceback of where it was raised."""
    svc = make(failure_behavior=FailureBehavior.FORGIVING)

    def raises_low_level():
        raise KeyError("already raised")

    def task():
        try:
            raises_low_level()
        except KeyError as e:
            if chained:
                raise Unrecoverable(e) from e
            raise Unrecoverable(e)

    error = unrecoverable_error(svc, task)
    assert type(error) is KeyError
    assert error.__cause__ is not error
    assert error.__context__ is not error
    frames = [f.name for f in traceback.extract_tb(error.__traceback__)]
    assert frames[-2:] == ["task", "raises_low_level"]


def test_unrecoverable_does_not_overwrite_the_errors_own_chain(make: MakeType):
    svc = make(failure_behavior=FailureBehavior.FORGIVING)

    def task():
        try:
            try:
                raise KeyError("first")
            except KeyError as first:
                raise ValueError("inner") from first
        except ValueError as inner:
            try:
                raise OSError("unrelated")
            except OSError:
                raise Unrecoverable(inner)

    error = unrecoverable_error(svc, task)
    assert type(error) is ValueError
    assert type(error.__cause__) is KeyError
    assert type(error.__context__) is KeyError


def test_unrecoverable_never_reaches_the_outside(make: MakeType, caplog):
    """Futures, statuses and the log all get the wrapped error."""
    svc = make(backoff=0, failure_behavior=FailureBehavior.FORGIVING)
    error = ValueError("fatal")

    def task():
        raise Unrecoverable(error)

    with caplog.at_level(logging.ERROR, logger=service_module.__name__):
        future = svc.call(task)
        assert future.exception(TIMEOUT) is error
        final = finish(svc)
    assert type(future.exception(0)) is ValueError
    assert final.error is error
    for status in svc.statuses:
        assert not isinstance(status.error, Unrecoverable)
    for record in caplog.records:
        if record.exc_info:
            assert not isinstance(record.exc_info[1], Unrecoverable)
    assert any(r.exc_info and r.exc_info[1] is error for r in caplog.records)


def test_unrecoverable_status_sequence(make: MakeType):
    svc = make(backoff=0, failure_behavior=FailureBehavior.FORGIVING)
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")

    def task():
        raise Unrecoverable(ValueError("fatal"))

    svc.call(task).exception(TIMEOUT)
    wait_until(lambda: svc.status.state is State.IDLE, message="idle")
    final = finish(svc)
    check_history(svc.statuses, final)
    assert [brief(s) for s in svc.statuses] == [
        ("pending", False, 0, 0, 0, None, False),
        ("idle", False, 0, 0, 0, None, False),
        ("working", False, 0, 0, 0, None, False),
        # No backoff: the first failure is the last attempt.
        ("working", False, 0, 1, 1, "ValueError", False),
        ("idle", False, 0, 1, 1, "ValueError", False),
        ("idle", True, 0, 1, 1, "ValueError", False),
        ("stopped", True, 0, 1, 1, "ValueError", False),
    ]


def test_join_raises_unrecoverable_around_a_runtime_error_on_the_worker(
    make: MakeType,
):
    """This is the public contract: join() reports its misuse as a wrapper."""
    svc = make()

    def task():
        try:
            svc.join()
        except Unrecoverable as fatal:
            return fatal.error
        return None

    error = svc.call(task).result(TIMEOUT)
    assert_join_error(error)


@pytest.mark.parametrize("where", ["setup", "poll", "teardown"])
def test_unrecoverable_in_a_hook_fails_the_service(
    make: MakeType, thread_exceptions, where: str
):
    """Like join() on the worker: no retry, queued tasks are cancelled, and the
    wrapped error escapes the thread."""
    error = OSError(f"fatal in {where}")
    entered, release = threading.Event(), threading.Event()

    def fatal():
        entered.set()
        assert release.wait(TIMEOUT)
        raise Unrecoverable(error)

    # Flaky(1) fails once, so that teardown runs after it.
    svc = make(Poller, backoff=0, max_failures=3, **{f"{where}_hook": fatal})
    future = svc.call(Flaky(1))
    assert entered.wait(TIMEOUT)
    queued = svc.echo(1)  # too late for the first round
    release.set()
    assert future.exception(TIMEOUT) is error
    assert svc.join(TIMEOUT)
    assert queued.cancelled()
    status = svc.status
    assert status.state is State.FAILED
    assert status.error is error
    assert error.__cause__ is None
    assert status.lifetime_failures == (1 if where == "teardown" else 0)  # no retry
    assert [a.exc_value for a in thread_exceptions] == [error]
    check_history(svc.statuses, status)


def test_unrecoverable_in_a_done_callback_fails_the_service(
    make: MakeType, thread_exceptions
):
    svc = make()
    gate = Gate()
    error = OSError("fatal in callback")
    future = svc.hold(gate)
    queued = svc.echo(1)

    def callback(f):
        raise Unrecoverable(error)

    future.add_done_callback(callback)
    gate.release.set()
    assert future.result(TIMEOUT) == "held"  # the result stands
    assert svc.join(TIMEOUT)
    assert queued.cancelled()
    assert svc.status.state is State.FAILED
    assert svc.status.error is error
    assert [a.exc_value for a in thread_exceptions] == [error]


def test_unrecoverable_in_final_teardown_fails_the_service(
    make: MakeType, thread_exceptions
):
    error = OSError("fatal in teardown")

    def teardown_hook():
        raise Unrecoverable(error)

    svc = make(teardown_hook=teardown_hook)
    svc.warm_up().result(TIMEOUT)
    finish(svc)
    assert svc.status.state is State.FAILED
    assert svc.status.error is error
    assert [a.exc_value for a in thread_exceptions] == [error]


# ---------------------------------------------------------------------------
# Interval
# ---------------------------------------------------------------------------


def run_turns(svc: Recorder, duration: float, turns: int = 3) -> list[float]:
    """Run a task that takes `duration` `turns` times, and return its start times."""
    starts = []

    def task():
        starts.append(time.monotonic())
        time.sleep(duration)
        return REQUEUE if len(starts) < turns else "done"

    assert svc.call(task).result(TIMEOUT) == "done"
    return starts


def span_of_gaps(starts: list[float], at_least: float) -> float:
    """Return the time from the first start to the last, after checking that no
    gap between starts is shorter than `at_least`."""
    gaps = [b - a for a, b in itertools.pairwise(starts)]
    assert min(gaps) >= at_least - SLACK
    return starts[-1] - starts[0]


def test_interval_is_measured_from_round_start(make: MakeType):
    """The time the tasks take is not added to the schedule."""
    interval, duration, turns = 0.4, 0.3, 3

    def measure() -> float:
        starts = run_turns(make(interval=interval), duration, turns)
        return span_of_gaps(starts, at_least=interval)

    # Measured from the end of each round, a gap would be interval + duration.
    gaps = turns - 1
    fast_enough(measure, limit=gaps * (interval + duration / 2))


def test_overrunning_round_is_followed_at_once(make: MakeType):
    interval, duration, turns = 0.3, 0.5, 3

    def measure() -> float:
        starts = run_turns(make(interval=interval), duration, turns)
        return span_of_gaps(starts, at_least=duration)

    # Waiting out another interval after the round, a gap would be longer by it.
    gaps = turns - 1
    fast_enough(measure, limit=gaps * (duration + interval / 2))


def test_zero_interval_does_not_starve_new_tasks(make: MakeType):
    svc = make(interval=0)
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
        "poll"
    }
    params = inspect.signature(PollingService.__init__).parameters
    base = inspect.signature(Service.__init__).parameters
    assert list(params) == list(base)
    assert params["interval"].default == 5.0
    assert params["daemon"].default is False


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


def test_tasks_in_a_round_share_one_poll(make: MakeType):
    svc = make(Poller, interval=0.05)
    gate = Gate()
    svc.hold(gate)
    gate.wait_started()
    futures = [svc.echo(i) for i in range(3)]
    gate.release.set()
    assert [f.result(TIMEOUT) for f in futures] == [0, 1, 2]
    assert svc.events == ["setup", "poll", "poll"]


def test_new_task_waits_for_a_fresh_poll(make: MakeType):
    polled = []
    svc = make(Poller, interval=0.3, poll_hook=lambda: polled.append(time.monotonic()))
    svc.echo(1).result(TIMEOUT)
    queued_at = time.monotonic()
    seen = svc.call(lambda: polled[-1]).result(TIMEOUT)
    assert seen >= queued_at
    assert polled[1] - polled[0] >= 0.3 - SLACK


def test_task_after_the_deadline_is_polled_for_at_once(make: MakeType):
    interval = 0.05
    svc = make(Poller, interval=interval)
    svc.echo(1).result(TIMEOUT)
    time.sleep(2 * interval)  # the next round is now overdue
    svc.echo(2).result(TIMEOUT)
    finish(svc)
    # Waiting for a round that is already due would show as WAITING.
    assert State.WAITING not in [s.state for s in svc.statuses]
    assert svc.events == ["setup", "poll", "poll", "teardown"]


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
    assert svc.events == ["setup", "poll", "teardown", "setup", "poll"]
    assert svc.status.lifetime_failures == 1


def test_poll_failing_every_time_gives_up(make: MakeType):
    poll = Flaky(10)
    svc = make(Poller, backoff=0, max_failures=2, poll_hook=poll)
    assert svc.echo(1).exception(TIMEOUT) is poll.errors[-1]
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.FAILED
    assert poll.calls == 2


def test_forgiving_polls_again_after_giving_up_on_a_round(make: MakeType):
    poll = Flaky(2)
    svc = make(
        Poller,
        backoff=0,
        max_failures=2,
        interval=0.01,
        failure_behavior=FailureBehavior.FORGIVING,
        poll_hook=poll,
    )
    assert svc.echo(1).exception(TIMEOUT) is poll.errors[-1]
    assert svc.echo(2).result(TIMEOUT) == 2
    assert poll.calls == 3


def test_task_failure_polls_again_without_waiting(make: MakeType):
    svc = make(Poller, backoff=0, interval=60)
    assert svc.call(Flaky(1)).result(TIMEOUT) == "ok"
    assert svc.events == ["setup", "poll", "teardown", "setup", "poll"]


@pytest.mark.parametrize("drain", [True, False])
def test_stopping_between_polls(make: MakeType, drain: bool):
    """Draining polls once more without waiting. Aborting does not poll."""
    svc = make(Poller, interval=60)
    svc.echo(1).result(TIMEOUT)
    waiting = svc.echo(2)
    wait_until(lambda: svc.status.state is State.WAITING, message="waiting")
    finish(svc, drain=drain)
    if drain:
        assert waiting.result(0) == 2
    else:
        assert waiting.cancelled()
    assert svc.events.count("poll") == (2 if drain else 1)


def test_cancel_interrupts_poll(make: MakeType):
    started_polling = threading.Event()

    def poll_hook():
        started_polling.set()
        svc.sleep(60)

    svc = make(Poller, poll_hook=poll_hook)
    future = svc.echo(1)
    assert started_polling.wait(TIMEOUT)
    svc.cancel()
    assert svc.join(TIMEOUT)
    assert future.cancelled()
    assert svc.events == ["setup", "poll", "teardown"]


def test_join_in_poll_fails_the_service(make: MakeType, thread_exceptions):
    svc = make(Poller, poll_hook=lambda: svc.join())
    error = svc.echo(1).exception(TIMEOUT)
    assert_join_error(error)
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.FAILED
    assert [a.exc_value for a in thread_exceptions] == [error]


# ---------------------------------------------------------------------------
# Rough edges: deadlocks, futures, arguments, introspection
# ---------------------------------------------------------------------------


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
def test_join_on_the_worker_fails_the_service(
    make: MakeType, thread_exceptions, where: str
):
    """join() on the worker would deadlock. It fails the service at once: no
    retry, and queued tasks are cancelled. From a task the worker exits
    normally; from setup or teardown the error escapes the thread."""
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

    svc = make(Joiner, backoff=0, max_failures=3)
    future = svc.call(svc.join if where == "task" else Flaky(1))
    assert entered.wait(TIMEOUT)
    queued = svc.echo(1)  # too late for the first round
    release.set()
    error = future.exception(TIMEOUT)
    assert_join_error(error)
    assert svc.join(TIMEOUT)
    assert queued.cancelled()
    status = svc.status
    assert status.state is State.FAILED
    assert status.error is error
    assert status.lifetime_failures == (0 if where == "setup" else 1)  # no retry
    escaped = [] if where == "task" else [error]
    assert [a.exc_value for a in thread_exceptions] == escaped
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


# ---------------------------------------------------------------------------
# Races and stress
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("round", range(3))
def test_concurrent_submitters_then_drain_runs_every_accepted_task(
    make: MakeType, chaos, round
):
    svc = make()
    accepted = {}
    executed = []
    stop_now = threading.Event()

    def submitter(tid):
        futures = []
        for i in itertools.count():
            try:
                futures.append(svc.call(executed.append, (tid, i)))
            except queue.ShutDown:
                break
            if stop_now.is_set() and i > 2000:  # stay bounded if stop is slow
                break
        accepted[tid] = futures

    threads = [threading.Thread(target=submitter, args=(t,)) for t in range(8)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    svc.stop()
    stop_now.set()
    for t in threads:
        t.join(TIMEOUT)
    assert svc.join(TIMEOUT)

    total = sum(len(f) for f in accepted.values())
    for futures in accepted.values():
        for f in futures:
            assert f.done() and not f.cancelled()
            assert f.exception() is None
    assert len(executed) == total == svc.status.completed
    for tid in accepted:  # each caller's tasks ran in the order queued
        mine = [i for t, i in executed if t == tid]
        assert mine == sorted(mine)
    check_history(svc.statuses, svc.status)


@pytest.mark.parametrize("round", range(3))
def test_concurrent_submitters_then_cancel_resolves_every_future(
    make: MakeType, chaos, round
):
    svc = make()
    accepted = []
    lock = threading.Lock()

    def task():
        svc.sleep(0.0005)

    def submitter():
        while True:
            try:
                future = svc.call(task)
            except queue.ShutDown:
                return
            with lock:
                accepted.append(future)

    threads = [threading.Thread(target=submitter) for _ in range(4)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    svc.cancel()
    for t in threads:
        t.join(TIMEOUT)
    assert svc.join(TIMEOUT)
    outcomes = {"ok": 0, "cancelled": 0}
    for f in accepted:
        assert f.done(), "a future was left pending"
        if f.cancelled():
            outcomes["cancelled"] += 1
        else:
            assert f.exception() is None
            outcomes["ok"] += 1
    assert outcomes["ok"] == svc.status.completed
    check_history(svc.statuses, svc.status)


def test_rapid_create_and_shutdown(chaos):
    rng = random.Random(1234)
    for _ in range(150):
        svc = started(Recorder(backoff=0, max_failures=2))
        futures = [svc.call(Flaky(rng.randint(0, 1))) for _ in range(rng.randint(0, 3))]
        action = rng.choice(["stop", "stop_no_drain", "cancel"])
        if action == "stop":
            svc.stop()
        elif action == "stop_no_drain":
            svc.stop(drain=False)
        else:
            svc.cancel()
        assert svc.join(TIMEOUT)
        assert all(f.done() for f in futures)
        if action == "stop":
            assert all(f.result(0) == "ok" for f in futures)
        check_history(svc.statuses, svc.status)
        assert svc.events.count("setup") == svc.events.count("teardown")


def test_many_threads_stopping_and_cancelling_at_once(chaos):
    for _ in range(20):
        svc = started(Recorder(backoff=0))
        futures = [svc.echo(i) for i in range(50)]
        barrier = threading.Barrier(8)
        errors = []

        def hammer(i):
            try:
                barrier.wait(TIMEOUT)
                [svc.stop, svc.cancel, lambda: svc.stop(drain=False)][i % 3]()
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        threads = [threading.Thread(target=hammer, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(TIMEOUT)
        assert not errors
        assert svc.join(TIMEOUT)
        assert all(f.done() for f in futures)
        check_history(svc.statuses, svc.status)


def test_status_history_under_random_failures_and_shutdown(chaos):
    rng = random.Random(99)
    for _ in range(30):
        svc = started(Recorder(backoff=0, max_failures=rng.randint(1, 3)))
        futures = []
        for _ in range(rng.randint(1, 10)):
            try:
                futures.append(svc.call(Flaky(rng.randint(0, 3))))
            except queue.ShutDown:  # it already gave up on an earlier task
                break
        time.sleep(rng.random() * 0.002)
        rng.choice([svc.stop, svc.cancel, lambda: svc.stop(drain=False)])()
        assert svc.join(TIMEOUT)
        assert all(f.done() for f in futures)
        check_history(svc.statuses, svc.status)
        gave_up = svc.status.consecutive_failures == svc.max_failures
        assert svc.status.state is (State.FAILED if gave_up else State.STOPPED)


def test_forgiving_history_under_random_failures_and_shutdown(chaos):
    rng = random.Random(7)
    for _ in range(30):
        svc = Recorder(
            backoff=0,
            max_failures=rng.randint(1, 3),
            failure_behavior=FailureBehavior.FORGIVING,
        )
        svc.start()
        tasks = [Flaky(rng.randint(0, 3)) for _ in range(rng.randint(1, 10))]
        # Nothing but the test stops a forgiving service, so all are accepted.
        futures = [svc.call(task) for task in tasks]
        time.sleep(rng.random() * 0.002)
        action = rng.choice(["stop", "stop_no_drain", "cancel"])
        if action == "stop":
            svc.stop()
        elif action == "stop_no_drain":
            svc.stop(drain=False)
        else:
            svc.cancel()
        assert svc.join(TIMEOUT)
        assert all(f.done() for f in futures)
        if action == "stop":
            for task, future in zip(tasks, futures, strict=True):
                if task.failures < svc.max_failures:
                    assert future.result(0) == "ok"
                else:
                    assert future.exception(0) is task.errors[-1]
        check_history(svc.statuses, svc.status)
        assert svc.status.state is State.STOPPED


def test_status_reads_during_churn_are_consistent(make: MakeType, chaos):
    svc = make(backoff=0, max_failures=2)
    stop_reading = threading.Event()
    problems = []

    def reader():
        while not stop_reading.is_set():
            s = svc.status
            if s.state is State.BACKOFF and s.retry_at is None:
                problems.append(s)
            str(s)  # must never raise

    t = threading.Thread(target=reader)
    t.start()
    for _ in range(200):
        svc.call(Flaky(1))
    svc.stop()
    assert svc.join(10)
    stop_reading.set()
    t.join(TIMEOUT)
    assert not problems


# ---------------------------------------------------------------------------
# Process-level behaviour
# ---------------------------------------------------------------------------


def run_python(code, timeout):
    """Run `code` in a fresh interpreter with the module under test as `service`."""
    source = f"import {service_module.__name__} as service\n" + textwrap.dedent(code)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    return subprocess.run(
        [sys.executable, "-c", source],
        check=False,
        cwd=HERE,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_forgetting_stop_blocks_interpreter_exit():
    with pytest.raises(subprocess.TimeoutExpired):
        run_python(
            """
            svc = service.Service()
            svc.start()
            svc.warm_up().result()
            print("done")
            """,
            timeout=2,
        )


def test_daemon_service_does_not_block_interpreter_exit():
    result = run_python(
        """
        svc = service.Service(daemon=True)
        svc.start()
        svc.warm_up().result()
        print("done")
        """,
        timeout=TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "done"


def test_daemon_service_is_cut_off_at_exit_without_teardown():
    result = run_python(
        """
        import threading, time

        running = threading.Event()

        class Svc(service.Service):
            def teardown(self):
                print("teardown")

            @service.background
            def slow(self):
                running.set()
                time.sleep(30)

        svc = Svc(daemon=True)
        svc.start()
        svc.slow()
        running.wait()
        """,
        timeout=TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    assert "teardown" not in result.stdout


def test_with_block_lets_interpreter_exit():
    result = run_python(
        """
        with service.Service() as svc:
            svc.warm_up().result()
        print(svc.status)
        """,
        timeout=TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "stopped, 1 done"


def test_exception_inside_with_block_still_exits():
    result = run_python(
        """
        with service.Service():
            raise SystemExit(3)
        """,
        timeout=TIMEOUT,
    )
    assert result.returncode == 3


CHILD_PRELUDE = """
import sys, time
def say(*args):
    # One write per line, so lines from the worker and main don't interleave.
    sys.stdout.write(" ".join(map(str, args)) + "\\n")
    sys.stdout.flush()

class Svc(service.Service):
    said_stopping = False

    def on_status(self, status):
        # Lets a test know that stop() or cancel() has been called.
        if status.stopping and not self.said_stopping:
            self.said_stopping = True
            say("stopping")

    def teardown(self):
        say("teardown")

    @service.background
    def coop(self, i, seconds):
        say("start", i)
        self.sleep(seconds)  # cancel() can interrupt this
        say("done", i)

    @service.background
    def blocking(self, i, seconds):
        say("start", i)
        time.sleep(seconds)  # nothing can interrupt this
        say("done", i)
"""


class Child:
    """A Python subprocess running `code` with the service module and helpers,
    whose output can be waited on line by line."""

    def __init__(self, code):
        source = (
            f"import {service_module.__name__} as service\n"
            + CHILD_PRELUDE
            + textwrap.dedent(code)
        )
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
        self.proc = subprocess.Popen(
            [sys.executable, "-c", source],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self.lines: list[str] = []
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr: list[str] = []
        self._pumps = [
            threading.Thread(target=self._pump_stdout),
            threading.Thread(target=lambda: self._stderr.extend(self.proc.stderr)),  # type: ignore[arg-type]
        ]
        for t in self._pumps:
            t.start()

    def _pump_stdout(self):
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._lines.put(line.rstrip("\n"))
        self._lines.put(None)

    def expect(self, wanted, timeout=TIMEOUT):
        """Wait for an output line equal to `wanted`, or find it already seen."""
        deadline = time.monotonic() + timeout
        while wanted not in self.lines:
            try:
                line = self._lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                pytest.fail(f"no {wanted!r} in output: {self.lines}")
            if line is None:
                pytest.fail(f"exited before {wanted!r}: {self.lines} {self.stderr}")
            self.lines.append(line)
            if line == wanted:
                return

    def seen(self, wanted: str):
        """Whether an output line equal to `wanted` has arrived, without waiting."""
        while True:
            try:
                line = self._lines.get_nowait()
            except queue.Empty:
                break
            if line is None:  # leave the end of the output for expect()
                self._lines.put(None)
                break
            self.lines.append(line)
        return wanted in self.lines

    @property
    def exited(self):
        return self.proc.poll() is not None

    def interrupt_until(
        self,
        predicate: Callable[[], bool],
        what: str,
        *,
        every: float = 1.0,
        timeout: float = TIMEOUT,
    ):
        """Send Ctrl+C, and send it again every `every` seconds until
        `predicate()`.

        One is not always enough. Python runs its signal handler in the main
        thread, and a SIGINT that the OS hands to another thread does not wake
        a main thread that is blocked on a lock. Nothing happens, until the user
        presses Ctrl+C again. Waiting for the effect before the next step also
        keeps signals apart: those that arrive before Python has handled the
        first are merged into one.
        """
        deadline = time.monotonic() + timeout
        while True:
            self.proc.send_signal(signal.SIGINT)
            resend_at = min(time.monotonic() + every, deadline)
            while time.monotonic() < resend_at:
                if predicate():
                    return
                time.sleep(0.005)
            if predicate():
                return
            if time.monotonic() >= deadline:
                self.kill()
                pytest.fail(f"no {what} after Ctrl+C: {self.lines} {self.stderr}")

    def interrupted_twice(self) -> bool:
        """Whether the traceback of a Ctrl+C in a Ctrl+C handler is complete.

        It ends the chain of two tracebacks, each ending in KeyboardInterrupt;
        a Ctrl+C before it is finished interrupts the printing instead.
        """
        return self.exited or self.stderr.count("KeyboardInterrupt") >= 2

    def interrupted(self):
        """Whether the traceback of a Ctrl+C has been printed."""
        return self.exited or "KeyboardInterrupt" in self.stderr

    def alive_after(self, seconds):
        try:
            self.proc.wait(seconds)
        except subprocess.TimeoutExpired:
            return True
        return False

    def finish(self, timeout):
        """Wait for exit; return the seconds it took. Kill it on timeout."""
        start = time.monotonic()
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.kill()
            pytest.fail(f"still running after {timeout}s: {self.lines}")
        return time.monotonic() - start

    def kill(self):
        self.proc.kill()
        self.proc.wait()
        for t in self._pumps:
            t.join(TIMEOUT)

    @property
    def output(self):
        """Every stdout line, including any not yet waited for."""
        for t in self._pumps:
            t.join(TIMEOUT)
        while not self._lines.empty():
            line = self._lines.get_nowait()
            if line is not None:
                self.lines.append(line)
        return self.lines

    @property
    def stderr(self):
        return "".join(self._stderr)


@pytest.fixture
def child():
    children: list[Child] = []

    def factory(code):
        c = Child(code)
        children.append(c)
        return c

    yield factory
    for c in children:
        if c.proc.poll() is None:
            c.kill()
        for t in c._pumps:
            t.join(TIMEOUT)


ctrl_c = pytest.mark.skipif(sys.platform == "win32", reason="sends SIGINT")
KILLED_BY_SIGINT = -signal.SIGINT  # how Python exits on an unhandled Ctrl+C


@ctrl_c
def test_ctrl_c_while_waiting_cancels_the_task_and_exits(child):
    c = child(
        """
        with Svc() as svc:
            future = svc.coop(0, 30)
            say("ready")
            future.result()
        """
    )
    c.expect("start 0")
    c.expect("ready")
    c.interrupt_until(lambda: c.seen("stopping"), "cancel")
    c.finish(TIMEOUT)  # not after the 30s task
    assert c.proc.returncode == KILLED_BY_SIGINT
    assert "done 0" not in c.output
    assert "teardown" in c.output
    assert "KeyboardInterrupt" in c.stderr


@ctrl_c
def test_ctrl_c_while_draining_cancels_the_rest(child):
    """The block ended normally, so __exit__ is draining: Ctrl+C must turn
    that into cancel(), not leave the queue running to completion."""
    c = child(
        """
        with Svc() as svc:
            for i in range(20):
                svc.coop(i, 1)
            say("ready")
        """
    )
    c.expect("ready")
    c.expect("start 0")
    c.expect("stopping")  # __exit__ has called stop(), and is waiting in join()
    c.interrupt_until(lambda: c.exited, "exit")
    c.finish(TIMEOUT)  # not after 20 tasks of a second each
    assert c.proc.returncode == KILLED_BY_SIGINT
    assert sum(line.startswith("done") for line in c.output) <= 2
    assert "teardown" in c.output


@ctrl_c
def test_ctrl_c_waits_for_a_task_that_cannot_be_interrupted(child):
    """Python can't interrupt another thread, so the running task finishes;
    nothing after it runs, and teardown still happens."""
    c = child(
        """
        with Svc() as svc:
            future = svc.blocking(0, 1.5)
            svc.coop(1, 0)
            say("ready")
            future.result()
        """
    )
    c.expect("start 0")
    c.expect("ready")
    c.interrupt_until(lambda: c.seen("stopping"), "cancel")
    c.finish(TIMEOUT)
    assert c.proc.returncode == KILLED_BY_SIGINT
    assert "done 0" in c.output  # it waited for the task
    assert "start 1" not in c.output
    assert "teardown" in c.output


@ctrl_c
def test_second_ctrl_c_still_waits_for_the_stuck_task(child):
    """The worker isn't a daemon thread, so the interpreter waits for it at
    exit even after a second Ctrl+C. It still tears down."""
    c = child(
        """
        with Svc() as svc:
            future = svc.blocking(0, 2)
            say("ready")
            future.result()
        """
    )
    c.expect("start 0")
    c.expect("ready")
    c.interrupt_until(lambda: c.seen("stopping"), "cancel")  # now in join()
    c.interrupt_until(c.interrupted_twice, "second KeyboardInterrupt")
    c.finish(TIMEOUT)
    assert "done 0" in c.output  # it waited for the task
    assert "teardown" in c.output


@ctrl_c
def test_third_ctrl_c_abandons_the_stuck_task(child):
    """The escape hatch: interrupting the interpreter's wait for threads at
    exit gives up on the worker, without teardown."""
    c = child(
        """
        with Svc() as svc:
            future = svc.blocking(0, 30)
            say("ready")
            future.result()
        """
    )
    c.expect("start 0")
    c.expect("ready")
    c.interrupt_until(lambda: c.seen("stopping"), "cancel")  # now in join()
    # The main thread is then done, and the interpreter waits for the worker.
    c.interrupt_until(c.interrupted_twice, "second KeyboardInterrupt")
    c.interrupt_until(lambda: c.exited, "exit")
    c.finish(TIMEOUT)  # not after the 30s task
    assert "teardown" not in c.output


@ctrl_c
def test_ctrl_c_without_with_block_hangs_until_second_ctrl_c(child):
    """Rough edge: without `with` (or stop()), nothing cancels the service,
    so after Ctrl+C the interpreter waits for the worker at exit. A second
    Ctrl+C exits without teardown."""
    c = child(
        """
        svc = Svc()
        svc.start()
        svc.coop(0, 30)
        say("ready")
        time.sleep(30)
        """
    )
    c.expect("start 0")
    c.expect("ready")
    c.interrupt_until(c.interrupted, "KeyboardInterrupt")  # the main thread is done
    assert c.alive_after(1)  # the interpreter waits for the worker at exit
    c.interrupt_until(lambda: c.exited, "exit")
    c.finish(TIMEOUT)  # not after the 30s task
    assert "teardown" not in c.output


# ---------------------------------------------------------------------------
# Regressions
# ---------------------------------------------------------------------------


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


@pytest.mark.parametrize("failing", ["worker", "notifier"])
def test_thread_start_failure_fails_the_service(monkeypatch, failing):
    """Either way the service ends FAILED, and futures queued while it was
    starting are cancelled."""
    queued: list[Future] = []

    class FailingThread(threading.Thread):
        def start(self):
            if self.name.endswith("-status") == (failing == "notifier"):
                queued.extend(svc.echo(i) for i in range(3))
                raise RuntimeError("can't start new thread")
            super().start()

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
    if svc._notifier.ident is not None:
        svc._notifier.join(TIMEOUT)
    svc.stop()  # stopping an already-finished service is still a no-op
    svc.cancel()


@pytest.mark.parametrize("failing", ["worker", "notifier"])
def test_thread_start_failure_leaks_no_threads(monkeypatch, failing):
    """Regression (bug 4): whichever thread fails to start, none are left running."""
    created: list[FailingThread] = []

    class FailingThread(threading.Thread):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

        def start(self):
            if self.name.endswith("-status") == (failing == "notifier"):
                raise RuntimeError("can't start new thread")
            super().start()

    monkeypatch.setattr(service_module, "Thread", FailingThread)
    with pytest.raises(RuntimeError, match="can't start"):
        Recorder().start()
    leaked = [t for t in created if t.is_alive()]
    try:
        for t in leaked:
            t.join(TIMEOUT)
        assert not any(t.is_alive() for t in leaked)
    finally:
        for t in leaked:  # clean up, so the leak check doesn't fail too
            if t.is_alive():
                # the worker shuts its queues itself
                t._target.__self__.cancel()  # pyright: ignore[reportAttributeAccessIssue]
                t.join(TIMEOUT)
