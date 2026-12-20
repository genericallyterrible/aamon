"""Helpers shared by the tests.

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

import asyncio
import itertools
import threading
import time
import types
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any, Literal, Protocol, overload

import pytest

import aamon.service as service_module
from aamon.service import (
    Directive,
    PollingService,
    Service,
    ServiceError,
    State,
    Status,
    background,
)

TIMEOUT = 5.0
HERE = Path(__file__).resolve().parent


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
    fake_clock(monkeypatch, now)
    return now


class Clock:
    """A clock for `service` that only moves when the test says so.

    It replaces what `service` reads, not what asyncio uses to wake up, so use
    it where only the service's own decision depends on the time (is a tick
    overdue?) and no real wait is involved.
    """

    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def fake_clock(monkeypatch: pytest.MonkeyPatch, now: float = 1000.0) -> Clock:
    """Make `service` read a `Clock` that the test moves with `advance`."""
    clock = Clock(now)
    monkeypatch.setattr(
        service_module, "time", types.SimpleNamespace(monotonic=clock.monotonic)
    )
    return clock


def flush(svc: Service, turns: int = 3) -> None:
    """Wait until the worker's loop has handled everything posted before this
    call, and run for `turns` more turns of the loop. So what a call just
    asked for has happened, or never will."""
    done = threading.Event()

    def hop(left: int) -> None:
        if left:
            asyncio.get_running_loop().call_soon(hop, left - 1)
        else:
            done.set()

    svc._post(hop, turns)  # pyright: ignore[reportPrivateUsage]
    assert done.wait(TIMEOUT), "the loop did not respond"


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

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def wait_started(self) -> None:
        """Wait until `started` is set, signaling that something is at the gate."""
        assert self.started.wait(TIMEOUT), "task never started"


class Flaky:
    """Callable that raises for its first `failures` calls, then returns."""

    def __init__(
        self,
        failures: int,
        exc_type: type[Exception] = ValueError,
        result: str | Directive = "ok",
    ) -> None:
        self.failures = failures
        self.exc_type: type[Exception] = exc_type
        self.result = result
        self.errors: list[Exception] = []
        self.calls: int = 0
        self.call_times: list[float] = []

    def __call__(self) -> str | Directive:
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
    ) -> None:
        self.events: list[str] = []
        self.statuses: list[Status] = []
        self.status_threads: set[threading.Thread] = set()
        self.setup_hook = setup_hook
        self.teardown_hook = teardown_hook
        self.status_hook = status_hook
        super().__init__(**kwargs)

    def setup(self) -> Coroutine[Any, Any, None] | None:
        self.events.append("setup")
        if self.setup_hook:
            self.setup_hook()
        return None

    def teardown(self) -> None:
        self.events.append("teardown")
        if self.teardown_hook:
            self.teardown_hook()

    def on_status(self, status: Status) -> None:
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
    def warm_up(self) -> None:
        """Do nothing, so that `setup` is guaranteed to have run."""

    @background
    def call[R](self, fn: Callable[..., R], /, *args, **kwargs) -> R:
        return fn(*args, **kwargs)

    @overload
    @background
    def hold(self, gate: Gate) -> Literal["held"]: ...

    @overload
    @background
    def hold[T](self, gate: Gate, result: T) -> T: ...

    @background
    def hold[T](self, gate: Gate, result: T | str = "held") -> T | str:
        """Block the loop until the gate is released."""
        gate.started.set()
        if not gate.release.wait(TIMEOUT):
            raise AssertionError("gate never released")
        return result

    @overload
    @background
    async def hold_asnyc(self, gate: Gate) -> Literal["held"]: ...

    @overload
    @background
    async def hold_asnyc[T](self, gate: Gate, result: T) -> T: ...

    @background
    async def hold_async[T](self, gate: Gate, result: T | str = "held") -> T | str:
        """Wait until the gate is released, without blocking. cancel() interrupts it."""
        gate.started.set()
        deadline = time.monotonic() + TIMEOUT
        while not gate.release.is_set():
            await asyncio.sleep(0.002)
            if time.monotonic() > deadline:
                raise AssertionError("gate never released")
        return result


class Poller(Recorder, PollingService):
    """A Recorder that polls, and records each poll among its events."""

    def __init__(self, *, poll_hook: Callable[[], Any] | None = None, **kwargs) -> None:
        self.poll_hook = poll_hook
        super().__init__(**kwargs)

    def poll(self) -> Coroutine[Any, Any, None] | None:
        self.events.append("poll")
        if self.poll_hook:
            self.poll_hook()
        return None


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


def check_history(statuses: list[Status], final: Status) -> None:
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


def assert_join_error(error: BaseException | None) -> None:
    """join() on the worker raises Unrecoverable(RuntimeError). Only the
    RuntimeError is ever seen outside the worker."""
    assert type(error) is RuntimeError
    assert "own worker thread" in str(error)
    assert error.__cause__ is None, "the wrapper must not leak as a cause"


def join_failed(svc: Service) -> BaseException | None:
    """Join `svc`, which must raise `ServiceError`. Return its cause."""
    with pytest.raises(ServiceError) as info:
        svc.join(TIMEOUT)
    return info.value.__cause__


def started[T: Service](svc: T) -> T:
    """Start `svc` and return it."""
    svc.start()
    return svc


def finish(svc: Service, *, drain: bool = True) -> Status:
    """Stop, join, and return the final status."""
    svc.stop(drain=drain)
    assert svc.join(TIMEOUT), "service did not stop"
    return svc.status


def wait_for_events(
    svc: Recorder,
    expected: list[str],
    timeout: float = TIMEOUT,
    delay: float = 0.005,
) -> None:
    """Assert `svc.events` becomes `expected`.

    A permanently failed future resolves before teardown runs, so the events
    can lag behind the caller by a moment.
    """
    deadline = time.monotonic() + timeout
    while svc.events != expected and time.monotonic() < deadline:
        time.sleep(delay)
    assert svc.events == expected


class MakeType(Protocol):
    def __call__[T: Recorder](self, cls: type[T] = Recorder, *args, **kwargs) -> T: ...


class EventedService(Service):
    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("backoff", 0.01)
        self.events: list[str] = []
        super().__init__(**kwargs)

    async def setup(self) -> None:
        self.events.append("setup")

    async def teardown(self) -> None:
        await asyncio.sleep(0)
        self.events.append("teardown")

    @background
    async def wait[T](self, seconds: float, name: T) -> T:
        self.events.append(f"start {name}")
        await asyncio.sleep(seconds)
        self.events.append(f"end {name}")
        return name

    @background
    async def wait_for[T](self, gate: threading.Event, name: T) -> T:
        """Like `wait`, but until `gate` is set, so a test needs no timing."""
        self.events.append(f"start {name}")
        while not gate.is_set():
            await asyncio.sleep(0.001)
        self.events.append(f"end {name}")
        return name

    @background
    async def flaky(
        self,
        seconds: float,
        calls: list[float],
        failures: int = 1,
    ) -> Literal["ok"]:
        calls.append(time.monotonic())
        await asyncio.sleep(seconds)
        if len(calls) <= failures:
            raise ValueError("flaky")
        return "ok"

    @background
    def warm_up(self) -> None:
        """Do nothing, so that `setup` is guaranteed to have run."""

    @background
    def plain[T](self, value: T) -> T:
        self.events.append(f"plain {value}")
        return value
