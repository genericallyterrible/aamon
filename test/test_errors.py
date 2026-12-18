"""Errors that end tasks or the service: crashes and `Unrecoverable`."""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
import traceback
from collections.abc import Callable

import pytest
from harness import (
    TIMEOUT,
    Boom,
    EventedService,
    Flaky,
    Gate,
    MakeType,
    Poller,
    Recorder,
    assert_join_error,
    brief,
    check_history,
    finish,
    wait_for_events,
    wait_until,
)

import aamon.service as service_module
from aamon.service import (
    FailureBehavior,
    Service,
    State,
    Unrecoverable,
    background,
)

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
    wait_for_events(svc, ["setup", "teardown"])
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
    wait_for_events(svc, ["setup", "teardown"])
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


@pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit])
def test_interrupt_in_a_subtask_crashes_the_service(
    make: MakeType, thread_exceptions, exc_type: type[BaseException]
):
    """asyncio re-raises these out of the loop when a task of the loop raises
    them, as a task's own subtask can."""
    svc = make()
    error = exc_type()

    async def boom():
        raise error

    async def task():
        subtask = asyncio.create_task(boom())
        await asyncio.sleep(0.05)
        subtask.exception()  # retrieved, so asyncio does not log it as lost

    svc.call(task)
    assert svc.join(TIMEOUT)
    assert svc.status.state is State.FAILED
    assert svc.status.error is error
    assert [a.exc_value for a in thread_exceptions] == [error]


def test_bug_in_the_scheduler_fails_the_service_and_cancels_the_queue(
    make: MakeType, thread_exceptions
):
    """A bug in the service itself must not leave callers waiting."""
    error = RuntimeError("scheduler bug")

    class Buggy(Recorder):
        async def _schedule(self):
            await self._wake.wait()  # until the first task is queued
            raise error

    svc = make(Buggy)
    queued = svc.echo(1)
    assert svc.join(TIMEOUT)
    assert queued.cancelled()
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
    wait_for_events(svc, ["setup", "teardown"])  # failures still tear down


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


def test_unrecoverable_from_a_task_group():
    class S(Service):
        async def child(self):
            raise Unrecoverable(KeyError("no"))

        @background
        async def group(self):
            async with asyncio.TaskGroup() as tasks:
                tasks.create_task(self.child())

    svc = S(failure_behavior=FailureBehavior.FORGIVING)
    svc.start()
    future = svc.group()
    assert isinstance(future.exception(TIMEOUT), KeyError)
    finish(svc)
    assert svc.status.state is State.STOPPED


def test_collapse_finds_an_unrecoverable_in_nested_groups():
    fatal = Unrecoverable(KeyError("k"))
    group = BaseExceptionGroup(
        "outer", [ValueError(), BaseExceptionGroup("inner", [fatal])]
    )
    assert service_module._collapse(group) is fatal


@pytest.mark.parametrize(
    "error",
    [
        ValueError(),
        ExceptionGroup("only errors", [ValueError()]),
        BaseExceptionGroup("no unrecoverable", [KeyboardInterrupt()]),
        BaseExceptionGroup(
            "something worse beside it",
            [Unrecoverable(KeyError("k")), KeyboardInterrupt()],
        ),
    ],
    ids=["plain", "errors_only", "no_unrecoverable", "mixed_with_a_crash"],
)
def test_collapse_leaves_everything_else_as_it_is(error: BaseException):
    assert service_module._collapse(error) is error
