"""The public API surface: names, values, defaults and signatures.

These are drift tests: an accidental change to the API shows up as a failure.
"""

from __future__ import annotations

import dataclasses
import inspect

import pytest
from harness import (
    MakeType,
    Poller,
    Recorder,
    fixed_clock,
)

import aamon.service as service_module
from aamon.service import (
    CANCEL,
    REQUEUE,
    Directive,
    FailureBehavior,
    Service,
    State,
    Status,
    Unrecoverable,
)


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
    assert [b.value for b in FailureBehavior] == ["forgiving", "breaker", "strict"]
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
        ("failure_behavior", FailureBehavior.FORGIVING),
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
        "backoff, 0 done, retry 1/3 in 100s (forgiving), ValueError('x')"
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


def test_unrecoverable_is_not_an_exception():
    """So ``except Exception`` in a task can't swallow it."""
    assert issubclass(Unrecoverable, BaseException)
    assert not issubclass(Unrecoverable, Exception)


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
        Unrecoverable(ValueError()),
        "text",
        None,
    ],
    ids=["keyboard_interrupt", "another_wrapper", "str", "none"],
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
        "stop",
        "cancel",
        "join",
        "max_failures",
        "failure_behavior",
        "backoff",
        "max_backoff",
        "daemon",
    }
    assert isinstance(inspect.getattr_static(Service, "status"), property)


def test_constructor_signature():
    params = list(inspect.signature(Service.__init__).parameters.values())[1:]
    kw = inspect.Parameter.KEYWORD_ONLY
    assert [(p.name, p.kind, p.default) for p in params] == [
        ("max_failures", kw, 5),
        ("failure_behavior", kw, FailureBehavior.FORGIVING),
        ("backoff", kw, 0.5),
        ("max_backoff", kw, 30.0),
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


def test_background_preserves_metadata():
    assert Recorder.echo.__name__ == "echo"
    assert Recorder.echo.__qualname__ == "Recorder.echo"
    assert Recorder.echo.__doc__ == "Return the argument."
    assert Recorder.echo.__wrapped__.__name__ == "echo"  # pyright: ignore[reportFunctionMemberAccess]


def test_thread_names_and_daemon_flag(make: MakeType):
    svc = make()
    assert svc._worker.name == "Recorder"
    # Non-daemon by default: see test_forgetting_stop_blocks_interpreter_exit.
    assert not svc._worker.daemon
    assert svc.daemon is False


@pytest.mark.parametrize("daemon", [False, True])
@pytest.mark.parametrize("cls", [Recorder, Poller])
def test_daemon_sets_the_worker_thread(cls, daemon: bool):
    svc = cls(daemon=daemon)  # never started, so there is nothing to clean up
    assert svc.daemon is daemon
    assert svc._worker.daemon is daemon


def test_logger_name():
    assert service_module._logger.name == service_module.__name__
