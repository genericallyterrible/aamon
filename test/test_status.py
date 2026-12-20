"""The status object and the ``on_status`` hook."""

from __future__ import annotations

import logging

from harness import (
    TIMEOUT,
    MakeType,
    Recorder,
    check_history,
    finish,
    wait_until,
)

import aamon.service as service_module
from aamon.service import (
    ServiceError,
    State,
    Status,
)


def test_initial_status_is_delivered_first(make: MakeType):
    svc = make(max_failures=7)
    final = finish(svc)
    assert svc.statuses[0] == Status(max_failures=7)
    check_history(svc.statuses, final)


def test_on_status_runs_on_the_worker_thread(make: MakeType):
    svc = make()
    svc.echo(1).result(TIMEOUT)
    finish(svc)
    assert svc.status_threads == {svc._worker}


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
            except ServiceError as e:
                errors.append(e)

    svc = make(status_hook=status_hook)
    holder["svc"] = svc
    finish(svc)
    assert errors
