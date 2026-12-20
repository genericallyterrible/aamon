"""The contract between a service, its callers and its tasks' errors."""

from __future__ import annotations

import asyncio
import gc
import threading
import weakref

import pytest
from harness import TIMEOUT, wait_until

from aamon import FailureBehavior, Service, ServiceError, background


class Mailer(Service):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.cancelled = threading.Event()
        self.running = threading.Event()

    @background
    async def slow(self):
        self.running.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            self.cancelled.set()
            raise

    @background
    def bad(self):
        raise ValueError("task error")


def test_cancelling_a_running_async_future_cancels_the_task():
    with Mailer() as svc:
        future = svc.slow()
        assert svc.running.wait(TIMEOUT)
        assert future.cancel()
        assert svc.cancelled.wait(TIMEOUT)  # the body was interrupted


def test_cancelling_a_queued_future_never_runs_it():
    with Mailer() as svc:
        blocker = svc.slow()
        assert svc.running.wait(TIMEOUT)
        queued = svc.slow()
        queued.cancel()
        blocker.cancel()
        assert svc.cancelled.wait(TIMEOUT)
        assert queued.cancelled()


@pytest.mark.parametrize("behavior", list(FailureBehavior))
def test_a_task_error_never_raises_from_join_or_exit(behavior):
    with Mailer(max_failures=1, failure_behavior=behavior) as svc:
        future = svc.bad()
        with pytest.raises(ValueError, match="task error"):
            future.result(TIMEOUT)
    assert svc.join(TIMEOUT)  # nothing was raised on exit either


def test_exit_raises_service_error_when_setup_never_works():
    class NoConnection(Service):
        def setup(self):
            raise OSError("refused")

        @background
        def send(self):
            pass

    with (
        pytest.raises(ServiceError) as info,
        NoConnection(max_failures=1, failure_behavior=FailureBehavior.STRICT) as svc,
    ):
        svc.send()
        wait_until(lambda: svc.status.state.value == "failed", message="failed")
    assert isinstance(info.value.__cause__, OSError)


def test_exit_does_not_mask_the_blocks_own_exception():
    class NoConnection(Service):
        def setup(self):
            raise OSError("refused")

        @background
        def send(self):
            pass

    with (
        pytest.raises(KeyError),
        NoConnection(max_failures=1, failure_behavior=FailureBehavior.STRICT) as svc,
    ):
        svc.send()
        wait_until(lambda: svc.status.state.value == "failed", message="failed")
        raise KeyError


def test_forgetting_super_init_is_reported_at_construction():
    class Forgetful(Service):
        def __init__(self):
            self.x = 1

    with pytest.raises(TypeError, match=r"Forgetful.__init__ must call super"):
        Forgetful()


def test_a_service_that_never_starts_has_no_event_loop():
    svc = Service()
    assert svc._loop is None
    svc.stop()  # callbacks queued before start are held, and harmless
    assert svc._loop is None


def test_start_reports_a_failure_to_make_the_event_loop(monkeypatch):
    """It reaches the caller, and the service can be started again."""
    svc = Mailer()

    def refuse():
        raise OSError(24, "Too many open files")

    with monkeypatch.context() as patch:
        patch.setattr(asyncio, "new_event_loop", refuse)
        with pytest.raises(OSError, match="Too many open files"):
            svc.start()

    with pytest.raises(RuntimeError, match="was already started"):
        svc.start()


def test_the_event_loop_is_closed_when_the_service_ends():
    with Mailer() as svc:
        loop = svc._loop
        assert loop is not None and not loop.is_closed()
    assert loop.is_closed()


def test_a_finished_future_does_not_keep_the_call_or_the_service_alive():
    class Payload:
        pass

    class Holder(Service):
        @background
        def use(self, payload):
            return 1

    svc = Holder()
    payload = Payload()
    payload_ref, service_ref = weakref.ref(payload), weakref.ref(svc)
    with svc:
        future = svc.use(payload)
        assert future.result(TIMEOUT) == 1
    del payload, svc
    gc.collect()
    assert future.result(0) == 1  # the caller still holds the finished future
    assert payload_ref() is None
    assert service_ref() is None
