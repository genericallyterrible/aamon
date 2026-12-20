"""The contract between a service, its callers and its tasks' errors."""

from __future__ import annotations

import asyncio
import threading

import pytest
from harness import TIMEOUT

from aamon import FailureBehavior, Service, background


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


@pytest.mark.parametrize("behavior", list(FailureBehavior))
def test_a_task_error_never_raises_from_join_or_exit(behavior):
    with Mailer(max_failures=1, failure_behavior=behavior) as svc:
        future = svc.bad()
        with pytest.raises(ValueError, match="task error"):
            future.result(TIMEOUT)
    assert svc.join(TIMEOUT)  # nothing was raised on exit either
