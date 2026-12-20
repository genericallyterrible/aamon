"""Fixtures for every test file."""

from __future__ import annotations

import importlib.util
import sys
import threading

import pytest
from harness import TIMEOUT, Recorder, started, wait_until

from aamon import ServiceError


def pytest_collection_modifyitems(items):
    """Give every test a hard time limit, if pytest-timeout is installed."""
    if importlib.util.find_spec("pytest_timeout"):
        for item in items:
            item.add_marker(pytest.mark.timeout(60))


@pytest.fixture(autouse=True)
def no_leaked_threads():
    """Fail any test that leaves service threads running."""
    before = set(threading.enumerate())
    yield
    wait_until(
        lambda: set(threading.enumerate()) <= before,
        message="service threads to exit (leaked thread)",
    )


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
    stuck = []
    for svc in made:
        try:
            if not svc.join(TIMEOUT):
                stuck.append(svc)
        except ServiceError:  # tests that crash a service check that themselves
            pass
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
