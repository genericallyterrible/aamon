"""Races and stress: concurrent callers, shutdown under load, and invariants
that must hold for every status history.
"""

from __future__ import annotations

import asyncio
import itertools
import random
import threading
import time

import pytest
from harness import (
    TIMEOUT,
    Flaky,
    MakeType,
    Recorder,
    check_history,
    started,
)

from aamon.service import (
    FailureBehavior,
    ServiceError,
    State,
)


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
            except ServiceError:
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

    async def task():
        await asyncio.sleep(0.0005)

    def submitter():
        while True:
            try:
                future = svc.call(task)
            except ServiceError:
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
        svc = started(
            Recorder(
                backoff=0,
                max_failures=rng.randint(1, 3),
                failure_behavior=FailureBehavior.STRICT,
            )
        )
        futures = []
        for _ in range(rng.randint(1, 10)):
            try:
                futures.append(svc.call(Flaky(rng.randint(0, 3))))
            except ServiceError:  # it already gave up on an earlier task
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
