# Aamon

[![Python version](https://img.shields.io/pypi/pyversions/aamon)]((https://pypi.org/project/aamon/))
[![PyPI version](https://img.shields.io/pypi/v/aamon)](https://pypi.org/project/aamon/)
[![Tests](https://github.com/genericallyterrible/aamon/actions/workflows/ci.yml/badge.svg)](https://github.com/genericallyterrible/aamon/actions/workflows/ci.yml)
<!-- [![Coverage](https://codecov.io/gh/genericallyterrible/aamon/branch/main/graph/badge.svg)](https://codecov.io/gh/genericallyterrible/aamon) -->
[![License: MIT](https://img.shields.io/github/license/genericallyterrible/aamon)](https://github.com/genericallyterrible/aamon/blob/main/LICENSE)

Aamon is a dependency-free Python library for classes that need a long-lived background worker with fault tolerance. Subclass `Service` and mark methods with `@background`. Calling a decorated method queues it to run on the service's own thread and returns a future to the caller right away. Usable in both sync and async contexts, a thread can wait on the futures with `.result()`, a coroutine can `await` it.

Aamon is useful for an object that holds a connection or other state, runs work against it, and has to recover when that work fails. For plain concurrency, prefer Python's built-in [threading](https://docs.python.org/3/library/threading.html) module, [ThreadPoolExecutor](https://docs.python.org/3/library/concurrent.futures.html#concurrent.futures.ThreadPoolExecutor) class, or [asyncio](https://docs.python.org/3/library/asyncio.html) module. For retries around a single call, prefer [tenacity](https://tenacity.readthedocs.io/en/latest/).

```python
import asyncio

from aamon import Service, background


class Mailer(Service):
    def setup(self) -> None:
        self.outbox: list[str] = []

    @background
    async def send(self, message: str) -> str:
        await asyncio.sleep(0.1)
        self.outbox.append(message)
        return f"sent {message!r}"


def sync_main() -> None:
    with Mailer() as mailer:
        result = mailer.send("hello").result()  # Get result sync
    print(result)


async def async_main() -> None:
    with Mailer() as mailer:
        result = await mailer.send("hello")  # Get result async
    print(result)


sync_main()
asyncio.run(async_main())
```

## Features

- One future for both kinds of caller: `.result()` in threads, `await` in coroutines.
- Tasks can be `def` or `async def`. `async def` tasks overlap while they await, and `def` tasks run one at a time.
- Failed tasks are retried with exponential backoff, after a fresh teardown and setup.
- Tasks can steer with `REQUEUE`, `CANCEL` and `Unrecoverable`.
- Immutable `Status` snapshots, and an `on_status` hook for every change.
- `PollingService` shares one periodic state update between many tasks.
- Fully typed, with no dependencies beyond the standard library.


## Installation

Aamon needs Python 3.13 or newer.

```bash
pip install aamon
```

or, with [uv](https://docs.astral.sh/uv/):

```bash
uv add aamon
```

To try the latest development version instead, install from GitHub:

```bash
pip install git+https://github.com/genericallyterrible/aamon
```

## Examples

### Threads only

This service owns a file, `setup` opens it and `teardown` closes it. Any thread can append to it without a lock, because every write runs on the service's one worker. A call returns at once, and `.result()` waits for the outcome.

```python
import tempfile
import threading
from pathlib import Path

from aamon import Service, background


class Journal(Service):
    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path

    def setup(self) -> None:
        self.file = self.path.open("a")

    def teardown(self) -> None:
        self.file.close()

    @background
    def write(self, line: str) -> int:
        self.file.write(line + "\n")
        self.file.flush()
        return len(line)


path = Path(tempfile.mkdtemp()) / "journal.txt"

with Journal(path) as journal:

    def work(name: str) -> None:
        for i in range(3):
            journal.write(f"{name} {i}")  # returns at once

    threads = [threading.Thread(target=work, args=(n,)) for n in "ab"]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(journal.write("done").result())  # wait for this one

print(len(path.read_text().splitlines()), "lines")
```

### Asyncio only

A program made of coroutines. Awaiting a task never blocks the caller's event loop, because the work runs on the service's own loop. Slow `async def` tasks overlap there, so a hundred 0.1 second lookups finish in about 0.1 seconds.

```python
import asyncio

from aamon import Service, background


class Lookup(Service):
    def setup(self) -> None:
        self.calls = 0

    @background
    async def fetch(self, key: int) -> str:
        self.calls += 1  # tasks share self, and need no lock for this
        await asyncio.sleep(0.1)  # stands in for a network call
        return f"value {key}"


async def main() -> None:
    with Lookup() as lookup:
        values = await asyncio.gather(*(lookup.fetch(k) for k in range(100)))
    print(len(values), "values from", lookup.calls, "calls")


asyncio.run(main())
```

### Threads and asyncio together

A thread and a coroutine can use the same service at the same time. Both get the same kind of future, and their tasks run on the same worker.

```python
import asyncio
import threading

from aamon import Service, background


class Counter(Service):
    total = 0

    @background
    async def add(self, n: int) -> int:
        await asyncio.sleep(0.01)
        self.total += n
        return self.total


async def main(counter: Counter) -> None:
    print("coroutine added", await counter.add(1))


with Counter() as counter:
    thread = threading.Thread(
        target=lambda: print("thread added", counter.add(10).result())
    )
    thread.start()
    asyncio.run(main(counter))
    thread.join()
    print("total", counter.total)
```

### Retrying failures

A task that raises an `Exception` is attempted again after a backoff, and `setup` and `teardown` run around each retry, so tasks must be safe to repeat. After `max_failures` attempts, `failure_behavior` decides what happens next. `FailureBehavior.FORGIVING` drops the failed task and carries on. The default, `FailureBehavior.STRICT`, stops the service. Either way, the future gets the exception. The service logs each failed attempt, so expect tracebacks in the output.

```python
from aamon import FailureBehavior, Service, background


class Flaky(Service):
    attempts = 0

    @background
    def fetch(self) -> str:
        Flaky.attempts += 1
        print("attempt", Flaky.attempts)
        if Flaky.attempts < 3:
            raise ConnectionError("not ready yet")
        return "connected"


with Flaky(backoff=0.05) as flaky:
    print(flaky.fetch().result())  # succeeds on the third attempt


class Down(Service):
    @background
    def fetch(self) -> str:
        raise ConnectionError("still down")


with Down(
    max_failures=2, backoff=0.05, failure_behavior=FailureBehavior.FORGIVING
) as down:
    try:
        down.fetch().result()
    except ConnectionError as error:
        print("gave up:", error)
```

### Steering a task

A task's return value can tell the service what to do. Return `REQUEUE` to run again from the top, behind the tasks already queued. Return `CANCEL` to drop the task, which cancels its future. Raise `Unrecoverable` around an exception to fail at once without a retry.

```python
from concurrent.futures import CancelledError

from aamon import (
    CANCEL,
    REQUEUE,
    Directive,
    FailureBehavior,
    Service,
    Unrecoverable,
    background,
)


class Jobs(Service):
    runs = 0

    @background
    def again(self) -> int | Directive:
        self.runs += 1
        return REQUEUE if self.runs < 3 else self.runs

    @background
    def skip(self) -> Directive:
        return CANCEL

    @background
    def reject(self) -> None:
        raise Unrecoverable(ValueError("bad input"))  # no retries


with Jobs(failure_behavior=FailureBehavior.FORGIVING) as jobs:
    print(jobs.again().result())  # ran three times
    try:
        jobs.skip().result()
    except CancelledError:
        print("skipped")
    try:
        jobs.reject().result()
    except ValueError as error:
        print("rejected:", error)
```

### Watching status

`service.status` is an immutable snapshot of what the service is doing, and `on_status` is called on the service's thread whenever it changes.

```python
import asyncio

from aamon import Service, State, Status, background


class Watched(Service):
    def setup(self) -> None:
        self.seen: list[State] = []

    def on_status(self, status: Status) -> None:
        if not self.seen or self.seen[-1] is not status.state:
            self.seen.append(status.state)

    @background
    async def work(self) -> None:
        await asyncio.sleep(0.05)


with Watched() as watched:
    print(watched.status.state)  # the state right now
    watched.work().result()

print([state.value for state in watched.seen])
```

### Sharing one read between tasks

When many tasks need the same expensive read, such as listing every job on a server, use `PollingService`. It runs `poll` on a shared tick, and tasks return `REQUEUE` until the state that `poll` stored says they are done.

```python
from aamon import REQUEUE, Directive, PollingService, background


class Waiter(PollingService):
    ticks = 0

    def poll(self) -> None:
        self.ticks += 1  # stands in for one read that every task shares

    @background
    def until(self, tick: int) -> int | Directive:
        return self.ticks if self.ticks >= tick else REQUEUE


with Waiter(interval=0.05) as waiter:
    print(waiter.until(3).result())
```

### Stopping

Leaving a `with` block calls `stop()`, which waits for queued tasks to finish, or `cancel()` if the block raised. To stop a service you started yourself, call `stop()` to drain the queue, or `cancel()` to also cancel tasks that are awaiting. `join()` waits for the worker thread to end.

```python
import asyncio

from aamon import Service, background


class Slow(Service):
    @background
    async def nap(self) -> None:
        await asyncio.sleep(60)


slow = Slow()
slow.start()
nap = slow.nap()
slow.cancel()
slow.join()
print(nap.cancelled(), slow.status.state.value)
```

## Documentation

The API reference is in the docstrings, which describe every class, parameter and failure mode: use `help(aamon.Service)`, or read [`src/aamon/service.py`](https://github.com/genericallyterrible/aamon/blob/main/src/aamon/service.py). There is no separate documentation site or tutorial yet.
