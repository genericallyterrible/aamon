"""Background services that run queued tasks on a single worker thread.

`Service` runs queued tasks and retries failures. `PollingService` adds a
shared poll before each round, for work that is best done in batches. Tasks may
be ``async def``: the worker then runs other tasks while they await.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import math
import time
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum, StrEnum
from queue import Queue, ShutDown
from threading import TIMEOUT_MAX, Condition, Lock, RLock, Thread, current_thread
from typing import Any, Concatenate, Final, Self, cast, overload

_logger = logging.getLogger(__name__)

type _Outcome = tuple[object, BaseException | None]
"""The result of an async attempt, and the error it raised, if any."""


class Directive(Enum):
    """What a task returns, in place of a result, to direct the service.

    Attributes
    ----------
    REQUEUE
        Give the task another turn later.
    CANCEL
        Drop the task, cancelling its future.
    """

    REQUEUE = "requeue"
    CANCEL = "cancel"


REQUEUE: Final = Directive.REQUEUE
"""Return from a task to give it another turn in the next scheduled round.

Requeuing is not a failure: nothing is torn down, and the task's count of
failed attempts starts over. If no further round will run, because the
service is stopping, the task's future is cancelled instead.
"""

CANCEL: Final = Directive.CANCEL
"""Return from a task to cancel it, without a retry.

Use it when the task finds that its work is no longer wanted or possible.
The task's future is cancelled. It is not a failure, so nothing is torn
down, and it does not count as completed.
"""


class FailureBehavior(StrEnum):
    """What a `Service` does when something fails `max_failures` times.

    Either way, the affected futures get the last exception.

    Attributes
    ----------
    STRICT
        The service gives up: it cancels the queued tasks and ends ``FAILED``.
    FORGIVING
        The service gives up on the affected tasks only, and carries on.
    """

    STRICT = "strict"
    FORGIVING = "forgiving"


class State(StrEnum):
    """What the worker of a `Service` is doing.

    Attributes
    ----------
    PENDING
        The worker has not started on the queue yet.
    IDLE
        There are no tasks. The worker is waiting for one.
    WAITING
        There are tasks, but none are due. The worker is waiting for the next
        scheduled round.
    WORKING
        The worker is preparing, or running an attempt at a task.
    BACKOFF
        The worker is waiting to retry after a failure.
    STOPPED
        The worker has exited normally.
    FAILED
        The worker has exited after the service gave up, or after a crash.
    """

    PENDING = "pending"
    IDLE = "idle"
    WAITING = "waiting"
    WORKING = "working"
    BACKOFF = "backoff"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass(frozen=True)
class Status:
    """Immutable snapshot of what a `Service` is doing.

    Attributes
    ----------
    max_failures : int
        The service's `Service.max_failures`, to compare with
        `consecutive_failures`.
    state : State
        What the worker is doing.
    stopping : bool
        Whether `Service.stop` or `Service.cancel` was called, or the service
        gave up.
    completed : int
        Number of tasks that have succeeded.
    consecutive_failures : int
        Number of failed attempts at the current task or preparation, or at
        the last one run if the worker is between them.
    lifetime_failures : int
        Number of failed attempts since the service was created.
    error : BaseException or None
        The most recent error. The next task that returns, or a preparation
        that succeeds after failing, clears it.
    retry_at : float or None
        While the worker is backing off, the `time.monotonic` value at which
        the next attempt is due. If async tasks or `Service.teardown` are
        still running then, the attempt starts after they finish.
    failure_behavior : FailureBehavior
        The service's `Service.failure_behavior`.
    """

    max_failures: int
    state: State = State.PENDING
    stopping: bool = False
    completed: int = 0
    consecutive_failures: int = 0
    lifetime_failures: int = 0
    error: BaseException | None = None
    retry_at: float | None = None
    failure_behavior: FailureBehavior = FailureBehavior.STRICT

    @property
    def is_finished(self) -> bool:
        """Whether the state is ``STOPPED`` or ``FAILED``."""
        return self.state in (State.STOPPED, State.FAILED)

    @property
    def accepting(self) -> bool:
        """Whether the service has not begun to stop."""
        return not (self.stopping or self.is_finished)

    @property
    def retry_in(self) -> float | None:
        """Seconds until the next attempt, or None if not backing off."""
        if self.retry_at is None:
            return None
        return max(0.0, self.retry_at - time.monotonic())

    def __str__(self) -> str:
        """Return a short, human-readable summary."""
        text = f"{self.state}, {self.completed} done"
        if self.stopping and not self.is_finished:
            text += ", stopping"
        if self.retry_in is not None:
            text += (
                f", retry {self.consecutive_failures}/{self.max_failures} "
                f"in {self.retry_in:.0f}s ({self.failure_behavior})"
            )
        if self.error is not None:
            text += f", {self.error!r}"
        return text


class ServiceCancelledException(BaseException):
    """Raised inside a task to interrupt it after `Service.cancel`.

    `Service.checkpoint` and `Service.sleep` raise it. It derives from
    `BaseException`, so ``except Exception`` does not swallow it. Tasks that
    catch it to clean up must re-raise it.
    """


class Unrecoverable(BaseException):
    """Mark an `Exception` as one that must not be retried.

    Raise it on the worker, around the error that explains the failure::

        raise Unrecoverable(ValueError("bad input"))

    The service unwraps it: futures, `Status.error` and the log get `error`
    itself, with ``from``, context and traceback carried over as if it had
    been raised there. Raised in a task, it fails the task at once, without
    retries, and `Service.failure_behavior` applies. Raised in `Service.setup`,
    `PollingService.poll`, `Service.teardown` or a future's done callback, it
    fails the service.

    It derives from `BaseException`, so ``except Exception`` does not swallow
    it. Don't catch it.

    Parameters
    ----------
    error : Exception
        The error to report.

    See Also
    --------
    CANCEL : Drop a task without an error.
    """

    def __init__(self, error: Exception):
        if not isinstance(error, Exception):
            raise TypeError("Unrecoverable must wrap an Exception")
        super().__init__(error)
        self.error = error


class _Mode(IntEnum):
    """How far the service has been told to stop. It only ever rises.

    Attributes
    ----------
    RUN
        Normal operation.
    DRAIN
        Give every queued task one last round.
    ABORT
        Finish the current attempt, and cancel the rest.
    CANCEL
        As ABORT, and also interrupt the current attempt.
    """

    RUN = 0
    DRAIN = 1
    ABORT = 2
    CANCEL = 3


@dataclass(slots=True)
class _BaseJob:
    """What every queued task carries. Use `_SyncJob` or `_AsyncJob`."""

    future: Future
    failures: int = field(default=0, kw_only=True)
    """Failed attempts since the task last ran cleanly."""
    final: bool = field(default=False, kw_only=True)
    """Whether the current turn refuses `REQUEUE`."""
    error: BaseException | None = field(default=None, kw_only=True)
    """The error of the last failed attempt."""


@dataclass(slots=True)
class _SyncJob(_BaseJob):
    """A queued ``def`` task."""

    task: Callable[[], object]


@dataclass(slots=True)
class _AsyncJob(_BaseJob):
    """A queued ``async def`` task."""

    task: Callable[[], Coroutine[Any, Any, object]]


type _Job = _SyncJob | _AsyncJob


@dataclass(slots=True)
class _Round:
    """The state of one round. Worker only."""

    jobs: deque[_Job] = field(default_factory=deque)
    """Jobs still to have their turn."""
    final: bool = False
    """Whether this round refuses `REQUEUE`."""
    ready: bool = False
    """Whether preparation has succeeded and nothing has been torn down since."""
    failures: int = 0
    """Failed preparations in a row."""


@dataclass(slots=True)
class _Recovery:
    """What to do after a failure, once nothing is running. Worker only."""

    retry_at: float = -math.inf
    """The `time.monotonic` value at which to carry on."""
    wait: bool = False
    """Whether anything is going to be retried, after a backoff."""
    preparing: bool = False
    """Whether preparation failed, so every job in the round is affected."""
    retries: deque[_Job] = field(default_factory=deque)
    """Failed jobs to run again."""
    failed: deque[tuple[_Job, BaseException]] = field(default_factory=deque)
    """Jobs that are out of attempts, to be given their error."""


async def _capture(awaitable: Awaitable[object]) -> _Outcome:
    """Await, and return the outcome instead of raising it.

    This keeps `KeyboardInterrupt` and `SystemExit` from escaping through the
    event loop, so that they reach the worker like any other error.
    """
    try:
        return await awaitable, None
    except BaseException as e:  # noqa: BLE001
        return None, e


def _collapse(error: BaseException) -> BaseException:
    """Pick the control exception out of a group, as `asyncio.TaskGroup` raises.

    A group that holds anything that would crash the worker is returned as is.
    """
    if not isinstance(error, BaseExceptionGroup) or isinstance(error, Exception):
        return error
    handled = (Exception, Unrecoverable, ServiceCancelledException)
    _, others = error.split(handled)
    if others is not None:
        return error
    for kind in (ServiceCancelledException, Unrecoverable):
        found, _ = error.split(kind)
        if found is not None:
            leaf: BaseException = found
            while isinstance(leaf, BaseExceptionGroup):
                leaf = leaf.exceptions[0]
            return leaf
    return error


# The async overload must be first: the other one also matches ``async def``.
@overload
def background[S: "Service", **P, R](
    func: Callable[Concatenate[S, P], Coroutine[Any, Any, R | Directive]],
) -> Callable[Concatenate[S, P], Future[R]]: ...
@overload
def background[S: "Service", **P, R](
    func: Callable[Concatenate[S, P], R | Directive],
) -> Callable[Concatenate[S, P], Future[R]]: ...


def background[S: "Service", **P, R](
    func: Callable[
        Concatenate[S, P], R | Directive | Coroutine[Any, Any, R | Directive]
    ],
) -> Callable[Concatenate[S, P], Future[R]]:
    """Make a `Service` method run on the worker thread.

    Calling the decorated method queues the call and returns a `Future` at
    once. The future holds the method's return value, or its last exception
    once retries end. Until then it stays pending, so the caller can give up
    with ``future.cancel()`` at any time.

    The service cancels the future if it drops the task: when the task returns
    `CANCEL`, or `REQUEUE` with no further round to come, and on
    ``stop(drain=False)`` or `Service.cancel`. An ``async def`` task that
    raises `asyncio.CancelledError` is cancelled too.

    Parameters
    ----------
    func : callable
        The method to wrap, which may be ``async def``. Its first argument
        must be a `Service` instance, so it cannot be a `staticmethod` or
        `classmethod`. It may return `REQUEUE` or `CANCEL` in place of a
        result.

    Returns
    -------
    callable
        A method with the same parameters as `func` that returns a `Future`
        for its result. The future never holds a `Directive`.

    Raises
    ------
    queue.ShutDown
        Raised by the returned method when the service is stopping.
    RuntimeError
        Raised by the returned method if the service was never started.

    Warnings
    --------
    Waiting on a future from inside a task of the same service deadlocks.
    An ``async def`` task that awaits one (with `asyncio.wrap_future`) can
    also deadlock, when a failure or a polling schedule holds the new task
    back.
    """

    @functools.wraps(func)
    def enqueue(self: S, /, *args: P.args, **kwargs: P.kwargs) -> Future[R]:
        future: Future[R] = Future()
        if inspect.iscoroutinefunction(func):
            job = _AsyncJob(future, functools.partial(func, self, *args, **kwargs))
        else:
            job = _SyncJob(future, functools.partial(func, self, *args, **kwargs))
        self._submit(job)
        return future

    return enqueue


def _cancel(future: Future) -> None:
    """Cancel a pending future and wake its waiters. Call once per job."""
    try:
        future.cancel()
    finally:  # a done callback can raise, and the waiters must still wake
        if future.cancelled():
            future.set_running_or_notify_cancel()


def _settle(
    future: Future, result: object = None, error: BaseException | None = None
) -> None:
    """Give `future` its outcome, unless it has one or the caller cancelled it."""
    if future.done() and not future.cancelled():
        return
    if not future.set_running_or_notify_cancel():
        return
    if error is None:
        future.set_result(result)
    else:
        future.set_exception(error)


def _unwrap(fatal: Unrecoverable) -> Exception:
    """Log the error inside `fatal`, and return it for the affected futures.

    The wrapper is only a carrier, so what the task attached to it moves onto
    the error: ``from`` (or ``from None``), the exception being handled, and the
    traceback. An error that was already raised keeps what it has.
    """
    error = fatal.error
    if error.__traceback__ is None:
        error.__traceback__ = fatal.__traceback__
    if fatal.__cause__ is not None or fatal.__suppress_context__:
        if fatal.__cause__ is not error:  # `raise Unrecoverable(e) from e`
            error.__cause__ = fatal.__cause__
    elif error.__context__ is None and fatal.__context__ is not error:
        error.__context__ = fatal.__context__
    _logger.error("unrecoverable error", exc_info=error)
    return error


class Service:
    """Base class for services that run queued tasks on a dedicated thread.

    Subclass it, decorate the methods that should run on the worker with
    `background`, and override `setup`, `teardown` and `on_status` as needed.
    Use the service in a ``with`` block, or call `start` and later `stop`.

    Tasks start in queue order. Plain ``def`` tasks run one at a time, and
    ``async def`` tasks overlap while they await. Anything that raises an
    `Exception` is retried with exponential backoff, after a teardown and a
    fresh setup, so tasks must be safe to repeat. A task can also return
    `REQUEUE` to run again later, return `CANCEL` to be dropped, or raise
    `Unrecoverable` to fail without a retry.

    Parameters
    ----------
    max_failures : int, default 5
        Maximum number of attempts, including the first.
    failure_behavior : FailureBehavior, default FailureBehavior.STRICT
        What the service does when something fails `max_failures` times.
    backoff : float, default 0.5
        Seconds from a failure to the first retry. The wait doubles after
        each further failure.
    max_backoff : float, default 30.0
        Upper limit on the wait, in seconds.
    interval : float, default 0.5
        Seconds from the start of one scheduled round to the next.
    daemon : bool, default False
        Whether the worker and status threads are daemon threads. A service
        that was not stopped keeps the interpreter alive unless this is true,
        and then it is cut off at exit: running and queued tasks are lost, and
        `teardown` does not run.

    Attributes
    ----------
    status : Status
        The latest status.

    Raises
    ------
    ValueError
        If `max_failures` is less than 1, `backoff` is negative or not
        finite, or `max_backoff` or `interval` is outside 0 to
        `threading.TIMEOUT_MAX`.

    See Also
    --------
    background : Make a method run on the worker.
    PollingService : Fetch shared state before each round.
    Status : What `status` reports.

    Notes
    -----
    The worker runs tasks in rounds. New tasks run as soon as the worker is
    free. A requeued task waits for the next *scheduled* round, which is due
    `interval` after the last one started, and new tasks don't bring it
    forward. A scheduled round takes the requeued tasks, then any new ones. If
    a round overruns, the next starts as soon as it ends, and the schedule
    slips.

    ``async def`` tasks, `setup`, `teardown` and `PollingService.poll` share
    one event loop on the worker thread. Tasks interleave only at ``await``,
    so attributes they share need no locks, though they can change across an
    ``await``. An awaiting task does not hold up its round, and can finish
    during a later one. Anything that blocks, including a plain ``def`` task,
    stops every task until it returns. There is no limit on how many tasks can
    be awaiting at once.

    After a failure, no new attempts start. Tasks that are already awaiting
    run to completion, and can still succeed, and only then does `teardown`
    run. So `setup` and `teardown` never run while a task is in progress.

    A failure in `setup` belongs to no single task: after `max_failures` in a
    row, every task in the round still waiting for its turn gets the
    exception. A failure in a task counts against that task alone. In both
    cases `failure_behavior` then decides whether the whole service gives up.

    Examples
    --------
    >>> class Mailer(Service):
    ...     conn = None
    ...
    ...     def setup(self) -> None:
    ...         self.conn = connect()
    ...
    ...     def teardown(self) -> None:
    ...         if self.conn:
    ...             self.conn.close()
    ...             self.conn = None
    ...
    ...     @background
    ...     def send(self, message: str) -> None | Directive:
    ...         try:
    ...             self.conn.send(message)
    ...         except RateLimited:
    ...             return REQUEUE
    >>> with Mailer() as mailer:
    ...     future = mailer.send("hello")  # returns at once
    """

    def __init__(
        self,
        *,
        max_failures: int = 5,
        failure_behavior: FailureBehavior = FailureBehavior.STRICT,
        backoff: float = 0.5,
        max_backoff: float = 30.0,
        interval: float = 0.5,
        daemon: bool = False,
    ):
        if max_failures < 1:
            raise ValueError("max_failures must be >= 1")
        if not math.isfinite(backoff) or backoff < 0:
            raise ValueError("backoff must be finite and >= 0")
        if not 0 <= max_backoff <= TIMEOUT_MAX:
            raise ValueError(f"max_backoff must be between 0 and {TIMEOUT_MAX}")
        if not 0 <= interval <= TIMEOUT_MAX:
            raise ValueError(f"interval must be between 0 and {TIMEOUT_MAX}")

        self.max_failures = max_failures
        self.failure_behavior = FailureBehavior(failure_behavior)
        self.backoff = backoff
        self.max_backoff = max_backoff
        self.interval = interval
        self.daemon = daemon

        self._status_lock = Lock()
        """Lock that keeps `_status` and `_statuses` in step."""
        self._status = Status(
            max_failures=self.max_failures,
            failure_behavior=self.failure_behavior,
        )
        self._statuses: Queue[Status] = Queue()
        """Statuses waiting for `on_status`, oldest first."""
        self._statuses.put(self._status)  # report the initial status

        self._wake = Condition()
        """Guards `_inbox`, `_mode`, `_poked`, and `_loop`. Can wake the worker."""
        self._inbox: deque[_Job] = deque()
        """New jobs, which have not had a turn."""
        self._mode = _Mode.RUN
        """Current execution mode of the service."""
        self._poked = False
        """Set, with `_wake` held, when the worker has something to look at."""
        self._loop: asyncio.AbstractEventLoop | None = None
        """The worker's event loop, made when first needed. Set with `_wake` held"""

        # Worker only.
        self._round = _Round()
        """The state of the current round."""
        self._waiting: deque[_Job] = deque()
        """Requeued jobs, for the next scheduled round."""
        self._due = -math.inf
        """The `time.monotonic` value at which a scheduled round is due."""
        self._failed = False
        """Whether the service has failed and the worker must exit."""
        self._is_set_up = False
        """Whether `setup` has run, successfully or not."""
        self._tearing_down = False
        """Whether `teardown` is running."""
        # Async
        self._woken = asyncio.Event()
        """Ends a wait that is running the event loop."""
        self._running: dict[asyncio.Task[_Outcome], _AsyncJob] = {}
        """Async tasks that have started and not finished."""
        self._finished: deque[tuple[_AsyncJob, object, BaseException | None]] = deque()
        """Outcomes of async tasks that are still to be dealt with."""
        self._preparing: asyncio.Task[_Outcome] | None = None
        """The async `setup` or `poll` that is running."""
        self._recovery: _Recovery | None = None
        """Set after a failure, until the worker has dealt with it."""
        # Startup
        self._start_lock = RLock()
        """Makes `start` and `__enter__` atomic. Reentrant, as one calls the other."""
        self._started = False
        """Whether `start` has been called."""
        self._entered = False
        """Whether `__enter__` has been called."""
        # Threads
        name = type(self).__name__
        self._worker = Thread(
            target=self._work,
            name=name,
            daemon=daemon,
        )
        """Thread that runs the tasks."""
        self._notifier = Thread(
            target=self._deliver,
            name=f"{name}-status",
            daemon=daemon,
        )
        """Thread that calls `on_status`, one status at a time, in order."""

    # ---- override these ----

    def setup(self) -> Coroutine[Any, Any, None] | None:
        """Prepare whatever the tasks need. May be ``async def``.

        Runs on the worker before the first attempt, and again before the
        next attempt after any failure. The default does nothing.

        Raises
        ------
        Exception
            Any `Exception` counts as a failed attempt.
        """

    def teardown(self) -> Coroutine[Any, Any, None] | None:
        """Release whatever `setup` acquired. May be ``async def``.

        Runs on the worker after a failure, once no task is still running, and
        when the service stops, but only if `setup` has run. It must cope with a `setup` that
        failed part way. The default does nothing.

        Notes
        -----
        An `Exception` is logged and otherwise ignored. Any other
        `BaseException` crashes the worker and fails the service, even
        during shutdown. `checkpoint` and `sleep` cannot be used here.
        """

    def on_status(self, status: Status) -> None:
        """Receive the initial status, then each change to it.

        The default does nothing.

        Parameters
        ----------
        status : Status
            The status at the time of the change. By the time this runs,
            `Service.status` may be newer.

        Notes
        -----
        Calls happen one at a time, in the order of the changes, on a thread of
        their own, so a slow callback delays later calls but not the worker. Any
        exception, even a `BaseException`, is logged and otherwise ignored.

        Do not call `join` from here. Check ``status.is_finished`` instead.

        This must be a plain ``def``: it runs outside the event loop.
        """

    # ---- public API ----

    @property
    def status(self) -> Status:
        """The latest status."""
        return self._status

    def start(self) -> None:
        """Start running tasks.

        It is safe to call from several threads: one call starts the service,
        and the others raise once it has.

        Raises
        ------
        RuntimeError
            If the service was already started, or a thread can't start.
        """
        with self._start_lock:
            if self._started:
                raise RuntimeError(f"{type(self).__name__} was already started")
            self._started = True
            try:
                self._notifier.start()
                self._worker.start()
            except BaseException as e:
                self._request(_Mode.CANCEL)  # so that later calls raise ShutDown
                self._update(state=State.FAILED, error=e)
                self._cancel_queued()
                self._statuses.shutdown()
                raise

    @background
    def warm_up(self) -> None:
        """Queue a task that does nothing, so that `setup` is guaranteed to run.

        Returns
        -------
        concurrent.futures.Future
            Resolves to None once this task has run.
        """

    def stop(self, *, drain: bool = True) -> None:
        """Ask the service to stop, without waiting for it.

        Parameters
        ----------
        drain : bool, default True
            If True, give every queued task one last round, starting at once.
            Failures are still retried, but a task that returns `REQUEUE` is
            cancelled. If False, finish only the attempts that are running and
            cancel the rest.

        See Also
        --------
        cancel : Stop and also interrupt any running tasks.
        join : Wait for the service to stop.
        """
        self._request(_Mode.DRAIN if drain else _Mode.ABORT)

    def cancel(self) -> None:
        """Stop without draining, and interrupt any running tasks.

        This is ``stop(drain=False)``, but `checkpoint` and `sleep` in a
        running task also raise `ServiceCancelledException`, and async tasks,
        `setup` and `poll` are cancelled where they await, as by
        `asyncio.Task.cancel`.
        """
        self._request(_Mode.CANCEL)

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the worker to exit and for `on_status` to catch up.

        Parameters
        ----------
        timeout : float or None, default None
            Maximum total seconds to wait. None waits indefinitely.

        Returns
        -------
        bool
            False if the timeout expired first, otherwise True.

        Raises
        ------
        RuntimeError
            If the service was never started, or if called from `on_status`, which
            would deadlock.
        Unrecoverable
            If called on the worker thread, which would deadlock. It wraps a
            `RuntimeError`.

        Warnings
        --------
        `on_status` must not wait on a thread that is blocked here.
        """
        if current_thread() is self._notifier:
            name = type(self).__name__
            raise RuntimeError(
                f"{name}.join() was called from inside {name}.on_status(), which "
                f"would deadlock. Check `status.is_finished` in on_status() instead, "
                f"or call join() from another thread."
            )
        if current_thread() is self._worker:
            name = type(self).__name__
            raise Unrecoverable(
                RuntimeError(
                    f"{name}.join() was called on its own worker thread (by a "
                    f"task, setup(), poll(), teardown() or a done callback), "
                    f"which would deadlock."
                )
            )
        deadline = None if timeout is None else time.monotonic() + timeout
        self._worker.join(timeout)
        if deadline is not None:
            timeout = max(0.0, deadline - time.monotonic())
        self._notifier.join(timeout)
        return not (self._worker.is_alive() or self._notifier.is_alive())

    def __enter__(self) -> Self:
        """Start the service, if needed, and return it.

        Raises
        ------
        RuntimeError
            If the service was already entered, even if that block has ended,
            or a thread can't start.
        """
        with self._start_lock:
            if self._entered:
                raise RuntimeError(
                    f"{type(self).__name__} was already used in a `with` block"
                )
            self._entered = True
            if not self._started:
                self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """Drain the queue, or cancel if the block raised, then `join`.

        If stopping or waiting is itself interrupted, for example by Ctrl+C
        during the drain, the service is cancelled and the interruption
        propagates.
        """
        if exc_type is not None:
            self.cancel()
            self.join()
            return

        try:
            self.stop()
            self.join()
        except BaseException:
            self.cancel()
            raise

    # ---- for use inside tasks ----

    def checkpoint(self) -> None:
        """Mark a point where `cancel` can interrupt the running task.

        Raises
        ------
        ServiceCancelledException
            If `cancel` has been called.
        RuntimeError
            If called from outside the worker thread, or from `teardown`.

        See Also
        --------
        sleep : A delay that `cancel` can interrupt.
        """
        self.sleep(0)

    def sleep(self, seconds: float) -> None:
        """Wait, unless `cancel` interrupts the wait.

        This blocks every task. In an ``async def`` task, use
        ``await asyncio.sleep(seconds)`` instead.

        Parameters
        ----------
        seconds : float
            How long to wait. ``math.inf`` waits until `cancel`.

        Raises
        ------
        ServiceCancelledException
            If `cancel` is called before or during the wait.
        RuntimeError
            If called from outside the worker thread, or from `teardown`.
        """
        if current_thread() is not self._worker:
            raise RuntimeError(
                "checkpoint() and sleep() can only be called from a @background task."
            )
        if self._tearing_down:
            raise RuntimeError("checkpoint() and sleep() can't be used in teardown()")
        seconds = min(seconds, TIMEOUT_MAX)  # longer waits overflow
        with self._wake:
            if self._wake.wait_for(lambda: self._mode is _Mode.CANCEL, seconds):
                raise ServiceCancelledException

    # ---- hooks for subclasses in this module ----

    def _next_start(self) -> float:
        """Return when queued tasks can next run, as a `time.monotonic` value.

        New tasks can run at once. Requeued ones wait for the schedule.
        Called with `_wake` held.
        """
        return -math.inf if self._inbox else self._due

    def _refresh(self) -> None:
        """Fetch anything a round needs after `setup`. The default does nothing."""

    # ---- internals ----

    @property
    def _aborting(self) -> bool:
        """Whether to take no more tasks and not retry."""
        return self._mode >= _Mode.ABORT

    def _request(self, mode: _Mode) -> None:
        """Move to `mode`, unless the service is already further along."""
        with self._wake:
            previous = self._mode
            self._mode = max(previous, mode)
            # Published before the worker can see the new mode and exit.
            self._update(stopping=True)
            if previous < self._mode == _Mode.CANCEL and self._loop:
                self._loop.call_soon_threadsafe(self._cancel_running)
            self._notify()

    def _update(self, **changes) -> None:
        """Apply `changes` to the status, and queue it for `on_status` if it changed."""
        with self._status_lock:
            status = replace(self._status, **changes)
            if status == self._status:
                return
            self._status = status
            self._statuses.put(status)

    def _deliver(self) -> None:
        """Pass each queued status to `on_status` until the queue shuts down."""
        while True:
            try:
                status = self._statuses.get()
            except ShutDown:
                return
            try:
                self.on_status(status)
            except BaseException:  # losing this thread would lose the rest
                _logger.exception("on_status failed")

    def _submit(self, job: _Job) -> None:
        """Queue a new task.

        Raises
        ------
        queue.ShutDown
            If the service is stopping, unless the caller is a task on the
            worker and the service is draining.
        RuntimeError
            If the service was never started.
        """
        with self._wake:
            draining_task = (
                current_thread() is self._worker and self._mode is _Mode.DRAIN
            )
            if self._mode is not _Mode.RUN and not draining_task:
                raise ShutDown
            if not self._started:
                raise RuntimeError(
                    f"call {type(self).__name__}.start() or use a `with` block "
                    f"before queuing tasks"
                )
            self._inbox.append(job)
            self._notify()

    def _notify(self) -> None:
        """Wake the worker. Called with `_wake` held."""
        self._poked = True
        self._wake.notify_all()
        if self._loop:
            self._loop.call_soon_threadsafe(self._woken.set)

    def _event_loop(self) -> asyncio.AbstractEventLoop:
        """Return the worker's event loop, making it if need be."""
        if self._loop is None:
            loop = asyncio.new_event_loop()
            with self._wake:
                self._loop = loop
        return self._loop

    def _pause(self, timeout: float | None, until: Callable[[], object]) -> None:
        """Wait until `until` is true or `timeout` passes, running async tasks."""
        if self._loop is None:
            with self._wake:
                self._wake.wait_for(until, timeout)
        else:
            self._loop.run_until_complete(self._pause_async(timeout, until))
            self._flush()

    async def _pause_async(
        self, timeout: float | None, until: Callable[[], object]
    ) -> None:
        """The part of `_pause` that runs on the event loop."""
        try:
            async with asyncio.timeout(timeout):
                while True:
                    self._woken.clear()
                    if until():
                        return
                    await self._woken.wait()
        except TimeoutError:
            pass

    def _breathe(self) -> None:
        """Let async tasks that are ready take a step."""
        if not self._running:
            return

        assert self._loop is not None
        self._loop.run_until_complete(asyncio.sleep(0))
        self._flush()

    def _flush(self) -> None:
        """Run the loop until every task that is done has had its callback run."""
        assert self._loop is not None
        while any(task.done() for task in self._running):
            self._loop.run_until_complete(asyncio.sleep(0))

    def _next_round(self) -> bool:
        """Wait until a round can start, then set up `_round`.

        Returns early, without a new round, if an async task finishes.

        Returns
        -------
        bool
            False if the service is stopping and there is nothing left to do.
        """
        while not self._finished:
            with self._wake:
                self._poked = False
                pending = bool(self._inbox or self._waiting)
                delay = None
                if self._mode is not _Mode.RUN:
                    if pending:
                        break
                    if not self._running:
                        return False
                    state = State.WORKING
                elif pending:
                    delay = min(self._next_start() - time.monotonic(), TIMEOUT_MAX)
                    if delay <= 0:
                        break
                    state = State.WORKING if self._running else State.WAITING
                else:
                    state = State.WORKING if self._running else State.IDLE
                self._update(state=state, retry_at=None)
            self._pause(delay, lambda: self._poked or self._finished)
        else:
            return True

        with self._wake:
            now = time.monotonic()
            final = self._mode is not _Mode.RUN
            jobs: deque[_Job] = deque()
            if final or now >= self._due:  # a scheduled round
                jobs, self._waiting = self._waiting, jobs
                # Set before the work starts, so the work doesn't add drift.
                self._due = now + self.interval
            jobs.extend(self._inbox)
            self._inbox.clear()
            self._round = _Round(jobs, final=final)
            return True

    def _work(self) -> None:
        """Run rounds until no tasks are left, then shut the service down.

        This is the worker's main loop. Anything that escapes it, whether
        from a task or from shutting down, fails the service. Whatever
        happens, the final state is published and the status queue is shut
        down, so that the notifier can finish.
        """
        try:
            try:
                while True:
                    self._collect()
                    if self._recovery:
                        self._recover()
                    elif self._round.jobs:
                        self._step()
                        self._breathe()
                    elif not self._next_round():
                        break
            finally:
                self._shut_down()
        except BaseException as e:
            # If shutting down raises after a crash, this is the later error;
            # the first one is kept as its __context__.
            self._failed = True
            self._update(state=State.FAILED, error=e, retry_at=None)
            raise
        finally:
            state = State.FAILED if self._failed else State.STOPPED
            self._update(state=state, retry_at=None)
            self._statuses.shutdown()  # the notifier delivers what's left

    def _shut_down(self) -> None:
        """Refuse new tasks, cancel any left over, and run `teardown` if needed.

        Async tasks that are still running, after a crash, are left to finish.
        """
        self._request(_Mode.ABORT)
        self._cancel_queued()  # only finds any after a crash
        while self._recovery or self._running or self._finished:
            try:
                self._abandon_recovery()
                self._pause(None, lambda: self._finished or not self._running)
                self._collect()
            except BaseException as e:
                _logger.exception("task failed during shutdown")
                self._failed = True
                self._update(error=e)
        try:
            self._teardown_if_needed()
        finally:
            self._close_loop()

    def _close_loop(self) -> None:
        """Finish off anything tasks left on the event loop, and close it."""
        with self._wake:
            loop, self._loop = self._loop, None
        if loop is None:
            return
        try:
            leftover = asyncio.all_tasks(loop)
            for task in leftover:
                task.cancel()
            if leftover:
                loop.run_until_complete(
                    asyncio.gather(*leftover, return_exceptions=True)
                )
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.run_until_complete(loop.shutdown_default_executor())
        finally:
            loop.close()

    def _cancel_queued(self) -> None:
        """Cancel every job that is still queued.

        A done callback that raises fails the service, but the other jobs are
        still cancelled.
        """
        for jobs in (self._round.jobs, self._waiting, self._inbox):
            while jobs:
                try:
                    _cancel(jobs.popleft().future)
                except Unrecoverable as fatal:
                    self._failed = True
                    self._update(error=_unwrap(fatal))
                except BaseException as e:
                    _logger.exception("done callback failed")
                    self._failed = True
                    self._update(error=e)

    def _step(self) -> None:
        """Deal with the next job in the round, or prepare for it."""
        jobs = self._round.jobs
        job = None
        try:
            if self._aborting or jobs[0].future.cancelled():
                _cancel(jobs.popleft().future)
            elif not self._round.ready:
                self._prepare()
            else:
                job = jobs.popleft()
                if self._attempt(job):
                    refused, job = job, None  # the handlers must not touch it
                    _cancel(refused.future)
        except ServiceCancelledException:
            self._request(_Mode.CANCEL)  # the next steps cancel the rest
            if job:
                _cancel(job.future)
        except Unrecoverable as fatal:
            # From setup, poll, or a done callback. _finish handles a task's own.
            error = _unwrap(fatal)
            self._fail_all(deque([job]) if job else jobs, error)
            raise error from None
        except BaseException as e:
            self._fail_all(deque([job]) if job else jobs, e)
            raise

    def _prepare(self) -> None:
        """Make one attempt to get ready for the next turn."""
        current = self._round
        self.checkpoint()
        self._update(
            state=State.WORKING,
            retry_at=None,
            consecutive_failures=current.failures or current.jobs[0].failures,
        )
        try:
            self._ensure_set_up()
            self._refresh()
        except Exception as e:
            _logger.exception("preparation failed")
            current.failures += 1
            recovery = self._handle_failure(e, current.failures)
            recovery.preparing = True
            if current.failures >= self.max_failures:
                while current.jobs:
                    recovery.failed.append((current.jobs.popleft(), e))
                current.failures = 0
            return
        if current.failures:
            current.failures = 0
            self._update(consecutive_failures=0, error=None)
        current.ready = True

    def _attempt(self, job: _Job) -> bool:
        """Start an attempt at a job. A plain one also finishes here.

        Returns
        -------
        bool
            True if the job's future must be cancelled. See `_finish`.
        """
        self.checkpoint()
        self._update(
            state=State.WORKING,
            retry_at=None,
            consecutive_failures=job.failures,
        )
        job.final = self._round.final
        try:
            result = job.task()
        except (Exception, Unrecoverable, ServiceCancelledException) as e:  # noqa: BLE001
            return self._finish(job, None, e)
        if not inspect.iscoroutine(result):
            return self._finish(job, result, None)
        if isinstance(job, _SyncJob):  # an async method behind a plain decorator
            job = _AsyncJob(
                job.future,
                # it has just returned a coroutine, so it will on a retry
                cast("Callable[[], Coroutine[Any, Any, object]]", job.task),
                failures=job.failures,
                final=job.final,
                error=job.error,
            )
        self._start_async(job, result)
        return False

    def _start_async(self, job: _AsyncJob, coroutine: Coroutine) -> None:
        """Run a job's coroutine on the event loop."""
        task = self._event_loop().create_task(_capture(coroutine))
        self._running[task] = job
        task.add_done_callback(functools.partial(self._on_task_done, coroutine))
        if self._mode is _Mode.CANCEL:  # requested before there was a loop to tell
            task.cancel()

    def _on_task_done(
        self,
        coroutine: Coroutine[Any, Any, object],
        task: asyncio.Task[_Outcome],
    ) -> None:
        """Set an async task's outcome aside for the worker. Runs on the loop."""
        job = self._running.pop(task)
        if task.cancelled():  # before it could start
            coroutine.close()
            result, error = None, asyncio.CancelledError()
        else:
            result, error = task.result()
        self._finished.append((job, result, error))
        self._woken.set()

    def _cancel_running(self) -> None:
        """Cancel whatever is awaiting. Runs on the event loop."""
        for task in (*self._running, self._preparing):
            if task:
                task.cancel()

    def _collect(self) -> None:
        """Deal with the async tasks that have finished."""
        while self._finished:
            job, result, error = self._finished.popleft()
            try:
                if self._finish(job, result, error):
                    refused, job = job, None
                    _cancel(refused.future)
            except Unrecoverable as fatal:  # from a done callback
                error = _unwrap(fatal)
                self._fail_all(deque([job]) if job else self._round.jobs, error)
                raise error from None
            except BaseException as e:
                self._fail_all(deque([job]) if job else self._round.jobs, e)
                raise

    def _finish(self, job: _Job, result: object, error: BaseException | None) -> bool:
        """Deal with the outcome of an attempt.

        Returns
        -------
        bool
            True if the job's future must be cancelled: the job returned
            `CANCEL`, was cancelled, or asked for a `REQUEUE` that must be
            refused.

        Raises
        ------
        BaseException
            `error`, if it is one that crashes the worker.
        """
        if error is not None:
            error = _collapse(error)
        if isinstance(error, ServiceCancelledException):
            self._request(_Mode.CANCEL)
            return True
        if isinstance(job, _AsyncJob) and isinstance(error, asyncio.CancelledError):
            return True
        if isinstance(error, Unrecoverable):
            self._fail_job(job, _unwrap(error), retry=False)
            return False
        if isinstance(error, Exception):
            _logger.error("task failed", exc_info=error)
            self._fail_job(job, error)
            return False
        if error is not None:
            raise error

        job.failures = 0
        directive = result if isinstance(result, Directive) else None
        changes = {
            "completed": self._status.completed + (1 if directive is None else 0)
        }
        if not self._recovery:  # don't hide a failure that is being dealt with
            changes |= {"consecutive_failures": 0, "error": None}
        self._update(**changes)
        if directive is None:
            _settle(job.future, result)
        elif directive is CANCEL or job.final or self._aborting:
            return True
        else:
            self._waiting.append(job)
        return False

    def _fail_job(self, job: _Job, error: Exception, *, retry: bool = True) -> None:
        """Count a failed attempt against `job`, and set it aside."""
        job.failures += 1
        job.error = error
        recovery = self._handle_failure(error, job.failures, retry=retry)
        if retry and job.failures < self.max_failures and not self._aborting:
            recovery.retries.append(job)
        else:
            recovery.failed.append((job, error))

    def _fail_all(self, jobs: deque[_Job], error: BaseException) -> None:
        """Give `error` to every job in `jobs`, emptying it."""
        while jobs:
            _settle(jobs.popleft().future, error=error)

    def _handle_failure(
        self,
        error: Exception,
        failures: int,
        *,
        retry: bool = True,
    ) -> _Recovery:
        """Record a failed attempt, and give up if that was the last one.

        Parameters
        ----------
        error : Exception
            The exception the attempt raised.
        failures : int
            Number of failed attempts in a row, including this one.
        retry : bool, default True
            False if this failure must not be retried.

        Returns
        -------
        _Recovery
            What `_recover` is to do about it.
        """
        can_retry = retry and failures < self.max_failures
        # The exponent is capped so that the float can't overflow.
        multiplier = 2.0 ** min(failures - 1, 1023)
        delay = min(self.backoff * multiplier, self.max_backoff)
        # The deadline is fixed before teardown, so teardown's time counts
        # towards the backoff and retry_at stays true.
        retry_at = time.monotonic() + delay
        counts = {
            "consecutive_failures": failures,
            "lifetime_failures": self._status.lifetime_failures + 1,
            "error": error,
        }
        if not self._recovery:
            self._recovery = _Recovery()
        recovery = self._recovery
        if can_retry:
            recovery.wait = True
            recovery.retry_at = max(recovery.retry_at, retry_at)
            self._update(state=State.BACKOFF, retry_at=recovery.retry_at, **counts)
        else:
            strict = self.failure_behavior is FailureBehavior.STRICT
            self._failed = self._failed or strict
            self._update(**counts)
            if strict:
                self._request(_Mode.ABORT)
        return recovery

    def _recover(self) -> None:
        """Let running tasks finish, tear down, and wait out the backoff.

        An abort cuts the wait short.
        """

        recovery = self._recovery
        if recovery is None:
            msg = "_recover expects self._recovery exists!"
            raise RuntimeError(msg)
        try:
            while self._running or self._finished:
                with self._wake:
                    self._poked = False
                if self._aborting:
                    self._cancel_queued()
                self._pause(None, lambda: self._finished or self._poked)
                self._collect()
            self._teardown_if_needed()
            while recovery.failed:
                job, error = recovery.failed.popleft()
                _settle(job.future, error=error)
            if recovery.wait:
                delay = max(0.0, recovery.retry_at - time.monotonic())
                self._pause(delay, lambda: self._aborting)
            if not self._aborting:
                self._round.jobs.extendleft(reversed(recovery.retries))
                recovery.retries.clear()
            self._abandon_recovery()
        except BaseException as e:
            affected = deque(job for job, _ in recovery.failed)
            affected.extend(recovery.retries)
            if recovery.preparing:
                affected.extend(self._round.jobs)
                self._round.jobs.clear()
            self._recovery = None
            self._fail_all(affected, e)
            raise

    def _abandon_recovery(self) -> None:
        """Give every job still set aside its error, and end the recovery."""
        recovery = self._recovery
        if not recovery:
            return
        while recovery.failed:
            job, error = recovery.failed.popleft()
            _settle(job.future, error=error)
        while recovery.retries:
            job = recovery.retries.popleft()
            _settle(job.future, error=job.error)
        self._recovery = None

    def _call(
        self,
        func: Callable[[], Coroutine[Any, Any, None] | None],
        *,
        cancellable: bool = True,
    ) -> None:
        """Call `setup`, `teardown` or `poll`, awaiting it if it is async."""
        result = func()
        if not inspect.isawaitable(result):
            return
        task = self._event_loop().create_task(_capture(result))
        if cancellable:
            self._preparing = task
            if self._mode is _Mode.CANCEL:
                task.cancel()
        try:
            assert self._loop is not None
            _, error = self._loop.run_until_complete(task)
        except asyncio.CancelledError as e:  # before it could start
            if inspect.iscoroutine(result):
                result.close()
            error = e
        finally:
            self._preparing = None
        if isinstance(error, asyncio.CancelledError) and self._mode is _Mode.CANCEL:
            raise ServiceCancelledException
        if error is not None:
            raise _collapse(error)

    def _ensure_set_up(self) -> None:
        """Run `setup` if it has not run since the last teardown."""
        if self._is_set_up:
            return
        self._is_set_up = True  # even if setup() fails part way
        self._call(self.setup)

    def _teardown_if_needed(self) -> None:
        """Run `teardown` if `setup` has run, logging any `Exception` it raises."""
        if not self._is_set_up:
            return
        self._round.ready = False
        self._is_set_up, self._tearing_down = False, True
        try:
            self._call(self.teardown, cancellable=False)
        except Unrecoverable as fatal:
            raise _unwrap(fatal) from None
        except Exception:
            _logger.exception("teardown failed")
        finally:
            self._tearing_down = False


class PollingService(Service):
    """A `Service` that runs `poll` before the tasks of each round.

    Use it when many tasks can share one expensive read, such as listing every
    job on a server. Override `poll` to store that state on ``self``, and have
    each task return `REQUEUE` until the state says it is done.

    Every round polls before its tasks run. New and requeued tasks alike wait
    for the next scheduled round, which is due `interval` after the last one
    started, so a task never sees state polled before it was queued. With no
    tasks, there is no polling. A failure in `poll` is handled like one in
    `setup`, and a task failure tears down, so `poll` runs again before the
    retry.

    It takes the parameters of `Service`, with a longer default `interval`.

    Parameters
    ----------
    interval : float, default 5.0
        Seconds from the start of one scheduled round to the next.

    See Also
    --------
    Service : Run tasks without a shared poll.

    Examples
    --------
    >>> class Jobs(PollingService):
    ...     def poll(self) -> None:
    ...         self.states = self.client.list_jobs()
    ...
    ...     @background
    ...     def wait_for(self, job_id: str) -> str | Directive:
    ...         state = self.states.get(job_id, "running")
    ...         return REQUEUE if state == "running" else state
    >>> with Jobs(interval=10) as jobs:
    ...     state = jobs.wait_for("abc").result()
    """

    def __init__(
        self,
        *,
        max_failures: int = 5,
        failure_behavior: FailureBehavior = FailureBehavior.STRICT,
        backoff: float = 0.5,
        max_backoff: float = 30.0,
        interval: float = 5.0,
        daemon: bool = False,
    ):
        super().__init__(
            max_failures=max_failures,
            failure_behavior=failure_behavior,
            backoff=backoff,
            max_backoff=max_backoff,
            interval=interval,
            daemon=daemon,
        )

    def poll(self) -> Coroutine[Any, Any, None] | None:
        """Fetch the state that tasks share. May be ``async def``.

        Async tasks from earlier rounds may still be running, and can see the
        new state when they resume.

        Runs on the worker, after `setup`. `checkpoint` and `sleep` work
        here. The default does nothing.

        Raises
        ------
        Exception
            Any `Exception` counts as a failed attempt.
        """

    def _next_start(self) -> float:
        return self._due  # new tasks wait too, so none sees stale state

    def _refresh(self) -> None:
        self._call(self.poll)
