"""Background services that run queued tasks on a single worker thread.

See `Service` for how to use them, and `PollingService` for work that is best
done in batches. Requires Python 3.13 or later.
"""

from __future__ import annotations

import functools
import logging
import math
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum, StrEnum
from queue import Queue, ShutDown
from threading import TIMEOUT_MAX, Condition, Lock, RLock, Thread, current_thread
from typing import Concatenate, Final, Self

_logger = logging.getLogger(__name__)

type _Task = Callable[[], object]


class Directive(Enum):
    """What a task can return, instead of a result, to tell the service what
    to do with it. The type of `REQUEUE` and `CANCEL`.

    Attributes
    ----------
    REQUEUE
        Give the task another turn later.
    CANCEL
        Cancel the task.
    """

    REQUEUE = "requeue"
    CANCEL = "cancel"


REQUEUE: Final = Directive.REQUEUE
"""Return this from a task to give it another turn later.

It is not a failure: nothing is torn down, and the task's count of failed
attempts starts over. The task waits for the next scheduled round. In a
stopping service's final round, or after ``stop(drain=False)`` or `cancel`,
the task's future is cancelled instead.
"""

CANCEL: Final = Directive.CANCEL
"""Return this from a task to cancel it, for good and without a retry.

Use it when the task finds that its work is no longer wanted or possible, and
repeating it would not help. It is not a failure: nothing is torn down, it
does not count as completed, and the task's count of failed attempts starts
over. The task's future is cancelled, as when the service drops it.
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
        The worker is waiting before it retries after a failure.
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
        The service's `Service.max_failures`, to compare against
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
        The most recent error. It is cleared by the next task that returns,
        or by a preparation that succeeds after failing.
    retry_at : float or None
        The `time.monotonic` value at which the next attempt is due, if the
        worker is backing off. If `Service.teardown` is still running then,
        the attempt starts as soon as it finishes.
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
    """Exception raised inside a task to abort it when the service is cancelled.

    `Service.checkpoint` and `Service.sleep` raise it after `Service.cancel`
    is called.

    Notes
    -----
    It derives from `BaseException`, so ``except Exception`` in a task does
    not swallow it. Code that catches it to clean up must re-raise it.
    """


class Unrecoverable(BaseException):
    """Wrapper that marks an `Exception` as one that must not be retried.

    Raise it on the worker (in a task, `Service.setup`, `PollingService.poll`
    or `Service.teardown`) around the error that explains the failure, for
    example ``raise Unrecoverable(ValueError("bad input"))``.

    The service unwraps it, so nothing outside the worker ever sees this
    class: futures, `Status.error` and the log get `error` itself. A task that
    raises it fails at once, without retries, and `failure_behavior` applies.
    Raised anywhere else on the worker it fails the service.

    Parameters
    ----------
    error : Exception
        The error to report.

    Raises
    ------
    TypeError
        If `error` is not an `Exception`.

    Attributes
    ----------
    error : Exception
        The wrapped error.

    Notes
    -----
    It derives from `BaseException`, so ``except Exception`` in a task does
    not swallow it and the task is not retried. Don't catch it.

    Chaining works as if `error` had been raised there: in
    ``raise Unrecoverable(error) from cause``, `cause` becomes
    ``error.__cause__``, and the exception being handled becomes its
    ``__context__``. The traceback is the one up to the ``raise``. An `error`
    that already has a traceback or context keeps it.
    """

    def __init__(self, error: Exception):
        if not isinstance(error, Exception):
            raise TypeError("Unrecoverable must wrap an Exception")
        super().__init__(error)
        self.error = error


class _Mode(IntEnum):
    """How far a service has been told to stop. It only ever goes up.

    Attributes
    ----------
    RUN
        Normal operation.
    DRAIN
        Give every queued task one last round.
    ABORT
        Finish the current attempt, and cancel the rest.
    CANCEL
        ABORT but also interrupt the current attempt.
    """

    RUN = 0
    DRAIN = 1
    ABORT = 2
    CANCEL = 3


@dataclass(slots=True)
class _Job:
    """A queued task."""

    future: Future
    task: _Task
    failures: int = 0
    """Failed attempts since the task last ran cleanly."""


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


def background[S: "Service", **P, R](
    func: Callable[Concatenate[S, P], R | Directive],
) -> Callable[Concatenate[S, P], Future[R]]:
    """Make a `Service` method run on the worker thread.

    Calling the decorated method queues the call and returns a `Future` at
    once.

    Parameters
    ----------
    func : callable
        The method to wrap. Its first argument must be a `Service` instance,
        so it cannot be a `staticmethod` or `classmethod`. It may return
        `REQUEUE` to be called again later, or `CANCEL` to be cancelled.

    Returns
    -------
    callable
        A method with the same parameters as `func` that returns a `Future`
        for its result. The future never holds a `Directive`.

    Raises
    ------
    queue.ShutDown
        Raised by the returned method when the service is stopping. A task on
        the worker can still queue more tasks while the service drains.
    RuntimeError
        Raised by the returned method if the service was never started.

    Warnings
    --------
    Waiting on a future from inside a task of the same service deadlocks.

    Notes
    -----
    The future holds the method's return value, or its last exception once
    retries end. It stays pending until then, so the caller can give up with
    ``future.cancel()`` at any time. A turn that is already running still
    finishes, and its result is thrown away.

    The future is also cancelled if the service drops the task: on
    ``stop(drain=False)`` or `Service.cancel`, when the task returns `CANCEL`,
    or when the task returns `REQUEUE` in the final round of a stopping
    service.
    """

    @functools.wraps(func)
    def enqueue(self: S, /, *args: P.args, **kwargs: P.kwargs) -> Future[R]:
        future: Future[R] = Future()
        self._submit(_Job(future, functools.partial(func, self, *args, **kwargs)))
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
    `background`, and optionally override `setup`, `teardown` and
    `on_status`.

    Use the service in a ``with`` block, or call `start` and later `stop`.
    A service can be started once, and entered by one ``with`` block.
    A started service that is never stopped keeps the interpreter from
    exiting, unless it is a `daemon`.

    The worker runs tasks in rounds, one task at a time. New tasks run as
    soon as the worker is free, in queue order. A task that returns `CANCEL` is
    finished with, and its future is cancelled. A task that returns `REQUEUE`
    waits for the next *scheduled* round, which is due `interval` after the
    last one started. New tasks don't bring it forward. A scheduled round
    takes the requeued tasks, then any new ones. If a round overruns, the
    next starts as soon as it ends, and the schedule slips. With no tasks,
    the worker sleeps.

    Anything that raises an `Exception` is retried with exponential backoff,
    after a teardown and a fresh setup, so tasks must be safe to repeat. A
    failure in `setup` belongs to no single task: after `max_failures` in a
    row, every task in the round still waiting for its turn gets the exception.
    A failure in a task counts against that task alone. In both cases
    `failure_behavior` then decides whether the whole service gives up.

    A task that knows that retrying cannot help raises `Unrecoverable` around
    its error. It is not retried, and `failure_behavior` applies at once. To
    cancel a task without an error, return `CANCEL`.

    Parameters
    ----------
    max_failures : int, default 5
        Maximum number of attempts, including the first.
    failure_behavior : FailureBehavior, default FailureBehavior.STRICT
        What the service does when something fails `max_failures` times.
    backoff : float, default 0.5
        Seconds from a failure to the first retry. The wait doubles after
        each further failure. Time spent in `teardown` counts towards it.
    max_backoff : float, default 30.0
        Upper limit on the wait, in seconds.
    interval : float, default 0.5
        Seconds from the start of one scheduled round to the next.
    daemon : bool, default False
        Whether the worker and status threads are daemon threads. The
        interpreter then exits without waiting for them, so a service that was
        not stopped is cut off: running and queued tasks are lost, and
        `teardown` does not run. Use ``with`` or `stop` for a clean exit.

    Raises
    ------
    ValueError
        If `max_failures` is less than 1, `failure_behavior` is not a
        `FailureBehavior` value, `backoff` is negative or not finite, or
        `max_backoff` or `interval` is outside 0 to `threading.TIMEOUT_MAX`.

    See Also
    --------
    background : Make a method run on the worker.
    PollingService : Fetch shared state before each round.
    Status : What `status` reports.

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
        """Guards `_inbox` and `_mode`, and wakes the worker."""
        self._inbox: deque[_Job] = deque()
        """New jobs, which have not had a turn."""
        self._mode = _Mode.RUN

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
        self._start_lock = RLock()
        """Makes `start` and `__enter__` atomic. Reentrant, as one calls the other."""
        self._started = False
        """Whether `start` has been called."""
        self._entered = False
        """Whether `__enter__` has been called."""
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

    def setup(self) -> None:
        """Prepare whatever the tasks need.

        Runs on the worker before the first attempt, and again before the
        next attempt after any failure. The default does nothing.

        Raises
        ------
        Exception
            Any `Exception` counts as a failed attempt.
        """

    def teardown(self) -> None:
        """Release whatever `setup` acquired.

        Runs on the worker after every failed attempt and when the service
        stops, but only if `setup` has run. It must cope with a `setup` that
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
            `self.status` may be newer.

        Notes
        -----
        Calls happen one at a time, in the order of the changes, on a thread
        of their own, so a slow callback delays later calls but not the
        worker. All exceptions, even BaseException, are logged and otherwise
        ignored.

        Do not call `join` from here, check ``status.is_finished`` instead.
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
            cancelled. If False, finish only the current attempt and cancel
            the rest.

        See Also
        --------
        cancel : Stop and also interrupt the running task.
        join : Wait for the service to stop.
        """
        self._request(_Mode.DRAIN if drain else _Mode.ABORT)

    def cancel(self) -> None:
        """Stop without draining, and interrupt the running task.

        This is ``stop(drain=False)``, but `checkpoint` and `sleep` in the
        running task also raise `ServiceCancelledException`.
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
            If called from `on_status`, which would deadlock, or if the
            service was never started.
        Unrecoverable
            If called from the worker thread, which would deadlock. It wraps a
            `RuntimeError`, which is what the affected futures receive. See
            `Unrecoverable`.

        Notes
        -----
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

        Parameters
        ----------
        seconds : float
            How long to wait. ``math.inf`` waits until `cancel`.

        Raises
        ------
        ServiceCancelledException
            If `cancel` is called before or during the wait. Code that
            catches it to clean up must re-raise it with a bare ``raise``,
            or the task keeps running.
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
            self._mode = max(self._mode, mode)
            # Published before the worker can see the new mode and exit.
            self._update(stopping=True)
            self._wake.notify_all()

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
            self._wake.notify_all()

    def _next_round(self) -> bool:
        """Wait until a round can start, then set up `_round`.

        Returns
        -------
        bool
            False if the service is stopping and there is nothing left to do.
        """
        with self._wake:
            while self._mode is _Mode.RUN:
                pending = bool(self._inbox or self._waiting)
                if pending:
                    delay = min(self._next_start() - time.monotonic(), TIMEOUT_MAX)
                    if delay <= 0:
                        break
                    status = State.WAITING
                else:
                    delay = None
                    status = State.IDLE
                self._update(state=status, retry_at=None)
                self._wake.wait(delay)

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
            return bool(jobs)

    def _work(self) -> None:
        """Run rounds until no tasks are left, then shut the service down.

        This is the worker's main loop. Anything that escapes it, whether
        from a task or from shutting down, fails the service. Whatever
        happens, the final state is published and the status queue is shut
        down, so that the notifier can finish.
        """
        try:
            try:
                while self._next_round():
                    self._run_round()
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
        """Refuse new tasks, cancel any left over, and run `teardown` if needed."""
        self._request(_Mode.ABORT)
        self._cancel_queued()  # only finds any after a crash
        self._teardown_if_needed()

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

    def _run_round(self) -> None:
        """Give each job in the round a turn, retrying failures in place."""
        jobs = self._round.jobs
        while jobs:
            job = None
            try:
                if self._aborting or jobs[0].future.cancelled():
                    _cancel(jobs.popleft().future)
                elif not self._round.ready:
                    self._prepare()
                else:
                    job = jobs.popleft()
                    if self._turn(job):
                        refused, job = job, None  # the handlers must not touch it
                        _cancel(refused.future)
            except ServiceCancelledException:
                self._request(_Mode.CANCEL)  # the loop cancels the rest
                if job:
                    _cancel(job.future)
            except Unrecoverable as fatal:
                # From setup, poll, or a done callback. _turn handles a task's own.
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
            if self._handle_failure(e, current.failures):
                self._fail_all(current.jobs, e)
                current.failures = 0
            return
        if current.failures:
            current.failures = 0
            self._update(consecutive_failures=0, error=None)
        current.ready = True

    def _turn(self, job: _Job) -> bool:
        """Make one attempt at a job, and deal with the outcome.

        Returns
        -------
        bool
            True if the job's future must be cancelled: the job returned
            `CANCEL`, or asked for a `REQUEUE` that must be refused.
        """
        self.checkpoint()
        self._update(
            state=State.WORKING,
            retry_at=None,
            consecutive_failures=job.failures,
        )
        try:
            result = job.task()
        except Unrecoverable as fatal:
            error = _unwrap(fatal)
            job.failures += 1
            self._handle_failure(error, job.failures, retry=False)
            _settle(job.future, error=error)
            return False
        except Exception as e:
            _logger.exception("task failed")
            job.failures += 1
            if self._handle_failure(e, job.failures) or self._aborting:
                _settle(job.future, error=e)
            else:
                self._round.jobs.appendleft(job)  # it goes again before the others
            return False

        job.failures = 0
        directive = result if isinstance(result, Directive) else None
        self._update(
            completed=self._status.completed + (1 if directive is None else 0),
            consecutive_failures=0,
            error=None,
        )
        if directive is None:
            _settle(job.future, result)
        elif directive is CANCEL or self._round.final or self._aborting:
            return True
        else:
            self._waiting.append(job)
        return False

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
    ) -> bool:
        """Record a failed attempt, tear down, and wait if there will be a retry.

        An abort cuts the wait short.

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
        bool
            True if that was the last attempt.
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
        if can_retry:
            self._update(state=State.BACKOFF, retry_at=retry_at, **counts)
        else:
            strict = self.failure_behavior is FailureBehavior.STRICT
            self._failed = self._failed or strict
            self._update(**counts)
            if strict:
                self._request(_Mode.ABORT)

        self._teardown_if_needed()

        if not can_retry:
            return True

        with self._wake:
            deadline = max(0.0, retry_at - time.monotonic())
            self._wake.wait_for(lambda: self._aborting, deadline)
        return False

    def _ensure_set_up(self) -> None:
        """Run `setup` if it has not run since the last teardown."""
        if self._is_set_up:
            return
        self._is_set_up = True  # even if setup() fails part way
        self.setup()

    def _teardown_if_needed(self) -> None:
        """Run `teardown` if `setup` has run, logging any `Exception` it raises."""
        if not self._is_set_up:
            return
        self._round.ready = False
        self._is_set_up, self._tearing_down = False, True
        try:
            self.teardown()
        except Unrecoverable as fatal:
            raise _unwrap(fatal) from None
        except Exception:
            _logger.exception("teardown failed")
        finally:
            self._tearing_down = False


class PollingService(Service):
    """A `Service` that runs `poll` before the tasks of each round.

    Use it when many tasks can share one expensive read, such as listing
    every job on a server. Override `poll` to store that state on ``self``,
    and have each task return `REQUEUE` until the state says it is done.

    Every round polls before its tasks run, and rounds are due `interval`
    after the last one started. New and requeued tasks alike wait for the next
    round, so a task never sees state polled before it was queued, and polls
    are never closer together than `interval`, apart from retries and the
    final round after `stop`. With no tasks, there is no polling, and a task
    that arrives after the deadline starts a round at once.

    A failure in `poll` is handled like a failure in `setup`. A task failure
    also tears down, so `poll` runs again before the retry.

    Parameters
    ----------
    interval : float, default 5.0
        Seconds from the start of one scheduled round to the next.
    max_failures, failure_behavior, backoff, max_backoff, daemon
        See `Service`.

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

    def poll(self) -> None:
        """Fetch the state that tasks share.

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
        self.poll()
