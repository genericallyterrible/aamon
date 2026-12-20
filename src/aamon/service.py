"""Background services that run queued tasks on an event loop in a thread.

`Service` runs queued tasks and retries failures. `PollingService` adds a
shared poll before each round, for work that is best done in batches. Tasks may
be ``async def``, and then others run while they await.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import logging
import math
import time
import weakref
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine, Generator
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from enum import Enum, IntEnum, StrEnum
from threading import RLock, Thread, current_thread
from types import TracebackType
from typing import Any, Concatenate, Final, Self, overload

_logger = logging.getLogger(__name__)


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
"""Return from a task to give it another turn later.

In a `Service` the task goes to the back of the queue and runs again from the
top, at once: there is no delay, so a ``def`` task that always requeues keeps the
service busy. To wait, make the task ``async def`` and ``await asyncio.sleep(...)``.
In a `PollingService` the task waits for the next tick.

Requeuing is not a failure: nothing is torn down, and the task's count of
failed attempts starts over. A draining service gives every task one last turn
at once, and cancels the future of a task that returns this then.
"""

CANCEL: Final = Directive.CANCEL
"""Return from a task to cancel it, without a retry.

Use it when the task finds that its work is no longer wanted or possible.
The task's future is cancelled. It is not a failure, so nothing is torn
down, and it does not count as completed.
"""


class FailureBehavior(StrEnum):
    """What a `Service` does when a task fails `max_failures` times.

    Either way, the task's future gets the last exception. A failure of `setup`
    or `PollingService.poll` belongs to no task. After `max_failures` in a row,
    every task then waiting gets the exception, and the behavior decides
    whether the service gives up too.

    Attributes
    ----------
    FORGIVING
        The service gives up on that task only, and carries on.
    BREAKER
        Like FORGIVING, and the service remembers: a dependency that failed a
        task, or `setup`, `max_failures` times is probably down for the next
        one too. Until some task returns, every task that fails, and every
        round of `setup`, is given up on after one attempt, so the queue drains
        quickly instead of each task spending the whole retry schedule. A task
        that raises `Unrecoverable` does not count, as that says nothing about
        the dependency.
    STRICT
        The service gives up: it cancels the queued tasks and ends ``FAILED``.
        `Service.join` raises `ServiceError` if `setup` or `poll` was the cause.
        It does not if a task was, because that error is in the task's future.
    """

    FORGIVING = "forgiving"
    BREAKER = "breaker"
    STRICT = "strict"


class State(StrEnum):
    """What a `Service` is doing.

    Attributes
    ----------
    PENDING
        The service has not started on the queue yet.
    IDLE
        There are no tasks. The service is waiting for one.
    WAITING
        There are tasks, but none are due. The service is waiting until one
        is.
    WORKING
        The service is preparing, or has attempts running.
    BACKOFF
        The service is waiting to retry after a failure.
    STOPPED
        The service has stopped normally.
    FAILED
        The service has stopped after it gave up, or after a crash.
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
        What the service is doing.
    stopping : bool
        Whether `Service.stop` or `Service.cancel` was called, or the service
        gave up.
    completed : int
        Number of tasks that have succeeded.
    consecutive_failures : int
        Number of failed attempts at the current task or preparation, or at
        the last one run if the service is between them.
    lifetime_failures : int
        Number of failed attempts since the service was created.
    error : BaseException or None
        The most recent error. The next task that returns, or a preparation
        that succeeds after failing, clears it.
    retry_at : float or None
        While the service is backing off, the `time.monotonic` value at which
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
    failure_behavior: FailureBehavior = FailureBehavior.FORGIVING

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


class ServiceError(RuntimeError):
    """The service itself failed, or can no longer take tasks.

    `Service.join` and leaving a ``with`` block raise it, chained from the cause,
    when the service failed in `Service.setup`, `PollingService.poll`,
    `Service.teardown` or a future's done callback, or crashed on a
    `BaseException`. A decorated method raises it when the service is stopping
    or has finished, chained from the failure if there was one.

    It is never raised because a task failed: a task's error goes to its
    future, and nowhere else.
    """


class Unrecoverable(BaseException):
    """Mark an `Exception` as one that must not be retried.

    Raise it on the service's thread, around the error that explains the failure::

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

    def __init__(self, error: Exception) -> None:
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
        Give every queued task one last turn.
    ABORT
        Finish the current attempt, and cancel the rest.
    CANCEL
        As ABORT, and also interrupt the current attempt.
    """

    RUN = 0
    DRAIN = 1
    ABORT = 2
    CANCEL = 3


type _SyncTaskResult[R] = R | Directive
type _AsyncTaskResult[R] = Coroutine[Any, None, _SyncTaskResult[R]]
type _TaskResult[R] = _SyncTaskResult[R] | _AsyncTaskResult[R]


@dataclass(slots=True, weakref_slot=True, eq=False)
class _Job:
    """A queued task."""

    future: Future[Any]
    call: Callable[[], _TaskResult[Any]]
    """Calls the method. It returns a result, or a coroutine for one."""
    failures: int = 0
    """Failed attempts since the task last ran cleanly."""
    final: bool = False
    """Whether the current turn refuses `REQUEUE`."""
    error: BaseException | None = None
    """The error of the last failed attempt."""
    started: bool = False
    """Whether the current attempt has begun to run."""
    task: asyncio.Task[None] | None = None
    """The asyncio task of the latest attempt."""


@dataclass(slots=True)
class _Recovery:
    """What to do after a failure, once no task is running."""

    retry_at: float = -math.inf
    """The `time.monotonic` value at which to carry on."""
    retries: list[_Job] = field(default_factory=list)
    """Failed jobs to run again."""
    failed: list[_Job] = field(default_factory=list)
    """Jobs that are out of attempts, to be given their error."""


async def _invoke(func: Callable[[], object]) -> object:
    """Call `func`, and await the result if it is a coroutine.

    This is how ``def`` and ``async def`` functions are treated alike. A ``def``
    function runs to completion here without suspending.
    """
    result = func()
    return await result if inspect.iscoroutine(result) else result


async def _capture(func: Callable[[], Awaitable[object]]) -> BaseException | None:
    """Await `func`, and return what it raised instead of raising it."""
    try:
        await func()
    except BaseException as e:  # noqa: BLE001
        return _collapse(e)
    return None


def _collapse(error: BaseException) -> BaseException:
    """Pick `Unrecoverable` out of a group, as `asyncio.TaskGroup` raises.

    A group that holds anything that would crash the service is returned as is.
    """
    if not isinstance(error, BaseExceptionGroup):
        return error
    found, rest = error.split(Unrecoverable)
    if found is None:
        return error
    if rest is not None and rest.split(Exception)[1] is not None:
        return error
    leaf: BaseException = found
    while isinstance(leaf, BaseExceptionGroup):
        leaf = leaf.exceptions[0]
    return leaf


class TaskFuture[R](Future[R]):
    """The `concurrent.futures.Future` of a queued task.

    Threads call ``result()`` as on any future. A coroutine can ``await`` it.
    """

    def __await__(self) -> Generator[Any, None, R]:
        return asyncio.wrap_future(self).__await__()


# The async overload must be first: the other one also matches ``async def``.
@overload
def background[S: "Service", **P, R](
    func: Callable[Concatenate[S, P], Coroutine[Any, Any, R | Directive]],
) -> Callable[Concatenate[S, P], TaskFuture[R]]: ...
@overload
def background[S: "Service", **P, R](
    func: Callable[Concatenate[S, P], R | Directive],
) -> Callable[Concatenate[S, P], TaskFuture[R]]: ...


def background[S: "Service", **P, R](
    func: Callable[
        Concatenate[S, P], R | Directive | Coroutine[Any, Any, R | Directive]
    ],
) -> Callable[Concatenate[S, P], TaskFuture[R]]:
    """Make a `Service` method run on the service's event loop.

    Calling the decorated method queues the call and returns a `TaskFuture`,
    a `Future` that can also be awaited, at once. The future holds the method's return value, or its last exception
    once retries end. Until then it stays pending, so the caller can give up
    with ``future.cancel()`` at any time.

    The service cancels the future if it drops the task: when the task returns
    `CANCEL`, or `REQUEUE` on its last turn while draining, and on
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
    ServiceError
        Raised by the returned method when the service is stopping or has
        finished.
    RuntimeError
        Raised by the returned method if the service was never started.

    Notes
    -----
    Cancelling the future also interrupts the task, if it is running and
    ``async def``, as `asyncio.Task.cancel` does where it awaits. A ``def`` task
    runs to its end.

    Calling a decorated method from inside a task queues a new task. It does not
    run the method in place. Put shared code in an undecorated method.

    Warnings
    --------
    Calling ``result()`` on a future from inside a task of the same service
    deadlocks. ``await`` it instead. Even that can deadlock if a failure holds
    the new task back, as recovery waits for the running one.
    """

    @functools.wraps(func)
    def enqueue(self: S, /, *args: P.args, **kwargs: P.kwargs) -> TaskFuture[R]:
        call = functools.partial(func, self, *args, **kwargs)
        return self._submit(call)

    return enqueue


def _cancel(future: Future[Any]) -> None:
    """Cancel a pending future and wake its waiters. Call once per job."""
    try:
        future.cancel()
    finally:  # a done callback can raise, and the waiters must still wake
        if future.cancelled():
            future.set_running_or_notify_cancel()


def _settle[T](
    future: Future[T | None],
    result: T | None = None,
    error: BaseException | None = None,
) -> None:
    """Give `future` its outcome, unless it has one or the caller cancelled it."""
    if future.done() and not future.cancelled():
        return
    try:
        if not future.set_running_or_notify_cancel():
            return
    except RuntimeError:  # already settled, e.g. a failure resolved early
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
    """Base class for services that run queued tasks on an event loop.

    Subclass it, decorate the methods that should run on the service with
    `background`, and override `setup`, `teardown` and `on_status` as needed.
    Use the service in a ``with`` block, or call `start` and later `stop`.

    Each service runs one `asyncio` event loop on its own thread. Every task is
    scheduled on it, in queue order. An ``async def`` task lets others run
    while it awaits. A ``def`` task runs from start to finish without letting
    anything else in, so ``def`` tasks run one at a time, and a slow one holds
    up everything. Attributes that tasks share need no locks, though they can
    change across an ``await``. There is no limit on how many tasks can be
    awaiting at once.

    Anything that raises an `Exception` is retried with exponential backoff,
    after a teardown and a fresh setup, so tasks must be safe to repeat. No
    new attempts start in the meantime. Tasks that are already awaiting run to
    completion, and can still succeed, before `teardown` runs.

    `setup` is lazy: it first runs when there is a task to start, not at
    `start`. A service with no tasks never sets up or tears down.

    A task can also return `REQUEUE` to run again from the top, behind the tasks
    already queued, return `CANCEL` to be dropped, or raise `Unrecoverable` to
    fail without a retry. To wait, make the task ``async def`` and await
    ``asyncio.sleep``: never block in a ``def`` task, which holds up everything.

    Parameters
    ----------
    max_failures : int, default 5
        Maximum number of attempts, including the first.
    failure_behavior : FailureBehavior, default FailureBehavior.FORGIVING
        What the service does when something fails `max_failures` times.
    backoff : float, default 0.5
        Seconds from a failure to the first retry. The wait doubles after
        each further failure.
    max_backoff : float, default 30.0
        Upper limit on the wait, in seconds.
    daemon : bool, default False
        Whether the service's thread is a daemon thread. A service that was not
        stopped keeps the interpreter alive unless this is true, and then it is
        cut off at exit: running and queued tasks are lost, and `teardown` does
        not run.

    Attributes
    ----------
    status : Status
        The latest status.
    max_failures, failure_behavior, backoff, max_backoff, daemon
        The parameters above. They are read-only.

    Raises
    ------
    ValueError
        If `max_failures` is less than 1, or `backoff` or `max_backoff` is
        negative or not finite.
    TypeError
        If a subclass's ``__init__`` does not call ``super().__init__()``.

    See Also
    --------
    background : Make a method run on the service.
    PollingService : Fetch shared state before tasks run.
    Status : What `status` reports.

    Notes
    -----
    A failure in `setup` belongs to no single task: after `max_failures` in a
    row, every task then waiting gets the exception, and the next task tries
    `setup` again. With `FailureBehavior.STRICT` the service instead fails and
    cancels them, and `join` raises `ServiceError`. A failure in a task counts
    against that task alone, and `failure_behavior` decides whether the whole
    service gives up. The task's error goes to its future, never to `join`.

    Examples
    --------
    >>> class Mailer(Service):
    ...     async def setup(self) -> None:
    ...         self.conn = await connect()
    ...
    ...     async def teardown(self) -> None:
    ...         await self.conn.close()
    ...
    ...     @background
    ...     async def send(self, message: str) -> None:
    ...         await self.conn.send(message)
    >>> with Mailer() as mailer:
    ...     mailer.send("hello").result()
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        init = cls.__dict__.get("__init__")
        if init is None:
            return

        @functools.wraps(init)
        def checked(self: Service, *args: Any, **kw: Any) -> None:
            init(self, *args, **kw)
            if "_lock" not in vars(self):
                raise TypeError(
                    f"{type(self).__name__}.__init__ must call super().__init__()"
                )

        cls.__init__ = checked  # type: ignore[method-assign]

    def __init__(
        self,
        *,
        max_failures: int = 5,
        failure_behavior: FailureBehavior = FailureBehavior.FORGIVING,
        backoff: float = 0.5,
        max_backoff: float = 30.0,
        daemon: bool = False,
    ):
        if max_failures < 1:
            raise ValueError("max_failures must be >= 1")
        if not math.isfinite(backoff) or backoff < 0:
            raise ValueError("backoff must be finite and >= 0")
        if not math.isfinite(max_backoff) or max_backoff < 0:
            raise ValueError("max_backoff must be finite and >= 0")

        self._max_failures = max_failures
        self._failure_behavior = FailureBehavior(failure_behavior)
        self._backoff = backoff
        self._max_backoff = max_backoff
        self._daemon = daemon

        # Shared between threads, guarded by `_lock`.
        self._lock = RLock()
        """Guards `_mode`, `_status`, `_started`, `_entered`, `_loop` and
        `_early`. It makes checking `_mode` and appending to `_inbox` one step,
        so no job is queued once the scheduler has decided to exit. It also
        keeps `_status` and its delivery in the same order, and makes `start`
        and `__enter__` atomic. Reentrant, as they call each other."""
        self._status = Status(
            max_failures=self.max_failures,
            failure_behavior=self.failure_behavior,
        )
        self._mode = _Mode.RUN
        self._inbox: deque[_Job] = deque()
        """Newly queued jobs."""
        self._started = False
        """Whether `start` has been called."""
        self._entered = False
        """Whether `__enter__` has been called."""

        # The thread and its loop. `start` makes the loop, so a service that
        # never starts has none.
        self._loop: asyncio.AbstractEventLoop | None = None
        """The service's event loop, once `start` has made it."""
        self._early: list[tuple[Callable[..., object], tuple[object, ...]]] = []
        """What `_post` was asked to run before there was a loop, in order."""
        self._worker = Thread(target=self._run, name=type(self).__name__, daemon=daemon)
        """Thread that runs the event loop."""
        self._post(self._deliver, self._status)

        # Loop thread only.
        self._wake = asyncio.Event()
        """Wakes the scheduler, which is its only waiter."""
        self._ready: deque[_Job] = deque()
        """Jobs to start now, in order."""
        self._running: dict[asyncio.Task[None], _Job] = {}
        """Attempts that have started and not finished."""
        self._preparing: asyncio.Task[BaseException | None] | None = None
        """The `setup` and `poll` that are running."""
        self._recovery: _Recovery | None = None
        self._tripped = False
        """Whether a task used up its attempts, for `FailureBehavior.BREAKER`."""
        """Set after a failure, until the scheduler has dealt with it."""
        self._prepare_failures = 0
        """Failed preparations in a row."""
        self._stale = True
        """Whether to prepare again before starting a job."""
        self._is_set_up = False
        """Whether `setup` has run, successfully or not."""
        self._delivering = False
        """Whether `on_status` is running."""
        self._failed = False
        """Whether the service is to end ``FAILED``."""
        self._crash_error: BaseException | None = None
        """The latest error that crashed the service."""

    # ---- override these ----

    def setup(self) -> Coroutine[Any, Any, None] | None:
        """Prepare whatever the tasks need. May be ``async def``.

        Runs on the service's loop before the first attempt, and again before the
        next attempt after any failure. The default does nothing.

        Raises
        ------
        Exception
            Any `Exception` counts as a failed attempt.
        """

    def teardown(self) -> Coroutine[Any, Any, None] | None:
        """Release whatever `setup` acquired. May be ``async def``.

        Runs on the service's loop after a failure, once no task is still
        running, and when the service stops, but only if `setup` has run. It
        must cope with a `setup` that failed part way. The default does
        nothing.

        Notes
        -----
        An `Exception` is logged and otherwise ignored. Any other
        `BaseException` crashes and fails the service, even during shutdown.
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
        Calls happen one at a time, in the order of the changes, on the event
        loop. They run when the running task next awaits or finishes, and a slow
        callback delays every task. Any exception, even a `BaseException`, is
        logged and otherwise ignored.

        Do not call `join` from here. Check ``status.is_finished`` instead.

        This must be a plain ``def``.
        """

    # ---- public API ----

    @property
    def max_failures(self) -> int:
        """Maximum number of attempts, including the first."""
        return self._max_failures

    @property
    def failure_behavior(self) -> FailureBehavior:
        """What the service does when a task fails `max_failures` times."""
        return self._failure_behavior

    @property
    def backoff(self) -> float:
        """Seconds from a failure to the first retry."""
        return self._backoff

    @property
    def max_backoff(self) -> float:
        """Upper limit on the wait before a retry, in seconds."""
        return self._max_backoff

    @property
    def daemon(self) -> bool:
        """Whether the service's thread is a daemon thread."""
        return self._daemon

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
            If the service was already started, or its thread can't start.
        OSError
            If the event loop can't be made, for example when the process is
            out of file descriptors.
        """
        with self._lock:
            if self._started:
                raise RuntimeError(f"{type(self).__name__} was already started")
            self._started = True
            try:
                self._loop = asyncio.new_event_loop()
                for callback, args in self._early:
                    self._loop.call_soon(callback, *args)
                self._early.clear()
                self._worker.start()
            except BaseException as e:
                self._request(_Mode.CANCEL)  # so that later calls raise ServiceError
                self._update(state=State.FAILED, error=e)
                self._cancel_queued()
                if self._loop:
                    self._loop.close()
                raise

    def stop(self, *, drain: bool = True) -> None:
        """Ask the service to stop, without waiting for it.

        Parameters
        ----------
        drain : bool, default True
            If True, give every queued task one last turn, starting at once.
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

        This is ``stop(drain=False)``, but async tasks, `setup` and `poll` are
        also cancelled where they await, as by `asyncio.Task.cancel`. A ``def``
        task cannot be interrupted, and runs to its end.
        """
        self._request(_Mode.CANCEL)

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the service's thread to exit.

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
        ServiceError
            Once the thread has exited, if the service failed in `setup`,
            `PollingService.poll` or `teardown`, in a future's done callback, or
            by a `BaseException`, with that error as its cause. Every call
            raises it. A task's own error never does: it is in the task's
            future, and `Status.error`.
        RuntimeError
            If the service was never started, or if called from `on_status`.
        Unrecoverable
            If called on the service's thread, which would deadlock. It wraps a
            `RuntimeError`.
        """
        if self._delivering and current_thread() is self._worker:
            name = type(self).__name__
            raise RuntimeError(
                f"{name}.join() was called from inside {name}.on_status(), which "
                f"would deadlock. Check `status.is_finished` in on_status() "
                f"instead, or call join() from another thread."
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
        self._worker.join(timeout)
        if self._worker.is_alive():
            return False
        if self._crash_error is not None:
            raise ServiceError(
                f"{type(self).__name__} failed: {self._crash_error!r}"
            ) from self._crash_error
        return True

    def __enter__(self) -> Self:
        """Start the service, if needed, and return it.

        Raises
        ------
        RuntimeError
            If the service was already entered, even if that block has ended,
            or a thread can't start.
        """
        with self._lock:
            if self._entered:
                raise RuntimeError(
                    f"{type(self).__name__} was already used in a `with` block"
                )
            self._entered = True
            if not self._started:
                self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Drain the queue, or cancel if the block raised, then `join`.

        Raises `ServiceError` as `join` does. If the block raised, that error
        propagates instead, and a service failure is only logged.

        If stopping or waiting is itself interrupted, for example by Ctrl+C
        during the drain, the service is cancelled and the interruption
        propagates.
        """
        if exc_type is not None:
            self.cancel()
            try:
                self.join()
            except ServiceError as e:
                _logger.error("service failed as its with block raised", exc_info=e)
            return

        try:
            self.stop()
            self.join()
        except BaseException:
            self.cancel()
            raise

    # ---- hooks for subclasses in this module ----

    def _hold(self, job: _Job) -> None:
        """Queue a job that returned `REQUEUE` behind the tasks already queued."""
        self._inbox.append(job)

    def _waiting(self) -> tuple[deque[_Job], ...]:
        """The queues of jobs that wait for `_release`."""
        return (self._inbox,)

    def _release(self, *, flush: bool) -> float | None:
        """Move the jobs that can run now into `_ready`.

        Parameters
        ----------
        flush : bool
            Whether to release every job, because the service is draining.

        Returns
        -------
        float or None
            Seconds until held jobs can next be released, or None if there are
            none.
        """
        while self._inbox:
            self._ready.append(self._inbox.popleft())
        return None

    async def _refresh(self) -> None:
        """Fetch anything tasks need after `setup`. The default does nothing."""

    # ---- scheduling ----

    async def _schedule(self) -> None:
        """Start jobs until the service is stopping and none are left."""
        while True:
            if self._aborting:
                self._cancel_queued()
            if self._recovery:
                await self._recover()
                continue
            delay = None
            if not self._ready and not self._aborting:
                delay = self._release(flush=self._mode is not _Mode.RUN)
            if self._ready:
                if self._ready[0].future.cancelled():
                    self._drop(self._ready.popleft().future)
                    if not self._ready:
                        self._prepare_failures = 0
                elif self._stale:
                    await self._prepare()
                else:
                    self._start(self._ready.popleft())
                    # Let it run up to its first await. A `def` task finishes.
                    await asyncio.sleep(0)
                continue

            with self._lock:
                if delay is None and self._inbox:
                    continue  # queued just after the release looked, so due now
                pending = any(self._waiting())
                if self._mode is not _Mode.RUN and not (pending or self._running):
                    self._mode = max(self._mode, _Mode.ABORT)  # refuse follow-ups
                    return
            if self._running:
                state = State.WORKING
            else:
                state = State.WAITING if pending else State.IDLE
            self._update(state=state, retry_at=None)
            await self._wait(delay)

    async def _wait(self, timeout: float | None = None) -> None:
        """Wait to be woken, or for `timeout` seconds.

        Callers check their condition again afterwards. There is no ``await``
        between a check and the wait, so a wake-up can't be missed.
        """
        try:
            async with asyncio.timeout(timeout):
                await self._wake.wait()
        except TimeoutError:
            pass
        self._wake.clear()

    def _start(self, job: _Job) -> None:
        """Make an asyncio task for one attempt at a job."""
        job.final = self._mode is not _Mode.RUN
        job.started = False
        self._update(
            state=State.WORKING, retry_at=None, consecutive_failures=job.failures
        )
        task = job.task = asyncio.get_running_loop().create_task(self._attempt(job))
        self._running[task] = job
        task.add_done_callback(self._on_done)

    async def _attempt(self, job: _Job) -> None:
        """Make one attempt at a job, and deal with the outcome."""
        job.started = True
        if self._recovery:  # another failed before this one could begin
            self._ready.appendleft(job)
            return
        try:
            result = await _invoke(job.call)
        except asyncio.CancelledError:
            self._drop(job.future)
        except BaseException as e:  # noqa: BLE001
            self._on_error(job, _collapse(e))
        else:
            self._on_result(job, result)

    def _interrupt(self, job: _Job) -> None:
        """Cancel the attempt of a job whose caller cancelled its future."""
        if job.task is not None and not job.task.done():
            job.task.cancel()

    def _on_done(self, task: asyncio.Task[None]) -> None:
        """Forget a finished attempt, and wake the scheduler."""
        job = self._running.pop(task)
        if task.cancelled() and not job.started:  # _attempt never ran
            self._drop(job.future)
        self._wake.set()

    def _on_result(self, job: _Job, result: object) -> None:
        """Deal with an attempt that returned."""
        job.failures = 0
        self._tripped = False
        directive = result if isinstance(result, Directive) else None
        changes: dict[str, object] = {
            "completed": self._status.completed + (1 if directive is None else 0)
        }
        if not (self._recovery or self._failed):  # don't hide a failure
            changes |= {"consecutive_failures": 0, "error": None}
        self._update(**changes)
        if directive is None:
            self._resolve(job.future, result)
        elif directive is CANCEL or job.final or self._aborting:
            self._drop(job.future)
        else:
            self._hold(job)

    def _on_error(self, job: _Job, error: BaseException) -> None:
        """Deal with an attempt that raised."""
        if isinstance(error, Unrecoverable):
            self._fail_job(job, _unwrap(error), retry=False)
        elif isinstance(error, Exception):
            _logger.error("task failed", exc_info=error)
            self._fail_job(job, error)
        else:
            self._crash(error)
            self._resolve(job.future, error=error)

    # ---- failure and recovery ----

    def _fail_job(self, job: _Job, error: Exception, *, retry: bool = True) -> None:
        """Count a failed attempt against `job`, and set it aside."""
        job.failures += 1
        job.error = error
        recovery, can_retry = self._handle_failure(
            error, job.failures, retry=retry and not self._tripped
        )
        if retry and not can_retry and self.failure_behavior is FailureBehavior.BREAKER:
            self._tripped = True  # `retry` was allowed, so the attempts ran out
        if can_retry and not self._aborting:
            recovery.retries.append(job)
        else:
            recovery.failed.append(job)
            self._resolve(job.future, error=error)  # don't keep awaiters waiting

    def _handle_failure(
        self, error: Exception, failures: int, *, retry: bool = True
    ) -> tuple[_Recovery, bool]:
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
        recovery : _Recovery
            What `_recover` is to do.
        can_retry : bool
            Whether another attempt is allowed.
        """
        can_retry = retry and failures < self.max_failures
        recovery = self._recovery = self._recovery or _Recovery()
        counts: dict[str, Any] = {
            "consecutive_failures": failures,
            "lifetime_failures": self._status.lifetime_failures + 1,
            "error": error,
        }
        if can_retry:
            # The exponent is capped so that the float can't overflow.
            multiplier = 2.0 ** min(failures - 1, 1023)
            delay = min(self.backoff * multiplier, self.max_backoff)
            recovery.retry_at = max(recovery.retry_at, time.monotonic() + delay)
            self._update(state=State.BACKOFF, retry_at=recovery.retry_at, **counts)
        else:
            strict = self.failure_behavior is FailureBehavior.STRICT
            self._failed = self._failed or strict
            self._update(**counts)
            if strict:
                self._request(_Mode.ABORT)
        return recovery, can_retry

    async def _recover(self) -> None:
        """Let running tasks finish, tear down, and wait out the backoff.

        An abort cuts the wait short.
        """
        recovery = self._recovery
        if not recovery:
            return
        while self._running:
            if self._aborting:
                self._cancel_queued()
                for job in (*recovery.failed, *recovery.retries):
                    self._resolve(job.future, error=job.error)
            await self._wait()
        crashed = self._crash_error
        await self._teardown()
        if self._crash_error is not crashed:  # teardown crashed
            for job in (*recovery.failed, *recovery.retries):
                job.error = self._crash_error
        for job in recovery.failed:
            self._resolve(job.future, error=job.error)
        while not self._aborting:
            delay = recovery.retry_at - time.monotonic()
            if delay <= 0:
                break
            await self._wait(delay)
        self._recovery = None
        if self._aborting:
            for job in recovery.retries:
                self._resolve(job.future, error=job.error)
        else:
            self._ready.extendleft(reversed(recovery.retries))  # ahead of the rest

    async def _prepare(self) -> None:
        """Make one attempt at `setup` if needed, and then `_refresh`."""
        self._update(
            state=State.WORKING,
            retry_at=None,
            consecutive_failures=self._prepare_failures or self._ready[0].failures,
        )
        loop = asyncio.get_running_loop()
        task = self._preparing = loop.create_task(_capture(self._set_up_and_refresh))
        await asyncio.wait([task])  # running attempts carry on meanwhile
        self._preparing = None
        error = asyncio.CancelledError() if task.cancelled() else task.result()

        if error is None:
            self._stale = False
            if self._prepare_failures:
                self._prepare_failures = 0
                self._update(consecutive_failures=0, error=None)
        elif isinstance(error, asyncio.CancelledError) and self._mode is _Mode.CANCEL:
            pass  # `cancel` interrupted it, and the scheduler drops what is queued
        elif isinstance(error, Exception):
            _logger.error("preparation failed", exc_info=error)
            self._prepare_failures += 1
            limit = 1 if self._tripped else self.max_failures
            exhausted = self._prepare_failures >= limit
            recovery, _ = self._handle_failure(
                error,
                self._prepare_failures,
                retry=not exhausted,
            )
            if exhausted:  # no task is to blame
                self._prepare_failures = 0
                if self.failure_behavior is FailureBehavior.STRICT:
                    self._crash(error)  # fail the service, and cancel the queue
                else:
                    self._tripped = self.failure_behavior is FailureBehavior.BREAKER
                    while self._ready:  # they get the error; setup is tried again
                        job = self._ready.popleft()
                        job.error = error
                        recovery.failed.append(job)
        else:
            if isinstance(error, Unrecoverable):
                error = _unwrap(error)
            self._crash(error)
            while self._ready:
                self._resolve(self._ready.popleft().future, error=error)

    async def _set_up_and_refresh(self) -> None:
        """Run `setup` if it has not run since the last teardown, then `_refresh`."""
        if not self._is_set_up:
            self._is_set_up = True  # even if setup() fails part way
            await _invoke(self.setup)
        await self._refresh()

    async def _teardown(self) -> None:
        """Run `teardown` if `setup` has run, logging any `Exception` it raises."""
        self._stale = True
        if not self._is_set_up:
            return
        self._is_set_up = False
        error = await _capture(lambda: _invoke(self.teardown))
        if isinstance(error, Exception):
            _logger.error("teardown failed", exc_info=error)
        elif isinstance(error, Unrecoverable):
            self._crash(_unwrap(error))
        elif error is not None:
            self._crash(error)

    # ---- outcomes ----

    def _resolve[T](
        self,
        future: Future[T | None],
        result: T | None = None,
        error: BaseException | None = None,
    ) -> None:
        """Give `future` its outcome. A done callback can crash the service."""
        try:
            _settle(future, result, error)
        except Unrecoverable as fatal:
            self._crash(_unwrap(fatal))
        except BaseException as e:  # noqa: BLE001
            self._crash(e)

    def _drop(self, future: Future[Any]) -> None:
        """Cancel `future`. Call once per job."""
        try:
            _cancel(future)
        except Unrecoverable as fatal:
            self._crash(_unwrap(fatal))
        except BaseException as e:  # noqa: BLE001
            self._crash(e)

    def _cancel_queued(self) -> None:
        """Cancel every job that has no attempt running or being recovered."""
        self._prepare_failures = 0
        for jobs in (self._ready, *self._waiting()):
            while jobs:
                self._drop(jobs.popleft().future)

    def _crash(self, error: BaseException) -> None:
        """Fail the service because of an error that must not be retried.

        After several, the last is reported, with the one before as context.
        """
        self._failed = True
        previous = self._crash_error
        if (
            previous not in (None, error)
            and error.__context__ is None
            and previous.__context__ is not error
        ):
            error.__context__ = previous
        self._crash_error = error
        self._update(error=error)
        self._request(_Mode.ABORT)

    # ---- the thread and the loop ----

    def _run(self) -> None:
        """Run the event loop until the service has shut down.

        The error that crashed the service, if any, is raised by `join`.
        """
        made = self._loop
        if made is None:  # `start` makes it before it starts this thread
            raise RuntimeError("the service has no event loop")
        # The runner also cleans up: leftover asyncio tasks, async generators,
        # and the default executor, and it closes the loop.
        with asyncio.Runner(loop_factory=lambda: made) as runner:
            loop = runner.get_loop()
            main = loop.create_task(self._main())
            while not main.done():
                try:
                    loop.run_until_complete(main)
                except BaseException as e:  # noqa: BLE001
                    # KeyboardInterrupt and SystemExit escape the loop when a
                    # task's own subtask raises them.
                    self._crash(e)

    async def _main(self) -> None:
        """Schedule jobs, shut down, and publish the final state."""
        try:
            await self._schedule()
            await self._teardown()
        except BaseException as e:  # a bug here must not leave callers waiting
            self._crash(e)
            self._cancel_queued()
            raise
        finally:
            state = State.FAILED if self._failed else State.STOPPED
            self._update(state=state, retry_at=None)

    def _post(self, callback: Callable[..., object], *args: object) -> None:
        """Run `callback` on the loop soon. Safe to call from any thread.

        Before the loop exists, the callbacks wait for it, in order. This is the
        only place that looks at `_loop`.
        """
        with self._lock:
            loop = self._loop
            if loop is None:
                self._early.append((callback, args))
                return
        try:
            loop.call_soon_threadsafe(callback, *args)
        except RuntimeError:  # the loop has closed
            pass

    def _cancel_running(self) -> None:
        """Cancel whatever is awaiting. Runs on the loop."""
        for task in (*self._running, self._preparing):
            if task:
                task.cancel()

    # ---- internals ----

    @property
    def _aborting(self) -> bool:
        """Whether to take no more tasks and not retry."""
        return self._mode >= _Mode.ABORT

    def _request(self, mode: _Mode) -> None:
        """Move to `mode`, unless the service is already further along."""
        with self._lock:
            previous = self._mode
            self._mode = max(previous, mode)
            self._update(stopping=True)
            if previous < self._mode == _Mode.CANCEL:  # only once, to spare cleanup
                self._post(self._cancel_running)
        self._post(self._wake.set)

    def _update(self, **changes: Any) -> None:
        """Apply `changes` to the status, and deliver it if it changed."""
        with self._lock:
            status = replace(self._status, **changes)
            if status == self._status:
                return
            self._status = status
            self._post(self._deliver, status)

    def _deliver(self, status: Status) -> None:
        """Pass one status to `on_status`. Runs on the loop."""
        self._delivering = True
        try:
            self.on_status(status)
        except BaseException:
            _logger.exception("on_status failed")
        finally:
            self._delivering = False

    def _submit[R](self, call: Callable[[], _TaskResult[R]]) -> TaskFuture[R]:
        """Queue a new task.

        Raises
        ------
        ServiceError
            If the service is stopping, unless the caller is a task of this
            service and the service is draining.
        RuntimeError
            If the service was never started.
        """
        future: TaskFuture[R] = TaskFuture()
        job = _Job(future, call)

        from_task = current_thread() is self._worker and not self._delivering
        with self._lock:
            if self._mode is not _Mode.RUN and not (
                from_task and self._mode is _Mode.DRAIN
            ):
                name = type(self).__name__
                if self._failed:
                    raise ServiceError(f"{name} has failed") from self._status.error
                raise ServiceError(f"{name} is stopping or has stopped") from None
            if not self._started:
                raise RuntimeError(
                    f"call {type(self).__name__}.start() or use a `with` block "
                    f"before queuing tasks"
                )
            self._inbox.append(job)

        # A future keeps its callbacks, and callers keep futures, so the callback
        # must not keep the job (with its arguments) or the service alive.
        service_ref, job_ref = weakref.ref(self), weakref.ref(job)

        def interrupt_if_cancelled(future: Future[Any]) -> None:
            service, job = service_ref(), job_ref()
            if future.cancelled() and service is not None and job is not None:
                service._post(service._interrupt, job)

        future.add_done_callback(interrupt_if_cancelled)
        self._post(self._wake.set)
        return future


class PollingService(Service):
    """A `Service` that runs `poll` before tasks run.

    Use it when many tasks can share one expensive read, such as listing every
    job on a server. Override `poll` to store that state on ``self``, and have
    each task return `REQUEUE` until the state says it is done.

    A task that returns `REQUEUE` waits for the next tick, at most one every
    `interval` seconds. Each tick polls, then starts the requeued tasks.

    A new task does not wait for a tick: it starts at once on the latest state,
    if that is no more than `interval` old, and otherwise after a poll. The
    first task, and the first after a failure, also start after a poll.

    With no tasks, there is no polling. A failure in `poll` is handled like one
    in `setup`. A task failure tears down, so`poll` runs again before the retry.

    It takes the parameters of `Service`, and `interval`.

    Parameters
    ----------
    interval : float, default 5.0
        Seconds from one tick to the next.

    Raises
    ------
    ValueError
        If `interval` is negative or not finite, or as `Service` raises it.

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
        failure_behavior: FailureBehavior = FailureBehavior.FORGIVING,
        backoff: float = 0.5,
        max_backoff: float = 30.0,
        interval: float = 5.0,
        daemon: bool = False,
    ):
        if not math.isfinite(interval) or interval < 0:
            raise ValueError("interval must be finite and >= 0")
        super().__init__(
            max_failures=max_failures,
            failure_behavior=failure_behavior,
            backoff=backoff,
            max_backoff=max_backoff,
            daemon=daemon,
        )
        self._interval = interval
        self._held: deque[_Job] = deque()
        """Requeued jobs that wait for the next tick."""
        self._due = -math.inf
        """The `time.monotonic` value of the next tick."""

    @property
    def interval(self) -> float:
        """Seconds from one tick to the next. Read-only."""
        return self._interval

    def poll(self) -> Coroutine[Any, Any, None] | None:
        """Fetch the state that tasks share. May be ``async def``.

        Async tasks from earlier ticks may still be running, and can see the
        new state when they resume.

        Runs on the service's loop, after `setup`. The default does nothing.

        Raises
        ------
        Exception
            Any `Exception` counts as a failed attempt.
        """

    def _hold(self, job: _Job) -> None:
        self._held.append(job)  # until the next tick

    def _waiting(self) -> tuple[deque[_Job], ...]:
        return (self._held, self._inbox)

    def _interrupt(self, job: _Job) -> None:
        super()._interrupt(job)
        if job in self._held:  # let it go now, not at the next tick
            self._held.remove(job)
            self._drop(job.future)
            self._wake.set()

    def _release(self, *, flush: bool) -> float | None:
        delay = None
        now = time.monotonic()
        if self._held:
            if flush or now >= self._due:
                self._ready.extend(self._held)
                self._held.clear()
                self._stale = True  # poll before these start
            else:
                delay = self._due - now
        if self._inbox and now >= self._due:
            self._stale = True  # the state is older than `interval`
        self._ready.extend(self._inbox)  # new tasks don't wait for a tick
        self._inbox.clear()
        return delay

    async def _refresh(self) -> None:
        self._due = time.monotonic() + self._interval
        await _invoke(self.poll)
