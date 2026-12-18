"""Process-level behaviour: interpreter exit, signals and child processes."""

from __future__ import annotations

import os
import queue
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Callable

import pytest
from harness import (
    HERE,
    TIMEOUT,
)

import aamon.service as service_module


def run_python(code, timeout):
    """Run `code` in a fresh interpreter with the module under test as `service`."""
    source = f"import {service_module.__name__} as service\n" + textwrap.dedent(code)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    return subprocess.run(
        [sys.executable, "-c", source],
        check=False,
        cwd=HERE,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_forgetting_stop_blocks_interpreter_exit():
    with pytest.raises(subprocess.TimeoutExpired):
        run_python(
            """
            svc = service.Service()
            svc.start()
            svc.warm_up().result()
            print("done")
            """,
            timeout=2,
        )


def test_daemon_service_does_not_block_interpreter_exit():
    result = run_python(
        """
        class Plain(service.Service):
            @service.background
            def warm_up(self):
                pass

        svc = Plain(daemon=True)
        svc.start()
        svc.warm_up().result()
        print("done")
        """,
        timeout=TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "done"


def test_daemon_service_is_cut_off_at_exit_without_teardown():
    result = run_python(
        """
        import threading, time

        running = threading.Event()

        class Svc(service.Service):
            def teardown(self):
                print("teardown")

            @service.background
            def slow(self):
                running.set()
                time.sleep(30)

        svc = Svc(daemon=True)
        svc.start()
        svc.slow()
        running.wait()
        """,
        timeout=TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    assert "teardown" not in result.stdout


def test_with_block_lets_interpreter_exit():
    result = run_python(
        """
        class Plain(service.Service):
            @service.background
            def warm_up(self):
                pass

        with Plain() as svc:
            svc.warm_up().result()
        print(svc.status)
        """,
        timeout=TIMEOUT,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "stopped, 1 done"


def test_exception_inside_with_block_still_exits():
    result = run_python(
        """
        with service.Service():
            raise SystemExit(3)
        """,
        timeout=TIMEOUT,
    )
    assert result.returncode == 3


CHILD_PRELUDE = """
import asyncio, sys, threading, time
def say(*args):
    # One write per line, so lines from the worker and main don't interleave.
    sys.stdout.write(" ".join(map(str, args)) + "\\n")
    sys.stdout.flush()

class Svc(service.Service):
    def __init__(self, **kwargs):
        self._stopping_said = threading.Lock()  # taken once, by whoever says it
        super().__init__(**kwargs)
        threading.Thread(target=self._watch, daemon=True).start()

    def _say_stopping(self):
        # Lets a test know that stop() or cancel() has been called.
        if self._stopping_said.acquire(blocking=False):
            say("stopping")

    def on_status(self, status):
        # Runs on the loop, so before teardown, but not while a ``def`` task
        # holds the loop.
        if status.stopping:
            self._say_stopping()

    def _watch(self):
        # Reads the status itself, so it also tells when the loop is held up.
        while not self.status.stopping:
            time.sleep(0.005)
        self._say_stopping()

    def teardown(self):
        say("teardown")

    @service.background
    async def coop(self, i, seconds):
        say("start", i)
        await asyncio.sleep(seconds)  # cancel() can interrupt this
        say("done", i)

    @service.background
    def blocking(self, i, seconds):
        say("start", i)
        time.sleep(seconds)  # nothing can interrupt this
        say("done", i)
"""


class Child:
    """A Python subprocess running `code` with the service module and helpers,
    whose output can be waited on line by line."""

    def __init__(self, code):
        source = (
            f"import {service_module.__name__} as service\n"
            + CHILD_PRELUDE
            + textwrap.dedent(code)
        )
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
        self.proc = subprocess.Popen(
            [sys.executable, "-c", source],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self.lines: list[str] = []
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr: list[str] = []
        self._pumps = [
            threading.Thread(target=self._pump_stdout),
            threading.Thread(target=lambda: self._stderr.extend(self.proc.stderr)),  # type: ignore[arg-type]
        ]
        for t in self._pumps:
            t.start()

    def _pump_stdout(self):
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self._lines.put(line.rstrip("\n"))
        self._lines.put(None)

    def expect(self, wanted, timeout=TIMEOUT):
        """Wait for an output line equal to `wanted`, or find it already seen."""
        deadline = time.monotonic() + timeout
        while wanted not in self.lines:
            try:
                line = self._lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                pytest.fail(f"no {wanted!r} in output: {self.lines}")
            if line is None:
                pytest.fail(f"exited before {wanted!r}: {self.lines} {self.stderr}")
            self.lines.append(line)
            if line == wanted:
                return

    def seen(self, wanted: str):
        """Whether an output line equal to `wanted` has arrived, without waiting."""
        while True:
            try:
                line = self._lines.get_nowait()
            except queue.Empty:
                break
            if line is None:  # leave the end of the output for expect()
                self._lines.put(None)
                break
            self.lines.append(line)
        return wanted in self.lines

    @property
    def exited(self):
        return self.proc.poll() is not None

    def interrupt_until(
        self,
        predicate: Callable[[], bool],
        what: str,
        *,
        every: float = 1.0,
        timeout: float = TIMEOUT,
    ):
        """Send Ctrl+C, and send it again every `every` seconds until
        `predicate()`.

        One is not always enough. Python runs its signal handler in the main
        thread, and a SIGINT that the OS hands to another thread does not wake
        a main thread that is blocked on a lock. Nothing happens, until the user
        presses Ctrl+C again. Waiting for the effect before the next step also
        keeps signals apart: those that arrive before Python has handled the
        first are merged into one.
        """
        deadline = time.monotonic() + timeout
        while True:
            self.proc.send_signal(signal.SIGINT)
            resend_at = min(time.monotonic() + every, deadline)
            while time.monotonic() < resend_at:
                if predicate():
                    return
                time.sleep(0.005)
            if predicate():
                return
            if time.monotonic() >= deadline:
                self.kill()
                pytest.fail(f"no {what} after Ctrl+C: {self.lines} {self.stderr}")

    def interrupted_twice(self) -> bool:
        """Whether the traceback of a Ctrl+C in a Ctrl+C handler is complete.

        It ends the chain of two tracebacks, each ending in KeyboardInterrupt;
        a Ctrl+C before it is finished interrupts the printing instead.
        """
        return self.exited or self.stderr.count("KeyboardInterrupt") >= 2

    def interrupted(self):
        """Whether the traceback of a Ctrl+C has been printed."""
        return self.exited or "KeyboardInterrupt" in self.stderr

    def alive_after(self, seconds):
        try:
            self.proc.wait(seconds)
        except subprocess.TimeoutExpired:
            return True
        return False

    def finish(self, timeout):
        """Wait for exit; return the seconds it took. Kill it on timeout."""
        start = time.monotonic()
        try:
            self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.kill()
            pytest.fail(f"still running after {timeout}s: {self.lines}")
        return time.monotonic() - start

    def kill(self):
        self.proc.kill()
        self.proc.wait()
        for t in self._pumps:
            t.join(TIMEOUT)

    @property
    def output(self):
        """Every stdout line, including any not yet waited for."""
        for t in self._pumps:
            t.join(TIMEOUT)
        while not self._lines.empty():
            line = self._lines.get_nowait()
            if line is not None:
                self.lines.append(line)
        return self.lines

    @property
    def stderr(self):
        return "".join(self._stderr)


@pytest.fixture
def child():
    children: list[Child] = []

    def factory(code):
        c = Child(code)
        children.append(c)
        return c

    yield factory
    for c in children:
        if c.proc.poll() is None:
            c.kill()
        for t in c._pumps:
            t.join(TIMEOUT)


ctrl_c = pytest.mark.skipif(sys.platform == "win32", reason="sends SIGINT")
KILLED_BY_SIGINT = -signal.SIGINT  # how Python exits on an unhandled Ctrl+C


@ctrl_c
def test_ctrl_c_while_waiting_cancels_the_task_and_exits(child):
    c = child(
        """
        with Svc() as svc:
            future = svc.coop(0, 30)
            say("ready")
            future.result()
        """
    )
    c.expect("start 0")
    c.expect("ready")
    c.interrupt_until(lambda: c.seen("stopping"), "cancel")
    c.finish(TIMEOUT)  # not after the 30s task
    assert c.proc.returncode == KILLED_BY_SIGINT
    assert "done 0" not in c.output
    assert "teardown" in c.output
    assert "KeyboardInterrupt" in c.stderr


@ctrl_c
def test_ctrl_c_while_draining_cancels_the_rest(child):
    """The block ended normally, so __exit__ is draining: Ctrl+C must turn
    that into cancel(), not leave the queue running to completion."""
    c = child(
        """
        with Svc() as svc:
            for i in range(20):
                svc.coop(i, 1)
            say("ready")
        """
    )
    c.expect("ready")
    c.expect("start 0")
    c.expect("stopping")  # __exit__ has called stop(), and is waiting in join()
    c.interrupt_until(lambda: c.exited, "exit")
    c.finish(TIMEOUT)  # not after 20 tasks of a second each
    assert c.proc.returncode == KILLED_BY_SIGINT
    assert sum(line.startswith("done") for line in c.output) <= 2
    assert "teardown" in c.output


@ctrl_c
def test_ctrl_c_waits_for_a_task_that_cannot_be_interrupted(child):
    """Python can't interrupt another thread, so the running task finishes;
    nothing after it runs, and teardown still happens."""
    c = child(
        """
        with Svc() as svc:
            future = svc.blocking(0, 1.5)
            svc.coop(1, 0)
            say("ready")
            future.result()
        """
    )
    c.expect("start 0")
    c.expect("ready")
    c.interrupt_until(lambda: c.seen("stopping"), "cancel")
    c.finish(TIMEOUT)
    assert c.proc.returncode == KILLED_BY_SIGINT
    assert "done 0" in c.output  # it waited for the task
    assert "start 1" not in c.output
    assert "teardown" in c.output


@ctrl_c
def test_second_ctrl_c_still_waits_for_the_stuck_task(child):
    """The worker isn't a daemon thread, so the interpreter waits for it at
    exit even after a second Ctrl+C. It still tears down."""
    c = child(
        """
        with Svc() as svc:
            future = svc.blocking(0, 2)
            say("ready")
            future.result()
        """
    )
    c.expect("start 0")
    c.expect("ready")
    c.interrupt_until(lambda: c.seen("stopping"), "cancel")  # now in join()
    c.interrupt_until(c.interrupted_twice, "second KeyboardInterrupt")
    c.finish(TIMEOUT)
    assert "done 0" in c.output  # it waited for the task
    assert "teardown" in c.output


@ctrl_c
def test_third_ctrl_c_abandons_the_stuck_task(child):
    """The escape hatch: interrupting the interpreter's wait for threads at
    exit gives up on the worker, without teardown."""
    c = child(
        """
        import threading

        def watch(svc):
            while not svc.status.stopping:
                time.sleep(0.005)
            say("cancelled")

        with Svc() as svc:
            future = svc.blocking(0, 30)
            threading.Thread(target=watch, args=(svc,), daemon=True).start()
            say("ready")
            future.result()
        """
    )
    c.expect("start 0")
    c.expect("ready")
    c.interrupt_until(lambda: c.seen("cancelled"), "cancel")  # now in join()
    # The main thread is then done, and the interpreter waits for the worker.
    c.interrupt_until(c.interrupted_twice, "second KeyboardInterrupt")
    c.interrupt_until(lambda: c.exited, "exit")
    c.finish(TIMEOUT)  # not after the 30s task
    assert "teardown" not in c.output


@ctrl_c
def test_ctrl_c_without_with_block_hangs_until_second_ctrl_c(child):
    """Rough edge: without `with` (or stop()), nothing cancels the service,
    so after Ctrl+C the interpreter waits for the worker at exit. A second
    Ctrl+C exits without teardown."""
    c = child(
        """
        svc = Svc()
        svc.start()
        svc.coop(0, 30)
        say("ready")
        time.sleep(30)
        """
    )
    c.expect("start 0")
    c.expect("ready")
    c.interrupt_until(c.interrupted, "KeyboardInterrupt")  # the main thread is done
    assert c.alive_after(1)  # the interpreter waits for the worker at exit
    c.interrupt_until(lambda: c.exited, "exit")
    c.finish(TIMEOUT)  # not after the 30s task
    assert "teardown" not in c.output
