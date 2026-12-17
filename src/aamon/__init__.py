from .service import CANCEL as CANCEL
from .service import REQUEUE as REQUEUE
from .service import Directive as Directive
from .service import FailureBehavior as FailureBehavior
from .service import PollingService as PollingService
from .service import Service as Service
from .service import ServiceCancelledException as ServiceCancelledException
from .service import State as State
from .service import Status as Status
from .service import TaskFuture as TaskFuture
from .service import Unrecoverable as Unrecoverable
from .service import background as background


def _example() -> None:
    import logging
    import time
    from concurrent.futures import Future
    from threading import current_thread

    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)

    class Example(Service):
        future: Future | None = None

        @background
        async def part2(self) -> None:
            logger.info("Worker: Start of Part 2")
            logger.info("Worker: End of Part 2")

        @background
        def part1(self) -> None:
            logger.info("Worker: Start of Part 1")
            self.sleep(0.5)
            self.future = self.part2()  # .result() here would deadlock
            logger.info("Worker: End of Part 1")

        def on_status(self, status: Status) -> None:
            logger.info(f"Status: {status}")

    logger.info(f"Main: {current_thread().ident}")
    logger.info("Main: Example 1")
    with Example() as e:
        f = e.part1()
        f.result()
        logger.info("Main: Closing Example 1")

    logger.info("")
    logger.info("Main: Example 2")
    e = Example()
    e.start()
    time.sleep(0.5)
    f = e.part1()
    f.cancel()
    e.stop()  # does not block
    e.join()  # blocks


if __name__ == "__main__":
    _example()
