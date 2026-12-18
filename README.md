# Aamon

A scaffold for building classes with background workers and observable statuses.

Each `Service` runs one asyncio event loop on its own thread. Methods marked
`@background` are queued on it and return a future that works for threads
(`.result()`) and for coroutines (`await`).

```python
import asyncio

from aamon import Service, background


class Mailer(Service):
    async def setup(self) -> None:
        self.conn = await connect()

    async def teardown(self) -> None:
        await self.conn.close()

    @background
    async def send(self, message: str) -> None:
        await asyncio.sleep(0.5)  # a delay is just an async method
        await self.conn.send(message)


with Mailer() as mailer:
    mailer.send("hello").result()
```

Use `PollingService` when many tasks can share one read: override `poll`, and
have tasks return `REQUEUE` until the shared state says they are done.
