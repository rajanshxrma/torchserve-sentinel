"""Async micro-batcher for the `/predict` endpoint.

Incoming requests enqueue their input and await a future. A background
worker task drains the queue once it has accumulated `max_batch_size` items
OR `max_wait_seconds` has elapsed since the first item in the current batch
arrived, whichever comes first -- then it runs a single call to the wrapped
prediction function over the whole batch and resolves each caller's future
with its slice of the output.

This is what makes "batched inference" real rather than nominal: concurrent
callers that land within the same window share one forward pass instead of
each triggering their own. `test_batching.py` proves this by firing several
concurrent requests and asserting they were served by fewer batches than
requests.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Generic, TypeVar

T = TypeVar("T")
R = TypeVar("R")

PredictFn = Callable[[list[T]], "list[R] | Awaitable[list[R]]"]


@dataclass
class BatcherStats:
    batches_processed: int = 0
    items_processed: int = 0
    max_observed_batch_size: int = 0


class MicroBatcher(Generic[T, R]):
    """Generic async micro-batcher. `predict_fn` receives a list of inputs
    and must return a list of outputs of the same length and order."""

    def __init__(
        self,
        predict_fn: PredictFn,
        max_batch_size: int = 16,
        max_wait_seconds: float = 0.01,
    ):
        self._predict_fn = predict_fn
        self.max_batch_size = max_batch_size
        self.max_wait_seconds = max_wait_seconds
        self._queue: asyncio.Queue = asyncio.Queue()
        self.stats = BatcherStats()
        self._worker_task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._worker_task is None:
            self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

    async def predict(self, item: T) -> R:
        """Enqueue one item and await its result. Safe to call concurrently
        from many coroutines/requests -- that's the whole point."""
        if self._worker_task is None:
            await self.start()
        loop = asyncio.get_event_loop()
        future: asyncio.Future = loop.create_future()
        await self._queue.put((item, future))
        return await future

    async def _collect_batch(self) -> tuple[list[T], list[asyncio.Future]]:
        # Blocks until at least one item is available.
        item, future = await self._queue.get()
        items, futures = [item], [future]

        deadline = time.monotonic() + self.max_wait_seconds
        while len(items) < self.max_batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                item, future = await asyncio.wait_for(self._queue.get(), timeout=remaining)
            except asyncio.TimeoutError:
                break
            items.append(item)
            futures.append(future)

        return items, futures

    async def _worker_loop(self) -> None:
        while True:
            items, futures = await self._collect_batch()

            self.stats.batches_processed += 1
            self.stats.items_processed += len(items)
            self.stats.max_observed_batch_size = max(
                self.stats.max_observed_batch_size, len(items)
            )

            try:
                results = self._predict_fn(items)
                if inspect.isawaitable(results):
                    results = await results
            except Exception as exc:  # noqa: BLE001 -- propagate to every caller in the batch
                for f in futures:
                    if not f.done():
                        f.set_exception(exc)
                continue

            if len(results) != len(items):
                err = ValueError(
                    f"predict_fn returned {len(results)} results for {len(items)} inputs"
                )
                for f in futures:
                    if not f.done():
                        f.set_exception(err)
                continue

            for f, r in zip(futures, results):
                if not f.done():
                    f.set_result(r)
