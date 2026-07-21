"""Proof that MicroBatcher actually batches: concurrent requests landing
within the same window are served by ONE call to predict_fn (fewer forward
passes than requests), and every caller still gets the exact result it
would have gotten from a sequential single-item call."""

import asyncio

import pytest

from torchserve_sentinel.batching import MicroBatcher


def sequential_predict(items: list[int]) -> list[int]:
    """Stand-in 'model': doubles each input. Deterministic and cheap, so
    results can be compared 1:1 against the batched path."""
    return [item * 2 for item in items]


class CountingPredictor:
    """Wraps a predict function and counts how many times it was actually
    invoked (i.e. how many forward passes happened), plus the batch sizes
    seen -- the concurrency-correctness proof depends on this being lower
    than the number of individual requests."""

    def __init__(self, fn):
        self.fn = fn
        self.call_count = 0
        self.batch_sizes: list[int] = []

    def __call__(self, items: list[int]) -> list[int]:
        self.call_count += 1
        self.batch_sizes.append(len(items))
        return self.fn(items)


@pytest.mark.asyncio
async def test_single_request_returns_correct_result():
    predictor = CountingPredictor(sequential_predict)
    batcher = MicroBatcher(predictor, max_batch_size=16, max_wait_seconds=0.02)
    await batcher.start()
    try:
        result = await batcher.predict(5)
        assert result == 10
        assert predictor.call_count == 1
    finally:
        await batcher.stop()


@pytest.mark.asyncio
async def test_concurrent_requests_match_sequential_single_item_inference():
    predictor = CountingPredictor(sequential_predict)
    batcher = MicroBatcher(predictor, max_batch_size=16, max_wait_seconds=0.05)
    await batcher.start()
    try:
        inputs = list(range(20))
        batched_results = await asyncio.gather(*(batcher.predict(x) for x in inputs))

        # What sequential, one-at-a-time inference would have produced.
        sequential_results = [sequential_predict([x])[0] for x in inputs]

        assert list(batched_results) == sequential_results
    finally:
        await batcher.stop()


@pytest.mark.asyncio
async def test_concurrent_requests_use_fewer_forward_passes_than_requests():
    predictor = CountingPredictor(sequential_predict)
    # Generous window so all 20 concurrently-fired requests land together.
    batcher = MicroBatcher(predictor, max_batch_size=32, max_wait_seconds=0.1)
    await batcher.start()
    try:
        inputs = list(range(20))
        await asyncio.gather(*(batcher.predict(x) for x in inputs))

        assert predictor.call_count < len(inputs)
        assert predictor.call_count == 1
        assert predictor.batch_sizes == [20]
    finally:
        await batcher.stop()


@pytest.mark.asyncio
async def test_batch_size_cap_splits_large_bursts_into_multiple_batches():
    predictor = CountingPredictor(sequential_predict)
    batcher = MicroBatcher(predictor, max_batch_size=8, max_wait_seconds=0.1)
    await batcher.start()
    try:
        inputs = list(range(25))
        results = await asyncio.gather(*(batcher.predict(x) for x in inputs))

        assert list(results) == [x * 2 for x in inputs]
        # 25 items with a cap of 8 must span at least 4 batches, and still
        # far fewer batches than individual requests.
        assert predictor.call_count >= 4
        assert predictor.call_count < len(inputs)
        assert all(size <= 8 for size in predictor.batch_sizes)
    finally:
        await batcher.stop()


@pytest.mark.asyncio
async def test_time_window_flushes_partial_batch_without_waiting_for_full_size():
    predictor = CountingPredictor(sequential_predict)
    batcher = MicroBatcher(predictor, max_batch_size=100, max_wait_seconds=0.03)
    await batcher.start()
    try:
        # Only 3 requests: nowhere near max_batch_size, so this proves the
        # time-window flush path (not just the size-cap path).
        result = await asyncio.gather(*(batcher.predict(x) for x in [1, 2, 3]))
        assert result == [2, 4, 6]
        assert predictor.call_count == 1
    finally:
        await batcher.stop()


@pytest.mark.asyncio
async def test_sequential_requests_each_get_their_own_batch():
    """When requests are NOT concurrent (each awaited fully before the next
    starts), there is no window for them to share -- this is the contrast
    case showing the batcher isn't just always coalescing everything."""
    predictor = CountingPredictor(sequential_predict)
    batcher = MicroBatcher(predictor, max_batch_size=16, max_wait_seconds=0.01)
    await batcher.start()
    try:
        results = []
        for x in range(5):
            results.append(await batcher.predict(x))
        assert results == [0, 2, 4, 6, 8]
        assert predictor.call_count == 5
    finally:
        await batcher.stop()


@pytest.mark.asyncio
async def test_exception_in_predict_fn_propagates_to_all_callers_in_batch():
    def failing_predict(items: list[int]) -> list[int]:
        raise RuntimeError("model exploded")

    predictor = CountingPredictor(failing_predict)
    batcher = MicroBatcher(predictor, max_batch_size=16, max_wait_seconds=0.05)
    await batcher.start()
    try:
        with pytest.raises(RuntimeError, match="model exploded"):
            await asyncio.gather(*(batcher.predict(x) for x in [1, 2, 3]))
    finally:
        await batcher.stop()


@pytest.mark.asyncio
async def test_async_predict_fn_is_supported():
    async def async_predict(items: list[int]) -> list[int]:
        await asyncio.sleep(0)
        return [item * 3 for item in items]

    predictor = CountingPredictor(async_predict)
    batcher = MicroBatcher(predictor, max_batch_size=16, max_wait_seconds=0.05)
    await batcher.start()
    try:
        results = await asyncio.gather(*(batcher.predict(x) for x in [1, 2, 3]))
        assert results == [3, 6, 9]
    finally:
        await batcher.stop()
