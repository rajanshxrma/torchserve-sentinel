"""Prometheus metric definitions for the serving API.

All metrics are prefixed `torchserve_sentinel_` and registered against a
dedicated CollectorRegistry (rather than the global default) so that
importing this module repeatedly in tests doesn't raise "duplicate metric"
errors.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

REGISTRY = CollectorRegistry()

REQUEST_LATENCY = Histogram(
    "torchserve_sentinel_request_latency_seconds",
    "Latency of /predict requests, end to end (including time spent waiting"
    " in the micro-batch queue)",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
    registry=REGISTRY,
)

BATCH_SIZE = Histogram(
    "torchserve_sentinel_batch_size",
    "Size of micro-batches actually sent through the model in one forward pass",
    buckets=(1, 2, 4, 8, 12, 16, 24, 32, 48, 64),
    registry=REGISTRY,
)

ENTITY_PREDICTIONS = Counter(
    "torchserve_sentinel_entity_predictions_total",
    "Count of predicted entities, by entity type",
    labelnames=("entity_type",),
    registry=REGISTRY,
)

DRIFT_SCORE = Gauge(
    "torchserve_sentinel_drift_score",
    "Population Stability Index between the rolling predicted entity-type"
    " distribution and the eval-set baseline for the currently served model"
    " version. See drift.py for exactly what this does and does not detect.",
    registry=REGISTRY,
)

REQUESTS_TOTAL = Counter(
    "torchserve_sentinel_requests_total",
    "Total /predict requests received, by outcome",
    labelnames=("outcome",),  # "ok" | "error"
    registry=REGISTRY,
)


def render_latest() -> bytes:
    return generate_latest(REGISTRY)


METRICS_CONTENT_TYPE = CONTENT_TYPE_LATEST
