"""FastAPI serving app: POST /predict, GET /health, GET /metrics.

`/predict` requests are not run through the model one at a time -- they are
enqueued into a `MicroBatcher` (batching.py) that coalesces concurrent
requests into shared forward passes. See `test/test_batching.py` for the
proof that this actually reduces forward-pass count, and `test_api.py` for
endpoint-level behavior.

Which model version is served is controlled by the `MODEL_VERSION` env var
(e.g. "v1"); if unset, the highest `vN` present under `models/` is used.
"""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field, model_validator

from torchserve_sentinel import metrics as sentinel_metrics
from torchserve_sentinel.batching import MicroBatcher
from torchserve_sentinel.drift import DriftTracker
from torchserve_sentinel.evaluate import extract_spans, predict_tags_for_tokens
from torchserve_sentinel.labels import ENTITY_TYPES, tokenize_with_offsets
from torchserve_sentinel.model import latest_model_version_dir, load_model_version

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_ROOT = Path(os.environ.get("MODELS_ROOT", REPO_ROOT / "models"))
MAX_BATCH_SIZE = int(os.environ.get("SENTINEL_MAX_BATCH_SIZE", "16"))
MAX_BATCH_WAIT_SECONDS = float(os.environ.get("SENTINEL_MAX_BATCH_WAIT_SECONDS", "0.01"))
DRIFT_WINDOW_SIZE = int(os.environ.get("SENTINEL_DRIFT_WINDOW_SIZE", "1000"))
MAX_TEXT_LENGTH = int(os.environ.get("SENTINEL_MAX_TEXT_LENGTH", "5000"))


def resolve_model_dir() -> Path:
    version = os.environ.get("MODEL_VERSION")
    if version:
        model_dir = MODELS_ROOT / version
        if not model_dir.exists():
            raise FileNotFoundError(f"MODEL_VERSION={version!r} not found under {MODELS_ROOT}")
        return model_dir
    model_dir = latest_model_version_dir(MODELS_ROOT)
    if model_dir is None:
        raise FileNotFoundError(f"no model versions found under {MODELS_ROOT}")
    return model_dir


class Predictor:
    """Owns the loaded model and turns raw text into entity predictions.
    This is the callable handed to MicroBatcher as its predict_fn."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self.loaded = load_model_version(model_dir)
        baseline = self.loaded.metrics.get("baseline_entity_distribution", {})
        self.drift_tracker = DriftTracker(
            baseline_distribution=baseline or {t: 0.0 for t in ENTITY_TYPES},
            window_size=DRIFT_WINDOW_SIZE,
        )

    @property
    def version(self) -> str:
        return self.model_dir.name

    def predict_batch(self, texts: list[str]) -> list[list[dict]]:
        token_offsets_per_text = [tokenize_with_offsets(t) for t in texts]
        token_lists = [[tok for tok, _, _ in offs] for offs in token_offsets_per_text]

        pred_tags_per_text = predict_tags_for_tokens(self.loaded, token_lists)

        results: list[list[dict]] = []
        for text, offsets, tags in zip(texts, token_offsets_per_text, pred_tags_per_text):
            entities = []
            for entity_type, start_tok, end_tok in extract_spans(tags):
                start_char = offsets[start_tok][1]
                end_char = offsets[end_tok - 1][2]
                entities.append(
                    {
                        "type": entity_type,
                        "text": text[start_char:end_char],
                        "start": start_char,
                        "end": end_char,
                    }
                )
            results.append(entities)
        return results


class PredictRequest(BaseModel):
    text: str | None = Field(default=None, description="Single input text")
    texts: list[str] | None = Field(default=None, description="Batch of input texts")

    @model_validator(mode="after")
    def _exactly_one_of_text_or_texts(self) -> "PredictRequest":
        if (self.text is None) == (self.texts is None):
            raise ValueError("provide exactly one of 'text' or 'texts'")
        if self.text is not None and not self.text.strip():
            raise ValueError("'text' must not be empty")
        if self.texts is not None:
            if len(self.texts) == 0:
                raise ValueError("'texts' must not be empty")
            for t in self.texts:
                if not isinstance(t, str) or not t.strip():
                    raise ValueError("every entry in 'texts' must be a non-empty string")
        all_texts = [self.text] if self.text is not None else self.texts
        for t in all_texts:
            if len(t) > MAX_TEXT_LENGTH:
                raise ValueError(f"text exceeds max length of {MAX_TEXT_LENGTH} characters")
        return self


class EntityOut(BaseModel):
    type: str
    text: str
    start: int
    end: int


class PredictSingleResponse(BaseModel):
    entities: list[EntityOut]
    model_version: str


class PredictBatchResponse(BaseModel):
    results: list[list[EntityOut]]
    model_version: str


class AppState:
    predictor: Predictor | None = None
    batcher: MicroBatcher | None = None


state = AppState()


async def _batch_predict_fn(texts: list[str]) -> list[list[dict]]:
    sentinel_metrics.BATCH_SIZE.observe(len(texts))
    return state.predictor.predict_batch(texts)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_dir = resolve_model_dir()
    state.predictor = Predictor(model_dir)
    state.batcher = MicroBatcher(
        _batch_predict_fn,
        max_batch_size=MAX_BATCH_SIZE,
        max_wait_seconds=MAX_BATCH_WAIT_SECONDS,
    )
    await state.batcher.start()
    try:
        yield
    finally:
        await state.batcher.stop()


app = FastAPI(title="torchserve-sentinel", lifespan=lifespan)


def _record_predictions(entities_per_text: list[list[dict]]) -> None:
    all_types: list[str] = []
    for entities in entities_per_text:
        for entity in entities:
            sentinel_metrics.ENTITY_PREDICTIONS.labels(entity_type=entity["type"]).inc()
            all_types.append(entity["type"])
    state.predictor.drift_tracker.record(all_types)
    sentinel_metrics.DRIFT_SCORE.set(state.predictor.drift_tracker.psi())


@app.post("/predict")
async def predict(request: PredictRequest):
    start_time = time.monotonic()
    try:
        if request.text is not None:
            entities = await state.batcher.predict(request.text)
            _record_predictions([entities])
            sentinel_metrics.REQUESTS_TOTAL.labels(outcome="ok").inc()
            return PredictSingleResponse(
                entities=[EntityOut(**e) for e in entities],
                model_version=state.predictor.version,
            )
        else:
            entities_per_text = await asyncio_gather_predict(request.texts)
            _record_predictions(entities_per_text)
            sentinel_metrics.REQUESTS_TOTAL.labels(outcome="ok").inc()
            return PredictBatchResponse(
                results=[[EntityOut(**e) for e in ents] for ents in entities_per_text],
                model_version=state.predictor.version,
            )
    except Exception:
        sentinel_metrics.REQUESTS_TOTAL.labels(outcome="error").inc()
        raise
    finally:
        sentinel_metrics.REQUEST_LATENCY.observe(time.monotonic() - start_time)


async def asyncio_gather_predict(texts: list[str]) -> list[list[dict]]:
    return list(await asyncio.gather(*(state.batcher.predict(t) for t in texts)))


@app.get("/health")
async def health():
    if state.predictor is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {
        "status": "ok",
        "model_version": state.predictor.version,
        "device": str(state.predictor.loaded.device),
        "entity_types": ENTITY_TYPES,
    }


@app.get("/metrics")
async def metrics_endpoint():
    if state.predictor is not None:
        sentinel_metrics.DRIFT_SCORE.set(state.predictor.drift_tracker.psi())
    return Response(
        content=sentinel_metrics.render_latest(),
        media_type=sentinel_metrics.METRICS_CONTENT_TYPE,
    )
