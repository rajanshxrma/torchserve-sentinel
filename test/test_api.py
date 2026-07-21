"""FastAPI TestClient tests for /predict, /health, /metrics.

A tiny "smoke" model (same fast path CI uses to sanity-check the training
pipeline) is trained once per test session into a temp directory and served
by the app -- these tests exercise the real model-loading and real
inference path, not a mock, matching how the rest of this project tests
against real components. Accuracy of the tiny model isn't the point here
(that's what evaluate.py's real run against models/v1 is for); these tests
check request/response plumbing, validation, and observability wiring.

Also includes direct unit tests of DriftTracker (drift.py), since drift
doesn't have a dedicated test file in this project's layout but its PSI
math is worth checking against hand-built distributions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from torchserve_sentinel.drift import DriftTracker, population_stability_index
from torchserve_sentinel.evaluate import entity_type_distribution, predict_tags, read_jsonl
from torchserve_sentinel.model import load_model_version
from torchserve_sentinel.train import TrainConfig, train

REPO_ROOT = Path(__file__).resolve().parents[1]


# --- DriftTracker unit tests (no model / no client needed) -----------------


def test_psi_is_zero_when_distributions_match():
    dist = {"PERSON": 0.5, "EMAIL": 0.5}
    assert population_stability_index(dist, dist) == pytest.approx(0.0, abs=1e-9)


def test_psi_increases_as_distributions_diverge():
    baseline = {"PERSON": 0.5, "EMAIL": 0.3, "PHONE": 0.2}
    slightly_off = {"PERSON": 0.45, "EMAIL": 0.35, "PHONE": 0.2}
    very_off = {"PERSON": 0.05, "EMAIL": 0.05, "PHONE": 0.9}

    psi_small = population_stability_index(baseline, slightly_off)
    psi_large = population_stability_index(baseline, very_off)

    assert psi_small > 0
    assert psi_large > psi_small


def test_drift_tracker_reports_zero_with_no_data():
    tracker = DriftTracker(baseline_distribution={"PERSON": 1.0}, window_size=100)
    assert tracker.sample_size == 0
    assert tracker.psi() == 0.0


def test_drift_tracker_matches_baseline_after_matching_predictions():
    tracker = DriftTracker(baseline_distribution={"PERSON": 0.5, "EMAIL": 0.5}, window_size=100)
    tracker.record(["PERSON", "EMAIL"] * 10)
    assert tracker.psi() == pytest.approx(0.0, abs=1e-6)


def test_drift_tracker_window_evicts_oldest():
    tracker = DriftTracker(baseline_distribution={"PERSON": 1.0}, window_size=5)
    tracker.record(["PERSON"] * 5)
    tracker.record(["EMAIL"] * 5)
    assert tracker.sample_size == 5
    assert tracker.current_distribution()["EMAIL"] == 1.0


# --- API fixture: real (tiny) trained model, real FastAPI app --------------


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    models_root = tmp_path_factory.mktemp("api_test_models")
    checkpoint_dir = tmp_path_factory.mktemp("api_test_checkpoints")
    model_dir = models_root / "v1"

    cfg = TrainConfig(
        data_dir=str(REPO_ROOT / "data" / "v1"),
        output_dir=str(model_dir),
        epochs=1,
        batch_size=8,
        max_train_examples=200,
        max_val_examples=50,
        checkpoint_dir=str(checkpoint_dir),
    )
    train(cfg)

    # Give the smoke model a (small, real) baseline entity distribution so
    # the drift tracker has something non-trivial to compare against.
    loaded = load_model_version(model_dir)
    sample_examples = read_jsonl(REPO_ROOT / "data" / "v1" / "test.jsonl")[:100]
    sample_preds = predict_tags(loaded, sample_examples, batch_size=32)
    baseline = entity_type_distribution(sample_preds)

    metrics_path = model_dir / "metrics.json"
    existing = json.loads(metrics_path.read_text())
    existing["baseline_entity_distribution"] = baseline
    metrics_path.write_text(json.dumps(existing))

    os.environ["MODELS_ROOT"] = str(models_root)
    os.environ["MODEL_VERSION"] = "v1"

    from torchserve_sentinel.api import app  # imported after env vars are set

    with TestClient(app) as test_client:
        yield test_client


# --- /health -----------------------------------------------------------


@pytest.mark.slow
def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_version"] == "v1"
    assert "entity_types" in body
    assert "PERSON" in body["entity_types"]


# --- /predict: happy paths -----------------------------------------------


@pytest.mark.slow
def test_predict_single_text(client):
    response = client.post("/predict", json={"text": "Please contact John Smith today."})
    assert response.status_code == 200
    body = response.json()
    assert "entities" in body
    assert body["model_version"] == "v1"
    assert isinstance(body["entities"], list)
    for entity in body["entities"]:
        assert set(entity.keys()) == {"type", "text", "start", "end"}
        assert entity["start"] < entity["end"]


@pytest.mark.slow
def test_predict_batch_texts(client):
    texts = ["Call me at 555-0100.", "No sensitive data in this sentence."]
    response = client.post("/predict", json={"texts": texts})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "v1"
    assert len(body["results"]) == len(texts)
    for entities in body["results"]:
        assert isinstance(entities, list)


@pytest.mark.slow
def test_predict_entities_have_correct_character_offsets(client):
    text = "hello world"
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    for entity in response.json()["entities"]:
        assert text[entity["start"] : entity["end"]] == entity["text"]


# --- /predict: malformed input handling -----------------------------------


@pytest.mark.slow
def test_predict_rejects_empty_body(client):
    response = client.post("/predict", json={})
    assert response.status_code == 422


@pytest.mark.slow
def test_predict_rejects_both_text_and_texts(client):
    response = client.post("/predict", json={"text": "a", "texts": ["b"]})
    assert response.status_code == 422


@pytest.mark.slow
def test_predict_rejects_blank_text(client):
    response = client.post("/predict", json={"text": "   "})
    assert response.status_code == 422


@pytest.mark.slow
def test_predict_rejects_empty_texts_list(client):
    response = client.post("/predict", json={"texts": []})
    assert response.status_code == 422


@pytest.mark.slow
def test_predict_rejects_non_string_entry_in_texts(client):
    response = client.post("/predict", json={"texts": [123]})
    assert response.status_code == 422


@pytest.mark.slow
def test_predict_rejects_oversized_text(client):
    response = client.post("/predict", json={"text": "a" * 6000})
    assert response.status_code == 422


@pytest.mark.slow
def test_predict_rejects_malformed_json(client):
    response = client.post(
        "/predict", content="not json", headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422


# --- /metrics ---------------------------------------------------------------


@pytest.mark.slow
def test_metrics_exposes_expected_series(client):
    # Generate at least one observation for each metric first.
    client.post("/predict", json={"text": "Email me at test@example.com please."})

    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]

    body = response.text
    assert "torchserve_sentinel_request_latency_seconds" in body
    assert "torchserve_sentinel_batch_size" in body
    assert "torchserve_sentinel_entity_predictions_total" in body
    assert "torchserve_sentinel_drift_score" in body
    assert "torchserve_sentinel_requests_total" in body
