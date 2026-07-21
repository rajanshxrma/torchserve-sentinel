"""Model loading/wrapping for PII token classification.

Wraps a HuggingFace `AutoModelForTokenClassification` (DistilBERT by default)
with the project's BIO label set, and provides the save/load conventions used
by the directory-based model versioning scheme (`models/v1/`, `models/v2/`,
...).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from torchserve_sentinel.labels import ID2TAG, NUM_LABELS, TAG2ID

BASE_MODEL_NAME = "distilbert-base-uncased"


def best_available_device() -> torch.device:
    """Prefer Apple Silicon MPS, then CUDA, then CPU. This project is
    developed and served on Apple Silicon, so MPS is the common case."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_base_model(model_name: str = BASE_MODEL_NAME) -> PreTrainedModel:
    """Load the pretrained base model with a freshly initialized token
    classification head sized to our BIO label set. Used to start training a
    new model version from scratch."""
    return AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        id2label=ID2TAG,
        label2id=TAG2ID,
    )


def load_tokenizer(model_name: str = BASE_MODEL_NAME) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_name)


@dataclass
class LoadedModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    version: str
    metrics: dict


def save_model_version(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    version_dir: Path,
    metrics: dict | None = None,
) -> None:
    """Save weights + tokenizer + label mappings + (optionally) metrics.json
    into a `models/vN/` directory. This is the entire "model registry" for
    this project -- see the README for why a directory convention is enough
    here instead of standing up a registry service."""
    version_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(version_dir)
    tokenizer.save_pretrained(version_dir)
    (version_dir / "labels.json").write_text(
        json.dumps({"id2label": ID2TAG, "label2id": TAG2ID}, indent=2)
    )
    if metrics is not None:
        (version_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))


def load_model_version(version_dir: Path, device: torch.device | None = None) -> LoadedModel:
    """Load a trained model version from `models/vN/`."""
    if not version_dir.exists():
        raise FileNotFoundError(f"model version directory not found: {version_dir}")
    device = device or best_available_device()
    model = AutoModelForTokenClassification.from_pretrained(version_dir)
    tokenizer = AutoTokenizer.from_pretrained(version_dir)
    model.to(device)
    model.eval()

    metrics_path = version_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        device=device,
        version=version_dir.name,
        metrics=metrics,
    )


def latest_model_version_dir(models_root: Path) -> Path | None:
    """Return the highest `vN` directory under `models_root`, or None if
    none exist. Used by api.py to pick a default when MODEL_VERSION is unset."""
    if not models_root.exists():
        return None
    candidates = []
    for entry in models_root.iterdir():
        if entry.is_dir() and entry.name.startswith("v") and entry.name[1:].isdigit():
            candidates.append(entry)
    if not candidates:
        return None
    return max(candidates, key=lambda p: int(p.name[1:]))
