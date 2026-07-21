#!/usr/bin/env python3
"""End-to-end quickstart: generates a small synthetic dataset, trains a tiny
model on a subset of it, and runs the trained model on a few example
sentences. Runnable in a couple of minutes on a laptop CPU/MPS.

This is NOT the real models/v1 training run (see README.md for that and for
real evaluation numbers) -- it's a fast, self-contained demo of the whole
pipeline: generate -> train -> predict, using a tiny model whose accuracy
should not be read as representative.

Usage:
    python examples/quickstart.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from torchserve_sentinel.evaluate import extract_spans, predict_tags_for_tokens  # noqa: E402
from torchserve_sentinel.labels import tokenize_with_offsets  # noqa: E402
from torchserve_sentinel.model import load_model_version  # noqa: E402
from torchserve_sentinel.train import TrainConfig, train  # noqa: E402

DATA_DIR = REPO_ROOT / "data" / "quickstart"
MODEL_DIR = REPO_ROOT / "models" / "quickstart"
CHECKPOINT_DIR = REPO_ROOT / "checkpoints-quickstart"

EXAMPLE_SENTENCES = [
    "Please contact Maria Alvarez at maria.alvarez@example.com about the order.",
    "Call 555-0182 or write to the office at 42 Elm Street, Springfield.",
    "The system is up and running with no issues today.",
]


def ensure_dataset() -> None:
    if (DATA_DIR / "train.jsonl").exists():
        return
    print(f"generating a small dataset at {DATA_DIR} ...")
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "data" / "generate.py"),
            "--version",
            "quickstart",
            "--seed",
            "42",
            "--train",
            "500",
            "--val",
            "100",
            "--test",
            "100",
        ],
        check=True,
        cwd=REPO_ROOT,
    )


def predict(model_dir: Path, text: str) -> list[dict]:
    loaded = load_model_version(model_dir)
    offsets = tokenize_with_offsets(text)
    tokens = [tok for tok, _, _ in offsets]
    tags = predict_tags_for_tokens(loaded, [tokens])[0]

    entities = []
    for entity_type, start_tok, end_tok in extract_spans(tags):
        start_char = offsets[start_tok][1]
        end_char = offsets[end_tok - 1][2]
        entities.append({"type": entity_type, "text": text[start_char:end_char]})
    return entities


def main() -> None:
    ensure_dataset()

    print("training a tiny model on a 500-example subset (a couple of minutes)...")
    cfg = TrainConfig(
        data_dir=str(DATA_DIR),
        output_dir=str(MODEL_DIR),
        epochs=1,
        batch_size=16,
        max_train_examples=500,
        max_val_examples=100,
        checkpoint_dir=str(CHECKPOINT_DIR),
    )
    train(cfg)

    print("\nrunning the trained model on a few example sentences:\n")
    for text in EXAMPLE_SENTENCES:
        entities = predict(MODEL_DIR, text)
        print(f"  text: {text!r}")
        if entities:
            for entity in entities:
                print(f"    - {entity['type']}: {entity['text']!r}")
        else:
            print("    (no entities found)")
        print()

    print(f"quickstart model saved at {MODEL_DIR}")
    print("this is a small demo model -- see README.md for real eval metrics from models/v1")


if __name__ == "__main__":
    main()
