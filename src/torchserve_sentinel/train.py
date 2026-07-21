"""Fine-tune DistilBERT for PII/sensitive-data token classification.

Loads a versioned dataset (`data/vN/{train,val}.jsonl`), fine-tunes
`distilbert-base-uncased` with a token classification head over the BIO tag
set in `labels.py`, and saves the result as a new model version
(`models/vN/`) along with a `metrics.json` documenting training config and
per-epoch training/validation loss.

Also serves as the CI "smoke train": with `--smoke` it trains on a tiny data
subset for one epoch, completing in well under a minute, to prove the
end-to-end training pipeline actually runs (not just that its pieces pass
isolated unit tests).

Usage:
    python -m torchserve_sentinel.train --data-dir data/v1 --output-dir models/v1
    python -m torchserve_sentinel.train --smoke   # fast CI pipeline check
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from torchserve_sentinel.labels import NUM_LABELS, TAG2ID
from torchserve_sentinel.model import (
    BASE_MODEL_NAME,
    best_available_device,
    load_base_model,
    load_tokenizer,
    save_model_version,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def read_jsonl(path: Path) -> list[dict]:
    examples = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


class TokenClassificationDataset(Dataset):
    """Wraps pre-tokenized (word-level) examples and aligns BIO labels to
    the model's subword tokenization at __getitem__ time."""

    def __init__(self, examples: list[dict], tokenizer, max_length: int = 128):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        ex = self.examples[idx]
        tokens, tags = ex["tokens"], ex["tags"]

        encoding = self.tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=True,
            max_length=self.max_length,
        )
        word_ids = encoding.word_ids()
        label_ids = []
        prev_word_id = None
        for word_id in word_ids:
            if word_id is None:
                # special token ([CLS], [SEP], padding)
                label_ids.append(-100)
            elif word_id != prev_word_id:
                # first subword piece of a word: use its gold tag
                label_ids.append(TAG2ID[tags[word_id]])
            else:
                # continuation subword piece: excluded from the loss
                label_ids.append(-100)
            prev_word_id = word_id

        return {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"],
            "labels": label_ids,
        }


def make_collate_fn(tokenizer):
    def collate(batch: list[dict]) -> dict:
        max_len = max(len(item["input_ids"]) for item in batch)
        pad_id = tokenizer.pad_token_id

        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad_len)
            attention_mask.append(item["attention_mask"] + [0] * pad_len)
            labels.append(item["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


@dataclass
class TrainConfig:
    data_dir: str
    output_dir: str
    base_model: str = BASE_MODEL_NAME
    epochs: int = 3
    batch_size: int = 16
    lr: float = 5e-5
    max_length: int = 128
    seed: int = 42
    max_train_examples: int | None = None
    max_val_examples: int | None = None
    checkpoint_dir: str = "checkpoints"


def token_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> tuple[int, int]:
    """Returns (correct, total) over non-ignored (-100) label positions."""
    preds = logits.argmax(dim=-1)
    mask = labels != -100
    correct = ((preds == labels) & mask).sum().item()
    total = mask.sum().item()
    return correct, total


def run_epoch(model, loader, device, optimizer=None) -> dict:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, n_batches = 0.0, 0
    correct, total = 0, 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        if is_train:
            optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss

        if is_train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        n_batches += 1
        c, t = token_accuracy(outputs.logits.detach(), batch["labels"])
        correct += c
        total += t

    return {
        "loss": total_loss / max(n_batches, 1),
        "token_accuracy": correct / max(total, 1),
    }


def train(cfg: TrainConfig) -> dict:
    torch.manual_seed(cfg.seed)

    data_dir = Path(cfg.data_dir)
    train_examples = read_jsonl(data_dir / "train.jsonl")
    val_examples = read_jsonl(data_dir / "val.jsonl")

    if cfg.max_train_examples is not None:
        train_examples = train_examples[: cfg.max_train_examples]
    if cfg.max_val_examples is not None:
        val_examples = val_examples[: cfg.max_val_examples]

    device = best_available_device()
    print(f"device: {device}")
    print(f"train examples: {len(train_examples)}, val examples: {len(val_examples)}")

    tokenizer = load_tokenizer(cfg.base_model)
    model = load_base_model(cfg.base_model)
    model.to(device)

    train_ds = TokenClassificationDataset(train_examples, tokenizer, cfg.max_length)
    val_ds = TokenClassificationDataset(val_examples, tokenizer, cfg.max_length)
    collate = make_collate_fn(tokenizer)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    checkpoint_dir = Path(cfg.checkpoint_dir)
    best_dir = checkpoint_dir / "best"
    latest_dir = checkpoint_dir / "latest"

    history = []
    best_val_loss = float("inf")
    start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.time()
        train_metrics = run_epoch(model, train_loader, device, optimizer)
        val_metrics = run_epoch(model, val_loader, device, optimizer=None)
        elapsed = time.time() - epoch_start

        print(
            f"epoch {epoch}/{cfg.epochs} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['token_accuracy']:.4f} "
            f"({elapsed:.1f}s)"
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_token_accuracy": train_metrics["token_accuracy"],
                "val_loss": val_metrics["loss"],
                "val_token_accuracy": val_metrics["token_accuracy"],
                "seconds": elapsed,
            }
        )

        # Only two checkpoints are ever kept on disk: "latest" (this epoch,
        # always overwritten) and "best" (overwritten only on improvement).
        # Every epoch's full weights are deliberately NOT retained.
        save_model_version(model, tokenizer, latest_dir)
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            save_model_version(model, tokenizer, best_dir)

    total_seconds = time.time() - start

    output_dir = Path(cfg.output_dir)
    # Promote the best checkpoint to the versioned model directory.
    if output_dir.exists():
        shutil.rmtree(output_dir)
    shutil.copytree(best_dir, output_dir)

    metrics = {
        "training": {
            "config": asdict(cfg),
            "num_labels": NUM_LABELS,
            "history": history,
            "best_val_loss": best_val_loss,
            "total_train_seconds": total_seconds,
        }
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Reclaim disk: the promoted copy in output_dir is now the artifact of
    # record, so the working checkpoint directory is no longer needed.
    shutil.rmtree(checkpoint_dir, ignore_errors=True)

    print(f"saved model version to {output_dir}")
    return metrics


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "v1"))
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "models" / "v1"))
    parser.add_argument("--base-model", default=BASE_MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-val-examples", type=int, default=None)
    parser.add_argument(
        "--checkpoint-dir", default=str(REPO_ROOT / "checkpoints"), help="scratch dir"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="fast pipeline check: tiny data subset, 1 epoch, CPU-friendly",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()

    cfg = TrainConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        seed=args.seed,
        max_train_examples=args.max_train_examples,
        max_val_examples=args.max_val_examples,
        checkpoint_dir=args.checkpoint_dir,
    )

    if args.smoke:
        cfg.epochs = 1
        cfg.max_train_examples = cfg.max_train_examples or 200
        cfg.max_val_examples = cfg.max_val_examples or 50
        cfg.batch_size = min(cfg.batch_size, 8)

    train(cfg)


if __name__ == "__main__":
    main()
