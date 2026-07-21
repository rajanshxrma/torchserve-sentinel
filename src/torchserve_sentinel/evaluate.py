"""Evaluate a trained model version: per-entity precision/recall/F1, a
token-level confusion summary, and the predicted entity-type distribution
that becomes the drift baseline for that model version.

The metric computation functions (`extract_spans`, `entity_prf`,
`token_confusion_matrix`, `entity_type_distribution`) are pure and take
plain tag lists, independent of model inference, so they can be unit tested
against small hand-built fixtures without loading a model
(`test/test_evaluate.py`).

Usage:
    python -m torchserve_sentinel.evaluate --model-dir models/v1 \
        --data-file data/v1/test.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from torchserve_sentinel.labels import ENTITY_TYPES, TAGS
from torchserve_sentinel.model import load_model_version

REPO_ROOT = Path(__file__).resolve().parents[2]

Span = tuple[str, int, int]  # (entity_type, start_idx, end_idx_exclusive)


def read_jsonl(path: Path) -> list[dict]:
    examples = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def extract_spans(tags: list[str]) -> list[Span]:
    """Extract (type, start, end) entity spans from a BIO tag sequence.
    Lenient: an orphan I-<TYPE> tag (not preceded by a matching B-/I-) is
    treated as starting a new span rather than being discarded, since model
    predictions are not guaranteed to respect BIO transition rules the way
    gold labels are."""
    spans: list[Span] = []
    start: int | None = None
    cur_type: str | None = None

    def close(end: int) -> None:
        nonlocal start, cur_type
        if start is not None:
            spans.append((cur_type, start, end))
        start, cur_type = None, None

    for i, tag in enumerate(tags):
        if tag == "O":
            close(i)
        elif tag.startswith("B-"):
            close(i)
            cur_type, start = tag[2:], i
        elif tag.startswith("I-"):
            etype = tag[2:]
            if start is not None and cur_type == etype:
                continue
            close(i)
            cur_type, start = etype, i
        else:
            raise ValueError(f"not a valid BIO tag: {tag!r}")
    close(len(tags))
    return spans


def entity_prf(
    gold_tags_per_example: list[list[str]],
    pred_tags_per_example: list[list[str]],
) -> dict:
    """Per-entity-type precision/recall/F1 (exact span match) plus overall
    micro and macro averages."""
    tp: Counter = Counter()
    fp: Counter = Counter()
    fn: Counter = Counter()

    for gold_tags, pred_tags in zip(gold_tags_per_example, pred_tags_per_example):
        gold_spans = set(extract_spans(gold_tags))
        pred_spans = set(extract_spans(pred_tags))

        for span in pred_spans:
            entity_type = span[0]
            if span in gold_spans:
                tp[entity_type] += 1
            else:
                fp[entity_type] += 1
        for span in gold_spans:
            if span not in pred_spans:
                fn[span[0]] += 1

    per_entity = {}
    for entity_type in ENTITY_TYPES:
        t, f_p, f_n = tp[entity_type], fp[entity_type], fn[entity_type]
        precision = t / (t + f_p) if (t + f_p) > 0 else 0.0
        recall = t / (t + f_n) if (t + f_n) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        per_entity[entity_type] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": t + f_n,
            "tp": t,
            "fp": f_p,
            "fn": f_n,
        }

    total_tp, total_fp, total_fn = sum(tp.values()), sum(fp.values()), sum(fn.values())
    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall) > 0
        else 0.0
    )
    macro_f1 = sum(v["f1"] for v in per_entity.values()) / len(per_entity)

    return {
        "per_entity": per_entity,
        "micro": {"precision": micro_precision, "recall": micro_recall, "f1": micro_f1},
        "macro_f1": macro_f1,
    }


def token_confusion_matrix(
    gold_tags_per_example: list[list[str]],
    pred_tags_per_example: list[list[str]],
) -> dict[str, dict[str, int]]:
    """Token-level confusion matrix over the full BIO tag vocabulary:
    matrix[gold_tag][predicted_tag] = count."""
    matrix: dict[str, dict[str, int]] = {g: {p: 0 for p in TAGS} for g in TAGS}
    for gold_tags, pred_tags in zip(gold_tags_per_example, pred_tags_per_example):
        for g, p in zip(gold_tags, pred_tags):
            matrix[g][p] += 1
    return matrix


def entity_type_distribution(tags_per_example: list[list[str]]) -> dict[str, float]:
    """Normalized distribution of entity types among B-<TYPE> spans (i.e.
    counting entities, not tokens). Used as the drift baseline."""
    counts = Counter()
    for tags in tags_per_example:
        for entity_type, _, _ in extract_spans(tags):
            counts[entity_type] += 1
    total = sum(counts.values())
    if total == 0:
        return {t: 0.0 for t in ENTITY_TYPES}
    return {t: counts.get(t, 0) / total for t in ENTITY_TYPES}


@torch.no_grad()
def predict_tags_for_tokens(
    loaded_model,
    token_lists: list[list[str]],
    batch_size: int = 32,
    max_length: int = 128,
) -> list[list[str]]:
    """Run the model over already word-tokenized inputs and return one
    predicted BIO tag per input word (first-subword's prediction is used for
    each word, mirroring how labels were aligned during training). This is
    the shared inference core used by both offline evaluation and the
    `/predict` serving path (api.py) -- both need the exact same tokenize
    -> subword-align -> forward-pass -> word-level-tag pipeline."""
    model, tokenizer, device = loaded_model.model, loaded_model.tokenizer, loaded_model.device
    id2label = model.config.id2label

    predictions: list[list[str]] = []
    for start in range(0, len(token_lists), batch_size):
        batch = token_lists[start : start + batch_size]
        # Empty token lists (e.g. an empty input string) can't be sent
        # through is_split_into_words tokenization; short-circuit them.
        nonempty_idxs = [i for i, toks in enumerate(batch) if toks]
        batch_predictions: list[list[str]] = [[] for _ in batch]
        if not nonempty_idxs:
            predictions.extend(batch_predictions)
            continue

        nonempty_batch = [batch[i] for i in nonempty_idxs]
        encoding = tokenizer(
            nonempty_batch,
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        ).to(device)

        logits = model(**encoding).logits
        pred_ids = logits.argmax(dim=-1).cpu()

        for local_i, tokens in enumerate(nonempty_batch):
            word_ids = encoding.word_ids(batch_index=local_i)
            word_tags = ["O"] * len(tokens)
            seen_words = set()
            for pos, word_id in enumerate(word_ids):
                if word_id is None or word_id in seen_words:
                    continue
                seen_words.add(word_id)
                word_tags[word_id] = id2label[int(pred_ids[local_i, pos])]
            batch_predictions[nonempty_idxs[local_i]] = word_tags

        predictions.extend(batch_predictions)

    return predictions


def predict_tags(
    loaded_model,
    examples: list[dict],
    batch_size: int = 32,
    max_length: int = 128,
) -> list[list[str]]:
    """Convenience wrapper over `predict_tags_for_tokens` for examples shaped
    like the JSONL dataset records (dicts with a "tokens" key)."""
    return predict_tags_for_tokens(
        loaded_model,
        [ex["tokens"] for ex in examples],
        batch_size=batch_size,
        max_length=max_length,
    )


def evaluate(model_dir: Path, data_file: Path, batch_size: int = 32) -> dict:
    loaded = load_model_version(model_dir)
    examples = read_jsonl(data_file)

    gold_tags = [ex["tags"] for ex in examples]
    pred_tags = predict_tags(loaded, examples, batch_size=batch_size)

    prf = entity_prf(gold_tags, pred_tags)
    confusion = token_confusion_matrix(gold_tags, pred_tags)
    baseline_distribution = entity_type_distribution(pred_tags)

    return {
        "evaluation": {
            "data_file": str(data_file),
            "num_examples": len(examples),
            "per_entity": prf["per_entity"],
            "micro": prf["micro"],
            "macro_f1": prf["macro_f1"],
            "confusion_matrix": confusion,
        },
        "baseline_entity_distribution": baseline_distribution,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(REPO_ROOT / "models" / "v1"))
    parser.add_argument("--data-file", default=str(REPO_ROOT / "data" / "v1" / "test.jsonl"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    results = evaluate(model_dir, Path(args.data_file), batch_size=args.batch_size)

    metrics_path = model_dir / "metrics.json"
    existing = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    existing.update(results)
    metrics_path.write_text(json.dumps(existing, indent=2))

    print(f"micro P/R/F1: {results['evaluation']['micro']}")
    print("per-entity F1:")
    for entity_type, m in results["evaluation"]["per_entity"].items():
        print(
            f"  {entity_type:<12} precision={m['precision']:.3f} "
            f"recall={m['recall']:.3f} f1={m['f1']:.3f} support={m['support']}"
        )
    print(f"wrote evaluation results to {metrics_path}")


if __name__ == "__main__":
    main()
