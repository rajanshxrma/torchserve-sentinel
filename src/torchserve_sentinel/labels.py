"""BIO tag vocabulary for PII/sensitive-data token classification.

This is the single source of truth for the entity type list and the tag
scheme used across training, evaluation, and serving. `data/generate.py`
imports `ENTITY_TYPES` from here so the synthetic data generator and the
model always agree on the label set.
"""

from __future__ import annotations

import re

# Shared word/punctuation tokenizer. Used both by data/generate.py to build
# gold (tokens, tags) examples and by api.py at serving time to tokenize raw
# input text -- it MUST be the same tokenizer in both places, since the model
# is trained on this exact word segmentation.
_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def simple_tokenize(text: str) -> list[str]:
    """Split text into words and individual punctuation marks."""
    return _TOKEN_RE.findall(text)


def tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Like `simple_tokenize`, but also returns each token's (start, end)
    character offsets in `text` -- used at serving time to report entity
    spans back to the caller in terms of the original input string."""
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


ENTITY_TYPES: list[str] = [
    "PERSON",
    "EMAIL",
    "PHONE",
    "SSN",
    "CREDIT_CARD",
    "ADDRESS",
    "IP_ADDRESS",
]

OUTSIDE_TAG = "O"


def build_tag_list() -> list[str]:
    """Full BIO tag vocabulary: O, then B-<TYPE>/I-<TYPE> for every entity
    type, grouped by type. Order is deterministic and used to build the
    tag<->id mapping, so it must never be reordered once a model is trained
    against it (id assignments would silently shift)."""
    tags = [OUTSIDE_TAG]
    for entity_type in ENTITY_TYPES:
        tags.append(f"B-{entity_type}")
        tags.append(f"I-{entity_type}")
    return tags


TAGS: list[str] = build_tag_list()
TAG2ID: dict[str, int] = {tag: idx for idx, tag in enumerate(TAGS)}
ID2TAG: dict[int, str] = dict(enumerate(TAGS))
NUM_LABELS: int = len(TAGS)


def entity_type_of(tag: str) -> str | None:
    """Return the entity type encoded by a B-/I- tag, or None for 'O'."""
    if tag == OUTSIDE_TAG:
        return None
    prefix, _, entity_type = tag.partition("-")
    if prefix not in ("B", "I") or entity_type not in ENTITY_TYPES:
        raise ValueError(f"not a valid BIO tag: {tag!r}")
    return entity_type


def is_valid_transition(prev_tag: str, tag: str) -> bool:
    """True if `tag` may legally follow `prev_tag` in a BIO sequence.

    An I-<TYPE> tag is only valid immediately after B-<TYPE> or I-<TYPE> of
    the same type; O and any B-<TYPE> are always valid follow-ons.
    """
    if tag == OUTSIDE_TAG or tag.startswith("B-"):
        return True
    if tag.startswith("I-"):
        entity_type = tag[2:]
        return prev_tag in (f"B-{entity_type}", f"I-{entity_type}")
    raise ValueError(f"not a valid BIO tag: {tag!r}")


def tags_to_ids(tags: list[str]) -> list[int]:
    return [TAG2ID[t] for t in tags]


def ids_to_tags(ids: list[int]) -> list[str]:
    return [ID2TAG[i] for i in ids]
