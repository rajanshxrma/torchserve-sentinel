"""Tests for torchserve_sentinel.labels: tag<->id round-trips and BIO
transition validity, including against data actually produced by the
synthetic generator."""

import importlib.util
import random
import sys
from pathlib import Path

from torchserve_sentinel.labels import (
    ENTITY_TYPES,
    ID2TAG,
    NUM_LABELS,
    TAG2ID,
    TAGS,
    entity_type_of,
    ids_to_tags,
    is_valid_transition,
    tags_to_ids,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATE_PATH = REPO_ROOT / "data" / "generate.py"

_spec = importlib.util.spec_from_file_location("generate", GENERATE_PATH)
generate = importlib.util.module_from_spec(_spec)
sys.modules["generate"] = generate
_spec.loader.exec_module(generate)


def test_tag_list_shape():
    # "O" plus a B-/I- pair per entity type.
    assert len(TAGS) == 1 + 2 * len(ENTITY_TYPES)
    assert NUM_LABELS == len(TAGS)
    assert TAGS[0] == "O"


def test_tag_id_round_trip():
    for tag in TAGS:
        assert ID2TAG[TAG2ID[tag]] == tag
    for idx, tag in ID2TAG.items():
        assert TAG2ID[tag] == idx


def test_tags_to_ids_and_back_round_trip():
    sample = ["O", "B-PERSON", "I-PERSON", "O", "B-EMAIL", "I-EMAIL", "I-EMAIL"]
    ids = tags_to_ids(sample)
    assert ids_to_tags(ids) == sample


def test_entity_type_of():
    assert entity_type_of("O") is None
    assert entity_type_of("B-PERSON") == "PERSON"
    assert entity_type_of("I-CREDIT_CARD") == "CREDIT_CARD"


def test_every_entity_type_has_both_b_and_i_tags():
    for entity_type in ENTITY_TYPES:
        assert f"B-{entity_type}" in TAG2ID
        assert f"I-{entity_type}" in TAG2ID


def test_valid_transitions():
    assert is_valid_transition("O", "O") is True
    assert is_valid_transition("O", "B-PERSON") is True
    assert is_valid_transition("B-PERSON", "I-PERSON") is True
    assert is_valid_transition("I-PERSON", "I-PERSON") is True
    assert is_valid_transition("B-PERSON", "B-EMAIL") is True


def test_invalid_transitions():
    # I-<TYPE> immediately after O, or after a different type, is invalid.
    assert is_valid_transition("O", "I-PERSON") is False
    assert is_valid_transition("B-PERSON", "I-EMAIL") is False
    assert is_valid_transition("B-EMAIL", "I-PERSON") is False


def test_no_invalid_transitions_in_generated_data():
    """Generated examples from data/generate.py must only ever contain
    legal BIO transitions -- this is the cross-check tying labels.py's
    notion of validity to what the generator actually produces."""
    fake = generate.Faker("en_US")
    fake.seed_instance(99)
    rng = random.Random(99)
    examples = generate.generate_split(500, fake, rng)

    for ex in examples:
        prev = "O"
        for tag in ex.tags:
            assert is_valid_transition(prev, tag), (prev, tag, ex.tokens, ex.tags)
            prev = tag


def test_generated_tags_are_all_known_to_labels_module():
    fake = generate.Faker("en_US")
    fake.seed_instance(11)
    rng = random.Random(11)
    examples = generate.generate_split(200, fake, rng)

    for ex in examples:
        for tag in ex.tags:
            assert tag in TAG2ID, tag
