"""Tests for data/generate.py: generated examples must have valid, internally
consistent BIO tagging, and the generator must be reproducible given a seed."""

import importlib.util
import random
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GENERATE_PATH = REPO_ROOT / "data" / "generate.py"

# data/generate.py is a standalone script (not part of the installed package),
# so it's loaded directly from its file path.
_spec = importlib.util.spec_from_file_location("generate", GENERATE_PATH)
generate = importlib.util.module_from_spec(_spec)
sys.modules["generate"] = generate
_spec.loader.exec_module(generate)


def _valid_bio_sequence(tags: list[str]) -> bool:
    """No I-<TYPE> may appear unless immediately preceded by B-<TYPE> or
    I-<TYPE> of the same entity type."""
    prev = "O"
    for tag in tags:
        if tag.startswith("I-"):
            entity_type = tag[2:]
            if prev not in (f"B-{entity_type}", f"I-{entity_type}"):
                return False
        elif tag != "O" and not tag.startswith("B-"):
            return False
        prev = tag
    return True


@pytest.fixture(scope="module")
def sample_examples():
    fake = generate.Faker(generate.GenerationConfig.__dataclass_fields__["locale"].default)
    fake.seed_instance(123)
    rng = random.Random(123)
    return generate.generate_split(300, fake, rng)


def test_tokens_and_tags_same_length(sample_examples):
    for ex in sample_examples:
        assert len(ex.tokens) == len(ex.tags)
        assert len(ex.tokens) > 0


def test_bio_sequences_are_valid(sample_examples):
    for ex in sample_examples:
        assert _valid_bio_sequence(ex.tags), ex.tags


def test_tags_use_known_entity_types(sample_examples):
    known = set(generate.ENTITY_TYPES)
    for ex in sample_examples:
        for tag in ex.tags:
            if tag != "O":
                prefix, _, entity_type = tag.partition("-")
                assert prefix in ("B", "I")
                assert entity_type in known, tag


def test_includes_zero_entity_examples(sample_examples):
    assert any(all(tag == "O" for tag in ex.tags) for ex in sample_examples)


def test_includes_multi_entity_examples(sample_examples):
    def entity_count(ex):
        return sum(1 for tag in ex.tags if tag.startswith("B-"))

    assert any(entity_count(ex) >= 2 for ex in sample_examples)


def test_includes_repeated_entity_type_examples(sample_examples):
    def types_seen(ex):
        return [tag[2:] for tag in ex.tags if tag.startswith("B-")]

    has_repeat = False
    for ex in sample_examples:
        seen = types_seen(ex)
        if len(seen) != len(set(seen)):
            has_repeat = True
            break
    assert has_repeat


def test_generation_is_deterministic_given_seed():
    fake1 = generate.Faker("en_US")
    fake1.seed_instance(7)
    rng1 = random.Random(7)
    examples1 = generate.generate_split(50, fake1, rng1)

    fake2 = generate.Faker("en_US")
    fake2.seed_instance(7)
    rng2 = random.Random(7)
    examples2 = generate.generate_split(50, fake2, rng2)

    assert [e.tokens for e in examples1] == [e.tokens for e in examples2]
    assert [e.tags for e in examples1] == [e.tags for e in examples2]


def test_simple_tokenize_splits_punctuation():
    assert generate.simple_tokenize("a@b.com") == ["a", "@", "b", ".", "com"]
    assert generate.simple_tokenize("hello, world!") == ["hello", ",", "world", "!"]


def test_all_templates_render_without_error():
    fake = generate.Faker("en_US")
    fake.seed_instance(1)
    rng = random.Random(1)
    for template in generate.TEMPLATES:
        ex = generate.render_template(template, fake, rng)
        assert len(ex.tokens) == len(ex.tags)
        assert _valid_bio_sequence(ex.tags)
