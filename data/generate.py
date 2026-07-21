#!/usr/bin/env python3
"""Synthetic PII/sensitive-data token classification dataset generator.

Builds labeled (tokens, BIO-tags) examples for the entity types PERSON,
EMAIL, PHONE, SSN, CREDIT_CARD, ADDRESS, IP_ADDRESS by filling sentence
templates with values from `faker`. All entity values are synthetic --
no real person's data is ever used or looked up.

Usage:
    python data/generate.py --version v1 --seed 42 \
        --train 7000 --val 1000 --test 1000

Produces (relative to this file's parent directory):
    data/<version>/train.jsonl
    data/<version>/val.jsonl
    data/<version>/test.jsonl
    data/<version>/README.md   (generation manifest)

Each JSONL line is: {"tokens": [...], "tags": [...]}
Tags follow BIO: O, B-<TYPE>, I-<TYPE>.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
from dataclasses import dataclass, field
from pathlib import Path

from faker import Faker

# The canonical entity type list for this project. src/torchserve_sentinel/labels.py
# mirrors this exact list -- it is the single source of truth for the BIO tag
# vocabulary and must be kept in sync if either changes.
ENTITY_TYPES = [
    "PERSON",
    "EMAIL",
    "PHONE",
    "SSN",
    "CREDIT_CARD",
    "ADDRESS",
    "IP_ADDRESS",
]

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


def simple_tokenize(text: str) -> list[str]:
    """Whitespace + punctuation tokenizer used for both gold BIO tagging and
    for tests. Deliberately simple and dependency-free: words and individual
    punctuation marks each become one token."""
    return _TOKEN_RE.findall(text)


def _entity_value(fake: Faker, entity_type: str) -> str:
    if entity_type == "PERSON":
        return fake.name()
    if entity_type == "EMAIL":
        return fake.email()
    if entity_type == "PHONE":
        return fake.phone_number()
    if entity_type == "SSN":
        return fake.ssn()
    if entity_type == "CREDIT_CARD":
        return fake.credit_card_number()
    if entity_type == "ADDRESS":
        return fake.address().replace("\n", ", ")
    if entity_type == "IP_ADDRESS":
        return fake.ipv4()
    raise ValueError(f"unknown entity type: {entity_type}")


_FIELD_RE = re.compile(r"^([A-Z_]+?)(?:_(\d+))?$")


def _base_entity_type(field_name: str) -> str:
    """Map a template field name like 'PERSON' or 'PERSON_2' to its base
    entity type 'PERSON', so a template can reference the same entity type
    more than once (each occurrence gets an independently generated value)."""
    match = _FIELD_RE.match(field_name)
    if not match:
        raise ValueError(f"unrecognized template field: {field_name}")
    base = match.group(1)
    if base not in ENTITY_TYPES:
        raise ValueError(f"unknown entity type in template field: {field_name}")
    return base


@dataclass
class Example:
    tokens: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps({"tokens": self.tokens, "tags": self.tags})


def render_template(template: str, fake: Faker, rng: random.Random) -> Example:
    """Fill a template's {ENTITY_TYPE} / {ENTITY_TYPE_n} placeholders with
    fresh faker values and produce token-aligned BIO tags for the result."""
    example = Example()
    formatter = string.Formatter()
    for literal_text, field_name, _spec, _conv in formatter.parse(template):
        if literal_text:
            for tok in simple_tokenize(literal_text):
                example.tokens.append(tok)
                example.tags.append("O")
        if field_name is None:
            continue
        entity_type = _base_entity_type(field_name)
        value = _entity_value(fake, entity_type)
        value_tokens = simple_tokenize(value)
        if not value_tokens:
            continue
        example.tokens.append(value_tokens[0])
        example.tags.append(f"B-{entity_type}")
        for tok in value_tokens[1:]:
            example.tokens.append(tok)
            example.tags.append(f"I-{entity_type}")
        # rng is threaded through so callers can decide per-template whether
        # to vary punctuation/casing later; kept for extensibility.
        _ = rng
    return example


# Templates are plain str.format() strings. Placeholders reference entity
# types (optionally suffixed _2, _3, ... to place the same type more than
# once in one sentence). Roughly balanced across: single-entity, multi-entity,
# repeated-type, and zero-entity (true negative) sentences.
TEMPLATES: list[str] = [
    # --- single entity ---
    "Please contact {PERSON} regarding the outstanding invoice.",
    "You can reach {PERSON} for further questions.",
    "Send the report to {EMAIL} by end of day.",
    "Our support address is {EMAIL} for billing issues.",
    "Call {PHONE} to confirm your appointment.",
    "The office line is {PHONE} during business hours.",
    "My SSN is {SSN} for the tax form.",
    "Please verify the social security number {SSN} on file.",
    "The card on file ends with the number {CREDIT_CARD}.",
    "Charge {CREDIT_CARD} for the monthly subscription.",
    "I live at {ADDRESS}.",
    "Ship the package to {ADDRESS} before Friday.",
    "The server responded from {IP_ADDRESS}.",
    "Block requests originating from {IP_ADDRESS}.",
    # --- two entities, different types ---
    "Please contact {PERSON} at {EMAIL} regarding invoice #12345.",
    "{PERSON} can be reached at {PHONE} after 9am.",
    "My SSN is {SSN} and I live at {ADDRESS}.",
    "Send the confirmation to {EMAIL} or call {PHONE}.",
    "{PERSON} lives at {ADDRESS} and pays by card {CREDIT_CARD}.",
    "The login attempt from {IP_ADDRESS} was made by {PERSON}.",
    "Update the billing card {CREDIT_CARD} for account holder {PERSON}.",
    "Forward this to {EMAIL}; the account is registered to {PERSON}.",
    "Deliver to {ADDRESS} and text {PHONE} on arrival.",
    "The request from {IP_ADDRESS} used the email {EMAIL}.",
    # --- three or more entities ---
    "{PERSON} ({EMAIL}, {PHONE}) submitted a claim with SSN {SSN}.",
    "Customer {PERSON} at {ADDRESS} paid with card {CREDIT_CARD}, confirmed via {EMAIL}.",
    "Session for {PERSON} from {IP_ADDRESS} used email {EMAIL} and phone {PHONE}.",
    "Please update {PERSON}'s file: SSN {SSN}, address {ADDRESS}, phone {PHONE}.",
    # --- repeated entity type in one sentence ---
    "{PERSON} and {PERSON_2} are listed as joint account holders.",
    "Forward this thread to both {EMAIL} and {EMAIL_2}.",
    "You can reach the team at {PHONE} or {PHONE_2}.",
    "Compare the cards {CREDIT_CARD} and {CREDIT_CARD_2} for duplicate charges.",
    "Traffic came from {IP_ADDRESS} and then {IP_ADDRESS_2} within a minute.",
    "{PERSON} referred {PERSON_2}, who lives at {ADDRESS}.",
    # --- entity embedded with surrounding punctuation ---
    "Contact: {PERSON}, Email: {EMAIL}, Phone: {PHONE}.",
    "SSN: {SSN}.",
    "Card number: {CREDIT_CARD}!",
    "IP: {IP_ADDRESS} (flagged).",
    "Name - {PERSON}; Address - {ADDRESS}.",
    # --- entity at sentence start ---
    "{PERSON} submitted the request this morning.",
    "{EMAIL} was used to register the new account.",
    "{ADDRESS} is the primary shipping location on file.",
    "{IP_ADDRESS} attempted three failed logins.",
    # --- zero-entity sentences (true negatives, including number-like text) ---
    "The meeting is scheduled for 10:30am on floor 3.",
    "Reference number 45789 is attached to the order for tracking.",
    "The quarterly report is due next Friday afternoon.",
    "Please review the attached document before the call.",
    "Our office will be closed on the national holiday.",
    "The invoice total comes to two hundred and fifty dollars.",
    "Version 2.3.1 of the client library was released today.",
    "The conference room is booked from noon until 2pm.",
    "Please restart the service after applying the update.",
    "The warehouse received the shipment ahead of schedule.",
    "Room 204 is reserved for the training session.",
    "The build finished successfully in under ten minutes.",
]


@dataclass
class GenerationConfig:
    version: str
    seed: int
    train: int
    val: int
    test: int
    locale: str = "en_US"


def generate_split(count: int, fake: Faker, rng: random.Random) -> list[Example]:
    examples = []
    for _ in range(count):
        template = rng.choice(TEMPLATES)
        examples.append(render_template(template, fake, rng))
    return examples


def write_jsonl(path: Path, examples: list[Example]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for ex in examples:
            f.write(ex.to_json() + "\n")


def write_manifest(out_dir: Path, cfg: GenerationConfig, counts: dict[str, int]) -> None:
    lines = [
        f"# data/{cfg.version} generation manifest",
        "",
        "Synthetic PII token-classification dataset. All entity values are generated",
        "by `faker` (no real person's data); templates are hand-written and combined",
        "with faker output by `data/generate.py`.",
        "",
        "## Parameters",
        "",
        f"- seed: `{cfg.seed}`",
        f"- faker locale: `{cfg.locale}`",
        f"- template count: `{len(TEMPLATES)}`",
        f"- entity types: `{', '.join(ENTITY_TYPES)}`",
        "",
        "## Split sizes",
        "",
    ]
    for split, n in counts.items():
        lines.append(f"- {split}: {n} examples")
    lines += [
        "",
        "## Reproducing",
        "",
        "```",
        f"python data/generate.py --version {cfg.version} --seed {cfg.seed} "
        f"--train {cfg.train} --val {cfg.val} --test {cfg.test}",
        "```",
        "",
        "## Format",
        "",
        'Each line of `train.jsonl` / `val.jsonl` / `test.jsonl` is a JSON object:',
        "```",
        '{"tokens": ["Please", "contact", "John", "Smith", "..."], '
        '"tags": ["O", "O", "B-PERSON", "I-PERSON", "..."]}',
        "```",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", type=int, default=7000)
    parser.add_argument("--val", type=int, default=1000)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--locale", default="en_US")
    args = parser.parse_args()

    cfg = GenerationConfig(
        version=args.version,
        seed=args.seed,
        train=args.train,
        val=args.val,
        test=args.test,
        locale=args.locale,
    )

    out_dir = Path(__file__).parent / cfg.version

    # Separate Faker + random instances per split so splits don't share the
    # exact same draw sequence, but everything is still deterministic given
    # the seed.
    counts = {}
    for split_name, count, offset in (
        ("train", cfg.train, 0),
        ("val", cfg.val, 1),
        ("test", cfg.test, 2),
    ):
        rng = random.Random(cfg.seed + offset)
        fake = Faker(cfg.locale)
        fake.seed_instance(cfg.seed + offset)
        examples = generate_split(count, fake, rng)
        write_jsonl(out_dir / f"{split_name}.jsonl", examples)
        counts[split_name] = len(examples)
        print(f"wrote {len(examples)} examples to {out_dir / f'{split_name}.jsonl'}")

    write_manifest(out_dir, cfg, counts)
    print(f"wrote manifest to {out_dir / 'README.md'}")


if __name__ == "__main__":
    main()
