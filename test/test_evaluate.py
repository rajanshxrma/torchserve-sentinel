"""Tests for the pure metric-computation functions in evaluate.py, using
small hand-built (gold, predicted) tag fixtures -- no model loading needed."""

from torchserve_sentinel.evaluate import (
    entity_prf,
    entity_type_distribution,
    extract_spans,
    token_confusion_matrix,
)


def test_extract_spans_single_entity():
    tags = ["O", "B-PERSON", "I-PERSON", "O"]
    assert extract_spans(tags) == [("PERSON", 1, 3)]


def test_extract_spans_multiple_entities():
    tags = ["B-PERSON", "I-PERSON", "O", "B-EMAIL", "O"]
    assert extract_spans(tags) == [("PERSON", 0, 2), ("EMAIL", 3, 4)]


def test_extract_spans_no_entities():
    assert extract_spans(["O", "O", "O"]) == []


def test_extract_spans_entity_at_end():
    tags = ["O", "B-SSN", "I-SSN"]
    assert extract_spans(tags) == [("SSN", 1, 3)]


def test_extract_spans_lenient_on_orphan_i_tag():
    # An I-<TYPE> with no preceding B-<TYPE> still yields a span (models
    # aren't guaranteed to respect BIO transition constraints).
    tags = ["I-PERSON", "I-PERSON", "O"]
    assert extract_spans(tags) == [("PERSON", 0, 2)]


def test_extract_spans_type_change_without_o():
    tags = ["B-PERSON", "B-EMAIL", "I-EMAIL"]
    assert extract_spans(tags) == [("PERSON", 0, 1), ("EMAIL", 1, 3)]


def test_entity_prf_perfect_predictions():
    gold = [["O", "B-PERSON", "I-PERSON", "O"], ["B-EMAIL", "O"]]
    pred = [["O", "B-PERSON", "I-PERSON", "O"], ["B-EMAIL", "O"]]

    result = entity_prf(gold, pred)
    assert result["per_entity"]["PERSON"]["precision"] == 1.0
    assert result["per_entity"]["PERSON"]["recall"] == 1.0
    assert result["per_entity"]["PERSON"]["f1"] == 1.0
    assert result["per_entity"]["EMAIL"]["f1"] == 1.0
    assert result["micro"]["f1"] == 1.0
    # entity types never present in gold or pred report zero support, zero score
    assert result["per_entity"]["SSN"]["support"] == 0
    assert result["per_entity"]["SSN"]["f1"] == 0.0


def test_entity_prf_missed_entity_hurts_recall_not_precision():
    gold = [["O", "B-PERSON", "I-PERSON", "O"]]
    pred = [["O", "O", "O", "O"]]

    result = entity_prf(gold, pred)
    assert result["per_entity"]["PERSON"]["recall"] == 0.0
    assert result["per_entity"]["PERSON"]["precision"] == 0.0  # no predictions -> 0 by convention
    assert result["per_entity"]["PERSON"]["fn"] == 1
    assert result["per_entity"]["PERSON"]["tp"] == 0


def test_entity_prf_spurious_prediction_hurts_precision_not_recall():
    gold = [["O", "O", "O"]]
    pred = [["O", "B-EMAIL", "O"]]

    result = entity_prf(gold, pred)
    assert result["per_entity"]["EMAIL"]["precision"] == 0.0
    assert result["per_entity"]["EMAIL"]["fp"] == 1
    assert result["per_entity"]["EMAIL"]["fn"] == 0


def test_entity_prf_partial_span_mismatch_counts_as_both_fp_and_fn():
    # Predicted span boundary differs from gold -> neither a match; this is
    # exact-span matching, not partial-credit overlap.
    gold = [["B-PERSON", "I-PERSON", "O"]]
    pred = [["B-PERSON", "O", "O"]]

    result = entity_prf(gold, pred)
    assert result["per_entity"]["PERSON"]["tp"] == 0
    assert result["per_entity"]["PERSON"]["fp"] == 1
    assert result["per_entity"]["PERSON"]["fn"] == 1


def test_token_confusion_matrix_diagonal_on_perfect_match():
    gold = [["O", "B-PERSON", "I-PERSON"]]
    pred = [["O", "B-PERSON", "I-PERSON"]]

    matrix = token_confusion_matrix(gold, pred)
    assert matrix["O"]["O"] == 1
    assert matrix["B-PERSON"]["B-PERSON"] == 1
    assert matrix["I-PERSON"]["I-PERSON"] == 1


def test_token_confusion_matrix_off_diagonal_on_mismatch():
    gold = [["B-PERSON"]]
    pred = [["B-EMAIL"]]

    matrix = token_confusion_matrix(gold, pred)
    assert matrix["B-PERSON"]["B-EMAIL"] == 1
    assert matrix["B-PERSON"]["B-PERSON"] == 0


def test_entity_type_distribution_sums_to_one():
    tags_per_example = [
        ["O", "B-PERSON", "I-PERSON", "O"],
        ["B-EMAIL", "O"],
        ["B-EMAIL", "O"],
    ]
    dist = entity_type_distribution(tags_per_example)
    assert abs(sum(dist.values()) - 1.0) < 1e-9
    assert dist["EMAIL"] > dist["PERSON"]


def test_entity_type_distribution_handles_no_entities():
    dist = entity_type_distribution([["O", "O"], ["O"]])
    assert sum(dist.values()) == 0.0
    assert all(v == 0.0 for v in dist.values())
