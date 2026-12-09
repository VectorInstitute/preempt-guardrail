"""Tests for synthetic-split preparation and span metrics."""

from train.metrics import exact_span_metrics, normalized, surface_format_recall
from train.prepare import entities_from_spans, round_trip


def _span(start: int, end: int, label: str, text: str, surface_format: str = "") -> dict[str, object]:
    return {"start": start, "end": end, "label": label, "text": text, "surface_format": surface_format}


def test_spans_become_sorted_entities() -> None:
    text = "Ben paid $200."
    entities, reason = entities_from_spans(
        text,
        [_span(9, 13, "MONEY", "$200", "USD:symbol"), _span(0, 3, "NAME", "Ben", "first")],
    )
    assert reason is None
    assert entities == [
        {"start": 0, "end": 3, "label": "NAME", "surface_format": "first"},
        {"start": 9, "end": 13, "label": "MONEY", "surface_format": "USD:symbol"},
    ]


def test_bad_rows_are_rejected_with_a_reason() -> None:
    text = "Ben paid $200."
    assert entities_from_spans(text, [_span(0, 3, "PERSON", "Ben")]) == ([], "unknown_label")
    assert entities_from_spans(text, [_span(0, 3, "NAME", "Bob")]) == ([], "text_mismatch")
    assert entities_from_spans(text, [_span(0, 30, "NAME", "Ben")]) == ([], "bad_offsets")
    overlapping = [_span(0, 3, "NAME", "Ben"), _span(2, 4, "AGE", "n ")]
    assert entities_from_spans(text, overlapping) == ([], "overlap")
    assert entities_from_spans(text, []) == ([], None)


def test_round_trip_flags_a_span_that_ends_inside_a_token() -> None:
    text = "Ben paid $200."
    offsets = [(0, 0), (0, 3), (4, 8), (9, 10), (10, 13), (13, 14), (0, 0)]
    assert round_trip(text, offsets, [(0, 3, "NAME"), (9, 13, "MONEY")]) == []
    assert round_trip(text, offsets, [(0, 2, "NAME")]) == [(0, 2, "NAME")]


def test_word_age_keeps_its_bounds_after_normalization() -> None:
    text = "She is thirty-six."
    assert normalized(text, (7, 17, "AGE")) == (7, 17, "AGE")
    assert normalized("He is 73 years old.", (6, 14, "AGE")) == (6, 8, "AGE")


def test_exact_span_metrics_and_format_recall() -> None:
    gold = [[(0, 3, "NAME"), (9, 13, "MONEY")], [(0, 2, "AGE")]]
    predicted = [[(0, 3, "NAME"), (10, 13, "MONEY")], [(0, 2, "AGE"), (5, 8, "NAME")]]
    scores = exact_span_metrics(gold, predicted)
    assert scores["precision"] == 2 / 4
    assert scores["recall"] == 2 / 3
    assert scores["boundary_errors"] == 1
    per_label = scores["per_label"]
    assert isinstance(per_label, dict)
    assert per_label["MONEY"]["recall"] == 0.0
    assert per_label["AGE"]["f1"] == 1.0
    formats = [["first", "USD:symbol"], ["digits"]]
    assert surface_format_recall(gold, formats, predicted) == {
        "AGE:digits": {"recall": 1.0, "support": 1},
        "MONEY:USD:symbol": {"recall": 0.0, "support": 1},
        "NAME:first": {"recall": 1.0, "support": 1},
    }
