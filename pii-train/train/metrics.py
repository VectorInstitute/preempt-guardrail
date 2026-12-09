"""Exact character-span scores for the token classifier."""

from collections import Counter

from preempt.contracts import LABELS
from preempt.spans import normalize_span


Span = tuple[int, int, str]


def normalized(text: str, span: Span) -> Span:
    """Adjust a span's bounds the way ``DistilBertRecognizer`` does at inference.

    The recognizer passes every decoded span through
    ``preempt.spans.normalize_span`` before returning it. Training and
    scoring call this so they measure the spans users will actually get.

    By label:

    - ``AGE`` is trimmed to its digits: "73 years old" becomes "73".
    - ``MONEY`` is extended over digits the tagger cut off, such as the rest
      of "1,250" when only "1," was tagged, and a trailing ``k``/``M``/``B``.
    - ``NAME`` is unchanged.

    An age in words ("thirty-six") has no digits, so trimming would leave an
    empty span. The recognizer keeps the original bounds in that case, and
    so does this function.

    Parameters
    ----------
    text : str
        Source text.
    span : Span
        ``(start, end, label)``.

    Returns
    -------
    Span
        The adjusted ``(start, end, label)``.

    Examples
    --------
    >>> normalized("He is 73 years old.", (6, 14, "AGE"))
    (6, 8, 'AGE')
    >>> normalized("She is thirty-six.", (7, 17, "AGE"))
    (7, 17, 'AGE')
    >>> normalized("It cost 1,250k.", (8, 10, "MONEY"))
    (8, 14, 'MONEY')
    >>> normalized("Ben paid.", (0, 3, "NAME"))
    (0, 3, 'NAME')

    """
    start, end, label = span
    norm_start, norm_end = normalize_span(text, start, end, label)
    # Empty after trimming, e.g. a word-form age: keep what the tagger found.
    if norm_start >= norm_end:
        return span
    return (norm_start, norm_end, label)


def _scores(true_positive: int, false_positive: int, false_negative: int) -> dict[str, float | int]:
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    support = true_positive + false_negative
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_negative_rate": false_negative / support if support else 0.0,
        "support": support,
    }


def _boundary_errors(gold: list[Span], predicted: list[Span]) -> int:
    errors = 0
    for gold_start, gold_end, gold_label in gold:
        for pred_start, pred_end, pred_label in predicted:
            overlaps = gold_start < pred_end and pred_start < gold_end
            same_span = gold_start == pred_start and gold_end == pred_end
            if gold_label == pred_label and overlaps and not same_span:
                errors += 1
                break
    return errors


def exact_span_metrics(gold_rows: list[list[Span]], predicted_rows: list[list[Span]]) -> dict[str, object]:
    """Score exact character spans, overall and per label.

    Parameters
    ----------
    gold_rows : list[list[Span]]
        Gold ``(start, end, label)`` spans per example.
    predicted_rows : list[list[Span]]
        Predicted spans per example, parallel to ``gold_rows``.

    Returns
    -------
    dict[str, object]
        Micro scores, per-label scores, and the boundary-error count. A
        boundary error is a gold span overlapped by a same-label prediction
        with different bounds.

    """
    per_label = {label: [0, 0, 0] for label in LABELS}
    boundary_errors = 0
    for gold, predicted in zip(gold_rows, predicted_rows, strict=True):
        boundary_errors += _boundary_errors(gold, predicted)
        for label, counts in per_label.items():
            gold_set = {span for span in gold if span[2] == label}
            pred_set = {span for span in predicted if span[2] == label}
            counts[0] += len(gold_set & pred_set)
            counts[1] += len(pred_set - gold_set)
            counts[2] += len(gold_set - pred_set)
    totals = [sum(counts[index] for counts in per_label.values()) for index in range(3)]
    return {
        **_scores(*totals),
        "per_label": {label: _scores(*counts) for label, counts in per_label.items()},
        "boundary_errors": boundary_errors,
    }


def surface_format_recall(
    gold_rows: list[list[Span]],
    gold_formats: list[list[str]],
    predicted_rows: list[list[Span]],
) -> dict[str, dict[str, float | int]]:
    """Return exact-span recall for each ``LABEL:surface_format``.

    Parameters
    ----------
    gold_rows : list[list[Span]]
        Gold spans per example.
    gold_formats : list[list[str]]
        Surface format per gold span, parallel to ``gold_rows``.
    predicted_rows : list[list[Span]]
        Predicted spans per example.

    Returns
    -------
    dict[str, dict[str, float | int]]
        ``recall`` and ``support`` keyed by ``LABEL:surface_format``, sorted.

    """
    support: Counter[str] = Counter()
    found: Counter[str] = Counter()
    for gold, formats, predicted in zip(gold_rows, gold_formats, predicted_rows, strict=True):
        predicted_set = set(predicted)
        for span, surface_format in zip(gold, formats, strict=True):
            key = f"{span[2]}:{surface_format}"
            support[key] += 1
            found[key] += span in predicted_set
    return {key: {"recall": found[key] / support[key], "support": support[key]} for key in sorted(support)}
