"""Check the synthetic train and validation splits and write trainer rows.

The splits come from ``synth.build`` and are already separated by template.
This step rejects rows whose spans break the contract, checks that the splits
share no template, and round-trips every gold span through the tokenizer and
BIO tags so spans the model cannot represent are counted before training.

Usage (from the ``pii-train/`` directory)::

    uv run --group train python -m train.prepare --output-dir runs/local/data
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from preempt.bio import spans_from_tags, tags_from_spans
from preempt.contracts import LABELS
from train.metrics import Span, normalized


SPLITS = ("train", "validation")
MAX_EXAMPLES = 20


def _check_span(text: str, span: object) -> tuple[int, int, str, str] | str:
    """Validate one span dict from ``synth.build`` against its row text.

    Returns the span as a ``(start, end, label, surface_format)`` tuple when
    it is valid, or a reject reason string when it is not. The caller tells
    the two apart with ``isinstance(result, str)``.

    Reasons, in the order they are checked:

    - ``bad_spans``: not a dict, or a key is missing or not a number.
    - ``unknown_label``: label is not in ``LABELS`` (``NAME``, ``AGE``, ``MONEY``).
    - ``bad_offsets``: empty, reversed, or outside the text.
    - ``text_mismatch``: ``text[start:end]`` differs from the stored ``text``.

    Examples
    --------
    >>> text = "Ben paid $200."
    >>> money = {"start": 9, "end": 13, "label": "MONEY", "text": "$200"}
    >>> _check_span(text, {**money, "surface_format": "USD:symbol"})
    (9, 13, 'MONEY', 'USD:symbol')
    >>> _check_span(text, {"start": 0, "end": 3, "label": "NAME", "text": "Bob"})
    'text_mismatch'
    >>> _check_span(text, {"start": 0, "end": 3, "label": "PERSON", "text": "Ben"})
    'unknown_label'

    """
    if not isinstance(span, dict):
        return "bad_spans"
    try:
        start = int(span["start"])
        end = int(span["end"])
        label = str(span["label"])
        value = str(span["text"])
    except (KeyError, TypeError, ValueError):
        return "bad_spans"
    if label not in LABELS:
        return "unknown_label"
    if start < 0 or end > len(text) or start >= end:
        return "bad_offsets"
    if text[start:end] != value:
        return "text_mismatch"
    return (start, end, label, str(span.get("surface_format", "")))


def entities_from_spans(text: str, spans: object) -> tuple[list[dict[str, object]], str | None]:
    """Convert one row's ``synth.build`` spans into the entities the trainer reads.

    Each span is checked with ``_check_span``. One bad span rejects the
    whole row, because a row with a wrong or missing label would teach the
    model that the entity is ``O``. Spans that overlap after sorting also
    reject the row, since BIO tags give each token one label.

    The output keeps only what training and scoring need: offsets, label,
    and ``surface_format`` (used for per-format recall). The span ``text``,
    ``entity_id``, and other generator fields are dropped.

    Parameters
    ----------
    text : str
        Source text.
    spans : object
        The row's ``spans`` list from ``synth.build``.

    Returns
    -------
    tuple[list[dict[str, object]], str | None]
        ``(entities, None)`` for a good row, with entities sorted by start.
        ``([], reason)`` for a bad row. A row with no spans (a negative
        example) is good and returns ``([], None)``.

    Examples
    --------
    >>> text = "Ben paid $200."
    >>> money = {"start": 9, "end": 13, "label": "MONEY", "text": "$200"}
    >>> name = {"start": 0, "end": 3, "label": "NAME", "text": "Ben"}
    >>> money["surface_format"], name["surface_format"] = "USD:symbol", "first"
    >>> entities_from_spans(text, [money, name])  # doctest: +NORMALIZE_WHITESPACE
    ([{'start': 0, 'end': 3, 'label': 'NAME', 'surface_format': 'first'},
      {'start': 9, 'end': 13, 'label': 'MONEY', 'surface_format': 'USD:symbol'}], None)
    >>> overlapping = [
    ...     {"start": 0, "end": 3, "label": "NAME", "text": "Ben"},
    ...     {"start": 2, "end": 4, "label": "AGE", "text": "n "},
    ... ]
    >>> entities_from_spans(text, overlapping)
    ([], 'overlap')
    >>> entities_from_spans(text, [])
    ([], None)

    """
    if not isinstance(spans, list):
        return [], "bad_spans"
    checked: list[tuple[int, int, str, str]] = []
    for span in spans:
        result = _check_span(text, span)
        if isinstance(result, str):
            return [], result
        checked.append(result)
    # Sorted by start, an overlap can only be between neighbours.
    checked.sort()
    for previous, following in zip(checked, checked[1:], strict=False):
        if following[0] < previous[1]:
            return [], "overlap"
    entities: list[dict[str, object]] = [
        {"start": start, "end": end, "label": label, "surface_format": surface_format}
        for start, end, label, surface_format in checked
    ]
    return entities, None


def entity_spans(entities: object) -> list[Span]:
    """Turn a prepared row's entity dicts into ``(start, end, label)`` tuples.

    Prepared rows store entities as dicts so the JSONL is readable. Scoring
    and BIO alignment compare spans as tuples, which are hashable and can go
    in sets. ``surface_format`` is dropped here; callers that need it read
    the dicts directly.

    Parameters
    ----------
    entities : object
        A prepared row's ``entities`` list, as written by ``main``.

    Returns
    -------
    list[Span]
        One span per entity, in list order.

    Raises
    ------
    TypeError
        ``entities`` is not a list.

    Examples
    --------
    >>> entity = {"start": 0, "end": 3, "label": "NAME", "surface_format": "first"}
    >>> entity_spans([entity])
    [(0, 3, 'NAME')]

    """
    if not isinstance(entities, list):
        raise TypeError("entities must be a list")
    return [(int(entity["start"]), int(entity["end"]), str(entity["label"])) for entity in entities]


def round_trip(text: str, offsets: list[tuple[int, int]], gold: list[Span]) -> list[Span]:
    """Return gold spans that a perfect model still could not reproduce.

    The model predicts one tag per token, never character offsets. This
    converts the gold spans into BIO tags, then decodes those tags back to
    spans exactly as inference does. Any gold span that does not come back
    unchanged cannot be scored as an exact match, even if the model predicts
    every tag correctly.

    That happens when a span boundary falls inside a token. A token is
    tagged by where it starts, so the whole token is pulled into or left out
    of the span. For example, ``distilbert-base-cased`` splits
    "forty-eightyo" into ``forty``, ``-``, ``eighty``, ``##o``. The gold AGE
    "forty-eight" ends inside ``eighty``, so it decodes as "forty-eighty".

    Parameters
    ----------
    text : str
        Source text.
    offsets : list[tuple[int, int]]
        ``(start, end)`` character offsets per token, from the tokenizer's
        ``offset_mapping``. Special tokens have ``(0, 0)`` and are skipped.
    gold : list[Span]
        Gold spans for ``text``.

    Returns
    -------
    list[Span]
        Gold spans that were lost or changed. Empty when every span survives.

    Examples
    --------
    Tokens for "Ben paid $200." with ``[CLS]`` and ``[SEP]`` at the ends:
    ``Ben``, ``paid``, ``$``, ``200``, ``.``.

    >>> text = "Ben paid $200."
    >>> offsets = [(0, 0), (0, 3), (4, 8), (9, 10), (10, 13), (13, 14), (0, 0)]
    >>> round_trip(text, offsets, [(0, 3, "NAME"), (9, 13, "MONEY")])
    []

    A gold NAME that ends inside the ``Ben`` token decodes as the whole
    token, ``(0, 3)``, so it is reported:

    >>> round_trip(text, offsets, [(0, 2, "NAME")])
    [(0, 2, 'NAME')]

    """
    tags = tags_from_spans(offsets, gold)
    # Confidences are irrelevant here; spans_from_tags only needs one per token.
    decoded, _ = spans_from_tags(text, offsets, tags, [1.0] * len(tags), source="gold")
    # Apply the same snap the recognizer applies to predictions, so a span is
    # only reported when inference itself would get it wrong.
    recovered = {normalized(text, (span.start, span.end, span.label)) for span in decoded}
    return [span for span in gold if span not in recovered]


def load_jsonl(path: Path) -> list[dict[str, object]]:
    """Load one JSON object per line.

    Parameters
    ----------
    path : Path
        JSONL file.

    Returns
    -------
    list[dict[str, object]]
        One record per line.

    """
    rows: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise TypeError(f"{path} contains a non-object row")
            rows.append(record)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    """Write one JSON object per line.

    Parameters
    ----------
    path : Path
        Destination file.
    rows : list[dict[str, object]]
        Records to write.

    """
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    """Read command-line arguments."""
    parser = argparse.ArgumentParser(description="Check synthetic NER splits and write trainer rows.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="distilbert-base-cased", help="Tokenizer used for the round trip.")
    parser.add_argument("--max-length", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    """Check both splits, write them, and fail on leakage or a missing label."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    stats: dict[str, object] = {"data_dir": str(args.data_dir), "model": args.model, "max_length": args.max_length}
    manifest_path = args.data_dir / "manifest.json"
    if manifest_path.exists():
        stats["manifest_seed"] = json.loads(manifest_path.read_text(encoding="utf-8")).get("seed")

    prepared: dict[str, list[dict[str, object]]] = {}
    templates: dict[str, set[str]] = {}
    failed = False
    for split in SPLITS:
        reject_reasons: Counter[str] = Counter()
        label_counts: Counter[str] = Counter()
        lengths: list[int] = []
        truncated_rows = 0
        misaligned: list[str] = []
        misaligned_count = 0
        rows: list[dict[str, object]] = []
        for record in load_jsonl(args.data_dir / f"{split}.jsonl"):
            text = str(record["text"])
            entities, reason = entities_from_spans(text, record.get("spans"))
            if reason is not None:
                reject_reasons[reason] += 1
                continue
            gold = entity_spans(entities)
            label_counts.update(span[2] for span in gold)
            encoded = tokenizer(text, truncation=True, max_length=args.max_length, return_offsets_mapping=True)
            full_length = len(tokenizer(text)["input_ids"])
            lengths.append(full_length)
            truncated_rows += full_length > args.max_length
            lost = round_trip(text, [(int(s), int(e)) for s, e in encoded["offset_mapping"]], gold)
            misaligned_count += len(lost)
            misaligned.extend(f"{span[2]} {text[span[0] : span[1]]!r} in {text!r}" for span in lost)
            rows.append(
                {
                    "id": record.get("id"),
                    "template_id": record.get("template_id"),
                    "text": text,
                    "entities": entities,
                },
            )
        lengths.sort()
        missing = [label for label in LABELS if label_counts[label] == 0]
        failed = failed or bool(missing)
        stats[split] = {
            "rows": len(rows),
            "rows_rejected": sum(reject_reasons.values()),
            "reject_reasons": dict(reject_reasons),
            "label_counts": {label: label_counts[label] for label in LABELS},
            "missing_labels": missing,
            "max_tokens": lengths[-1] if lengths else 0,
            "p99_tokens": lengths[int(0.99 * (len(lengths) - 1))] if lengths else 0,
            "truncated_rows": truncated_rows,
            "misaligned_entities": misaligned_count,
            "misaligned_examples": misaligned[:MAX_EXAMPLES],
        }
        prepared[split] = rows
        templates[split] = {str(row["template_id"]) for row in rows}

    shared = sorted(templates["train"] & templates["validation"])
    stats["shared_templates"] = len(shared)
    failed = failed or bool(shared)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    if failed:
        raise SystemExit("prepare failed: a label has no spans or train and validation share templates")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in prepared.items():
        write_jsonl(args.output_dir / f"{split}.jsonl", rows)
    (args.output_dir / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
