"""Write missed and spurious spans from a trained checkpoint on prepared rows.

Usage (from the ``pii-train/`` directory)::

    uv run --group train python -m train.misses --run-dir runs/local
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from preempt.contracts import LABELS
from train.metrics import Span
from train.prepare import entity_spans, load_jsonl
from train.train import predict_split


def _show(text: str, span: Span) -> str:
    snippet = text[span[0] : span[1]].replace("\n", "\\n")
    return f'{span[2]} [{span[0]}:{span[1]}] "{snippet}"'


def _overlap(span: Span, others: list[Span]) -> Span | None:
    return next((other for other in others if span[0] < other[1] and other[0] < span[1]), None)


def describe(text: str, gold: list[Span], predicted: list[Span]) -> str | None:
    """Format one row's prediction errors for ``<split>-misses.txt``.

    Spans are compared exactly: same start, end, and label. Two kinds of
    error are listed:

    - **missed**: a gold span with no exact prediction (a false negative).
    - **spurious**: a prediction with no exact gold span (a false positive).

    A boundary error shows up as both, one missed and one spurious span
    that overlap. Each listed span names the first span on the other side
    it overlaps, or says ``no overlap``. Overlap ignores the label, so a
    NAME predicted where the gold is MONEY is shown as overlapping.

    Parameters
    ----------
    text : str
        Source text. Newlines are shown as ``\\n`` so a block stays readable.
    gold : list[Span]
        Gold spans.
    predicted : list[Span]
        Predicted spans.

    Returns
    -------
    str | None
        The report block, or ``None`` when every span matches exactly, so
        the caller can skip correct rows.

    Examples
    --------
    The model tagged only the first name and missed the age:

    >>> text = "Ann Lee is 42."
    >>> print(describe(text, [(0, 7, "NAME"), (11, 13, "AGE")], [(0, 3, "NAME")]))
    Ann Lee is 42.
    gold:
      NAME [0:7] "Ann Lee"
      AGE [11:13] "42"
    predicted:
      NAME [0:3] "Ann"
    missed:
      NAME [0:7] "Ann Lee"  overlaps NAME [0:3] "Ann"
      AGE [11:13] "42"  no overlap
    spurious:
      NAME [0:3] "Ann"  overlaps NAME [0:7] "Ann Lee"
    >>> describe(text, [(11, 13, "AGE")], [(11, 13, "AGE")]) is None
    True

    """
    # Lists, not sets: rows have a handful of spans and order is kept for display.
    missed = [span for span in gold if span not in predicted]
    spurious = [span for span in predicted if span not in gold]
    if not missed and not spurious:
        return None
    lines = [text.replace("\n", "\\n"), "gold:"]
    lines.extend(f"  {_show(text, span)}" for span in gold)
    lines.append("predicted:")
    lines.extend(f"  {_show(text, span)}" for span in predicted)
    for title, spans, others in (("missed", missed, predicted), ("spurious", spurious, gold)):
        if not spans:
            continue
        lines.append(f"{title}:")
        for span in spans:
            other = _overlap(span, others)
            note = "no overlap" if other is None else f"overlaps {_show(text, other)}"
            lines.append(f"  {_show(text, span)}  {note}")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    """Read command-line arguments."""
    parser = argparse.ArgumentParser(description="Write span misses from a DistilBERT checkpoint.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory written by train.train.")
    parser.add_argument("--split", default="validation", help="Prepared split under <run-dir>/data.")
    parser.add_argument("--labels", nargs="+", default=list(LABELS), choices=LABELS)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    """Load the checkpoint, predict the split, and write ``<split>-misses.txt``."""
    args = parse_args()
    run_dir = args.run_dir.expanduser()
    checkpoint = run_dir / "checkpoint"
    rows = load_jsonl(run_dir / "data" / f"{args.split}.jsonl")
    focus = set(args.labels)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(checkpoint)
    model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    predicted_rows, _ = predict_split(model, tokenizer, rows, args.max_length, args.batch_size)

    blocks: list[str] = []
    for row, predicted in zip(rows, predicted_rows, strict=True):
        gold = [span for span in entity_spans(row["entities"]) if span[2] in focus]
        block = describe(str(row["text"]), gold, [span for span in predicted if span[2] in focus])
        if block is not None:
            blocks.append(block)

    destination = run_dir / f"{args.split}-misses.txt"
    destination.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    print(f"{destination} ({len(blocks)} of {len(rows)} rows)")


if __name__ == "__main__":
    main()
