"""Fine-tune DistilBERT on the prepared splits and write span metrics.

Training starts from the pretrained base weights. Checkpoints tuned on
Ai4Privacy data are refused, as a start point or otherwise.

Usage (from the ``pii-train/`` directory)::

    uv run --group train python -m train.train \\
        --data-dir runs/local/data --output-dir runs/local
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    EvalPrediction,
    Trainer,
    TrainingArguments,
)

from preempt.bio import ID_TO_TAG, IGNORE_TAG_ID, TAG_NAMES, TAG_TO_ID, spans_from_tags, tags_from_spans
from train.metrics import Span, exact_span_metrics, normalized, surface_format_recall
from train.prepare import entity_spans, load_jsonl


BLOCKED_MODELS = ("ai4privacy", "preempt-distilbert-pii")


def check_base_model(model: str) -> None:
    """Raise ValueError for a checkpoint that was tuned on Ai4Privacy data.

    Parameters
    ----------
    model : str
        Hugging Face model id or local path.

    """
    lowered = model.lower()
    if any(blocked in lowered for blocked in BLOCKED_MODELS):
        raise ValueError(f"{model} is derived from Ai4Privacy data; start from base pretrained weights")


class TokenDataset(torch.utils.data.Dataset):
    """Tokenized examples with BIO labels aligned from character spans."""

    def __init__(self, rows: list[dict[str, object]], tokenizer: object, max_length: int) -> None:
        """Tokenize every row once and keep the offsets for decoding.

        Parameters
        ----------
        rows : list[dict[str, object]]
            Prepared rows with ``text`` and ``entities``.
        tokenizer : object
            Fast tokenizer. Called with ``return_offsets_mapping``.
        max_length : int
            Maximum tokens per example.

        """
        self.texts = [str(row["text"]) for row in rows]
        self.gold = [entity_spans(row["entities"]) for row in rows]
        self.offsets: list[list[tuple[int, int]]] = []
        self._features: list[dict[str, list[int]]] = []
        for text, gold in zip(self.texts, self.gold, strict=True):
            encoded = tokenizer(  # type: ignore[operator]
                text,
                truncation=True,
                max_length=max_length,
                return_offsets_mapping=True,
            )
            offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
            self.offsets.append(offsets)
            self._features.append(
                {
                    "input_ids": [int(token_id) for token_id in encoded["input_ids"]],
                    "attention_mask": [int(flag) for flag in encoded["attention_mask"]],
                    "labels": tags_from_spans(offsets, gold),
                },
            )

    def __len__(self) -> int:
        """Return the number of examples."""
        return len(self._features)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        """Return one tokenized example."""
        return self._features[index]


def decode(text: str, offsets: list[tuple[int, int]], tag_ids: list[int], confidences: list[float]) -> list[Span]:
    """Decode tags into normalized spans, as the recognizer does.

    Parameters
    ----------
    text : str
        Source text.
    offsets : list[tuple[int, int]]
        Tokenizer offsets for ``text``.
    tag_ids : list[int]
        Predicted tag id per token.
    confidences : list[float]
        Score per token.

    Returns
    -------
    list[Span]
        Predicted ``(start, end, label)`` spans.

    """
    spans, _ = spans_from_tags(text, offsets, tag_ids, confidences, source="distilbert")
    return [normalized(text, (span.start, span.end, span.label)) for span in spans]


def span_f1_metrics(dataset: TokenDataset) -> Callable[[EvalPrediction], dict[str, float]]:
    """Build a ``compute_metrics`` callback that scores exact spans.

    Parameters
    ----------
    dataset : TokenDataset
        The evaluation dataset. The Trainer keeps its order during evaluation.

    Returns
    -------
    Callable[[EvalPrediction], dict[str, float]]
        Callback returning micro and per-label span F1.

    """

    def compute(prediction: EvalPrediction) -> dict[str, float]:
        tag_batch = np.asarray(prediction.predictions)
        predicted: list[list[Span]] = []
        for index, (text, offsets) in enumerate(zip(dataset.texts, dataset.offsets, strict=True)):
            tag_ids = [int(tag) for tag in tag_batch[index, : len(offsets)]]
            tag_ids = [TAG_TO_ID["O"] if tag == IGNORE_TAG_ID else tag for tag in tag_ids]
            predicted.append(decode(text, offsets, tag_ids, [1.0] * len(tag_ids)))
        scores = exact_span_metrics(dataset.gold, predicted)
        per_label = scores["per_label"]
        assert isinstance(per_label, dict)
        result = {
            "span_precision": float(scores["precision"]),  # type: ignore[arg-type]
            "span_recall": float(scores["recall"]),  # type: ignore[arg-type]
            "span_f1": float(scores["f1"]),  # type: ignore[arg-type]
        }
        for label, label_scores in per_label.items():
            result[f"span_f1_{label}"] = float(label_scores["f1"])
        return result

    return compute


def argmax_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Keep tag ids instead of full logits during evaluation."""
    del labels
    return logits.argmax(dim=-1)


def predict_split(
    model: torch.nn.Module,
    tokenizer: object,
    rows: list[dict[str, object]],
    max_length: int,
    batch_size: int,
) -> tuple[list[list[Span]], int]:
    """Decode rows into character spans with token confidences.

    Parameters
    ----------
    model : torch.nn.Module
        Trained token classifier.
    tokenizer : object
        Fast tokenizer matching ``model``.
    rows : list[dict[str, object]]
        Rows with ``text``.
    max_length : int
        Maximum tokens per example.
    batch_size : int
        Examples per forward pass.

    Returns
    -------
    tuple[list[list[Span]], int]
        Predicted spans per row, and rows longer than ``max_length``.

    """
    device = next(model.parameters()).device
    model.eval()
    predicted_rows: list[list[Span]] = []
    truncated_rows = 0
    for start in range(0, len(rows), batch_size):
        texts = [str(row["text"]) for row in rows[start : start + batch_size]]
        encoded = tokenizer(  # type: ignore[operator]
            texts,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        offset_batch = encoded.pop("offset_mapping").tolist()
        with torch.no_grad():
            probs = torch.softmax(model(**{key: value.to(device) for key, value in encoded.items()}).logits, dim=-1)
        tag_batch = probs.argmax(dim=-1).tolist()
        score_batch = probs.max(dim=-1).values.tolist()
        for index, text in enumerate(texts):
            offsets = [(int(token_start), int(token_end)) for token_start, token_end in offset_batch[index]]
            predicted_rows.append(decode(text, offsets, tag_batch[index], score_batch[index]))
            truncated_rows += len(tokenizer(text)["input_ids"]) > max_length  # type: ignore[operator]
    return predicted_rows, truncated_rows


def evaluate_split(
    model: torch.nn.Module,
    tokenizer: object,
    rows: list[dict[str, object]],
    max_length: int,
    batch_size: int,
) -> dict[str, object]:
    """Score a split with exact-span metrics and per-format recall.

    Parameters
    ----------
    model : torch.nn.Module
        Trained token classifier.
    tokenizer : object
        Fast tokenizer matching ``model``.
    rows : list[dict[str, object]]
        Prepared rows.
    max_length : int
        Maximum tokens per example.
    batch_size : int
        Examples per forward pass.

    Returns
    -------
    dict[str, object]
        Exact-span metrics, truncated-row count, and recall per surface format.

    """
    predicted, truncated_rows = predict_split(model, tokenizer, rows, max_length, batch_size)
    gold = [entity_spans(row["entities"]) for row in rows]
    formats: list[list[str]] = []
    for row in rows:
        entities = row["entities"]
        if not isinstance(entities, list):
            raise TypeError("entities must be a list")
        formats.append([str(entity.get("surface_format", "")) for entity in entities])
    metrics = exact_span_metrics(gold, predicted)
    metrics["truncated_rows"] = truncated_rows
    metrics["surface_format_recall"] = surface_format_recall(gold, formats, predicted)
    return metrics


def parse_args() -> argparse.Namespace:
    """Read command-line arguments."""
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for NAME, AGE, and MONEY spans.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Output of train.prepare.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="distilbert-base-cased")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--warmup", type=float, default=0.1, help="Warmup as a fraction of total steps.")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    """Train, keep the best validation span F1 epoch, and write ``metrics.json``."""
    args = parse_args()
    check_base_model(args.model)
    train_rows = load_jsonl(args.data_dir / "train.jsonl")
    validation_rows = load_jsonl(args.data_dir / "validation.jsonl")
    stats_path = args.data_dir / "stats.json"
    prepare_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else None

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model,
        num_labels=len(TAG_NAMES),
        id2label=ID_TO_TAG,
        label2id=TAG_TO_ID,
    )
    validation_dataset = TokenDataset(validation_rows, tokenizer, args.max_length)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.output_dir / "trainer"),
            learning_rate=args.learning_rate,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            warmup_steps=args.warmup,
            weight_decay=args.weight_decay,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="span_f1",
            greater_is_better=True,
            bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            logging_steps=50,
            report_to="none",
            seed=args.seed,
        ),
        train_dataset=TokenDataset(train_rows, tokenizer, args.max_length),
        eval_dataset=validation_dataset,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        processing_class=tokenizer,
        compute_metrics=span_f1_metrics(validation_dataset),
        preprocess_logits_for_metrics=argmax_logits,
    )
    trainer.train()

    checkpoint_dir = args.output_dir / "checkpoint"
    trainer.save_model(str(checkpoint_dir))
    tokenizer.save_pretrained(checkpoint_dir)

    metrics = {
        "model": args.model,
        "tags": list(TAG_NAMES),
        "max_length": args.max_length,
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "warmup": args.warmup,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "epoch_history": [entry for entry in trainer.state.log_history if "eval_span_f1" in entry],
        "prepare": prepare_stats,
        "validation": evaluate_split(model, tokenizer, validation_rows, args.max_length, args.batch_size),
    }
    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(metrics_path)


if __name__ == "__main__":
    main()
