"""Near-duplicate detection on templates, using word 4-gram Jaccard similarity.

Used twice: to keep the training pool from repeating itself, and to drop any
training template that is close to a benchmark template, which would inflate
benchmark scores.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import yaml

from synth.schema import PLACEHOLDER_RE


_WORD_RE = re.compile(r"<[a-z]+>|[a-z0-9']+")


def shingles(text: str, n: int = 4) -> frozenset[tuple[str, ...]]:
    """Return word n-grams with placeholders collapsed to their entity type.

    For example, {NAME} and {NAME_2} both become <name>.
    """
    normalized = PLACEHOLDER_RE.sub(lambda m: f" <{m.group(1).lower()}> ", text).lower()
    words = _WORD_RE.findall(normalized)
    if len(words) < n:
        return frozenset({tuple(words)})
    return frozenset(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


class NearDuplicateIndex:
    """Inverted shingle index answering "is this text close to one I've seen"."""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        # A list of sets of shingles for each text
        self._sets: list[frozenset[tuple[str, ...]]] = []
        # A dictionary of shingles to the list of text IDs that contain them
        self._postings: defaultdict[tuple[str, ...], list[int]] = defaultdict(list)

    def __len__(self) -> int:
        """Return the number of indexed texts."""
        return len(self._sets)

    def add(self, text: str) -> None:
        """Index a text."""
        doc = shingles(text)
        doc_id = len(self._sets)
        self._sets.append(doc)
        for gram in doc:
            self._postings[gram].append(doc_id)

    def max_similarity(self, text: str) -> float:
        """Return the highest Jaccard similarity to any indexed text."""
        doc = shingles(text)
        overlaps = Counter(doc_id for gram in doc for doc_id in self._postings.get(gram, ()))
        best = 0.0
        for doc_id, shared in overlaps.items():
            union = len(doc) + len(self._sets[doc_id]) - shared
            best = max(best, shared / union)
        return best

    def is_duplicate(self, text: str) -> bool:
        """Return whether a text is at or above the similarity threshold."""
        return self.max_similarity(text) >= self.threshold


def load_reference_texts(paths: Iterable[Path]) -> list[str]:
    """Read template texts from YAML (``templates: [{text}]``) or JSONL files.

    Directories are searched for ``*.yaml``, ``*.yml``, and ``*.jsonl``.
    """
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(p for ext in ("*.yaml", "*.yml", "*.jsonl") for p in path.glob(ext)))
        else:
            files.append(path)
    texts: list[str] = []
    for file in files:
        if file.suffix == ".jsonl":
            texts.extend(json.loads(line)["text"] for line in file.read_text().splitlines() if line.strip())
        else:
            data = yaml.safe_load(file.read_text()) or {}
            texts.extend(str(t["text"]) for t in data.get("templates", []))
    return texts
