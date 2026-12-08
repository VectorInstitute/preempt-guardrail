"""Records written by the template generator and the dataset builder."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal


EntityType = Literal["NAME", "AGE", "MONEY"]
MoneyScale = Literal["small", "medium", "large", "huge"]

ENTITY_TYPES: tuple[EntityType, ...] = ("NAME", "AGE", "MONEY")
MONEY_SCALES: tuple[MoneyScale, ...] = ("small", "medium", "large", "huge")

# {NAME} twice is one person. {NAME_2} is a second person.
PLACEHOLDER_RE = re.compile(r"\{(NAME|AGE|MONEY)(?:_([2-9]))?\}")


def slot_label(token: str) -> EntityType:
    """Return the entity type of a placeholder token such as ``MONEY_2``."""
    label = token.split("_", 1)[0]
    if label not in ENTITY_TYPES:
        raise ValueError(f"unknown placeholder {{{token}}}")
    return label


@dataclass(frozen=True)
class Template:
    """A teacher-written text with typed placeholders and no concrete PII."""

    id: str
    domain: str
    register: str
    text: str
    # Unique placeholder tokens in order of first appearance.
    slots: list[str]
    # Per money placeholder, the magnitude the sentence implies.
    money_scales: dict[str, MoneyScale] = field(default_factory=dict)
    teacher_model: str = ""
    notes: str = ""

    def mention_counts(self) -> dict[EntityType, int]:
        """Count placeholder occurrences per entity type, repeats included."""
        counts: dict[EntityType, int] = dict.fromkeys(ENTITY_TYPES, 0)
        for match in PLACEHOLDER_RE.finditer(self.text):
            counts[slot_label(match.group(1))] += 1
        return counts

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return asdict(self)

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> Template:
        """Build a template from a dict written by ``to_json``."""
        return cls(**raw)


@dataclass(frozen=True)
class Span:
    """An exact character span of one filled placeholder."""

    start: int
    end: int
    label: EntityType
    text: str
    entity_id: str
    surface_format: str


@dataclass(frozen=True)
class Example:
    """One filled training text with its spans."""

    id: str
    template_id: str
    domain: str
    register: str
    seed: str
    text: str
    spans: list[Span]

    def to_json(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""
        return asdict(self)
