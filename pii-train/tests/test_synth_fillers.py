"""Tests for the NAME, AGE, and MONEY samplers."""

import random
import re

import pytest
from synth.fillers import (
    MONEY_FORMATS,
    Person,
    _indian_grouped,
    number_to_words,
    render_name,
    repeat_name,
    sample_age,
    sample_money,
    sample_person,
)


PERSON = Person("Sarah", "Lopez", "J", "en_US", native=False, family_first=False)


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "zero"),
        (7, "seven"),
        (42, "forty-two"),
        (90, "ninety"),
        (105, "one hundred five"),
        (25_000, "twenty-five thousand"),
        (2_500_000, "two million five hundred thousand"),
    ],
)
def test_number_to_words(n: int, words: str) -> None:
    assert number_to_words(n) == words


@pytest.mark.parametrize(
    ("fmt", "text"),
    [
        ("full", "Sarah Lopez"),
        ("first", "Sarah"),
        ("last", "Lopez"),
        ("initial_last", "S. Lopez"),
        ("first_initial", "Sarah L."),
        ("middle_initial", "Sarah J. Lopez"),
        ("lower", "sarah lopez"),
        ("upper", "SARAH LOPEZ"),
    ],
)
def test_render_name_formats(fmt: str, text: str) -> None:
    assert render_name(PERSON, fmt) == text


def test_native_family_first_name_has_no_space() -> None:
    person = Person("亮", "梁", "A", "zh_CN", native=True, family_first=True)
    assert render_name(person, "full") == "梁亮"
    assert render_name(person, "initial_last") == "梁亮"


def test_repeat_name_is_shorter_or_same() -> None:
    for seed in range(50):
        text, _ = repeat_name(PERSON, "full", random.Random(seed))
        assert text in {"Sarah", "Sarah Lopez"}


def test_sample_person_is_deterministic_and_varied() -> None:
    people = [sample_person(random.Random(seed)) for seed in range(300)]
    assert sample_person(random.Random(3)) == people[3]
    assert len({p.locale for p in people}) >= 15
    assert len({p.first for p in people}) >= 200
    assert any(p.native for p in people)


def test_sample_age_range_and_formats() -> None:
    samples = [sample_age(random.Random(seed)) for seed in range(2000)]
    digits = [int(text) for text, fmt in samples if fmt == "digits"]
    assert min(digits) >= 1
    assert max(digits) <= 104
    assert any(fmt == "words" for _, fmt in samples)


def test_sample_money_covers_every_format_and_currencies() -> None:
    formats: set[str] = set()
    currencies: set[str] = set()
    for scale in ("small", "medium", "large", "huge"):
        for seed in range(1500):
            text, fmt = sample_money(random.Random(f"{scale}-{seed}"), scale)  # type: ignore[arg-type]
            assert text == text.strip()
            assert text
            code, style = fmt.split(":")
            currencies.add(code)
            formats.add(style)
    assert formats == set(MONEY_FORMATS)
    assert {"USD", "EUR", "GBP", "JPY", "INR", "CAD"} <= currencies


def test_bare_suffix_matches_short_magnitudes() -> None:
    bare = []
    for seed in range(4000):
        text, fmt = sample_money(random.Random(seed), "huge")
        if fmt.endswith(":bare_suffix"):
            bare.append(text)
    assert bare
    assert all(re.fullmatch(r"\d+(\.\d+)?(B|bn|b|M|m|mn|k|K)", t) for t in bare), bare[:10]


def test_small_amounts_stay_small() -> None:
    for seed in range(500):
        text, fmt = sample_money(random.Random(seed), "small")
        if fmt == "USD:symbol":
            assert float(text.lstrip("US$").replace(",", "")) <= 100


def test_indian_grouping() -> None:
    assert _indian_grouped(250_000) == "2,50,000"
    assert _indian_grouped(12_345_678) == "1,23,45,678"
    assert _indian_grouped(999) == "999"
