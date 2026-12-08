"""Seeded samplers for NAME, AGE, and MONEY surface text.

Every sampler takes a ``random.Random`` from the caller, so the same item seed
reproduces the same text. Names come from Faker's locale lists (MIT). Nothing
here calls a model.

Boundary rules, shared with the template prompt:

- NAME is the name only. Titles such as "Dr." stay in the template, outside
  the span.
- AGE is the number only ("42" or "forty-two"). "years old" stays outside.
- MONEY is the whole amount: symbol or code, number, magnitude suffix, and
  currency word ("$2.5M", "1,200 euros", "50 grand").
"""

from __future__ import annotations

import random
import string
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from faker import Faker

from synth.schema import MoneyScale


NAME_LOCALES: dict[str, float] = {
    "en_US": 20,
    "en_GB": 6,
    "en_CA": 4,
    "en_AU": 2,
    "en_IN": 6,
    "en_NG": 3,
    "yo_NG": 1,
    "es_MX": 5,
    "es_ES": 3,
    "pt_BR": 4,
    "fr_FR": 4,
    "de_DE": 4,
    "it_IT": 3,
    "nl_NL": 2,
    "pl_PL": 2,
    "tr_TR": 2,
    "vi_VN": 2,
    "fil_PH": 2,
    "id_ID": 1,
    "zh_CN": 4,
    "ja_JP": 2,
    "ko_KR": 1,
    "ar_AA": 1,
    "fa_IR": 1,
}
# Chinese and Japanese names are mostly romanized; the rest keep native script.
ROMANIZED_LOCALES = frozenset({"zh_CN", "ja_JP"})
NATIVE_SCRIPT_RATE = 0.15
FAMILY_NAME_FIRST_LOCALES = frozenset({"zh_CN", "ja_JP", "ko_KR"})

NAME_FORMATS: dict[str, float] = {
    "full": 45,
    "first": 25,
    "last": 5,
    "initial_last": 7,
    "first_initial": 5,
    "middle_initial": 5,
    "lower": 6,
    "upper": 2,
}
_LOWERCASE_REGISTERS = frozenset({"chat", "social_post", "question"})
_UPPERCASE_REGISTERS = frozenset({"form", "record"})


@dataclass(frozen=True)
class Person:
    """One sampled person.

    ``native`` marks a non-Latin-script name. ``family_first`` puts the family
    name first in the full form, as in "Zhang Wei" or "梁亮".
    """

    first: str
    last: str
    middle_initial: str
    locale: str
    native: bool
    family_first: bool


@cache
def _faker(locale: str) -> Faker:
    return Faker(locale)


def _is_latin(text: str) -> bool:
    return all("LATIN" in unicodedata.name(ch, "") for ch in text if ch.isalpha())


def sample_person(rng: random.Random) -> Person:
    """Sample a person from a weighted mix of Faker locales."""
    locale = rng.choices(list(NAME_LOCALES), weights=list(NAME_LOCALES.values()))[0]
    fake = _faker(locale)
    fake.seed_instance(rng.getrandbits(32))
    if locale in ROMANIZED_LOCALES and rng.random() >= NATIVE_SCRIPT_RATE:
        first, last = fake.first_romanized_name(), fake.last_romanized_name()
    else:
        first, last = fake.first_name(), fake.last_name()
    native = not (_is_latin(first) and _is_latin(last))
    east_asian = locale in FAMILY_NAME_FIRST_LOCALES
    return Person(
        first=first,
        last=last,
        middle_initial=rng.choice(string.ascii_uppercase),
        locale=locale,
        native=native,
        family_first=east_asian and (native or rng.random() < 0.5),
    )


def choose_name_format(rng: random.Random, register: str) -> str:
    """Pick a surface format; casing tricks only appear where people use them."""
    formats = dict(NAME_FORMATS)
    if register not in _LOWERCASE_REGISTERS:
        formats.pop("lower")
    if register not in _UPPERCASE_REGISTERS:
        formats.pop("upper")
    return rng.choices(list(formats), weights=list(formats.values()))[0]


def render_name(person: Person, fmt: str) -> str:
    """Render a person in one surface format."""
    if person.native:
        # Initials and casing don't apply to non-Latin scripts.
        if fmt in {"first", "last"}:
            return person.first if fmt == "first" else person.last
        if person.family_first:
            return f"{person.last}{person.first}"
        return f"{person.first} {person.last}"
    full = f"{person.last} {person.first}" if person.family_first else f"{person.first} {person.last}"
    renderers = {
        "full": full,
        "first": person.first,
        "last": person.last,
        "initial_last": f"{person.first[0]}. {person.last}",
        "first_initial": f"{person.first} {person.last[0]}.",
        "middle_initial": f"{person.first} {person.middle_initial}. {person.last}",
        "lower": full.lower(),
        "upper": full.upper(),
    }
    return renderers[fmt]


def repeat_name(person: Person, first_fmt: str, rng: random.Random) -> tuple[str, str]:
    """Render a later mention of the same person, usually shorter."""
    if first_fmt in {"first", "last"} or rng.random() < 0.4:
        return render_name(person, first_fmt), first_fmt
    if first_fmt == "lower":
        return person.first.lower() if not person.native else person.first, "lower_first"
    if first_fmt == "upper":
        return person.first.upper() if not person.native else person.first, "upper_first"
    return render_name(person, "first"), "first"


_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
_TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def number_to_words(n: int) -> str:
    """Spell a non-negative integer in US English, such as ``forty-two``."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        return f"{_ONES[hundreds]} hundred" + (f" {number_to_words(rest)}" if rest else "")
    for size, word in ((1_000_000_000, "billion"), (1_000_000, "million"), (1_000, "thousand")):
        if n >= size:
            head, rest = divmod(n, size)
            return f"{number_to_words(head)} {word}" + (f" {number_to_words(rest)}" if rest else "")
    raise AssertionError("unreachable")


def sample_age(rng: random.Random) -> tuple[str, str]:
    """Return ``(text, surface_format)`` for one age, mostly adults."""
    bucket = rng.random()
    if bucket < 0.1:
        age = rng.randint(1, 17)
    elif bucket < 0.9:
        age = rng.randint(18, 79)
    else:
        age = rng.randint(80, 104)
    if rng.random() < 0.15:
        return number_to_words(age), "words"
    return str(age), "digits"


@dataclass(frozen=True)
class Currency:
    """Display data for one currency; ``rate`` is units per USD, roughly."""

    code: str
    rate: float
    weight: float
    symbols: tuple[str, ...]
    singular: str
    plural: str
    has_cents: bool = True
    colloquial: bool = False
    eu_style: bool = False


CURRENCIES: tuple[Currency, ...] = (
    Currency("USD", 1.0, 42, ("$", "$", "$", "US$"), "dollar", "dollars", colloquial=True),
    Currency("CAD", 1.37, 10, ("$", "C$", "CA$"), "Canadian dollar", "Canadian dollars", colloquial=True),
    Currency("EUR", 0.92, 14, ("€",), "euro", "euros", eu_style=True),
    Currency("GBP", 0.79, 9, ("£",), "pound", "pounds"),
    Currency("JPY", 150, 5, ("¥",), "yen", "yen", has_cents=False),
    Currency("INR", 83, 6, ("₹", "Rs. ", "Rs "), "rupee", "rupees"),
    Currency("AUD", 1.5, 4, ("A$", "AU$"), "Australian dollar", "Australian dollars", colloquial=True),
    Currency("CHF", 0.88, 2, ("CHF ",), "Swiss franc", "Swiss francs", eu_style=True),
    Currency("BRL", 5.0, 2, ("R$", "R$ "), "real", "reais", eu_style=True),
    Currency("MXN", 17, 2, ("MX$", "$"), "peso", "pesos"),
    Currency("CNY", 7.2, 2, ("¥", "CN¥", "RMB "), "yuan", "yuan", has_cents=False),
)

# USD bounds per scale; other currencies are converted with ``Currency.rate``.
SCALE_BOUNDS_USD: dict[MoneyScale, tuple[float, float]] = {
    "small": (1, 100),
    "medium": (100, 10_000),
    "large": (10_000, 1_000_000),
    "huge": (1_000_000, 50_000_000_000),
}

MONEY_FORMATS: dict[str, float] = {
    "symbol": 30,
    "symbol_suffix": 12,
    "symbol_scale_word": 6,
    "bare_suffix": 5,
    "code_prefix": 6,
    "code_suffix": 6,
    "word_currency": 12,
    "colloquial": 5,
    "spelled": 4,
    "eu_style": 8,
    "indian": 6,
}


def _round_sig(value: float, digits: int) -> float:
    if value <= 0:
        return 0.0
    magnitude = len(str(int(value)))
    factor = 10 ** max(magnitude - digits, 0)
    return round(value / factor) * factor if magnitude > digits else round(value, max(digits - magnitude, 0))


def _sample_value(rng: random.Random, scale: MoneyScale, currency: Currency) -> float:
    low, high = SCALE_BOUNDS_USD[scale]
    usd = low * (high / low) ** rng.random()
    value = usd * currency.rate
    if value < 1_000 and currency.has_cents and rng.random() < 0.4:
        return round(value, 2)
    return float(max(1, _round_sig(value, rng.choice((1, 2, 2, 3, 3, 4)))))


def _grouped(value: float, *, cents: bool, thousands: str = ",", decimal: str = ".") -> str:
    whole, frac = divmod(round(value * 100), 100)
    text = f"{whole:,}".replace(",", thousands)
    if cents:
        text += f"{decimal}{frac:02d}"
    return text


def _indian_grouped(value: int) -> str:
    digits = str(value)
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    pairs: list[str] = []
    while len(head) > 2:
        pairs.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([head, *pairs, tail]) if head else ",".join([*pairs, tail])


def _compact(value: float) -> tuple[str, str]:
    """Return ``(mantissa, unit)`` such as ``("2.5", "M")``."""
    for size, unit in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if value >= size:
            mantissa = f"{value / size:.2f}".rstrip("0").rstrip(".")
            return mantissa, unit
    return f"{value:g}", ""


_SUFFIX_VARIANTS = {"B": ("B", "B", "bn", "b"), "M": ("M", "M", "m", "mn"), "k": ("k", "K", "k")}
_SCALE_WORDS = {"B": "billion", "M": "million", "k": "thousand"}


def _applicable(fmt: str, value: float, currency: Currency) -> bool:
    integral = value == int(value)
    checks = {
        "symbol_suffix": value >= 1_000,
        "symbol_scale_word": value >= 1_000_000,
        "bare_suffix": value >= 10_000,
        "colloquial": currency.colloquial and integral and (value < 1_000 or (value % 1_000 == 0 and value < 1e6)),
        "spelled": integral and value < 1_000_000 and len(str(int(value)).rstrip("0")) <= 2,
        "eu_style": currency.eu_style,
        "indian": currency.code == "INR" and value >= 100_000,
    }
    return checks.get(fmt, True)


def _trim(number: float) -> str:
    return f"{number:.2f}".rstrip("0").rstrip(".")


def _with_suffix(value: float, rng: random.Random) -> str:
    mantissa, unit = _compact(value)
    return mantissa + rng.choice(_SUFFIX_VARIANTS[unit])


def _with_scale_word(value: float) -> str:
    mantissa, unit = _compact(value)
    return f"{mantissa} {_SCALE_WORDS[unit]}"


def _word_currency(value: float, currency: Currency, rng: random.Random) -> str:
    if value >= 1_000_000 and rng.random() < 0.5:
        return f"{_with_scale_word(value)} {currency.plural}"
    noun = currency.singular if value == 1 else currency.plural
    return f"{_grouped(value, cents=value != int(value))} {noun}"


def _colloquial(value: float) -> str:
    return f"{int(value)} bucks" if value < 1_000 else f"{int(value) // 1_000} grand"


def _eu_style(value: float, currency: Currency, symbol: str, rng: random.Random) -> str:
    cents = value != int(value) or rng.random() < 0.3
    text = _grouped(value, cents=cents, thousands=rng.choice((".", " ")), decimal=",")
    if currency.code == "EUR":
        return f"{text} €" if rng.random() < 0.7 else f"€{text}"
    return f"{symbol}{text}" if currency.code == "BRL" else f"{currency.code} {text}"


def _indian(value: float, rng: random.Random) -> str:
    whole = int(value)
    if rng.random() < 0.5:
        return f"{rng.choice(('₹', 'Rs. '))}{_indian_grouped(whole)}"
    lakhs = whole / 100_000
    return f"{_trim(lakhs / 100)} crore rupees" if lakhs >= 100 else f"{_trim(lakhs)} lakh rupees"


def _render_money(fmt: str, value: float, currency: Currency, rng: random.Random) -> str:
    plain = _grouped(value, cents=value != int(value))
    symbol = rng.choice(currency.symbols)
    renderers: dict[str, Callable[[], str]] = {
        "symbol": lambda: f"{symbol}{plain}",
        "symbol_suffix": lambda: f"{symbol}{_with_suffix(value, rng)}",
        "symbol_scale_word": lambda: f"{symbol}{_with_scale_word(value)}",
        "bare_suffix": lambda: _with_suffix(value, rng),
        "code_prefix": lambda: f"{currency.code} {plain}",
        "code_suffix": lambda: f"{plain} {currency.code}",
        "word_currency": lambda: _word_currency(value, currency, rng),
        "colloquial": lambda: _colloquial(value),
        "spelled": lambda: f"{number_to_words(int(value))} {currency.singular if value == 1 else currency.plural}",
        "eu_style": lambda: _eu_style(value, currency, symbol, rng),
        "indian": lambda: _indian(value, rng),
    }
    if fmt not in renderers:
        raise ValueError(f"unknown money format {fmt!r}")
    return renderers[fmt]()


def sample_money(rng: random.Random, scale: MoneyScale) -> tuple[str, str]:
    """Return ``(text, surface_format)``; the format records ``CODE:style``."""
    currency = rng.choices(CURRENCIES, weights=[c.weight for c in CURRENCIES])[0]
    value = _sample_value(rng, scale, currency)
    formats = {fmt: w for fmt, w in MONEY_FORMATS.items() if _applicable(fmt, value, currency)}
    fmt = rng.choices(list(formats), weights=list(formats.values()))[0]
    return _render_money(fmt, value, currency, rng), f"{currency.code}:{fmt}"
