"""Tests for pattern MONEY spans and ``RegexRecognizer``."""

import pytest

from preempt import RegexRecognizer, Sanitizer
from preempt.contracts import EntitySpan, validate_span
from preempt.spans import dollar_word_spans


KEY, TWEAK = "EF4359D8D580AA4F7F036D6F04FC6A94", "D8E7920AFA330A73"


class FixedRecognizer:
    """Recognizer stand-in that returns the same spans for any text."""

    def __init__(self, spans: list[EntitySpan]) -> None:
        self.spans = spans

    def recognize(self, text: str) -> list[EntitySpan]:
        """Return the fixed spans."""
        del text
        return list(self.spans)


def _amounts(text: str) -> list[str]:
    return [text[start:end] for start, end in dollar_word_spans(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("My salary is 85,000 dollars a year.", ["85,000"]),
        ("Paid 450 dollars, then 1 dollar.", ["450", "1"]),
        ("It is 1,250.50 US dollars or 1700 CAD.", ["1,250.50", "1700"]),
        ("Saved 12k dollars and 2M USD.", ["12k", "2M"]),
        ("Worth 40 Dollars, or 40dollars.", ["40", "40"]),
        ("It cost 300 Canadian dollars.", ["300"]),
        ("Pay 214681.16 Hong Kong Dollar and 37k Cayman Islands Dollar.", ["214681.16", "37k"]),
        ("A donation of 907.6211kNamibia Dollar.", ["907.6211k"]),
        ("The amount was Brunei Dollar 688080, or USD 500.", ["688080", "500"]),
        ("Dues raised by CAD150.", ["150"]),
        ("Spent 40 usd, then 9 cad.", ["40", "9"]),
    ],
)
def test_dollar_word_amounts_are_found(text: str, expected: list[str]) -> None:
    """A number before a dollar word is a span, without the word."""
    assert _amounts(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "The dollars were 85,000 short.",
        "He is 52 and has dollar bills.",
        "Version 3 dollarize the app.",
        "Item A12 dollars",
        "Room 1,250 USDA rules.",
        "The dollar fell 2 percent today.",
        "Meet at Dollar Tree 24 hours a day.",
        "IPv6 c53e:8d71:8bb5:4cad:ad4b:77dc:f521:5a9a and id 4cad99.",
        "Hex 4cad and 12usd.",
    ],
)
def test_text_without_a_dollar_amount_has_no_span(text: str) -> None:
    """A dollar word with no number right before it, or a longer word, is not an amount."""
    assert _amounts(text) == []


def test_only_the_whole_number_is_matched() -> None:
    """The match starts at the first digit, not inside "1,250" or "3.50"."""
    assert _amounts("Spent 1,250 dollars and 3.50 dollars.") == ["1,250", "3.50"]


def test_recognizer_alone_finds_symbol_and_word_amounts() -> None:
    """Without a base recognizer, both pattern kinds are MONEY spans."""
    text = "Rent is $1,250 and the fee is 85 dollars."
    spans = RegexRecognizer().recognize(text)

    assert [(span.text, span.label, span.source) for span in spans] == [
        ("1,250", "MONEY", "currency"),
        ("85", "MONEY", "currency"),
    ]
    for span in spans:
        validate_span(text, span)


def test_base_money_span_that_covers_the_amount_is_kept() -> None:
    """A model MONEY span over the same amount is left as it is."""
    text = "Paid 85,000 dollars."
    model_span = EntitySpan(5, 11, "85,000", "MONEY", 0.9, "model")
    spans = RegexRecognizer(FixedRecognizer([model_span])).recognize(text)

    assert spans == [model_span]


def test_overlapping_spans_are_replaced_by_the_amount() -> None:
    """An AGE on the number of "52 dollars", or a partial MONEY, gives way."""
    text = "She turned 52 and got 52 dollars, then 1,250 dollars."
    age = EntitySpan(11, 13, "52", "AGE", 0.9, "model")
    wrong_age = EntitySpan(22, 24, "52", "AGE", 0.9, "model")
    partial = EntitySpan(39, 40, "1", "MONEY", 0.6, "model")
    spans = RegexRecognizer(FixedRecognizer([age, wrong_age, partial])).recognize(text)

    assert [(span.text, span.label) for span in spans] == [("52", "AGE"), ("52", "MONEY"), ("1,250", "MONEY")]


def test_other_base_spans_pass_through() -> None:
    """Names and other labels from the base recognizer are unchanged."""
    text = "Ann paid 20 dollars."
    name = EntitySpan(0, 3, "Ann", "NAME", 0.99, "model")
    spans = RegexRecognizer(FixedRecognizer([name])).recognize(text)

    assert spans[0] == name
    assert [(span.text, span.label) for span in spans[1:]] == [("20", "MONEY")]


def test_sanitizer_round_trips_dollar_word_amounts() -> None:
    """Amounts found by pattern are encrypted, keep the word, and decrypt back."""
    texts = ["My salary is 85000 dollars and rent is 1700 USD."]
    sanitizer = Sanitizer(RegexRecognizer(), KEY, TWEAK)
    encrypted, invalid = sanitizer.encrypt(texts, entity="Money")

    assert not invalid
    assert "85000" not in encrypted[0] and "1700" not in encrypted[0]
    assert " dollars and rent is " in encrypted[0] and encrypted[0].endswith(" USD.")
    assert sanitizer.decrypt(encrypted, entity="Money") == texts
