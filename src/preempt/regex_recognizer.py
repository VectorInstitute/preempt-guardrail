"""Pattern-based MONEY spans, alone or on top of another recognizer."""

from preempt.contracts import EntitySpan, Recognizer
from preempt.spans import fill_money_spans


class RegexRecognizer:
    """Find amounts written with a currency symbol or a dollar word.

    Matches ``$10,000``, ``10,000€``, ``12,000 dollars``, ``12k USD``, and
    ``40 US dollars``. Only the number is the span, so the symbol or word
    stays in the text. With ``base``, pattern amounts fill MONEY gaps in that
    recognizer's spans and replace any span they overlap.
    """

    def __init__(self, base: Recognizer | None = None) -> None:
        """Store the recognizer whose spans are filled, if any.

        Parameters
        ----------
        base : Recognizer | None
            Recognizer to run first, such as ``GlinerRecognizer``. ``None``
            returns pattern amounts only.

        """
        self.base = base

    def recognize(self, text: str) -> list[EntitySpan]:
        """Return the base spans plus pattern amounts no MONEY span covers.

        Parameters
        ----------
        text : str
            Source text.

        Returns
        -------
        list[EntitySpan]
            Spans in start order. Added amounts have ``source="currency"``.

        """
        spans = self.base.recognize(text) if self.base is not None else []
        return fill_money_spans(text, spans)
