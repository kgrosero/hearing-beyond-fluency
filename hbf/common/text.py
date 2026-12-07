"""Text normalization used to score transcripts: spoken-form numbers and the tier normalization."""
from __future__ import annotations

import re


def tier_norm(text: str) -> str:
    """Lowercase, keep apostrophes, drop punctuation and brackets (the normalization behind the tiers' error rates)."""
    text = re.sub(r"[()\[\]]", " ", (text or "").lower())
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def verbalize(text: str) -> str:
    """Spell digits as words ("2nd" -> "second", "007" -> "zero zero seven", "42" -> "forty-two")."""
    from num2words import num2words

    def ordinal(m):
        return num2words(int(m.group(1)), to="ordinal")

    def cardinal(m):
        d = m.group(0)
        if len(d) > 1 and d.startswith("0"):  # digit string, read digit by digit
            return " ".join(num2words(int(c)) for c in d)
        return num2words(int(d)).replace(",", "")

    text = re.sub(r"\b(\d+)(st|nd|rd|th)\b", ordinal, text)
    text = re.sub(r"\d+", cardinal, text)
    return re.sub(r"\s+", " ", text).strip()
