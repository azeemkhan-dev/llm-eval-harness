"""Pull a final numeric answer out of free-form model output.

Models format answers in many ways: ``Answer: 18``, ``**18**``, ``$\\$18$``,
``\\boxed{18}``, ``#### 18``, or just a sentence ending in a number. The extractor tries
the most explicit signal first and falls back to weaker ones, and it reports which
rule fired so the report can say how many answers came from the last-number guess.

Numbers are returned as `Fraction`, so ``18``, ``18.00`` and ``\\frac{36}{2}`` compare
equal without float rounding.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

Method = Literal["answer_line", "boxed", "hashes", "last_number", "none"]

# A number: optional sign, then either comma-grouped thousands (1,450,000) or plain
# digits, then an optional decimal part. Grouping must be exactly 3 digits per group, so
# a list like "3,5" is read as two numbers. A trailing full stop is not a decimal point.
_NUMBER = r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?"
_FRACTION = r"(?<![\w.])-?\d+\s*/\s*\d+(?![\d.]\d)"
_LATEX_FRAC = r"-?\\d?frac\{\s*(-?\d+)\s*\}\{\s*(\d+)\s*\}"

_NUMBER_RE = re.compile(_NUMBER)
_FRACTION_RE = re.compile(_FRACTION)
_LATEX_FRAC_RE = re.compile(_LATEX_FRAC)
# "Answer: 18", "Final answer: 18", "The answer is 18", "Answer = 18". The colon/"is"
# is required, so "To answer this, 3 apples ..." does not count.
_ANSWER_RE = re.compile(r"(?i)\b(?:final\s+)?answer\s*(?:is\b|:|=)\s*:?")
_HASHES_RE = re.compile(r"####\s*([^\n]*)")
_BOXED_RE = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
_TEXT_RE = re.compile(r"\\(?:text|textbf|mathrm|mbox)\s*\{([^{}]*)\}")


@dataclass(frozen=True)
class Extraction:
    """The answer found in a response, and how it was found."""

    value: Fraction | None
    method: Method
    raw: str | None = None  # the matched text, for debugging and reports

    @property
    def found(self) -> bool:
        return self.value is not None


def normalize(text: str) -> str:
    """Strip formatting that hides numbers: LaTeX money, bold markers, thin spaces."""
    text = text.replace("\u2212", "-").replace("\u2013", "-")  # Unicode minus, en dash
    text = text.replace("\u00a0", " ").replace("\u202f", " ")  # no-break spaces
    text = _TEXT_RE.sub(r"\1", text)
    text = text.replace("{,}", ",")  # LaTeX thousands: 1{,}450
    text = re.sub(r"(?<=\d)\\[,!; ](?=\d)", "", text)  # LaTeX thin space: 1\,450
    text = text.replace("\\$", "").replace("$", "")
    text = text.replace("**", "").replace("__", "")
    text = text.replace("\\left", "").replace("\\right", "")
    return text


def parse_number(token: str) -> Fraction:
    """Turn one matched number token into a Fraction. Commas are thousands separators."""
    token = token.replace(" ", "")
    if "/" in token:
        num, den = token.split("/")
        return Fraction(int(num), int(den))
    return Fraction(token.replace(",", ""))


def first_number(segment: str) -> tuple[Fraction, str] | None:
    """The first number in a short segment, allowing fractions (``3/4``, ``\\frac{3}{4}``)."""
    candidates: list[tuple[int, Fraction, str]] = []
    if m := _LATEX_FRAC_RE.search(segment):
        sign = -1 if m.group(0).startswith("-") else 1
        candidates.append(
            (m.start(), sign * Fraction(int(m.group(1)), int(m.group(2))), m.group(0))
        )
    if (m := _FRACTION_RE.search(segment)) and int(m.group(0).split("/")[1]) != 0:
        candidates.append((m.start(), parse_number(m.group(0)), m.group(0)))
    if m := _NUMBER_RE.search(segment):
        candidates.append((m.start(), parse_number(m.group(0)), m.group(0)))
    if not candidates:
        return None
    # Earliest match wins; at the same position the longer, more specific form wins
    # (the fraction "3/4" over the number "3"), which the insertion order gives us.
    _, value, raw = min(candidates, key=lambda c: c[0])
    return value, raw


def stated_number(segment: str) -> tuple[Fraction, str] | None:
    """The number an answer segment states: after the last ``=`` if it has one.

    ``Answer: 500 + 1,500 + 125 = 2,125`` states 2,125, not 500. Without an ``=`` the
    first number wins, so ``Answer: 18 eggs, which is $36`` states 18.
    """
    _, sep, tail = segment.rpartition("=")
    if sep and (hit := first_number(tail)):
        return hit
    return first_number(segment)


def extract_answer(text: str) -> Extraction:
    """Find the final answer, trying explicit markers before guessing.

    Order: the last ``Answer:`` line, the last ``\\boxed{}``, the last ``####``, then the
    last number anywhere in the text.
    """
    clean = normalize(text)

    for m in reversed(list(_ANSWER_RE.finditer(clean))):
        line = clean[m.end() :].split("\n", 1)[0]
        if hit := stated_number(line):
            return Extraction(hit[0], "answer_line", hit[1])

    for m in reversed(list(_BOXED_RE.finditer(clean))):
        if hit := stated_number(m.group(1)):
            return Extraction(hit[0], "boxed", hit[1])

    for m in reversed(list(_HASHES_RE.finditer(clean))):
        if hit := first_number(m.group(1)):
            return Extraction(hit[0], "hashes", hit[1])

    numbers = _NUMBER_RE.findall(clean)
    if numbers:
        return Extraction(parse_number(numbers[-1]), "last_number", numbers[-1])
    return Extraction(None, "none")
