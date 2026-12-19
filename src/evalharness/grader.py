"""The deterministic numeric grader: is the extracted answer equal to the reference?

This is the ground truth the LLM judge (a later step) is checked against. Values are
compared exactly as fractions, so ``18.00`` matches ``18`` and nothing is lost to
float rounding.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from evalharness.extraction import Extraction, Method, extract_answer
from evalharness.providers import Completion

Reason = Literal["correct", "wrong", "no_answer", "truncated"]


@dataclass(frozen=True)
class Grade:
    correct: bool
    reason: Reason
    extracted: Fraction | None
    reference: Fraction
    method: Method


def grade_text(text: str, reference: Fraction, *, truncated: bool = False) -> Grade:
    """Grade one response.

    A response cut off at the token limit only counts if it already stated its answer
    explicitly. Its last number is just wherever the text stopped, so the last-number
    fallback is not trusted there.
    """
    found: Extraction = extract_answer(text)
    if truncated and found.method in ("last_number", "none"):
        return Grade(False, "truncated", found.value, reference, found.method)
    if found.value is None:
        return Grade(False, "no_answer", None, reference, found.method)
    correct = found.value == reference
    return Grade(correct, "correct" if correct else "wrong", found.value, reference, found.method)


def grade_completion(completion: Completion, reference: Fraction) -> Grade:
    return grade_text(completion.text, reference, truncated=completion.truncated)
