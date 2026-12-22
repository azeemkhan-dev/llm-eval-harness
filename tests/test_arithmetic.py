"""Equation checker tests. Skipping an unclear equation matters as much as catching a wrong one."""

from __future__ import annotations

import pytest

from evalharness.arithmetic import check_equations, classify_error


@pytest.mark.parametrize(
    "text",
    [
        "16 - 3 - 4 = 9",
        "She makes 9 * 2 = $18 every day.",
        "$9 \\times 2 = 18$",
        "9 \u00d7 $2 = $18",
        "**1,500 + 125 = 1,625**",
        "20% of 50 = 10",
        "50 * 20% = 10",
        "100% - 20% = 80%",
        "1/2 of 20 = 10",
        "\\frac{36}{2} = 18",
        "\\[ 36 \\div 2 = 18 \\]",
        "2(40+9) = 98",
        "3 x 4 = 12",
        "10 / 3 = 3.33",
        "10 / 3 = 3.34",
        "cost = 9 * 2 = 18",
        "2 hours * 60 = 120 minutes",
        "1. 40-yard line: 40 * 2 = 80",
        "- 16 - 3 = 13",
        "18 = 9 * 2",
    ],
)
def test_right_equations(text: str) -> None:
    equations = check_equations(text)
    assert equations and all(e.correct for e in equations)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("16 - 3 - 4 = 8", 9),
        ("She makes 9 * 2 = $19 every day.", 18),
        ("9 \\times 2 = 81", 18),
        ("30 hamsters + 15 guinea pigs = 55 pets", 45),
        ("The total is $18 (9 * 2 = 17)", 18),
        ("9 eggs at 3 * 2 = 7 dollars", 6),
        ("10 / 4 = 3.5", 2.5),
        ("5 + 3 = 8, so 8 * 2 = 18", 16),
    ],
)
def test_wrong_equations(text: str, expected: float) -> None:
    wrong = [e for e in check_equations(text) if not e.correct]
    assert [float(e.expected) for e in wrong] == [expected]


@pytest.mark.parametrize(
    "text",
    [
        "4s + 16 = 32",  # algebra
        "2x = 8",
        "x = 24 - 3",
        "3 hours - 30 minutes = 2.5 hours",  # hidden conversion
        "3 dozen - 5 = 31",  # a word that carries a number
        "1 1/2 / 1/2 = 3",  # mixed number
        "10 / 0 = 5",
        "4:00 PM - 1:00 PM = 3 hours",  # clock times
        "18 = 8 - 2",  # no sum on the left, so it may be a definition
        "Total = 18",
        "Answer: 18",
        "",
    ],
)
def test_unclear_equations_are_skipped(text: str) -> None:
    assert check_equations(text) == []


def test_classify_error() -> None:
    assert classify_error("5 + 3 = 9\nAnswer: 9") == "arithmetic"
    assert classify_error("5 + 3 = 8\nAnswer: 8") == "logic"
    assert classify_error("5 + 3 = 8\n8 * 2 = 18\nAnswer: 18") == "arithmetic"
    assert classify_error("Answer: 9") is None
