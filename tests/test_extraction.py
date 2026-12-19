"""Answer extraction on real response shapes.

The two `gemini_*` fixtures are unedited responses from gemini-3.5-flash-lite to GSM8K
test items 146 and 489. The other strings reproduce formats seen in live output
(LaTeX money such as `$\\$18$`, bold answers) or known traps for a naive regex.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from evalharness.extraction import extract_answer, normalize, parse_number

FIXTURES = Path(__file__).parent / "fixtures"


def test_real_step_by_step_response_uses_answer_line() -> None:
    text = (FIXTURES / "gemini_step_by_step_0146.txt").read_text(encoding="utf-8")
    found = extract_answer(text)
    assert found.value == 2125
    assert found.method == "answer_line"


def test_real_direct_response_negative_bare_number() -> None:
    text = (FIXTURES / "gemini_direct_0489.txt").read_text(encoding="utf-8")
    found = extract_answer(text)
    assert found.value == -10
    assert found.method == "last_number"


@pytest.mark.parametrize(
    ("text", "value", "method"),
    [
        # LaTeX money and markdown, as returned by Gemini
        ("She makes $\\$18$ every day.", 18, "last_number"),
        ("Janet makes **$18** a day.", 18, "last_number"),
        ("**Answer:** $\\$18$", 18, "answer_line"),
        ("Final answer: 18", 18, "answer_line"),
        ("The answer is 18.", 18, "answer_line"),
        ("Answer = 42", 42, "answer_line"),
        # decimals and the end-of-sentence full stop
        ("Answer: $18.00", 18, "answer_line"),
        ("So the total is 18.", 18, "last_number"),
        ("The rope is 18.5 m long.", Fraction(37, 2), "last_number"),
        # thousands separators, including LaTeX forms
        ("He made a profit of $70,000.", 70000, "last_number"),
        ("Answer: 1,450,000", 1450000, "answer_line"),
        ("Answer: $1{,}450{,}000$", 1450000, "answer_line"),
        ("Answer: $1\\,450\\,000$", 1450000, "answer_line"),
        # negatives, including the Unicode minus sign
        ("The average is \u221210 degrees.", -10, "last_number"),
        ("Answer: -3", -3, "answer_line"),
        # with no "=" on the answer line, the first number after the marker wins
        ("Answer: 18 eggs, which is $36", 18, "answer_line"),
        # the last answer line wins when the model corrects itself
        ("Answer: 12\nWait, I forgot the tax.\nAnswer: 15", 15, "answer_line"),
        # fractions in an explicit answer
        ("Answer: \\frac{3}{4}", Fraction(3, 4), "answer_line"),
        ("Answer: 3/4 of a cup", Fraction(3, 4), "answer_line"),
        # boxed and GSM8K-style markers
        ("so the result is $\\boxed{2125}$ pieces", 2125, "boxed"),
        ("He runs 9*60=540 meters\n#### 540", 540, "hashes"),
        ("\\boxed{\\text{5 apples}} is the count, not 7", 5, "boxed"),
        # "answer" used as an ordinary word does not count as a marker
        ("To answer this, note 3 boxes hold 12 each, so 36", 36, "last_number"),
    ],
)
def test_extract(text: str, value: Fraction | int, method: str) -> None:
    found = extract_answer(text)
    assert found.value == value
    assert found.method == method


def test_comma_list_is_not_one_number() -> None:
    # "3, 5, and 7" must not collapse into 357, and "3,5" is two numbers.
    assert extract_answer("The primes are 3, 5, and 7").value == 7
    assert extract_answer("Coordinates (3,5)").value == 5


def test_subtraction_is_not_read_as_negative() -> None:
    # "16-3-4=9": the "-3" is a minus sign between numbers, not a negative number.
    assert extract_answer("16-3-4").value == 4
    assert extract_answer("Answer: 16-3-4=9").value == 9


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Answer: 500 + 1,500 + 125 = 2,125", 2125),
        ("Answer: 9 \\times 2 = \\$18", 18),
        ("Answer: 2125 (500 + 1500 + 125 = 2125)", 2125),
        ("$\\boxed{9 \\times 2 = 18}$", 18),
    ],
)
def test_equation_on_answer_line_uses_result(text: str, value: int) -> None:
    assert extract_answer(text).value == value


def test_no_number_found() -> None:
    found = extract_answer("I cannot determine the answer from the information given.")
    assert found.value is None
    assert found.method == "none"
    assert not found.found


def test_normalize_strips_formatting() -> None:
    assert normalize("**$\\$1{,}200$**") == "1,200"
    assert normalize("\u22125\u00a0km") == "-5 km"


@pytest.mark.parametrize(
    ("token", "value"),
    [("2,125", 2125), ("-10", -10), ("18.00", 18), ("3/4", Fraction(3, 4)), ("0.5", 0.5)],
)
def test_parse_number(token: str, value: float) -> None:
    assert parse_number(token) == value
