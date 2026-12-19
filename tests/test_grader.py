from __future__ import annotations

from fractions import Fraction

from evalharness.grader import grade_completion, grade_text
from evalharness.providers import Completion


def test_correct_with_formatting() -> None:
    result = grade_text("**Answer:** $\\$18.00$", Fraction(18))
    assert result.correct and result.reason == "correct"
    assert result.method == "answer_line"


def test_wrong() -> None:
    result = grade_text("Answer: 17", Fraction(18))
    assert not result.correct
    assert result.reason == "wrong"
    assert result.extracted == 17


def test_no_answer() -> None:
    result = grade_text("I am not sure.", Fraction(18))
    assert result.reason == "no_answer" and result.extracted is None


def test_exact_comparison_not_float() -> None:
    # 0.1 + 0.2 style rounding cannot make a wrong answer look right.
    assert not grade_text("Answer: 0.30000000000000004", Fraction(3, 10)).correct
    assert grade_text("Answer: 0.3", Fraction(3, 10)).correct


def test_truncated_response_needs_an_explicit_answer() -> None:
    cut = Completion(
        "Step 1: 16 - 3 = 13. Step 2: 13 - 4 = 9. Step 3: 9 * 2 = 18",
        "m",
        finish_reason="max_tokens",
    )
    result = grade_completion(cut, Fraction(18))
    assert not result.correct and result.reason == "truncated"

    stated = Completion("Answer: 18\nTo double-check, 16 - 3", "m", finish_reason="max_tokens")
    assert grade_completion(stated, Fraction(18)).correct


def test_completion_not_truncated_uses_fallback() -> None:
    assert grade_completion(Completion("so she earns $18.", "m"), Fraction(18)).correct
