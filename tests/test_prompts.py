"""Prompt conditions: both ask for an answer line and differ only in the prompt."""

from __future__ import annotations

import pytest

from evalharness.extraction import extract_answer
from evalharness.prompts import CONDITIONS, DIRECT, STEP_BY_STEP, Condition, get_condition


@pytest.mark.parametrize("condition", list(CONDITIONS.values()), ids=list(CONDITIONS))
def test_every_condition_asks_for_an_answer_line(condition: Condition) -> None:
    rendered = condition.render("  How many?  ")
    assert rendered.startswith("How many?\n")
    assert rendered.rstrip().endswith("Answer: <number>")


def test_thinking_is_pinned_and_equal() -> None:
    assert DIRECT.config.thinking_level is not None
    assert DIRECT.config.thinking_level == STEP_BY_STEP.config.thinking_level
    assert DIRECT.config.thinking_budget is None and STEP_BY_STEP.config.thinking_budget is None
    assert DIRECT.config.temperature == STEP_BY_STEP.config.temperature == 0.0


def test_reply_in_the_requested_form_uses_the_answer_line() -> None:
    assert extract_answer("Answer: 42").method == "answer_line"


def test_question_braces_are_not_template_fields() -> None:
    assert "{x}" in DIRECT.render("What is {x}?")


def test_unknown_condition() -> None:
    assert get_condition("direct") is DIRECT
    with pytest.raises(ValueError, match="unknown condition"):
        get_condition("cot")
