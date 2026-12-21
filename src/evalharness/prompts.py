"""The prompt conditions a run compares.

Both conditions end by asking for an ``Answer: <number>`` line. If the direct prompt
asked for a bare number instead, its answers would all be found by the last-number
fallback while the step-by-step ones came from the answer line, and the extraction
method would differ along with the prompt.

Each condition pins its own generation settings. Thinking is set explicitly, and to the
same level in both, so the only thing that changes between them is the prompt. (On
gemini-3.5-flash-lite, ``thinking_budget`` is rejected but ``thinking_level`` works.)
"""

from __future__ import annotations

from dataclasses import dataclass

from evalharness.providers import GenerationConfig

# Bump this when any template text changes; each run records it in its metadata. The cache
# key uses the prompt text itself, so an edited template never reuses old answers.
PROMPTS_VERSION = "1"

THINKING_LEVEL = "minimal"


@dataclass(frozen=True)
class Condition:
    name: str
    template: str  # formatted with {question}
    config: GenerationConfig
    system: str | None = None

    def render(self, question: str) -> str:
        return self.template.format(question=question.strip())


DIRECT = Condition(
    name="direct",
    template=(
        "{question}\n\n"
        "Give only the final answer, with no working, on one line in the form\n"
        "Answer: <number>"
    ),
    config=GenerationConfig(max_output_tokens=256, thinking_level=THINKING_LEVEL),
)

STEP_BY_STEP = Condition(
    name="step_by_step",
    template=(
        "{question}\n\n"
        "Solve this step by step, showing your working. Then give the final answer on its "
        "own last line in the form\n"
        "Answer: <number>"
    ),
    config=GenerationConfig(max_output_tokens=2048, thinking_level=THINKING_LEVEL),
)

CONDITIONS: dict[str, Condition] = {c.name: c for c in (DIRECT, STEP_BY_STEP)}


def get_condition(name: str) -> Condition:
    try:
        return CONDITIONS[name]
    except KeyError:
        known = ", ".join(sorted(CONDITIONS))
        raise ValueError(f"unknown condition {name!r} (expected one of: {known})") from None
