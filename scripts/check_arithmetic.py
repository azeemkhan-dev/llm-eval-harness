"""Measure the equation checker on GSM8K's own worked solutions.

Two numbers come out: how many equations it flags in solutions that are meant to be right,
and how often it notices when one result per solution is changed. No model is called.

    python scripts/check_arithmetic.py
"""

import random
import re

from evalharness.arithmetic import check_equations
from evalharness.dataset import DEFAULT_DATA_PATH, GSM8K_TEST_SHA256, load_gsm8k

# "<<9*2=18>>18": the dataset's calculator note, then the number as written in the text.
NOTE_RE = re.compile(r"<<[^<>=]*[-+*/][^<>=]*=(-?\d+)>>(\d+)")


def strip_notes(text: str) -> str:
    return re.sub(r"<<.*?>>", "", text)


def main() -> None:
    items = load_gsm8k(DEFAULT_DATA_PATH, expected_sha256=GSM8K_TEST_SHA256).items
    rng = random.Random(0)
    equations = flagged = changed = caught = 0
    for item in items:
        found = check_equations(strip_notes(item.solution))
        equations += len(found)
        for equation in found:
            if not equation.correct:
                flagged += 1
                print(f"flagged {item.id}: {equation.text} (computed {equation.expected})")
        notes = [m for m in NOTE_RE.finditer(item.solution) if m[1] == m[2]]
        if notes:
            note = rng.choice(notes)
            wrong = str(int(note[2]) + rng.choice([1, 2, 10]))
            text = item.solution[: note.start()] + wrong + item.solution[note.end() :]
            changed += 1
            caught += any(not e.correct for e in check_equations(strip_notes(text)))
    print(f"original solutions: {flagged} of {equations} equations flagged")
    print(f"one result changed: noticed in {caught} of {changed} ({caught / changed:.1%})")


if __name__ == "__main__":
    main()
