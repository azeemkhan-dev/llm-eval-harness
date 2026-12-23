"""Rewrite GSM8K questions: new numbers, or one extra sentence that doesn't matter.

Number swaps
------------

GSM8K's worked solutions carry calculator notes such as ``<<16-3-4=9>>``. Each number in a
note is linked to where it came from: a number in the question, the result of an earlier
note, or a known constant such as 7 days in a week. With the links in place, new numbers can
go into the question and the notes can be recomputed to get the new answer.

A wrong link gives a wrong reference answer, and replaying the original numbers can't
reveal it, because linked values are equal by definition. So the linking is strict:

- A number with no known source rejects the whole question.
- If a number could have come from more than one place, every question number it might
  depend on keeps its original value. The answer is then the same whichever link is right.
- A question number up to 12 that feeds two places in the working also keeps its value. One
  of the two may be an unstated count that happens to be equal, such as 2 parents.
- Clock times, fractions, ordinals and the number 1 are never changed.

New numbers stay close to the old ones: same digit count and between half and one and a half
times the size. That keeps a drop in accuracy from being put down to harder sums.

Irrelevant sentences
--------------------
One sentence with a number goes in just before the final question, and the answer stays the
same. The sentences come from a file with one entry per question. A template such as "a
friend has 9 apples" could change the answer to "how many apples altogether?". Code can only
check the form of a sentence. That it is irrelevant has to be checked by reading.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from evalharness.arithmetic import Unreadable, evaluate
from evalharness.dataset import Dataset, DatasetError, EvalSet, Item, select
from evalharness.extraction import parse_number

RejectReason = Literal[
    "no_notes",
    "unreadable_note",
    "note_without_operator",
    "note_does_not_add_up",
    "unknown_number",
    "answer_not_from_notes",
    "nothing_to_swap",
    "no_valid_numbers",
]

NUMBER_SWAP = "number_swap"
IRRELEVANT_SENTENCE = "irrelevant_sentence"
MAX_ATTEMPTS = 5_000
SMALL = 12  # unstated counts (2 parents, 4 seasons) are about this size at most

_NOTE_RE = re.compile(r"<<([^<>]*)>>")
_NOTE_TOKEN_RE = re.compile(r"\s*(\d+(?:\.\d+)?|\.\d+|[-+*/()%])")
_DIGITS = r"\d{1,3}(?:,\d{3})+(?!\d)|\d*\.\d+|\d+"
_WORD_VALUES = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}  # fmt: skip
_VALUE_WORDS = {value: word for word, value in _WORD_VALUES.items() if value <= 12}
_MENTION_RE = re.compile(rf"(?P<num>{_DIGITS})|\b(?P<word>{'|'.join(_WORD_VALUES)})\b", re.I)
_CLOCK_RANGE_RE = re.compile(r"\d+\s*(?:to|until|till|and|-)\s*\d+\s*[ap]\.?m\b", re.I)

# Constants a solution may use without the question stating them. Each needs a cue in the
# question, so a number the author worked out in their head isn't mistaken for a constant.
_CONSTANTS: tuple[tuple[str, str], ...] = (
    ("1", r""),
    (
        "2",
        r"\b(?:twice|doubl\w*|half|halves|both|couples?|pairs?|average|second)\b",
    ),
    ("2", r"\b(?:parents|round[- ]trip)\b"),
    ("3", r"\b(?:tripl\w*|thrice|thirds?|yards?)\b"),
    ("4", r"\b(?:quarters?|quadrupl\w*|fourths?|months?|gallons?)\b"),
    ("5", r"\b(?:nickels?|weekdays?|fifths?|work\s?week)\b"),
    ("7", r"\b(?:weeks?|weekly|daily|every day|each day|per day|a day)\b"),
    ("10", r"\b(?:dimes?|decades?|tenths?)\b"),
    ("12", r"\b(?:dozens?|months?|monthly|years?|yearly|annual\w*|foot|feet|inch(?:es)?)\b"),
    ("16", r"\b(?:ounces?|pounds?|oz|lbs?)\b"),
    ("24", r"\b(?:days?|daily|hours?)\b"),
    ("25", r"\bquarters?\b"),
    ("30", r"\b(?:months?|monthly|half|June|April|September|November)\b"),
    ("36", r"\byards?\b"),
    ("52", r"\b(?:weeks?|weekly|years?|yearly|annual\w*)\b"),
    ("60", r"\b(?:hours?|minutes?|seconds?|hourly|mph)\b"),
    ("100", r"%|\b(?:percent\w*|cents?|dollars?|pennies|meters?|century|centuries)\b|\$"),
    ("365", r"\b(?:years?|yearly|annual\w*|daily|every day)\b"),
    ("1000", r"\b(?:thousands?|kilo\w*|kg|km|grams?|lit(?:er|re)s?|meters?)\b"),
    ("5280", r"\bmiles?\b"),
    ("1/2", r"\b(?:half|halves)\b"),
    ("1/3", r"\bthirds?\b"),
    ("1/4", r"\b(?:quarters?|fourths?)\b"),
    ("3/2", r"\bhalf\b"),
    ("1/10", r"\b(?:dimes?|tenths?)\b"),
    ("1/20", r"\bnickels?\b"),
    ("1/100", r"%|\b(?:percent\w*|cents?|pennies|penny)\b"),
)

# Swapped values must stay possible: no 9-day week, no 30-hour day. (Unit, limit.)
_UNIT_CAPS = (
    ("day", 31), ("day", 7), ("hour", 24), ("week", 52), ("month", 12), ("minute", 60),
    ("second", 60),
)  # fmt: skip


class VariantError(ValueError):
    """The question can't be turned into a variant. `reason` says why."""

    def __init__(self, reason: RejectReason, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason: RejectReason = reason


@dataclass(frozen=True)
class Change:
    """One number replaced in the question. `at` is its offset in the original text."""

    at: int
    old: str
    new: str


@dataclass(frozen=True)
class Mention:
    """A number as it appears in the question."""

    at: int
    text: str
    value: Fraction
    fixed: bool  # never swapped: clock time, fraction, ordinal, 1, ...
    percent: bool = False
    cap: Fraction | None = None


@dataclass(frozen=True)
class _Source:
    """Where a number in a note may have come from."""

    kind: Literal["mention", "result", "constant"]
    index: int = 0  # which mention or note
    # The number is scale * value + offset, so ".2" and "80" can both come from "20%".
    scale: Fraction = Fraction(1)
    offset: Fraction = Fraction(0)


@dataclass(frozen=True)
class _Note:
    tokens: tuple[str | int, ...]  # an int is a position in `numbers`
    numbers: tuple[Fraction, ...]
    result: Fraction


@dataclass(frozen=True)
class Graph:
    """A solution as linked calculations. `swappable` lists the mentions that may change."""

    mentions: tuple[Mention, ...]
    notes: tuple[_Note, ...]
    links: tuple[tuple[_Source, ...], ...]  # one source per number, per note
    swappable: tuple[int, ...]

    def replay(self, values: Sequence[Fraction]) -> list[Fraction]:
        """Every note's result when the question's numbers are `values`."""
        results: list[Fraction] = []
        for note, sources in zip(self.notes, self.links, strict=True):
            numbers = []
            for original, source in zip(note.numbers, sources, strict=True):
                if source.kind == "constant":
                    numbers.append(original)
                    continue
                base = values if source.kind == "mention" else results
                numbers.append(source.scale * base[source.index] + source.offset)
            results.append(_evaluate_note(note.tokens, numbers))
        return results


def _evaluate_note(tokens: Sequence[str | int], numbers: Sequence[Fraction]) -> Fraction:
    # Numbers go in as "(n/d)" so that exact fractions survive the text-based evaluator.
    flat: list[str] = []
    for token in tokens:
        if isinstance(token, str):
            flat.append(token)
            continue
        n = numbers[token]
        sign = ["-"] if n < 0 else []
        flat += ["(", *sign, str(abs(n.numerator)), "/", str(n.denominator), ")"]
    return evaluate(flat, Fraction(1, 100))


# --- reading the question -------------------------------------------------------------


def find_mentions(question: str) -> list[Mention]:
    """The numbers in a question, digits and words, marking those that must not change."""
    clock_spans = [m.span() for m in _CLOCK_RANGE_RE.finditer(question)]
    found: list[Mention] = []
    for m in _MENTION_RE.finditer(question):
        before, after = question[: m.start()], question[m.end() :]
        value = Fraction(_WORD_VALUES[m[0].lower()]) if m["word"] else parse_number(m[0])
        fixed = (
            value <= 1
            or any(start <= m.start() < end for start, end in clock_spans)
            or re.match(r"\s*(?:[ap]\.?m\b|o'?clock)|:\d|\s*/\s*\d|\s+\d+/\d", after, re.I)
            is not None
            or re.search(r"\d\s*/\s*$|\d:$|\d\s*[-\u2013]$|[A-Za-z#]$|\d\.$", before) is not None
        )
        if m["word"]:
            # "twenty-five", "four hundred", "two thirds"
            compound = r"[-\s]+(?:hundred|thousand|million|half|halves|thirds?|fourths?|quarters?|"
            compound += rf"fifths?|sixths?|eighths?|tenths?|{'|'.join(_WORD_VALUES)})\b"
            fixed = fixed or value > 12 or re.match(compound, after, re.I) is not None
            fixed = fixed or re.search(r"(?:ty-|\band a )$", before) is not None
        else:
            # Ordinals and glued units ("1st", "5k"), big-number words, and years.
            glued = re.match(r"[A-Za-z]|\s+(?:hundred|thousand|million)", after) is not None
            year = 1900 <= value <= 2100 and "," not in m[0] and not before.endswith("$")
            fixed = fixed or glued or year
        percent = re.match(r"\s*(?:%|percent)", after) is not None
        cap = Fraction(95) if percent and value < 100 else None
        for unit, limit in _UNIT_CAPS:
            if value <= limit and re.match(rf"[-\s]+{unit}s?\b", after):
                cap = Fraction(limit)
        found.append(Mention(m.start(), m[0], value, fixed, percent, cap))
    return found


def _constants(question: str) -> set[Fraction]:
    return {Fraction(v) for v, cue in _CONSTANTS if re.search(cue, question, re.I)}


def _fraction_values(question: str) -> set[Fraction]:
    """``3/4`` or ``1 1/2`` in the question may show up as 0.75 or 1.5 in a note."""
    values: set[Fraction] = set()
    for m in re.finditer(r"(?:(\d+)\s+)?(\d+)\s*/\s*(\d+)", question):
        if int(m[3]):
            part = Fraction(int(m[2]), int(m[3]))
            values |= {part, part + int(m[1] or 0)}
    return values


# --- reading the solution -------------------------------------------------------------


def _read_notes(solution: str) -> list[_Note]:
    notes: list[_Note] = []
    for m in _NOTE_RE.finditer(solution):
        left, sep, right = m[1].partition("=")
        tokens: list[str | int] = []
        numbers: list[Fraction] = []
        pos = 0
        while pos < len(left.rstrip()):
            t = _NOTE_TOKEN_RE.match(left, pos)
            if t is None:
                raise VariantError("unreadable_note", m[1])
            pos = t.end()
            if t[1][0].isdigit() or t[1][0] == ".":
                tokens.append(len(numbers))
                numbers.append(parse_number(t[1]))
            else:
                tokens.append(t[1])
        try:
            result = parse_number(right.strip())
            computed = _evaluate_note(tokens, numbers)
        except (ValueError, ZeroDivisionError, Unreadable) as exc:
            raise VariantError("unreadable_note", m[1]) from exc
        if not sep or len(numbers) < 2:
            raise VariantError("note_without_operator", m[1])
        if computed != result:
            raise VariantError("note_does_not_add_up", m[1])
        notes.append(_Note(tuple(tokens), tuple(numbers), result))
    if not notes:
        raise VariantError("no_notes")
    return notes


def _sources(
    number: Fraction,
    mentions: Sequence[Mention],
    earlier: Sequence[Fraction],
    constants: set[Fraction],
) -> list[_Source]:
    found = [_Source("constant")] if number in constants else []
    for i, mention in enumerate(mentions):
        if mention.value == number:
            found.append(_Source("mention", i))
        if mention.percent:
            for scale, offset in ((1, 0), (-1, 100), (1, 100)):  # 20%: 20, 80, 120
                for unit in (Fraction(1), Fraction(1, 100)):
                    source = _Source("mention", i, unit * scale, unit * offset)
                    if source.scale * mention.value + source.offset == number and (
                        source != _Source("mention", i)
                    ):
                        found.append(source)
    found += [_Source("result", i) for i, result in enumerate(earlier) if result == number]
    return found


def build_graph(item: Item) -> Graph:
    """Link every number in the solution's notes to its source, or raise VariantError."""
    mentions = find_mentions(item.question)
    notes = _read_notes(item.solution)
    if notes[-1].result != item.reference:
        raise VariantError("answer_not_from_notes")
    constants = _constants(item.question) | _fraction_values(item.question)

    candidates: list[list[list[_Source]]] = []
    for n, note in enumerate(notes):
        earlier = [previous.result for previous in notes[:n]]
        candidates.append([_sources(x, mentions, earlier, constants) for x in note.numbers])
        for number, sources in zip(note.numbers, candidates[-1], strict=True):
            if not sources:
                raise VariantError("unknown_number", str(number))

    # Which mentions each note's result might depend on, through any candidate link.
    depends: list[set[int]] = []
    for note_sources in candidates:
        reach: set[int] = set()
        for source in (s for sources in note_sources for s in sources):
            if source.kind == "mention":
                reach.add(source.index)
            elif source.kind == "result":
                reach |= depends[source.index]
        depends.append(reach)

    frozen = {i for i, mention in enumerate(mentions) if mention.fixed}
    # The same number twice in a question may or may not be the same quantity.
    counts = Counter(mention.value for mention in mentions)
    frozen |= {i for i, mention in enumerate(mentions) if counts[mention.value] > 1}
    # A small number used twice may hide an unstated one: "$2 per mile" and "there and back".
    uses = Counter(
        source.index
        for note_sources in candidates
        for sources in note_sources
        for source in sources
        if source.kind == "mention"
    )
    frozen |= {i for i, n in uses.items() if n > 1 and mentions[i].value <= SMALL}
    for sources in (s for note_sources in candidates for s in note_sources):
        if len(sources) > 1:
            for source in sources:
                if source.kind == "mention":
                    frozen.add(source.index)
                elif source.kind == "result":
                    frozen |= depends[source.index]

    swappable = tuple(sorted(depends[-1] - frozen))
    if not swappable:
        raise VariantError("nothing_to_swap")
    links = tuple(tuple(sources[0] for sources in note_sources) for note_sources in candidates)
    return Graph(tuple(mentions), tuple(notes), links, swappable)


# --- choosing new numbers -------------------------------------------------------------


def _decimals(text: str) -> int:
    return len(text.partition(".")[2])


def _choices(mention: Mention) -> list[Fraction]:
    """Values that could replace a number: as round, as long and about as big."""
    unit = 10 ** _decimals(mention.text)
    whole = int(mention.value * unit)
    step = 1
    if whole >= 10:
        while whole % (step * 10) == 0:
            step *= 10
        step = step // 2 if step > 1 else 5 if whole % 5 == 0 else 1
    top = Fraction(3 * whole, 2)
    if mention.cap is not None:
        top = min(top, mention.cap * unit)
    if mention.text.isalpha():
        top = min(top, Fraction(12))
    low = -(-whole // (2 * step)) * step
    return [
        Fraction(n, unit)
        for n in range(max(low, step), int(top) + 1, step)
        if n != whole and n > unit and len(str(n)) == len(str(whole))
    ]


def _render(value: Fraction, like: str) -> str:
    """Write a value the way the original was written: word, commas, decimals."""
    if like.isalpha():
        word = _VALUE_WORDS[int(value)]
        return word.capitalize() if like[0].isupper() else word
    text = f"{float(value):,.{_decimals(like)}f}"
    return text if "," in like else text.replace(",", "")


def _plausible(old: Sequence[Fraction], new: Sequence[Fraction]) -> bool:
    """Each step stays the same kind of number and about the same size."""
    for before, after in zip(old, new, strict=True):
        if before > 0 and not before / 2 <= after <= before * 2:
            return False
        if before <= 0 and (before < 0) != (after < 0):
            return False
        # Whole numbers stay whole, and 7.5 doesn't become 7.4375.
        if (after * 100).denominator != 1 or (before.denominator == 1 and after.denominator != 1):
            return False
    return True


def _same_order(old: Sequence[Fraction], new: Sequence[Fraction]) -> bool:
    """The question's numbers keep their order, so "from 3 to 8" doesn't run backwards."""
    ranked = [new[i] for i in sorted(range(len(old)), key=lambda i: old[i])]
    ties = Counter(old)
    return ranked == sorted(ranked) and all(
        ties[a] > 1 or n == 1 for a, n in zip(old, (Counter(new)[v] for v in new), strict=True)
    )


@dataclass(frozen=True)
class Variant:
    """A question with new numbers and the answer that goes with them."""

    index: int
    changes: tuple[Change, ...]
    reference: Fraction


def apply_changes(question: str, changes: Sequence[Change]) -> str:
    for change in sorted(changes, key=lambda c: c.at, reverse=True):
        end = change.at + len(change.old)
        if question[change.at : end] != change.old:
            raise ValueError(f"expected {change.old!r} at offset {change.at}")
        question = question[: change.at] + change.new + question[end:]
    return question


def swap_numbers(item: Item, seed: int) -> Variant:
    """Give a question new numbers, or raise VariantError if it can't be done safely.

    The random draw depends only on the seed and the item, so leaving one question out
    doesn't change the others.
    """
    graph = build_graph(item)
    original = [mention.value for mention in graph.mentions]
    old_results = [note.result for note in graph.notes]
    choices = [_choices(graph.mentions[i]) for i in graph.swappable]
    active = [(i, c) for i, c in zip(graph.swappable, choices, strict=True) if c]
    rng = random.Random(f"{seed}:{item.index}")
    for values in _draws(original, active, rng):
        if not _same_order(original, values):  # much cheaper than a replay, so it goes first
            continue
        try:
            results = graph.replay(values)
        except Unreadable:  # division by zero
            continue
        if results[-1] != item.reference and _plausible(old_results, results):
            changes = tuple(
                Change(graph.mentions[i].at, graph.mentions[i].text,
                       _render(values[i], graph.mentions[i].text))
                for i, _ in active
            )  # fmt: skip
            return Variant(item.index, changes, results[-1])
    raise VariantError("no_valid_numbers")


def _draws(
    original: Sequence[Fraction],
    active: Sequence[tuple[int, list[Fraction]]],
    rng: random.Random,
) -> Iterator[list[Fraction]]:
    if not active:
        return
    options = [choices for _, choices in active]
    combinations = math.prod(len(choices) for choices in options)
    # Each combination comes up at most once, so a question with no valid swap ends early.
    for pick in rng.sample(range(combinations), min(combinations, MAX_ATTEMPTS)):
        values = list(original)
        for (i, _), choices in zip(active, options, strict=True):
            pick, position = divmod(pick, len(choices))
            values[i] = choices[position]
        yield values


# --- irrelevant sentences -------------------------------------------------------------

_SENTENCE_END_RE = re.compile(
    r"(?<!\bDr)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bvs)[.!?][\"'\u201d\u2019)]*\s+(?=\S)"
)


@dataclass(frozen=True)
class Distractor:
    """A sentence to add. It goes before the last sentence unless `before` says otherwise."""

    sentence: str
    before: str | None = None  # the text it has to come before


def add_sentence(item: Item, distractor: Distractor) -> Variant:
    """Put an irrelevant sentence into a question, or raise ValueError if its form is wrong."""
    sentence = distractor.sentence
    if sentence != sentence.strip() or not sentence.endswith("."):
        raise ValueError(f"item {item.index}: not a clean sentence: {sentence!r}")
    if _SENTENCE_END_RE.search(sentence):
        raise ValueError(f"item {item.index}: more than one sentence: {sentence!r}")
    numbers = [m.value for m in find_mentions(sentence)]
    if len(numbers) != 1:
        raise ValueError(f"item {item.index}: needs exactly one number: {sentence!r}")
    # If the number were already in the problem, using it wouldn't show the model was misled.
    working = [parse_number(m[0]) for m in re.finditer(_DIGITS, item.solution)]
    taken = {m.value for m in find_mentions(item.question)} | set(working) | {item.reference}
    if numbers[0] in taken:
        raise ValueError(f"item {item.index}: {numbers[0]} is already in the problem")

    question = item.question
    if distractor.before is not None:
        if question.count(distractor.before) != 1:
            raise ValueError(f"item {item.index}: {distractor.before!r} is not there exactly once")
        at = question.index(distractor.before)
    else:
        ends = [m.end() for m in _SENTENCE_END_RE.finditer(question)]
        at = ends[-1] if ends else len(question) - len(question.lstrip())
    return Variant(item.index, (Change(at, "", sentence + " "),), item.reference)


def add_sentences(
    dataset: Dataset, evalset: EvalSet, distractors: Mapping[int, Distractor]
) -> VariantSet:
    """Add one irrelevant sentence to every question of `evalset`."""
    different = sorted(set(distractors) ^ set(evalset.indices))
    if different:
        raise DatasetError(f"sentences and {evalset.name} don't cover the same items: {different}")
    try:
        variants = [add_sentence(i, distractors[i.index]) for i in select(dataset, evalset)]
    except ValueError as exc:
        raise DatasetError(str(exc)) from exc
    return VariantSet(
        f"{evalset.name}_{IRRELEVANT_SENTENCE}",
        IRRELEVANT_SENTENCE,
        evalset.name,
        dataset.sha256,
        None,
        tuple(variants),
        {},
        {},
    )


def load_distractors(path: Path) -> dict[int, Distractor]:
    """Read ``{"12": "A sentence."}``; a value can also be ``{"sentence": ..., "before": ...}``."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {
            int(i): Distractor(v) if isinstance(v, str) else Distractor(v["sentence"], v["before"])
            for i, v in raw.items()
        }
    except (OSError, ValueError, AttributeError, KeyError, TypeError) as exc:
        raise DatasetError(f"{path}: expected a JSON object of item index to sentence") from exc


# --- variant sets ---------------------------------------------------------------------


@dataclass(frozen=True)
class VariantSet:
    """Rewritten questions from one evaluation set, at most one per original.

    Only the changes are stored, not the questions. They are applied to the hash-checked
    dataset file when the set is used.
    """

    name: str
    kind: str
    base_evalset: str
    dataset_sha256: str
    seed: int | None  # None if nothing was drawn at random
    variants: tuple[Variant, ...]
    excluded: Mapping[int, str]  # index -> why it was left out after reading it
    rejected: Mapping[str, int]  # reason -> how many questions couldn't be rewritten

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "variant": self.kind,
            "base_evalset": self.base_evalset,
            "dataset_sha256": self.dataset_sha256,
            "seed": self.seed,
            "size": len(self.variants),
            "rejected": dict(sorted(self.rejected.items())),
            "excluded": {str(i): why for i, why in sorted(self.excluded.items())},
            "items": [
                {
                    "index": v.index,
                    "reference": str(v.reference),
                    "changes": [[c.at, c.old, c.new] for c in v.changes],
                }
                for v in self.variants
            ],
        }


def make_number_swaps(
    dataset: Dataset, evalset: EvalSet, seed: int, excluded: Mapping[int, str] | None = None
) -> VariantSet:
    """Swap the numbers in every question of `evalset` that allows it."""
    excluded = excluded or {}
    unknown = sorted(set(excluded) - set(evalset.indices))
    if unknown:
        raise DatasetError(f"excluded items are not in {evalset.name}: {unknown}")
    variants: list[Variant] = []
    rejected: Counter[str] = Counter()
    for item in select(dataset, evalset):
        if item.index in excluded:
            continue
        try:
            variants.append(swap_numbers(item, seed))
        except VariantError as exc:
            rejected[exc.reason] += 1
    return VariantSet(
        f"{evalset.name}_{NUMBER_SWAP}",
        NUMBER_SWAP,
        evalset.name,
        dataset.sha256,
        seed,
        tuple(variants),
        dict(excluded),
        dict(rejected),
    )


def save_variant_set(variant_set: VariantSet, path: Path) -> None:
    # One line per question keeps the file readable and its diffs small.
    raw = variant_set.to_json()
    items = ",\n".join("  " + json.dumps(i, ensure_ascii=False) for i in raw.pop("items"))
    head = json.dumps(raw, indent=1, ensure_ascii=False).removesuffix("\n}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'{head},\n "items": [\n{items}\n ]\n}}\n', encoding="utf-8", newline="\n")


def load_exclusions(path: Path) -> dict[int, str]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {int(index): str(reason) for index, reason in raw.items()}
    except (OSError, ValueError, AttributeError) as exc:
        raise DatasetError(f"{path}: expected a JSON object of item index to reason") from exc


def is_variant_file(path: Path) -> bool:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(raw, dict) and "variant" in raw


def load_variant_set(path: Path) -> VariantSet:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        variants = tuple(
            Variant(
                int(row["index"]),
                tuple(Change(int(at), str(old), str(new)) for at, old, new in row["changes"]),
                Fraction(row["reference"]),
            )
            for row in raw["items"]
        )
        loaded = VariantSet(
            raw["name"],
            raw["variant"],
            raw["base_evalset"],
            raw["dataset_sha256"],
            None if raw["seed"] is None else int(raw["seed"]),
            variants,
            {int(i): why for i, why in raw["excluded"].items()},
            raw["rejected"],
        )
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
        raise DatasetError(f"{path}: not a valid variant set") from exc
    if len({v.index for v in variants}) != len(variants):
        raise DatasetError(f"{path}: more than one variant of the same question")
    return loaded


def select_variants(dataset: Dataset, variant_set: VariantSet) -> list[Item]:
    """The rewritten questions as items, ready to run."""
    indices = tuple(v.index for v in variant_set.variants)
    originals = select(
        dataset,
        EvalSet(variant_set.name, variant_set.dataset_sha256, variant_set.seed or 0, indices),
    )
    items: list[Item] = []
    for item, variant in zip(originals, variant_set.variants, strict=True):
        try:
            question = apply_changes(item.question, variant.changes)
        except ValueError as exc:
            raise DatasetError(f"{variant_set.name}, item {item.index}: {exc}") from exc
        # The original working no longer applies, so only the new answer is kept.
        solution = f"#### {variant.reference}"
        items.append(Item(item.index, question, solution, variant.reference, variant_set.kind))
    return items
