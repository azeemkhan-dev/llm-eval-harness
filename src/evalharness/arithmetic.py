"""Recompute the equations in a model's working, without calling a model.

Each ``a op b = c`` the checker can read is worked out again with exact fractions. If one
is wrong, the response has an arithmetic error. If they all hold but the final answer is
wrong, the mistake is in the reasoning. The judge's error labels are checked against this.

Free text is messy, so the checker only calls an equation wrong when it can read it
clearly. Algebra, mixed units (``3 hours - 30 minutes = 2.5 hours``) and words that hide a
number (``3 dozen``) are skipped unless they happen to work out, so some errors are missed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from typing import Literal

from evalharness.extraction import normalize, parse_number

ErrorType = Literal["logic", "arithmetic"]

_FRAC_RE = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
_TIMES_X_RE = re.compile(r"(?:(?<=[\d)%])|(?<=\s))\s*[xX]\s*(?=[\d(.])")
_WORD_HYPHEN_RE = re.compile(r"(?<=\w)-(?=[A-Za-z])")  # "40-yard", "part-time"
_PART_OF_RE = re.compile(r"(%|\d\s*/\s*\d+)\s*of\b(?:\s+the\b)?")
_IMPLIED_TIMES_RE = re.compile(r"(?<=\d)(?=\()|(?<=\))(?=[\d(])")
_PER_UNIT_RE = re.compile(r"/\s*[A-Za-z]+")
# Commas and full stops inside numbers are not followed by a space, so they survive this.
_CLAUSE_RE = re.compile(
    r"[,;:](?=\s|$)|[.?!](?=\s|$)|\b(?:so|and|then|which)\b|[\u2192\u21d2\u2248]"
)
_TOKEN_RE = re.compile(
    r"\s*(?:(?P<num>(?:\d{1,3}(?:,\d{3})+(?!\d)|\d+)(?:\.\d+)?|\.\d+)|(?P<op>[-+*/()%])"
    r"|(?P<word>[A-Za-z][A-Za-z'\u2019]*)|(?P<other>\S))"
)


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


_NUMBER_WORDS = _words(
    "dozen dozens hundred hundreds thousand thousands million millions billion half halves "
    "third thirds quarter quarters twice double triple pair pairs percent squared cubed "
    "one two three four five six seven eight nine ten"
)
# Units that convert into each other. Two different ones in an equation may hide a
# conversion, so a mismatch there proves nothing. "30 hamsters + 15 pigs" is safe.
_MEASURES = _words(
    "second sec minute min hour hr day week month year inch inche feet foot ft yard meter "
    "metre cm centimeter mm km kilometer mile ounce oz pound lb gram g kg kilogram ton cup "
    "pint quart gallon ml liter litre l cent penny pennie dime nickel dollar"
)


@dataclass(frozen=True)
class Equation:
    """One equation the checker could read. `expected` is the recomputed left side."""

    text: str
    expected: Fraction
    stated: Fraction
    correct: bool


@dataclass(frozen=True)
class _Side:
    value: Fraction
    literal_percent: Fraction  # the same expression with "20%" read as 20
    has_operator: bool
    decimals: int | None  # digits after the point if this side is one plain number
    measures: frozenset[str]
    clear: bool  # nothing was left over and nothing ambiguous was dropped


class Unreadable(Exception):
    """The tokens are not a complete arithmetic expression."""


def evaluate(tokens: list[str], percent: Fraction) -> Fraction:
    """Evaluate a full token list, or raise Unreadable."""
    pos = 0

    def peek() -> str | None:
        return tokens[pos] if pos < len(tokens) else None

    def atom() -> Fraction:
        nonlocal pos
        token = peek()
        if token is None:
            raise Unreadable
        pos += 1
        if token == "-":
            return -atom()
        if token == "(":
            value = total()
            if peek() != ")":
                raise Unreadable
            pos += 1
        elif token[0].isdigit() or token[0] == ".":
            value = parse_number(token)
        else:
            raise Unreadable
        if peek() == "%":
            pos += 1
            value *= percent
        return value

    def product() -> Fraction:
        nonlocal pos
        value = atom()
        while (op := peek()) in ("*", "/"):
            pos += 1
            right = atom()
            if op == "/" and right == 0:
                raise Unreadable
            value = value * right if op == "*" else value / right
        return value

    def total() -> Fraction:
        nonlocal pos
        value = product()
        while (op := peek()) in ("+", "-"):
            pos += 1
            right = product()
            value = value + right if op == "+" else value - right
        return value

    result = total()
    if pos != len(tokens):
        raise Unreadable
    return result


def _is_variable(word: str) -> bool:
    return len(word) == 1 and word != "a"


def _read_side(segment: str, *, left: bool) -> _Side | None:
    """Read the expression next to the equals sign, ignoring unit words.

    The left side is read back from the ``=`` and the right side forward from it, taking
    the longest stretch that is a valid expression.
    """
    tokens: list[str] = []
    words_before: list[list[str]] = [[]]  # words_before[i] sit just before tokens[i]
    for m in _TOKEN_RE.finditer(segment):
        if m.lastgroup == "word":
            words_before[-1].append(m.group("word").lower())
        elif m.lastgroup == "other":
            return None
        else:
            tokens.append(m.group(m.lastgroup or 0))
            words_before.append([])
    if any(_is_variable(w) for words in words_before for w in words):
        return None

    size = len(tokens)
    spans = [(i, size) for i in range(size)] if left else [(0, j) for j in range(size, 0, -1)]
    for start, end in spans:
        part = tokens[start:end]
        try:
            value = evaluate(part, Fraction(1, 100))
            literal = evaluate(part, Fraction(1))
        except Unreadable:
            continue
        # Only words touching the expression can change its value; the rest is prose.
        inner = [w for group in words_before[start + 1 : end] for w in group]
        nearby = [*words_before[start][-1:], *inner, *words_before[end][:1]]
        clear = not any(w in _NUMBER_WORDS for w in nearby)
        # An operator followed by several words, or a long gap before the "=", is a sentence
        # that happens to contain numbers.
        gaps = zip(part, words_before[start + 1 : end], strict=False)
        clear = clear and not any(t in ("+", "-", "*", "/") and len(g) > 1 for t, g in gaps)
        if left:
            clear = clear and len(words_before[end]) <= 3
        if left and start > 0:
            # "18 (9 * 2" and "9 eggs at 3 * 2" are fine. In "2 (4 + 9" or "1 1/2" the
            # number before belongs to the expression, so it was misread.
            before = tokens[start - 1]
            separated = before not in ("+", "-", "*", "/", "%") and bool(words_before[start])
            clear = clear and (before == "(" or separated)
        if not left and end < size:
            clear = clear and (tokens[end] == ")" or bool(words_before[end]))
        plain = len(part) == 1
        return _Side(
            value=value,
            literal_percent=literal,
            has_operator=any(t in "+*/" for t in part) or "-" in part[1:],
            decimals=len(part[0].partition(".")[2]) if plain else None,
            measures=frozenset(u for w in nearby if (u := w.rstrip("s")) in _MEASURES),
            clear=clear,
        )
    return None


def _matches(expected: Fraction, stated: Fraction, decimals: int | None) -> bool:
    """Equal, allowing the stated number to be rounded either way at its last digit."""
    if expected == stated:
        return True
    if decimals is None:
        return False
    unit = Fraction(1, 10**decimals)
    needs_rounding = (expected / unit).denominator != 1
    return needs_rounding and abs(expected - stated) < unit


def _prepare(line: str) -> str:
    line = _LIST_MARKER_RE.sub("", line)
    while _FRAC_RE.search(line):
        line = _FRAC_RE.sub(r"((\1)/(\2))", line)
    line = re.sub(r"\\(?:times|cdot)(?![A-Za-z])|[\u00d7\u00b7]", "*", line)
    line = re.sub(r"\\div(?![A-Za-z])|\u00f7", "/", line)
    line = re.sub(r"\\approx(?![A-Za-z])", "\u2248", line)
    line = line.replace("\\%", "%")
    line = re.sub(r"\\[()\[\],;! ]|\\quad", " ", line)
    line = re.sub(r"[\u20ac\u00a3\u20b9`]", "", line)
    line = _WORD_HYPHEN_RE.sub(" ", line)
    line = _TIMES_X_RE.sub("*", line)
    line = _IMPLIED_TIMES_RE.sub("*", line)
    line = _PART_OF_RE.sub(r"(\1) * ", line) if "%" not in line else line.replace("% of", "% *")
    return _PER_UNIT_RE.sub("", line)


def check_equations(text: str) -> list[Equation]:
    """Every equation in `text` that can be read clearly, recomputed."""
    found: list[Equation] = []
    for raw_line in normalize(text).splitlines():
        for clause in _CLAUSE_RE.split(_prepare(raw_line)):
            parts = clause.split("=")
            for left_text, right_text in pairwise(parts):
                left = _read_side(left_text, left=True)
                right = _read_side(right_text, left=False)
                if left is None or right is None or not (left.has_operator or right.has_operator):
                    continue
                decimals = right.decimals
                correct = any(
                    _matches(a, b, decimals)
                    for a in (left.value, left.literal_percent)
                    for b in (right.value, right.literal_percent)
                )
                readable = left.clear and right.clear and left.has_operator
                one_measure = len(left.measures | right.measures) <= 1
                if not correct and not (readable and one_measure):
                    continue  # can't tell a wrong sum from one that was misread
                label = f"{left_text.strip()} = {right_text.strip()}"
                found.append(Equation(label, left.value, right.value, correct))
    return found


def classify_error(text: str) -> ErrorType | None:
    """The error type of a response already known to be wrong.

    Returns None if there is no equation to check, as with a bare answer.
    """
    equations = check_equations(text)
    if not equations:
        return None
    return "logic" if all(e.correct for e in equations) else "arithmetic"
