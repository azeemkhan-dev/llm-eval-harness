"""Number swaps: linking a solution to its question, choosing numbers, saving and running.

Most items are short made-up ones, each written to trigger a single rule.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

from evalharness.cli import main
from evalharness.dataset import (
    DatasetError,
    Item,
    load_gsm8k,
    make_evalset,
    parse_reference,
    save_evalset,
)
from evalharness.variants import (
    Change,
    Distractor,
    VariantError,
    add_sentence,
    add_sentences,
    apply_changes,
    build_graph,
    find_mentions,
    load_distractors,
    load_exclusions,
    load_variant_set,
    make_number_swaps,
    save_variant_set,
    select_variants,
    swap_numbers,
)

SAMPLE = Path(__file__).parent / "fixtures" / "gsm8k_sample.jsonl"
EVALSETS = Path(__file__).parent.parent / "evalsets"


def item(question: str, solution: str, index: int = 0) -> Item:
    return Item(index, question, solution, parse_reference(solution))


def swappable(question: str, solution: str) -> list[str]:
    graph = build_graph(item(question, solution))
    return [graph.mentions[i].text for i in graph.swappable]


# --- reading the question -------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "free"),
    [
        ("She has 16 eggs and eats three.", ["16", "three"]),
        ("It costs $1,250 or $2.50.", ["1,250", "2.50"]),
        ("A 60-mile trip at 30% off", ["60", "30"]),
        ("Works from 1 to 4 PM, then until 6:30 pm, for 8 hours", ["8"]),
        ("She ate 3/4 of 20 pies and 2 1/2 cakes", ["20"]),
        ("On her 30th birthday in 2007", []),
        ("Only one of them, or 1 of them", []),
        ("twenty-five people, four hundred bees, two thirds", []),
        ("someone often weighs a tent", []),
    ],
)
def test_numbers_that_may_change(question: str, free: list[str]) -> None:
    assert [m.text for m in find_mentions(question) if not m.fixed] == free


# --- linking --------------------------------------------------------------------------


def test_links_numbers_to_the_question_and_to_earlier_results() -> None:
    first = load_gsm8k(SAMPLE).items[0]  # 16 eggs, eats three, bakes with four, $2 each
    graph = build_graph(first)
    assert [graph.mentions[i].text for i in graph.swappable] == ["16", "three", "four", "2"]
    values = [Fraction(v) for v in (20, 5, 6, 3)]
    assert graph.replay(values) == [9, 27]


def test_percentages_link_through_their_decimal_and_what_is_left() -> None:
    question = "A $50 coat is 20% off. What does it cost?"
    assert swappable(question, "50*.8=<<50*.8=40>>40\n#### 40") == ["50", "20"]
    graph = build_graph(item(question, "50*.8=<<50*.8=40>>40\n#### 40"))
    assert graph.replay([Fraction(50), Fraction(30)]) == [35]


@pytest.mark.parametrize(
    ("question", "solution", "reason"),
    [
        ("Has 5 and 6.", "It is 11.\n#### 11", "no_notes"),
        ("Has 5 and 6.", "<<5+x=11>>\n#### 11", "unreadable_note"),
        ("Has 5 and 6.", "<<5/0=11>>\n#### 11", "unreadable_note"),
        ("Has 5 and 6.", "<<11=11>>\n#### 11", "note_without_operator"),
        ("Has 5 and 6.", "<<5+6=12>>\n#### 12", "note_does_not_add_up"),
        ("Runs 60 and is 3 faster.", "60-3=57. <<60+57=117>>\n#### 117", "unknown_number"),
        ("Has 5 and 6.", "<<5+6=11>>, so 12.\n#### 12", "answer_not_from_notes"),
        ("Has 1 and 1/2.", "<<1+1=2>>\n#### 2", "nothing_to_swap"),
    ],
)
def test_rejects_what_it_cannot_link(question: str, solution: str, reason: str) -> None:
    with pytest.raises(VariantError) as caught:
        build_graph(item(question, solution))
    assert caught.value.reason == reason


def test_constants_need_a_cue_in_the_question() -> None:
    solution = "<<9*7=63>>\n#### 63"
    assert swappable("Eats 9 a day. How many in a week?", solution) == ["9"]
    with pytest.raises(VariantError, match="unknown_number: 7"):
        build_graph(item("Eats 9 per box. How many?", solution))


def test_ambiguous_numbers_keep_their_value() -> None:
    # The 7 may be the question's 7 or the days of the week.
    assert swappable(
        "Eats 7 apples a day for a week, plus 20.", "<<7*7=49>> <<49+20=69>>\n#### 69"
    ) == ["20"]
    # Two different 15s: no way to tell which one the solution means.
    assert swappable("Has 15 red, 15 blue and 9 green.", "<<15+9=24>>\n#### 24") == ["9"]
    # 8 is both the question's number and the first result.
    solution = "<<5+3=8>> <<8*20=160>>\n#### 160"
    assert swappable("Has 5 and 3, then 8, at 20 each.", solution) == ["20"]


def test_a_small_number_used_twice_keeps_its_value() -> None:
    # The first 2 is the trip there and back, not the price.
    solution = "<<30*2=60>> <<60*2=120>>\n#### 120"
    assert swappable("Drives 30 miles there and back at $2 a mile.", solution) == ["30"]
    # A big number used twice really is the same quantity.
    solution = "<<500-60=440>> <<500+440=940>>\n#### 940"
    assert swappable("Spent $500 in May and $60 less in June.", solution) == ["500", "60"]


def test_parents_count_as_an_unstated_two() -> None:
    solution = "<<12*2=24>> <<24+9=33>>\n#### 33"
    question = "Her parents pay 12 each, plus 9 for 2 drinks."
    assert swappable(question, solution) == ["12", "9"]


# --- new numbers ----------------------------------------------------------------------


def test_swap_changes_every_free_number_and_the_answer() -> None:
    first = load_gsm8k(SAMPLE).items[0]
    for seed in range(20):
        variant = swap_numbers(first, seed)
        eggs, eaten, baked, price = (
            m.value for m in find_mentions(apply_changes(first.question, variant.changes))
        )
        assert variant.reference == (eggs - eaten - baked) * price != 18
        assert all(c.old != c.new for c in variant.changes) and len(variant.changes) == 4
        assert [c.new.isalpha() for c in variant.changes] == [False, True, True, False]
        assert 8 <= eggs <= 24 and eaten < baked


def test_swap_depends_only_on_the_seed_and_the_item() -> None:
    first = load_gsm8k(SAMPLE).items[0]
    assert swap_numbers(first, 1) == swap_numbers(first, 1)
    assert len({swap_numbers(first, seed) for seed in range(10)}) > 1


def test_whole_answers_stay_whole_and_limits_hold() -> None:
    split = item("6 friends share 48 sweets.", "<<48/6=8>>\n#### 8")
    week = item("Works 5 days, 9 hours each.", "<<5*9=45>>\n#### 45")
    for seed in range(20):
        assert swap_numbers(split, seed).reference.denominator == 1
        assert int(swap_numbers(week, seed).changes[0].new) <= 7


def test_numbers_keep_their_format() -> None:
    priced = item("Pays $1,500 and $2.50.", "<<1500+2.50=1502.50>>\n#### 1502.50")
    new = [c.new for c in swap_numbers(priced, 0).changes]
    assert new[0][1] == "," and len(new[0]) == 5
    assert new[1][1] == "." and len(new[1]) == 4


def test_no_valid_numbers() -> None:
    with pytest.raises(VariantError, match="no_valid_numbers"):
        # 2 can only become 3, which doesn't divide 100 (fixed by appearing twice).
        swap_numbers(item("100 plus 100, over 2.", "<<100/2=50>>\n#### 50"), 0)


def test_apply_changes_by_position() -> None:
    changes = [Change(0, "5", "12"), Change(8, "5", "7")]
    assert apply_changes("5 and a 5", changes) == "12 and a 7"
    with pytest.raises(ValueError, match="offset 0"):
        apply_changes("6 and a 5", changes)


# --- irrelevant sentences -------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "before", "expected"),
    [
        ("Has 5. Buys 6. How many?", None, "Has 5. Buys 6. It is 40 cm long. How many?"),
        ("Has 5 and 6, how many?", None, "It is 40 cm long. Has 5 and 6, how many?"),
        ("Has 5. How many vs. the 6?", None, "Has 5. It is 40 cm long. How many vs. the 6?"),
        ("Dr. Lee has 5 and 6?", None, "It is 40 cm long. Dr. Lee has 5 and 6?"),
        ('"5!" "Or 6?"  Which?', None, '"5!" "Or 6?"  It is 40 cm long. Which?'),
        ("Has 5. If 6 go. How many?", "If 6", "Has 5. It is 40 cm long. If 6 go. How many?"),
    ],
)
def test_sentence_goes_before_the_question(
    question: str, before: str | None, expected: str
) -> None:
    source = item(question, "<<5+6=11>>\n#### 11")
    variant = add_sentence(source, Distractor("It is 40 cm long.", before))
    assert apply_changes(question, variant.changes) == expected
    assert variant.reference == 11


@pytest.mark.parametrize(
    ("sentence", "message"),
    [
        ("It is 40 cm long", "not a clean sentence"),
        ("It is 40 cm long. It is red.", "more than one sentence"),
        ("It is red.", "exactly one number"),
        ("It is 40 by 30 cm.", "exactly one number"),
        ("It is 5 cm long.", "already in the problem"),  # in the question
        ("It is 11 cm long.", "already in the problem"),  # the answer
        ("It is 33 cm long.", "already in the problem"),  # only in the working
    ],
)
def test_sentence_rules(sentence: str, message: str) -> None:
    source = item("Has 5 and 6. How many?", "<<5+6=11>>, not 33.\n#### 11")
    with pytest.raises(ValueError, match=message):
        add_sentence(source, Distractor(sentence))


def test_sentences_must_cover_the_evaluation_set(tmp_path: Path) -> None:
    dataset = load_gsm8k(SAMPLE)
    evalset = make_evalset(dataset, 2, seed=1)
    first, second = evalset.indices
    with pytest.raises(DatasetError, match="same items"):
        add_sentences(dataset, evalset, {first: Distractor("It is 77 cm long.")})
    with pytest.raises(DatasetError, match="clean sentence"):
        add_sentences(dataset, evalset, dict.fromkeys((first, second), Distractor("77")))
    path = tmp_path / "sentences.json"
    path.write_text('{"1": {"sentence": "No place given."}}', encoding="utf-8")
    with pytest.raises(DatasetError, match="item index to sentence"):
        load_distractors(path)


def test_committed_sentences_only_add_one_sentence() -> None:
    name = "gsm8k_test_200_seed2026"
    variants = load_variant_set(EVALSETS / f"{name}_irrelevant_sentence.json")
    base = json.loads((EVALSETS / f"{name}.json").read_text(encoding="utf-8"))
    sentences = load_distractors(EVALSETS / f"{name}_added_sentences.json")
    assert [v.index for v in variants.variants] == base["indices"]
    assert variants.dataset_sha256 == base["dataset_sha256"] and variants.seed is None
    for variant in variants.variants:
        (change,) = variant.changes
        assert (change.old, change.new) == ("", sentences[variant.index].sentence + " ")


# --- variant sets ---------------------------------------------------------------------


def test_variant_set_round_trip(tmp_path: Path) -> None:
    dataset = load_gsm8k(SAMPLE)
    evalset = make_evalset(dataset, 5, seed=1)
    made = make_number_swaps(dataset, evalset, seed=3, excluded={1: "reads badly"})
    assert len(made.variants) + sum(made.rejected.values()) + len(made.excluded) == 5
    path = tmp_path / "swap.json"
    save_variant_set(made, path)
    assert load_variant_set(path) == made

    items = select_variants(dataset, made)
    assert items[0].id == "gsm8k-test-0000-number_swap"
    assert items[0].question != dataset.items[0].question
    assert items[0].reference == made.variants[0].reference
    assert 1 not in [i.index for i in items]


def test_variant_set_errors(tmp_path: Path) -> None:
    dataset = load_gsm8k(SAMPLE)
    evalset = make_evalset(dataset, 5, seed=1)
    with pytest.raises(DatasetError, match="not in"):
        make_number_swaps(dataset, evalset, 3, excluded={99: "?"})
    path = tmp_path / "swap.json"
    save_variant_set(make_number_swaps(dataset, evalset, 3), path)
    raw = json.loads(path.read_text(encoding="utf-8"))

    path.write_text(json.dumps({**raw, "items": raw["items"][:1] * 2}), encoding="utf-8")
    with pytest.raises(DatasetError, match="more than one"):
        load_variant_set(path)
    raw["items"][0]["changes"][0][1] = "999"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(DatasetError, match="expected '999'"):
        select_variants(dataset, load_variant_set(path))
    path.write_text('{"variant": "number_swap"}', encoding="utf-8")
    with pytest.raises(DatasetError, match="not a valid variant set"):
        load_variant_set(path)
    path.write_text("[1]", encoding="utf-8")
    with pytest.raises(DatasetError, match="item index to reason"):
        load_exclusions(path)


def test_committed_variant_set() -> None:
    name = "gsm8k_test_200_seed2026"
    variants = load_variant_set(EVALSETS / f"{name}_number_swap.json")
    base = json.loads((EVALSETS / f"{name}.json").read_text(encoding="utf-8"))
    excluded = load_exclusions(EVALSETS / f"{name}_number_swap_excluded.json")
    indices = {v.index for v in variants.variants}
    assert variants.dataset_sha256 == base["dataset_sha256"] and variants.base_evalset == name
    assert indices <= set(base["indices"]) and not indices & set(excluded)
    assert variants.excluded == excluded
    total = len(indices) + len(excluded) + sum(variants.rejected.values())
    assert (len(indices), total) == (105, 200)


# --- commands -------------------------------------------------------------------------


def test_cli_distract(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    evalset = tmp_path / "set.json"
    save_evalset(make_evalset(load_gsm8k(SAMPLE), 5, seed=1), evalset)
    sentences = tmp_path / "sentences.json"
    sentences.write_text(json.dumps({str(i): "The road is 77 km long." for i in range(5)}))
    out = tmp_path / "distract.json"
    args = ["distract", "--evalset", str(evalset), "--sentences", str(sentences), "--show"]
    assert main([*args, "--out", str(out), "--data", str(SAMPLE)]) == 0
    assert "5 questions with an irrelevant sentence" in capsys.readouterr().out
    dataset = load_gsm8k(SAMPLE)
    for changed, original in zip(
        select_variants(dataset, load_variant_set(out)), dataset.items, strict=True
    ):
        assert changed.question.replace("The road is 77 km long. ", "") == original.question
        assert changed.reference == original.reference
        assert changed.id.endswith("-irrelevant_sentence")


def test_cli_swap_run_and_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    evalset = tmp_path / "set.json"
    save_evalset(make_evalset(load_gsm8k(SAMPLE), 5, seed=1), evalset)
    swapped = tmp_path / "swap.json"
    data = ["--data", str(SAMPLE)]
    args = ["swap", "--evalset", str(evalset), "--seed", "3", "--out", str(swapped), "--show"]
    assert main([*args, *data]) == 0
    out = capsys.readouterr().out
    assert "gsm8k-test-0000-number_swap" in out and "questions with new numbers" in out

    for path, name in ((evalset, "a"), (swapped, "b")):
        run = ["run", "--evalset", str(path), "--condition", "direct", "--provider", "fake"]
        run += ["--cache", str(tmp_path / "cache.jsonl"), "--out", str(tmp_path / name)]
        assert main([*run, *data]) == 0
    meta = json.loads((tmp_path / "b" / "meta.json").read_text(encoding="utf-8"))
    assert meta["variant"] == "number_swap" and meta["evalset"] != meta["base_evalset"]
    capsys.readouterr()

    assert main(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    out = capsys.readouterr().out
    assert "direct (original) vs direct (number_swap)" in out
    assert "only in one of the two sets" in out
