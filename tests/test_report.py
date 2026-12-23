"""Report, compare and CI gate tests, built on small hand-made run folders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evalharness.cli import EXIT_GATE, main
from evalharness.report import (
    Document,
    ReportError,
    Section,
    Table,
    check_gate,
    compare_runs,
    comparison_document,
    load_run,
    run_document,
    summarize,
    to_html,
    to_markdown,
)

META: dict[str, Any] = {
    "evalset": "toy",
    "dataset_sha256": "abc",
    "prompts_version": "1",
    "model": "fake",
    "config": {"thinking_level": "minimal", "max_output_tokens": 256},
}


def record(i: int, outcome: str, **extra: Any) -> dict[str, Any]:
    """One results.jsonl line. outcome: correct, wrong, no_answer, truncated, error, skipped."""
    base: dict[str, Any] = {"id": f"q{i:03d}", "index": i, "reference": str(i)}
    if outcome in ("error", "skipped"):
        return {**base, "status": outcome, **extra}
    return {
        **base,
        "status": "ok",
        "correct": outcome == "correct",
        "reason": outcome,
        "method": "answer_line",
        "extracted": str(i if outcome == "correct" else i + 1),
        "output_tokens": 10,
        "thinking_tokens": 0,
        "latency_s": 0.5,
        **extra,
    }


def write_run(path: Path, condition: str, outcomes: list[str], **meta: Any) -> Path:
    path.mkdir(parents=True)
    (path / "meta.json").write_text(json.dumps({**META, "condition": condition, **meta}))
    lines = [json.dumps(record(i, o)) for i, o in enumerate(outcomes)]
    (path / "results.jsonl").write_text("\n".join(lines) + "\n")
    return path


# --- one run ------------------------------------------------------------------------


def test_summarize_counts_only_answered_items(tmp_path: Path) -> None:
    run = load_run(
        write_run(tmp_path / "r", "direct", ["correct", "correct", "wrong", "error", "skipped"])
    )
    stats = summarize(run)
    assert (stats.items, stats.ok, stats.errors, stats.skipped) == (5, 3, 1, 1)
    assert stats.correct == 2 and stats.accuracy == pytest.approx(2 / 3)
    assert not stats.complete
    assert stats.reasons["wrong"] == 1 and stats.methods["answer_line"] == 3
    assert stats.mean_output_tokens == 10 and stats.mean_latency_s == 0.5
    assert stats.wilson is not None and stats.wilson.low < 2 / 3 < stats.wilson.high


def test_summarize_with_no_answers(tmp_path: Path) -> None:
    stats = summarize(load_run(write_run(tmp_path / "r", "direct", ["error", "error"])))
    assert stats.accuracy is None and stats.wilson is None


def test_load_run_reports_missing_files(tmp_path: Path) -> None:
    with pytest.raises(ReportError, match=r"meta\.json not found"):
        load_run(tmp_path)


def test_load_run_reports_bad_json(tmp_path: Path) -> None:
    run_dir = write_run(tmp_path / "r", "direct", ["correct"])
    (run_dir / "results.jsonl").write_text("{not json\n")
    with pytest.raises(ReportError, match="unreadable"):
        load_run(run_dir)


@pytest.mark.parametrize(
    ("outcomes", "threshold", "passed", "message"),
    [
        (["correct"] * 9 + ["wrong"], 90, True, "accuracy 90.0% >= 90%"),
        (["correct"] * 9 + ["wrong"], 90.5, False, "accuracy 90.0% < 90.5%"),
        (["correct"] * 9 + ["error"], 50, False, "1 of 10 items have no answer"),
        (["correct"] * 9 + ["skipped"], 0, False, "1 of 10 items have no answer"),
        ([], 0, False, "no items"),
    ],
)
def test_gate(
    tmp_path: Path, outcomes: list[str], threshold: float, passed: bool, message: str
) -> None:
    gate = check_gate(summarize(load_run(write_run(tmp_path / "r", "x", outcomes))), threshold)
    assert gate.passed is passed
    assert message in gate.message


def test_gate_rejects_a_threshold_out_of_range(tmp_path: Path) -> None:
    stats = summarize(load_run(write_run(tmp_path / "r", "x", ["correct"])))
    with pytest.raises(ValueError, match="between 0 and 100"):
        check_gate(stats, 101)


def test_run_document_lists_failures_and_flags_incomplete_runs(tmp_path: Path) -> None:
    outcomes = ["correct", "wrong", "no_answer", "truncated", "error"]
    doc = run_document(load_run(write_run(tmp_path / "r", "direct", outcomes)), max_failures=2)
    md = to_markdown(doc)
    assert md.startswith("# Run report: direct on fake")
    assert "| Accuracy | 25.0% |" in md
    assert "This run is incomplete: 1 item(s) have no answer." in md
    assert "| q001 | wrong | 1 | 2 | answer_line |" in md
    assert "Showing 2 of 4." in md


# --- two runs -----------------------------------------------------------------------


def paired_runs(tmp_path: Path, a: list[str], b: list[str], **meta_b: Any) -> tuple[Path, Path]:
    return write_run(tmp_path / "a", "direct", a), write_run(tmp_path / "b", "cot", b, **meta_b)


def test_compare_counts_pairs_and_runs_both_tests(tmp_path: Path) -> None:
    # 30 both right, 2 only A, 12 only B, 6 neither
    a = ["correct"] * 30 + ["correct"] * 2 + ["wrong"] * 12 + ["wrong"] * 6
    b = ["correct"] * 30 + ["wrong"] * 2 + ["correct"] * 12 + ["wrong"] * 6
    run_a, run_b = paired_runs(tmp_path, a, b)
    c = compare_runs(load_run(run_a), load_run(run_b), resamples=2000)
    assert (c.counts.both, c.counts.only_a, c.counts.only_b, c.counts.neither) == (30, 2, 12, 6)
    assert c.paired == 50 and c.excluded == 0 and not c.warnings
    assert c.mcnemar.p_value == pytest.approx(0.012939, abs=1e-6)  # 2*P(X<=2), X~Bin(14,.5)
    assert c.significant and not c.regression
    assert c.bootstrap.difference == pytest.approx(0.2)
    assert c.bootstrap.low > 0 and c.bootstrap.clusters == 50
    md = to_markdown(comparison_document(c))
    assert "cot is more accurate, by 20.0 points" in md
    assert "| direct right | 30 | 2 |" in md


def test_compare_flags_a_regression(tmp_path: Path) -> None:
    run_a, run_b = paired_runs(tmp_path, ["correct"] * 12, ["wrong"] * 12)
    c = compare_runs(load_run(run_a), load_run(run_b), resamples=200)
    assert c.regression
    assert "direct is more accurate" in to_markdown(comparison_document(c))


def test_compare_does_not_name_a_winner_without_significance(tmp_path: Path) -> None:
    run_a, run_b = paired_runs(tmp_path, ["correct", "wrong"] * 5, ["wrong", "correct"] * 5)
    c = compare_runs(load_run(run_a), load_run(run_b), resamples=200)
    assert not c.significant and not c.regression
    assert "No significant difference" in to_markdown(comparison_document(c))


def test_compare_leaves_out_items_without_an_answer(tmp_path: Path) -> None:
    run_a, run_b = paired_runs(
        tmp_path, ["correct", "error", "correct"], ["correct", "correct", "skipped"]
    )
    c = compare_runs(load_run(run_a), load_run(run_b), resamples=100)
    assert c.paired == 1 and c.excluded == 2
    assert any("2 item(s) are left out" in w for w in c.warnings)


def test_compare_warns_about_different_models(tmp_path: Path) -> None:
    run_a, run_b = paired_runs(tmp_path, ["correct"], ["correct"], model="other")
    c = compare_runs(load_run(run_a), load_run(run_b), resamples=10)
    assert any("different models" in w for w in c.warnings)


def test_compare_refuses_different_evalsets(tmp_path: Path) -> None:
    run_a, run_b = paired_runs(tmp_path, ["correct"], ["correct"], evalset="other")
    with pytest.raises(ReportError, match="differ in evalset"):
        compare_runs(load_run(run_a), load_run(run_b))


def test_cli_compare_all_corrects_for_several_tests(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 7 against 0 gives p = 0.0156 alone, which is not enough when four tests are run.
    a, b = paired_runs(tmp_path, ["wrong"] * 7 + ["correct"] * 3, ["correct"] * 10)
    pair = ["--pair", str(a), str(b)]
    assert main(["compare-all", *pair, "--resamples", "100"]) == 0
    assert "| 0.0156 | 0.0156 | yes |" in capsys.readouterr().out
    assert main(["compare-all", *(pair * 4), "--resamples", "100"]) == 0
    out = capsys.readouterr().out
    assert out.count("| 0.0156 | 0.0625 | no |") == 4 and "4 planned comparisons" in out


def write_swapped_run(path: Path, condition: str, outcomes: dict[int, str]) -> Path:
    write_run(path, condition, [], evalset="swapped", base_evalset="demo", variant="number_swap")
    lines = [json.dumps({**record(i, o), "id": f"q{i:03d}-swap"}) for i, o in outcomes.items()]
    (path / "results.jsonl").write_text("\n".join(lines) + "\n")
    return path


def test_compare_pairs_rewritten_questions_with_their_originals(tmp_path: Path) -> None:
    a = write_run(
        tmp_path / "a", "direct", ["wrong", "correct", "correct", "wrong"], evalset="demo"
    )
    b = write_swapped_run(tmp_path / "b", "direct", {1: "wrong", 2: "correct"})
    c = compare_runs(load_run(a), load_run(b), resamples=100)
    # Items 0 and 3 have no rewritten version, so they don't count for the originals either.
    assert (c.paired, c.excluded) == (2, 0)
    assert (c.counts.both, c.counts.only_a) == (1, 1)
    assert c.accuracy_a.estimate == 1.0
    assert any("2 question(s) are only in one" in w for w in c.warnings)
    assert "direct (number_swap) wrong" in to_markdown(comparison_document(c))


def test_compare_warns_when_prompt_and_questions_both_change(tmp_path: Path) -> None:
    a = write_run(tmp_path / "a", "direct", ["correct"], evalset="demo")
    b = write_swapped_run(tmp_path / "b", "step_by_step", {0: "correct"})
    c = compare_runs(load_run(a), load_run(b), resamples=100)
    assert any("prompts differ too" in w for w in c.warnings)


def test_compare_refuses_runs_with_nothing_in_common(tmp_path: Path) -> None:
    run_a, run_b = paired_runs(tmp_path, ["error"], ["correct"])
    with pytest.raises(ReportError, match="no answered items in common"):
        compare_runs(load_run(run_a), load_run(run_b))


# --- rendering ----------------------------------------------------------------------


def test_markdown_escapes_pipes_in_cells() -> None:
    doc = Document("T", [Section("S", [Table(["h"], [["a|b"]]), "text"])])
    assert to_markdown(doc) == "# T\n\n## S\n\n| h |\n|---|\n| a\\|b |\n\ntext\n"


def test_html_escapes_text_and_is_self_contained() -> None:
    doc = Document("<T>", [Section("S & more", [Table(["h"], [["<b>"]]), "x < y"])])
    page = to_html(doc)
    assert page.startswith("<!DOCTYPE html>")
    assert "<title>&lt;T&gt;</title>" in page and "<h2>S &amp; more</h2>" in page
    assert "<td>&lt;b&gt;</td>" in page and "<p>x &lt; y</p>" in page
    assert "<script" not in page and "http" not in page


# --- CLI ----------------------------------------------------------------------------


def test_cli_report_prints_markdown_and_applies_the_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = write_run(tmp_path / "r", "direct", ["correct"] * 3 + ["wrong"])
    assert main(["report", str(run_dir)]) == 0
    assert "| Accuracy | 75.0% |" in capsys.readouterr().out

    assert main(["report", str(run_dir), "--fail-under", "75"]) == 0
    assert "gate passed" in capsys.readouterr().err
    assert main(["report", str(run_dir), "--fail-under", "80"]) == EXIT_GATE
    assert "gate failed: accuracy 75.0% < 80%" in capsys.readouterr().err


def test_cli_report_writes_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = write_run(tmp_path / "r", "direct", ["correct"])
    md, page = tmp_path / "out" / "report.md", tmp_path / "out" / "report.html"
    assert main(["report", str(run_dir), "--md", str(md), "--html", str(page)]) == 0
    assert capsys.readouterr().out == ""
    assert md.read_text(encoding="utf-8").startswith("# Run report")
    assert "<h1>Run report: direct on fake</h1>" in page.read_text(encoding="utf-8")


def test_cli_compare_and_regression_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_a, run_b = paired_runs(tmp_path, ["correct"] * 12, ["wrong"] * 12)
    args = ["compare", str(run_a), str(run_b), "--resamples", "200"]
    assert main(args) == 0
    assert "# Comparison: direct vs cot" in capsys.readouterr().out
    assert main([*args, "--fail-on-regression"]) == EXIT_GATE
    assert "cot is significantly less accurate" in capsys.readouterr().err
    assert main([str(a) for a in ("compare", run_b, run_a, "--fail-on-regression")]) == 0


def test_cli_report_errors_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["report", str(tmp_path)]) == 1
    assert "error:" in capsys.readouterr().err
