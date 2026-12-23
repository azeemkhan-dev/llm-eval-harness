"""Judge tests, all offline: reading replies, running, resuming and agreement."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evalharness.cache import CompletionCache
from evalharness.cli import main
from evalharness.judge import (
    JUDGE_CONFIG,
    Judgement,
    error_agreement,
    judge_document,
    judge_run,
    parse_reply,
    verdict_agreement,
)
from evalharness.providers import FakeProvider, ProviderError
from evalharness.report import ReportError, load_run, to_html, to_markdown

RIGHT = "Reason: It matches.\nVerdict: correct\nError: none"


def wrong(label: str) -> str:
    return f"Reason: A bad step.\nVerdict: incorrect\nError: {label}"


def record(i: int, reason: str, response: str) -> dict[str, Any]:
    return {
        "id": f"q{i}",
        "index": i,
        "status": "ok",
        "question": f"Question {i}?",
        "reference": "8",
        "response": response,
        "reason": reason,
        "correct": reason == "correct",
    }


RECORDS = [
    record(0, "correct", "5 + 3 = 8\nAnswer: 8"),
    record(1, "wrong", "5 + 3 = 9\nAnswer: 9"),
    record(2, "wrong", "5 - 3 = 2\nAnswer: 2"),
    record(3, "wrong", "Answer: 7"),
    record(4, "no_answer", "5 + 3 = 9 or so"),
    {"id": "q5", "index": 5, "status": "error", "error": "boom"},
]
REPLIES = {
    0: RIGHT,
    1: wrong("arithmetic"),
    2: wrong("logic"),
    3: wrong("unclear"),
    4: wrong("logic"),
}


def judge_model(prompt: str) -> str:
    return next(reply for i, reply in REPLIES.items() if f"Question {i}?" in prompt)


def write_run(path: Path, records: list[dict[str, Any]]) -> Path:
    path.mkdir()
    (path / "meta.json").write_text(
        json.dumps({"evalset": "toy", "condition": "step_by_step", "model": "fake"})
    )
    (path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    return path


@pytest.mark.parametrize(
    ("text", "verdict", "label"),
    [
        (RIGHT, "correct", "none"),
        ("**Reason:** x\n**Verdict:** Incorrect.\n**Error:** Logic", "incorrect", "logic"),
        ("- verdict: incorrect\n- error: arithmetic", "incorrect", "arithmetic"),
        ("Verdict: correct\nError: logic", None, None),  # contradicts itself
        ("Verdict: incorrect\nError: none", None, None),
        ("Verdict: incorrect", None, None),
        ("Verdict: maybe\nError: none", None, None),
        ("", None, None),
    ],
)
def test_parse_reply(text: str, verdict: str | None, label: str | None) -> None:
    reply = parse_reply(text)
    assert (reply.verdict, reply.label) == (verdict, label)


@pytest.mark.asyncio
async def test_only_wrong_answers_can_be_judged(tmp_path: Path) -> None:
    run = load_run(write_run(tmp_path / "run", RECORDS))
    with CompletionCache(tmp_path / "cache.jsonl") as cache:
        summary = await judge_run(run, FakeProvider(judge_model), cache=cache, only_wrong=True)
        assert [j.id for j in summary.judgements] == ["q1", "q2", "q3", "q4"]
        text = to_markdown(judge_document(run, summary, "judge", only_wrong=True))
        assert "agreement isn't measured" in text and "called 0 of them correct" in text

        perfect = load_run(write_run(tmp_path / "perfect", RECORDS[:1]))
        summary = await judge_run(perfect, FakeProvider(judge_model), cache=cache, only_wrong=True)
    assert (summary.judgements, summary.calls) == ([], 0)


@pytest.mark.asyncio
async def test_judge_run_compares_with_grader_and_checker(tmp_path: Path) -> None:
    run = load_run(write_run(tmp_path / "run", RECORDS))
    provider = FakeProvider(judge_model)
    with CompletionCache(tmp_path / "cache.jsonl") as cache:
        summary = await judge_run(run, provider, cache=cache)

    assert [j.id for j in summary.judgements] == ["q0", "q1", "q2", "q3", "q4"]
    assert summary.calls == 5
    assert provider.calls[0].config == JUDGE_CONFIG
    # The grader's decision must not leak into the prompt.
    assert "no_answer" not in provider.calls[4].prompt

    verdicts = verdict_agreement(summary.judgements)
    assert (verdicts.n, verdicts.matching, verdicts.kappa) == (5, 5, 1.0)
    # q3 has no equation and q4 has no answer, so neither has a type from the checker.
    assert [j.checker_label for j in summary.judgements] == [
        None,
        "arithmetic",
        "logic",
        None,
        None,
    ]
    errors = error_agreement(summary.judgements)
    assert (errors.n, errors.matching, errors.kappa) == (2, 2, 1.0)


@pytest.mark.asyncio
async def test_failed_and_unreadable_replies_are_counted_not_guessed(tmp_path: Path) -> None:
    run = load_run(write_run(tmp_path / "run", RECORDS[:3]))
    provider = FakeProvider(lambda _p: "no idea", failures=[ProviderError("bad request")])
    with CompletionCache(tmp_path / "cache.jsonl") as cache:
        summary = await judge_run(run, provider, cache=cache, concurrency=1)
    assert [j.status for j in summary.judgements] == ["error", "ok", "ok"]
    assert verdict_agreement(summary.judgements).n == 0
    text = to_markdown(judge_document(run, summary, provider.model))
    assert "| Unreadable replies | 2 |" in text
    assert "| Failed or skipped calls | 1 |" in text
    assert "No items to compare." in text


def test_kappa_is_undefined_when_everything_has_one_label() -> None:
    same = [Judgement(f"q{i}", "ok", "correct", None, "correct", "none") for i in range(3)]
    assert verdict_agreement(same).kappa is None


@pytest.mark.asyncio
async def test_document_lists_disagreements_and_warns_about_self_judging(tmp_path: Path) -> None:
    run = load_run(write_run(tmp_path / "run", RECORDS[:2]))
    with CompletionCache(tmp_path / "cache.jsonl") as cache:
        summary = await judge_run(run, FakeProvider(lambda _p: RIGHT), cache=cache)
    doc = judge_document(run, summary, "fake")
    text = to_markdown(doc)
    assert "same model that wrote the answers" in text
    assert "| q1 | incorrect | correct | It matches. |" in text
    assert "(should be 8)" in text
    assert "same model" not in to_markdown(judge_document(run, summary, "other"))
    assert "<table>" in to_html(doc)


@pytest.mark.asyncio
async def test_runs_that_cannot_be_judged(tmp_path: Path) -> None:
    old = {k: v for k, v in RECORDS[0].items() if k != "question"}
    with CompletionCache(tmp_path / "cache.jsonl") as cache:
        with pytest.raises(ReportError, match="question"):
            await judge_run(
                load_run(write_run(tmp_path / "old", [old])), FakeProvider(), cache=cache
            )
        with pytest.raises(ReportError, match="no answers"):
            await judge_run(
                load_run(write_run(tmp_path / "none", RECORDS[5:])), FakeProvider(), cache=cache
            )


def test_judge_command_writes_files_and_resumes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_dir = write_run(tmp_path / "run", RECORDS)
    args = ["judge", str(run_dir), "--provider", "fake", "--cache", str(tmp_path / "c.jsonl")]
    assert main(args) == 0
    assert "# Judge review: step_by_step" in capsys.readouterr().out
    lines = (run_dir / "judge.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5 and json.loads(lines[1])["checker_label"] == "arithmetic"
    assert json.loads((run_dir / "judge_meta.json").read_text(encoding="utf-8"))["calls"] == 5
    assert main(args) == 0  # everything comes from the cache now
    assert json.loads((run_dir / "judge_meta.json").read_text(encoding="utf-8"))["calls"] == 0
