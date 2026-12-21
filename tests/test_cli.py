import json
from pathlib import Path

import pytest

from evalharness import __version__
from evalharness.cli import main
from evalharness.dataset import load_gsm8k, make_evalset, save_evalset


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert capsys.readouterr().out.strip() == f"evalh {__version__}"


def test_no_args_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: evalh" in capsys.readouterr().out


def test_ask_with_fake_provider(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ask", "hello", "--provider", "fake", "--thinking-budget", "0"]) == 0
    out = capsys.readouterr()
    assert out.out == "\n"  # the default fake answers with an empty string
    assert "[fake]" in out.err and "finish=stop" in out.err


def test_run_with_fake_provider_writes_results_and_resumes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = Path(__file__).parent / "fixtures" / "gsm8k_sample.jsonl"
    dataset = load_gsm8k(data)
    evalset_path = tmp_path / "set.json"
    save_evalset(make_evalset(dataset, 3, seed=1), evalset_path)
    args = [
        "run", "--evalset", str(evalset_path), "--condition", "direct",
        "--provider", "fake", "--data", str(data),
        "--cache", str(tmp_path / "cache.jsonl"), "--out", str(tmp_path / "out"),
    ]  # fmt: skip

    assert main(args) == 0
    first = capsys.readouterr().out
    assert "0/3 correct" in first and "3 calls" in first  # the fake answers with ""

    lines = (tmp_path / "out" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert [r["reason"] for r in records] == ["no_answer"] * 3
    meta = json.loads((tmp_path / "out" / "meta.json").read_text(encoding="utf-8"))
    assert meta["condition"] == "direct" and meta["config"]["thinking_level"] == "minimal"
    assert meta["dataset_sha256"] == dataset.sha256

    assert main(args) == 0  # second run: nothing is sent again
    assert "3 from cache, 0 calls" in capsys.readouterr().out
