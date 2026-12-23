"""Dataset loading, the hash-checked download and evaluation sets.

`gsm8k_sample.jsonl` holds five real GSM8K test lines (items 0, 1, 146, 489 and 611),
chosen to cover comma-grouped and negative reference answers. CI has no `data/`
folder, so nothing here reads the full dataset.
"""

from __future__ import annotations

import io
import json
from fractions import Fraction
from pathlib import Path

import pytest

from evalharness.cli import main
from evalharness.dataset import (
    GSM8K_TEST_URL,
    Dataset,
    DatasetError,
    EvalSet,
    fetch_gsm8k,
    load_evalset,
    load_gsm8k,
    make_evalset,
    parse_reference,
    save_evalset,
    select,
    sha256_file,
)

SAMPLE = Path(__file__).parent / "fixtures" / "gsm8k_sample.jsonl"
EVALSETS = Path(__file__).parent.parent / "evalsets"


def test_load_sample() -> None:
    data = load_gsm8k(SAMPLE)
    assert len(data) == 5
    assert [item.reference for item in data.items] == [18, 3, 2125, -10, 1450000]
    assert data.items[0].question.startswith("Janet")
    assert data.items[0].id == "gsm8k-test-0000"
    assert "<<16-3-4=9>>" in data.items[0].solution


def test_load_refuses_wrong_hash() -> None:
    with pytest.raises(DatasetError, match="sha256"):
        load_gsm8k(SAMPLE, expected_sha256="0" * 64)
    assert len(load_gsm8k(SAMPLE, expected_sha256=sha256_file(SAMPLE))) == 5


def test_load_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="fetch-data"):
        load_gsm8k(tmp_path / "nope.jsonl")


def test_load_reports_bad_line(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"question": "q", "answer": "no marker here"}\n', encoding="utf-8")
    with pytest.raises(DatasetError, match=r"bad\.jsonl:1"):
        load_gsm8k(bad)


@pytest.mark.parametrize(
    ("solution", "value"),
    [("...\n#### 18", 18), ("#### 1,450,000", 1450000), ("#### -3", -3), ("#### 2.5", 2.5)],
)
def test_parse_reference(solution: str, value: float) -> None:
    assert parse_reference(solution) == Fraction(value)


def test_parse_reference_rejects_text() -> None:
    with pytest.raises(DatasetError):
        parse_reference("#### twelve")


class FakeResponse(io.BytesIO):
    pass


def test_fetch_checks_hash_and_skips_when_present(tmp_path: Path) -> None:
    payload = SAMPLE.read_bytes()
    good = sha256_file(SAMPLE)
    urls: list[str] = []

    def opener(url: str) -> FakeResponse:
        urls.append(url)
        return FakeResponse(payload)

    dest = tmp_path / "gsm8k" / "test.jsonl"
    assert fetch_gsm8k(dest, expected_sha256=good, opener=opener) is True
    assert dest.read_bytes() == payload
    assert urls == [GSM8K_TEST_URL]
    # Already present with the right hash: no second download.
    assert fetch_gsm8k(dest, expected_sha256=good, opener=opener) is False
    assert len(urls) == 1


def test_fetch_rejects_wrong_content(tmp_path: Path) -> None:
    dest = tmp_path / "test.jsonl"
    with pytest.raises(DatasetError, match="sha256"):
        fetch_gsm8k(dest, expected_sha256="0" * 64, opener=lambda _url: FakeResponse(b"x"))
    assert not dest.exists()
    assert not list(tmp_path.iterdir())  # the partial file is cleaned up


def test_url_is_pinned_to_a_commit() -> None:
    assert "/main/" not in GSM8K_TEST_URL and "/master/" not in GSM8K_TEST_URL


def test_evalset_is_deterministic_and_sorted() -> None:
    data = load_gsm8k(SAMPLE)
    a, b = make_evalset(data, 3, seed=7), make_evalset(data, 3, seed=7)
    assert a == b
    assert list(a.indices) == sorted(set(a.indices))
    assert a.name == "gsm8k_test_3_seed7"
    assert a.dataset_sha256 == data.sha256


def test_evalset_round_trip_and_select(tmp_path: Path) -> None:
    data = load_gsm8k(SAMPLE)
    evalset = make_evalset(data, 2, seed=1)
    path = tmp_path / "set.json"
    save_evalset(evalset, path)
    loaded = load_evalset(path)
    assert loaded == evalset
    assert [item.index for item in select(data, loaded)] == list(evalset.indices)


def test_select_refuses_other_dataset() -> None:
    data = load_gsm8k(SAMPLE)
    evalset = EvalSet("x", "f" * 64, 0, (0, 1))
    with pytest.raises(DatasetError, match="drawn from"):
        select(data, evalset)


def test_select_refuses_out_of_range() -> None:
    data = load_gsm8k(SAMPLE)
    with pytest.raises(DatasetError, match="out of range"):
        select(data, EvalSet("x", data.sha256, 0, (0, 99)))


def test_load_evalset_rejects_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "dup.json"
    path.write_text(
        json.dumps({"name": "x", "dataset_sha256": "a", "seed": 0, "indices": [1, 1]}),
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="duplicate"):
        load_evalset(path)


def test_make_evalset_bounds() -> None:
    data = Dataset((), "a", Path("x"))
    with pytest.raises(DatasetError):
        make_evalset(data, 1, seed=0)


def test_committed_evalset_is_well_formed() -> None:
    """The committed 200-item set must match the pinned dataset hash and be valid."""
    from evalharness.dataset import GSM8K_TEST_SHA256, GSM8K_TEST_SIZE

    files = sorted(EVALSETS.glob("gsm8k_test_*_seed[0-9][0-9][0-9][0-9].json"))
    assert files, "no committed evaluation set"
    for path in files:
        evalset = load_evalset(path)
        assert evalset.dataset_sha256 == GSM8K_TEST_SHA256
        assert all(0 <= i < GSM8K_TEST_SIZE for i in evalset.indices)
        assert list(evalset.indices) == sorted(evalset.indices)


def test_cli_grade(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["grade", "Answer: $\\$1,200$", "--reference", "1200"]) == 0
    assert "correct: extracted=1200 via answer_line" in capsys.readouterr().out
    assert main(["grade", "no idea", "--reference", "5"]) == 1


def test_cli_sample_reports_missing_data(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["sample", "--seed", "1", "--data", str(tmp_path / "missing.jsonl")]) == 1
    assert "fetch-data" in capsys.readouterr().err
