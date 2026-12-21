"""Cache tests: key coverage, round trip, and recovery from a run killed mid-write."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from evalharness.cache import CompletionCache, cache_key
from evalharness.providers import Completion, GenerationConfig

BASE = GenerationConfig(thinking_level="minimal")


def test_key_is_stable() -> None:
    assert cache_key("m", "p", None, BASE) == cache_key("m", "p", None, BASE)


@pytest.mark.parametrize(
    ("model", "prompt", "system", "config"),
    [
        ("other", "p", None, BASE),
        ("m", "p2", None, BASE),
        ("m", "p", "be brief", BASE),
        ("m", "p", None, dataclasses.replace(BASE, temperature=0.5)),
        ("m", "p", None, dataclasses.replace(BASE, max_output_tokens=99)),
        ("m", "p", None, dataclasses.replace(BASE, thinking_level="high")),
        ("m", "p", None, GenerationConfig(thinking_budget=0)),
        ("m", "p", None, dataclasses.replace(BASE, seed=1)),
    ],
)
def test_key_changes_with_every_input(
    model: str, prompt: str, system: str | None, config: GenerationConfig
) -> None:
    assert cache_key(model, prompt, system, config) != cache_key("m", "p", None, BASE)


def test_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    done = Completion("Answer: 18 €", "m", 10, 3, 5, "max_tokens", 1.25)
    with CompletionCache(path) as cache:
        cache.put("k1", done)
    reopened = CompletionCache(path)
    assert len(reopened) == 1 and "k1" in reopened
    assert reopened.get("k1") == done
    assert reopened.get("missing") is None


def test_torn_last_line_is_skipped_and_appending_still_works(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    with CompletionCache(path) as cache:
        cache.put("k1", Completion("one", "m"))
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"key": "k2", "completion": {"text": "tw')  # killed mid-write

    cache = CompletionCache(path)
    assert cache.skipped_lines == 1 and len(cache) == 1
    with cache:
        cache.put("k3", Completion("three", "m"))

    reopened = CompletionCache(path)
    assert reopened.skipped_lines == 1
    assert reopened.get("k1") == Completion("one", "m")
    assert reopened.get("k3") == Completion("three", "m")


def test_lines_are_lf_only(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    with CompletionCache(path) as cache:
        cache.put("k", Completion("a\nb", "m"))
    assert b"\r" not in path.read_bytes()
