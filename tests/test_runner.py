"""Runner tests, all offline: resume from cache, retries, concurrency cap, early stop."""

from __future__ import annotations

import asyncio
import itertools
import random
import re
from fractions import Fraction
from pathlib import Path

import pytest

from evalharness.cache import CompletionCache
from evalharness.dataset import Item
from evalharness.prompts import DIRECT, STEP_BY_STEP
from evalharness.providers import (
    Completion,
    FakeProvider,
    GenerationConfig,
    ProviderError,
    RefusalError,
    TransientProviderError,
)
from evalharness.providers.base import DEFAULT_CONFIG
from evalharness.runner import RetryPolicy, run_condition

ITEMS = [Item(i, f"Question {i}: what is {i} + {i}?", "", Fraction(2 * i)) for i in range(6)]


def doubler(prompt: str) -> str:
    """Answers the ITEMS questions correctly."""
    n = int(re.search(r"Question (\d+)", prompt).group(1))  # type: ignore[union-attr]
    return f"{n} + {n} = {2 * n}\nAnswer: {2 * n}"


async def no_sleep(_seconds: float) -> None:
    return None


class RecordingSleep:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


@pytest.mark.asyncio
async def test_all_correct_in_item_order(tmp_path: Path) -> None:
    provider = FakeProvider(doubler)
    with CompletionCache(tmp_path / "c.jsonl") as cache:
        summary = await run_condition(ITEMS, STEP_BY_STEP, provider, cache=cache, sleep=no_sleep)
    assert [r.item.index for r in summary.results] == list(range(6))
    assert summary.correct == 6 and summary.count("ok") == 6 and summary.calls == 6
    assert all(r.grade and r.grade.method == "answer_line" for r in summary.results)
    # The condition's own settings are what reach the provider.
    assert {c.config for c in provider.calls} == {STEP_BY_STEP.config}


@pytest.mark.asyncio
async def test_results_keep_item_order_when_calls_finish_out_of_order(tmp_path: Path) -> None:
    class Slow:
        model = "slow"

        async def complete(
            self,
            prompt: str,
            *,
            system: str | None = None,
            config: GenerationConfig = DEFAULT_CONFIG,
        ) -> Completion:
            n = int(re.search(r"Question (\d+)", prompt).group(1))  # type: ignore[union-attr]
            await asyncio.sleep(0.01 * (6 - n))  # later items finish first
            return Completion(doubler(prompt), self.model)

    with CompletionCache(tmp_path / "c.jsonl") as cache:
        summary = await run_condition(ITEMS, DIRECT, Slow(), cache=cache, concurrency=6)
    assert [r.item.index for r in summary.results] == list(range(6))


@pytest.mark.asyncio
async def test_resume_only_calls_for_missing_items(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    # First run: items 2 and 3 fail for good (a non-retryable error), the rest succeed.
    broken = {2, 3}

    def flaky(prompt: str) -> str:
        n = int(re.search(r"Question (\d+)", prompt).group(1))  # type: ignore[union-attr]
        if n in broken:
            raise ProviderError("server said no")
        return doubler(prompt)

    first = FakeProvider(flaky)
    with CompletionCache(path) as cache:
        s1 = await run_condition(ITEMS, DIRECT, first, cache=cache, concurrency=1)
    assert s1.count("ok") == 4 and s1.count("error") == 2

    # Second run with a working provider: only the two failed items are sent.
    second = FakeProvider(doubler)
    with CompletionCache(path) as cache:
        s2 = await run_condition(ITEMS, DIRECT, second, cache=cache)
    sent = sorted(int(re.search(r"Question (\d+)", c.prompt).group(1)) for c in second.calls)  # type: ignore[union-attr]
    assert sent == [2, 3]
    assert s2.correct == 6 and s2.cache_hits == 4

    # Third run: everything comes from the cache.
    third = FakeProvider(doubler)
    with CompletionCache(path) as cache:
        s3 = await run_condition(ITEMS, DIRECT, third, cache=cache)
    assert third.calls == [] and s3.cache_hits == 6 and s3.calls == 0


@pytest.mark.asyncio
async def test_cache_is_per_condition(tmp_path: Path) -> None:
    with CompletionCache(tmp_path / "c.jsonl") as cache:
        await run_condition(ITEMS, DIRECT, FakeProvider(doubler), cache=cache)
        other = FakeProvider(doubler)
        await run_condition(ITEMS, STEP_BY_STEP, other, cache=cache)
    assert len(other.calls) == len(ITEMS)


@pytest.mark.asyncio
async def test_transient_errors_are_retried_with_backoff(tmp_path: Path) -> None:
    sleep = RecordingSleep()
    provider = FakeProvider(
        doubler, failures=[TransientProviderError("429"), TransientProviderError("503")]
    )
    retry = RetryPolicy(max_attempts=5, base_delay_s=2.0, max_delay_s=60.0)
    with CompletionCache(tmp_path / "c.jsonl") as cache:
        summary = await run_condition(
            ITEMS[:1],
            DIRECT,
            provider,
            cache=cache,
            retry=retry,
            sleep=sleep,
            rng=random.Random(0),
        )
    result = summary.results[0]
    assert result.status == "ok" and result.attempts == 3 and summary.calls == 3
    assert len(sleep.delays) == 2
    assert 1.0 <= sleep.delays[0] <= 2.0 and 2.0 <= sleep.delays[1] <= 4.0


@pytest.mark.parametrize("error", [ProviderError("400 bad request"), RefusalError("blocked")])
@pytest.mark.asyncio
async def test_permanent_errors_are_not_retried(tmp_path: Path, error: ProviderError) -> None:
    provider = FakeProvider(doubler, failures=[error])
    path = tmp_path / "c.jsonl"
    with CompletionCache(path) as cache:
        summary = await run_condition(ITEMS[:2], DIRECT, provider, cache=cache, concurrency=1)
    failed, fine = summary.results
    assert failed.status == "error" and failed.attempts == 1 and failed.grade is None
    assert type(error).__name__ in (failed.error or "")
    assert fine.status == "ok"
    assert len(CompletionCache(path)) == 1  # the failure was not cached


@pytest.mark.asyncio
async def test_exhausted_retries_are_not_cached(tmp_path: Path) -> None:
    provider = FakeProvider(doubler, failures=[TransientProviderError("429")] * 2)
    path = tmp_path / "c.jsonl"
    with CompletionCache(path) as cache:
        summary = await run_condition(
            ITEMS[:1],
            DIRECT,
            provider,
            cache=cache,
            retry=RetryPolicy(max_attempts=2),
            sleep=no_sleep,
        )
    assert summary.results[0].status == "error" and summary.results[0].attempts == 2
    assert len(CompletionCache(path)) == 0


@pytest.mark.asyncio
async def test_stops_after_consecutive_quota_failures(tmp_path: Path) -> None:
    provider = FakeProvider(doubler, failures=[TransientProviderError("429 quota")] * 100)
    with CompletionCache(tmp_path / "c.jsonl") as cache:
        summary = await run_condition(
            ITEMS,
            DIRECT,
            provider,
            cache=cache,
            concurrency=1,
            retry=RetryPolicy(max_attempts=2),
            max_consecutive_failures=2,
            sleep=no_sleep,
        )
    assert summary.stopped_early
    assert [r.status for r in summary.results] == ["error", "error"] + ["skipped"] * 4
    assert summary.calls == 4


@pytest.mark.asyncio
async def test_a_success_resets_the_failure_count(tmp_path: Path) -> None:
    # One item exhausts its retries, then the rest succeed: no early stop.
    provider = FakeProvider(doubler, failures=[TransientProviderError("503")] * 2)
    with CompletionCache(tmp_path / "c.jsonl") as cache:
        summary = await run_condition(
            ITEMS,
            DIRECT,
            provider,
            cache=cache,
            concurrency=1,
            retry=RetryPolicy(max_attempts=2),
            max_consecutive_failures=2,
            sleep=no_sleep,
        )
    assert not summary.stopped_early
    assert summary.count("error") == 1 and summary.count("ok") == 5


@pytest.mark.asyncio
async def test_concurrency_cap_is_respected(tmp_path: Path) -> None:
    in_flight = 0
    peak = 0

    class Counting:
        model = "counting"

        async def complete(
            self,
            prompt: str,
            *,
            system: str | None = None,
            config: GenerationConfig = DEFAULT_CONFIG,
        ) -> Completion:
            nonlocal in_flight, peak
            in_flight += 1
            peak = max(peak, in_flight)
            await asyncio.sleep(0.01)
            in_flight -= 1
            return Completion(doubler(prompt), self.model)

    with CompletionCache(tmp_path / "c.jsonl") as cache:
        summary = await run_condition(ITEMS, DIRECT, Counting(), cache=cache, concurrency=2)
    assert summary.correct == 6
    assert peak == 2


@pytest.mark.asyncio
async def test_min_interval_spaces_out_call_starts(tmp_path: Path) -> None:
    now = 0.0
    starts: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        nonlocal now
        now += seconds

    class Timed:
        model = "timed"

        async def complete(
            self,
            prompt: str,
            *,
            system: str | None = None,
            config: GenerationConfig = DEFAULT_CONFIG,
        ) -> Completion:
            starts.append(now)
            return Completion(doubler(prompt), self.model)

    with CompletionCache(tmp_path / "c.jsonl") as cache:
        await run_condition(
            ITEMS[:4],
            DIRECT,
            Timed(),
            cache=cache,
            concurrency=4,
            min_interval_s=4.0,
            sleep=fake_sleep,
            clock=lambda: now,
        )
    gaps = [b - a for a, b in itertools.pairwise(starts)]
    assert gaps == [4.0, 4.0, 4.0]


def test_concurrency_must_be_positive(tmp_path: Path) -> None:
    with CompletionCache(tmp_path / "c.jsonl") as cache, pytest.raises(ValueError):
        asyncio.run(run_condition(ITEMS, DIRECT, FakeProvider(), cache=cache, concurrency=0))


def test_result_json_has_strings_for_numbers(tmp_path: Path) -> None:
    provider = FakeProvider(lambda _prompt: "Answer: 2.0")
    with CompletionCache(tmp_path / "c.jsonl") as cache:
        summary = asyncio.run(run_condition(ITEMS[1:2], DIRECT, provider, cache=cache))
    record = summary.results[0].to_json()
    assert record["extracted"] == "2" and record["reference"] == "2"
    assert record["correct"] is True and record["method"] == "answer_line"
