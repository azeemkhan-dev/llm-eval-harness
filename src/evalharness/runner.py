"""Run one prompt condition over a list of items: concurrent, retried, cached.

- Concurrency is capped by a semaphore, and an optional minimum gap between call starts
  keeps a run under a requests-per-minute quota.
- Only ``TransientProviderError`` is retried, with exponential backoff and jitter. Any
  other provider error is recorded for that item and the run moves on.
- Every successful completion goes into the cache as soon as it arrives, so rerunning
  the same command after a crash only calls the model for what is missing.
- A free-tier daily quota shows up as the same 429 as a per-minute limit. If several
  items in a row run out of retries, the run stops and marks the rest as skipped. Rerun
  it once the quota resets.

Results come back in item order, whatever order the calls finished in.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from evalharness.cache import CompletionCache, cache_key
from evalharness.dataset import Item
from evalharness.grader import Grade, grade_completion
from evalharness.prompts import Condition
from evalharness.providers import Completion, Provider, ProviderError, TransientProviderError

Status = Literal["ok", "error", "skipped"]
Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 5
    base_delay_s: float = 2.0
    max_delay_s: float = 60.0

    def delay(self, attempt: int, rng: random.Random) -> float:
        """Wait before retry `attempt` (1-based): doubles each time, random from half to full."""
        ceiling = min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1))
        return rng.uniform(ceiling / 2, ceiling)


@dataclass(frozen=True)
class ItemResult:
    item: Item
    condition: str
    prompt: str
    status: Status
    completion: Completion | None = None
    grade: Grade | None = None
    error: str | None = None
    attempts: int = 0
    cached: bool = False

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.item.id,
            "index": self.item.index,
            "condition": self.condition,
            "status": self.status,
            "reference": str(self.item.reference),
            "attempts": self.attempts,
            "cached": self.cached,
            "error": self.error,
            "prompt": self.prompt,
        }
        if self.grade is not None:
            out["correct"] = self.grade.correct
            out["reason"] = self.grade.reason
            out["method"] = self.grade.method
            out["extracted"] = None if self.grade.extracted is None else str(self.grade.extracted)
        if self.completion is not None:
            c = self.completion
            out["response"] = c.text
            out["model"] = c.model
            out["finish_reason"] = c.finish_reason
            out["input_tokens"] = c.input_tokens
            out["output_tokens"] = c.output_tokens
            out["thinking_tokens"] = c.thinking_tokens
            out["latency_s"] = round(c.latency_s, 3)
        return out


@dataclass
class RunSummary:
    results: list[ItemResult]
    stopped_early: bool = False
    calls: int = 0  # requests actually sent, retries included

    def count(self, status: Status) -> int:
        return sum(r.status == status for r in self.results)

    @property
    def correct(self) -> int:
        return sum(r.grade is not None and r.grade.correct for r in self.results)

    @property
    def cache_hits(self) -> int:
        return sum(r.cached for r in self.results)


class _Pacer:
    """Spaces out call starts by at least `interval_s` seconds."""

    def __init__(self, interval_s: float, sleep: Sleep, clock: Callable[[], float]) -> None:
        self._interval = interval_s
        self._sleep = sleep
        self._clock = clock
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def wait(self) -> None:
        if self._interval <= 0:
            return
        async with self._lock:
            now = self._clock()
            if now < self._next:
                await self._sleep(self._next - now)
                now = self._next
            self._next = now + self._interval


@dataclass
class _State:
    consecutive_failures: int = 0
    calls: int = 0
    stop: asyncio.Event = field(default_factory=asyncio.Event)


async def run_condition(
    items: Sequence[Item],
    condition: Condition,
    provider: Provider,
    *,
    cache: CompletionCache,
    concurrency: int = 4,
    retry: RetryPolicy | None = None,
    min_interval_s: float = 0.0,
    max_consecutive_failures: int = 3,
    sleep: Sleep = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
    rng: random.Random | None = None,
    on_result: Callable[[ItemResult], None] | None = None,
) -> RunSummary:
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    rng = rng or random.Random()
    retry = retry or RetryPolicy()
    semaphore = asyncio.Semaphore(concurrency)
    pacer = _Pacer(min_interval_s, sleep, clock)
    state = _State()

    async def call_with_retries(prompt: str) -> tuple[Completion | None, str | None, int]:
        attempt = 0
        while True:
            attempt += 1
            await pacer.wait()
            state.calls += 1
            try:
                completion = await provider.complete(
                    prompt, system=condition.system, config=condition.config
                )
                return completion, None, attempt
            except TransientProviderError as exc:
                if attempt >= retry.max_attempts or state.stop.is_set():
                    return None, f"transient: {exc}", attempt
                await sleep(retry.delay(attempt, rng))
            except ProviderError as exc:
                return None, f"{type(exc).__name__}: {exc}", attempt

    async def run_one(item: Item) -> ItemResult:
        prompt = condition.render(item.question)
        key = cache_key(provider.model, prompt, condition.system, condition.config)
        hit = cache.get(key)
        if hit is not None:
            return ItemResult(
                item,
                condition.name,
                prompt,
                "ok",
                hit,
                grade_completion(hit, item.reference),
                cached=True,
            )
        async with semaphore:
            if state.stop.is_set():
                return ItemResult(item, condition.name, prompt, "skipped")
            completion, error, attempts = await call_with_retries(prompt)
        if completion is None:
            if error is not None and error.startswith("transient"):
                state.consecutive_failures += 1
                if state.consecutive_failures >= max_consecutive_failures:
                    state.stop.set()
            return ItemResult(item, condition.name, prompt, "error", error=error, attempts=attempts)
        state.consecutive_failures = 0
        cache.put(key, completion)
        grade = grade_completion(completion, item.reference)
        return ItemResult(item, condition.name, prompt, "ok", completion, grade, attempts=attempts)

    async def run_and_report(item: Item) -> ItemResult:
        result = await run_one(item)
        if on_result is not None:
            on_result(result)
        return result

    results = await asyncio.gather(*(run_and_report(item) for item in items))
    return RunSummary(list(results), stopped_early=state.stop.is_set(), calls=state.calls)
