"""Send a batch of prompts to a model: concurrent, retried, cached.

`complete_all` does the sending. `run_condition` uses it to answer and grade the items
of an evaluation set, and the judge uses it to review those answers.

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
from evalharness.providers import (
    Completion,
    GenerationConfig,
    Provider,
    ProviderError,
    TransientProviderError,
)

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
class Request:
    prompt: str
    config: GenerationConfig
    system: str | None = None


@dataclass(frozen=True)
class Outcome:
    """What happened to one request. `completion` is set only when status is ``ok``."""

    status: Status
    completion: Completion | None = None
    error: str | None = None
    attempts: int = 0
    cached: bool = False


@dataclass(frozen=True)
class BatchResult:
    outcomes: list[Outcome]
    stopped_early: bool
    calls: int  # requests actually sent, retries included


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
            "question": self.item.question,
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


async def complete_all(
    requests: Sequence[Request],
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
    on_outcome: Callable[[int, Outcome], None] | None = None,
) -> BatchResult:
    """Send every request that isn't cached. Outcomes come back in request order.

    `on_outcome` gets each request's position and outcome as soon as it finishes.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    rng = rng or random.Random()
    retry = retry or RetryPolicy()
    semaphore = asyncio.Semaphore(concurrency)
    pacer = _Pacer(min_interval_s, sleep, clock)
    state = _State()

    async def call_with_retries(request: Request) -> tuple[Completion | None, str | None, int]:
        attempt = 0
        while True:
            attempt += 1
            await pacer.wait()
            state.calls += 1
            try:
                completion = await provider.complete(
                    request.prompt, system=request.system, config=request.config
                )
                return completion, None, attempt
            except TransientProviderError as exc:
                if attempt >= retry.max_attempts or state.stop.is_set():
                    return None, f"transient: {exc}", attempt
                await sleep(retry.delay(attempt, rng))
            except ProviderError as exc:
                return None, f"{type(exc).__name__}: {exc}", attempt

    async def send(request: Request) -> Outcome:
        key = cache_key(provider.model, request.prompt, request.system, request.config)
        hit = cache.get(key)
        if hit is not None:
            return Outcome("ok", hit, cached=True)
        async with semaphore:
            if state.stop.is_set():
                return Outcome("skipped")
            completion, error, attempts = await call_with_retries(request)
        if completion is None:
            if error is not None and error.startswith("transient"):
                state.consecutive_failures += 1
                if state.consecutive_failures >= max_consecutive_failures:
                    state.stop.set()
            return Outcome("error", error=error, attempts=attempts)
        state.consecutive_failures = 0
        cache.put(key, completion)
        return Outcome("ok", completion, attempts=attempts)

    async def send_and_report(position: int, request: Request) -> Outcome:
        outcome = await send(request)
        if on_outcome is not None:
            on_outcome(position, outcome)
        return outcome

    outcomes = await asyncio.gather(*(send_and_report(i, r) for i, r in enumerate(requests)))
    return BatchResult(list(outcomes), state.stop.is_set(), state.calls)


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
    requests = [
        Request(condition.render(item.question), condition.config, condition.system)
        for item in items
    ]

    def to_result(position: int, outcome: Outcome) -> ItemResult:
        item = items[position]
        done = outcome.completion
        return ItemResult(
            item,
            condition.name,
            requests[position].prompt,
            outcome.status,
            done,
            None if done is None else grade_completion(done, item.reference),
            error=outcome.error,
            attempts=outcome.attempts,
            cached=outcome.cached,
        )

    def report(position: int, outcome: Outcome) -> None:
        if on_result is not None:
            on_result(to_result(position, outcome))

    batch = await complete_all(
        requests,
        provider,
        cache=cache,
        concurrency=concurrency,
        retry=retry,
        min_interval_s=min_interval_s,
        max_consecutive_failures=max_consecutive_failures,
        sleep=sleep,
        clock=clock,
        rng=rng,
        on_outcome=report,
    )
    results = [to_result(i, outcome) for i, outcome in enumerate(batch.outcomes)]
    return RunSummary(results, stopped_early=batch.stopped_early, calls=batch.calls)
