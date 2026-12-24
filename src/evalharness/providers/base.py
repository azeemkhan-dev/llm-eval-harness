"""The provider interface every model backend implements.

The harness only ever asks a model one thing: answer this prompt once. Keeping the
interface that small means the runner, cache and judge never depend on a vendor SDK,
and tests can swap in `FakeProvider` without a key or network access.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class ProviderError(RuntimeError):
    """A call failed in a way that retrying will not fix (bad request, auth, ...)."""


class TransientProviderError(ProviderError):
    """A call failed in a way that is worth retrying (rate limit, server error, timeout)."""


class RefusalError(ProviderError):
    """The model declined to answer, or the prompt was blocked."""


# google-genai picks its HTTP library at run time, so match these by name instead of importing.
_CONNECTION_ERRORS = {
    ("httpx", "TransportError"),
    ("httpx2", "TransportError"),
    ("aiohttp", "ClientConnectionError"),
    ("aiohttp", "ClientPayloadError"),
}


def is_connection_error(exc: BaseException) -> bool:
    """True if the request failed on the network, so trying again may work."""
    if isinstance(exc, ConnectionError):
        return True
    names = {(c.__module__.partition(".")[0], c.__name__) for c in type(exc).__mro__}
    return not names.isdisjoint(_CONNECTION_ERRORS)


@dataclass(frozen=True)
class GenerationConfig:
    """Sampling settings for one call.

    Part of the cache key in later steps, so every field must be hashable and every
    setting that changes the output must live here, not in provider state.
    """

    temperature: float = 0.0
    max_output_tokens: int = 1024
    # Exactly one way of controlling reasoning should be set, or neither (provider default).
    thinking_budget: int | None = None  # tokens; 0 turns thinking off where supported
    thinking_level: str | None = None  # e.g. "minimal", "low", "medium", "high"
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.thinking_budget is not None and self.thinking_level is not None:
            raise ValueError("set thinking_budget or thinking_level, not both")
        if self.thinking_budget is not None and self.thinking_budget < 0:
            raise ValueError("thinking_budget must be >= 0")
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be > 0")


@dataclass(frozen=True)
class Completion:
    """One model answer plus the accounting the report needs."""

    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    finish_reason: str = "stop"  # "stop" | "max_tokens" | provider-specific value
    latency_s: float = 0.0

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "max_tokens"


DEFAULT_CONFIG = GenerationConfig()


class Provider(Protocol):
    """A model backend. `model` identifies it in reports and cache keys."""

    @property
    def model(self) -> str: ...

    async def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        config: GenerationConfig = DEFAULT_CONFIG,
    ) -> Completion: ...
