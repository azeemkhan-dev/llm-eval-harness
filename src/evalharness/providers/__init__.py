"""Model providers. Build one with `make_provider("gemini:<model>")` or `"fake"`."""

from __future__ import annotations

from evalharness.providers.base import (
    Completion,
    GenerationConfig,
    Provider,
    ProviderError,
    RefusalError,
    TransientProviderError,
)
from evalharness.providers.fake import FakeProvider

__all__ = [
    "Completion",
    "FakeProvider",
    "GenerationConfig",
    "Provider",
    "ProviderError",
    "RefusalError",
    "TransientProviderError",
    "make_provider",
]


def make_provider(spec: str) -> Provider:
    """Build a provider from a spec such as ``gemini``, ``gemini:gemini-3.5-flash`` or ``fake``."""
    name, _, model = spec.partition(":")
    if name == "fake":
        return FakeProvider(model=model or "fake")
    if name == "gemini":
        from evalharness.providers.gemini import DEFAULT_MODEL, GeminiProvider

        return GeminiProvider(model=model or DEFAULT_MODEL)
    raise ValueError(f"unknown provider {name!r} (expected 'gemini' or 'fake')")
