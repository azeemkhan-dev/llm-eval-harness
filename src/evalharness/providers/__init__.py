"""Model providers. Build one with `make_provider`, from a spec such as `gemini:<model>`."""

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
    """Build a provider from ``gemini``, ``langchain`` or ``fake``, plus ``:<model>`` if needed."""
    name, _, model = spec.partition(":")
    if name == "fake":
        return FakeProvider(model=model or "fake")
    if name == "gemini":
        from evalharness.providers.gemini import DEFAULT_MODEL, GeminiProvider

        return GeminiProvider(model=model or DEFAULT_MODEL)
    if name == "langchain":
        try:
            from evalharness.providers import langchain
        except ModuleNotFoundError as exc:
            raise ValueError(
                f"the langchain provider needs an extra package ({exc.name}); "
                'install it with: pip install -e ".[langchain]"'
            ) from exc
        return langchain.LangChainProvider(model=model or langchain.DEFAULT_MODEL)
    raise ValueError(f"unknown provider {name!r} (expected 'gemini', 'langchain' or 'fake')")
