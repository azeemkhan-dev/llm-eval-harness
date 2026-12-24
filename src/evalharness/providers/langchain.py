"""LangChain provider: scores a LangChain chain the same way as a direct Gemini call.

The default chain is a prompt template piped into ``ChatGoogleGenerativeAI``. Pass
``build_chain`` to score a different one. It gets the generation settings and must return a
runnable that takes ``{"prompt": str, "system": list}`` and gives back one ``AIMessage``.
The harness can't check that a custom chain applies the settings.

LangChain is an optional extra: ``pip install -e ".[langchain]"``.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

from langchain_core.exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelRateLimitError,
    ModelRefusalError,
    ModelTimeoutError,
)
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI

from evalharness.providers.base import (
    DEFAULT_CONFIG,
    Completion,
    GenerationConfig,
    ProviderError,
    RefusalError,
    TransientProviderError,
    is_connection_error,
)

DEFAULT_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_S = 120.0

Chain = Runnable[dict[str, Any], Any]
ChainBuilder = Callable[[GenerationConfig], Chain]

_TRANSIENT = (
    ModelAPIError,
    ModelConnectionError,
    ModelRateLimitError,
    ModelTimeoutError,
)
_REFUSAL_REASONS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION"}


def gemini_chain(model: str, config: GenerationConfig) -> Chain:
    """A prompt template piped into Gemini, with the harness's settings applied."""
    settings: dict[str, Any] = {
        "temperature": config.temperature,
        "max_output_tokens": config.max_output_tokens,
    }
    if config.seed is not None:
        settings["seed"] = config.seed
    if config.thinking_budget is not None:
        settings["thinking_budget"] = config.thinking_budget
    if config.thinking_level is not None:
        settings["thinking_level"] = config.thinking_level
    # One attempt per call: the runner does the retrying.
    llm = ChatGoogleGenerativeAI(model=model, max_retries=1, **settings)
    return _prompt_template() | llm


def _prompt_template() -> ChatPromptTemplate:
    # The question goes in as a value, so braces in it are left alone.
    return ChatPromptTemplate([("placeholder", "{system}"), ("human", "{prompt}")])


class LangChainProvider:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        build_chain: ChainBuilder | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self._name = model
        self._build_chain = build_chain or (lambda config: gemini_chain(model, config))
        self._timeout_s = timeout_s
        self._chains: dict[GenerationConfig, Chain] = {}

    @property
    def model(self) -> str:
        # The prefix keeps these answers apart from direct Gemini calls in the cache.
        return f"langchain:{self._name}"

    async def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        config: GenerationConfig = DEFAULT_CONFIG,
    ) -> Completion:
        if config not in self._chains:
            self._chains[config] = self._build_chain(config)
        messages = [] if system is None else [SystemMessage(system)]
        started = time.perf_counter()
        try:
            message = await asyncio.wait_for(
                self._chains[config].ainvoke({"prompt": prompt, "system": messages}),
                timeout=self._timeout_s,
            )
        except TimeoutError as exc:
            raise TransientProviderError(
                f"the chain sent no reply within {self._timeout_s:g} s"
            ) from exc
        except _TRANSIENT as exc:
            raise TransientProviderError(f"LangChain: {exc}") from exc
        except ModelRefusalError as exc:
            raise RefusalError(f"LangChain: {exc}") from exc
        except Exception as exc:
            # LangChain has no class for a 408 from Gemini (the SDK error is the cause), and
            # passes lost connections through as they are.
            if getattr(exc.__cause__, "code", None) == 408 or is_connection_error(exc):
                raise TransientProviderError(f"LangChain: {exc}") from exc
            raise ProviderError(f"LangChain {type(exc).__name__}: {exc}") from exc
        latency = time.perf_counter() - started
        if not isinstance(message, AIMessage):
            raise ProviderError(f"the chain returned {type(message).__name__}, not an AIMessage")
        return self._to_completion(message, latency)

    def _to_completion(self, message: AIMessage, latency: float) -> Completion:
        metadata = message.response_metadata
        # A blocked prompt comes back from LangChain as an empty message, not an error.
        block_reason = (metadata.get("prompt_feedback") or {}).get("block_reason")
        reason = str(metadata.get("finish_reason") or "")
        if block_reason:
            raise RefusalError(f"Gemini blocked the prompt (reason: {block_reason})")
        if reason.upper() in _REFUSAL_REASONS:
            raise RefusalError(f"Gemini declined (finish reason: {reason})")
        if not reason and not message.content:
            raise RefusalError("the chain returned an empty message with no finish reason")

        usage = message.usage_metadata
        thinking = (usage.get("output_token_details") or {}).get("reasoning", 0) if usage else 0
        return Completion(
            text=str(message.text),  # text blocks only, so thinking is left out
            model=self.model,
            input_tokens=usage["input_tokens"] if usage else 0,
            # LangChain counts thinking as output; the harness keeps them separate.
            output_tokens=usage["output_tokens"] - thinking if usage else 0,
            thinking_tokens=thinking,
            finish_reason=_finish_reason(reason),
            latency_s=latency,
        )


def _finish_reason(reason: str) -> str:
    known = {"": "stop", "STOP": "stop", "MAX_TOKENS": "max_tokens", "LENGTH": "max_tokens"}
    return known.get(reason.upper(), reason.lower())
