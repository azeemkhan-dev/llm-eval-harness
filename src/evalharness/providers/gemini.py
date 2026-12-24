"""Gemini provider, using the google-genai SDK.

One call per `complete`. Retrying is the runner's job: this adapter only sorts errors
into `TransientProviderError` (worth retrying) and `ProviderError` (not), so retry
policy and rate limiting live in one place.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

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
# The SDK sets no limit of its own. Normal replies take a few seconds, but a judge run once
# waited 11 minutes for one.
DEFAULT_TIMEOUT_S = 120.0

_TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}
_REFUSAL_REASONS = {
    types.FinishReason.SAFETY,
    types.FinishReason.PROHIBITED_CONTENT,
    types.FinishReason.BLOCKLIST,
    types.FinishReason.SPII,
    types.FinishReason.RECITATION,
}


class GeminiProvider:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        client: genai.Client | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self._model = model
        self._timeout_s = timeout_s
        # A zero-argument client reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment.
        self._client = client or genai.Client()

    @property
    def model(self) -> str:
        return self._model

    async def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        config: GenerationConfig = DEFAULT_CONFIG,
    ) -> Completion:
        started = time.perf_counter()
        try:
            response = await asyncio.wait_for(
                self._client.aio.models.generate_content(
                    model=self._model, contents=prompt, config=to_gemini_config(config, system)
                ),
                timeout=self._timeout_s,
            )
        except TimeoutError as exc:
            raise TransientProviderError(
                f"Gemini sent no reply within {self._timeout_s:g} s"
            ) from exc
        except genai_errors.APIError as exc:
            if exc.code in _TRANSIENT_STATUS:
                raise TransientProviderError(f"Gemini {exc.code}: {exc.message}") from exc
            hint = ""
            if exc.code == 400 and config.thinking_budget is not None:
                # Seen live: gemini-3.5-flash-lite rejects thinking_budget but accepts
                # thinking_level.
                hint = " (this model may not accept thinking_budget; try thinking_level)"
            raise ProviderError(f"Gemini {exc.code}: {exc.message}{hint}") from exc
        except Exception as exc:
            if is_connection_error(exc):
                raise TransientProviderError(f"no connection to Gemini: {exc!r}") from exc
            raise
        latency = time.perf_counter() - started

        if not response.candidates:
            feedback = response.prompt_feedback
            reason = feedback.block_reason if feedback else None
            raise RefusalError(f"Gemini blocked the prompt (reason: {reason})")
        candidate = response.candidates[0]
        if candidate.finish_reason in _REFUSAL_REASONS:
            raise RefusalError(f"Gemini declined (finish reason: {candidate.finish_reason})")

        parts = candidate.content.parts if candidate.content and candidate.content.parts else []
        # Thought summaries (if any) are not part of the answer.
        text = "".join(p.text or "" for p in parts if not p.thought)
        usage = response.usage_metadata
        return Completion(
            text=text,
            model=self._model,
            input_tokens=(usage.prompt_token_count or 0) if usage else 0,
            output_tokens=(usage.candidates_token_count or 0) if usage else 0,
            thinking_tokens=(usage.thoughts_token_count or 0) if usage else 0,
            finish_reason=_finish_reason(candidate.finish_reason),
            latency_s=latency,
        )


def to_gemini_config(config: GenerationConfig, system: str | None) -> types.GenerateContentConfig:
    """Translate the harness's settings into a Gemini request config."""
    kwargs: dict[str, Any] = {
        "temperature": config.temperature,
        "max_output_tokens": config.max_output_tokens,
    }
    if system is not None:
        kwargs["system_instruction"] = system
    if config.seed is not None:
        kwargs["seed"] = config.seed
    if config.thinking_budget is not None:
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=config.thinking_budget)
    elif config.thinking_level is not None:
        level = types.ThinkingLevel(config.thinking_level.upper())
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=level)
    return types.GenerateContentConfig(**kwargs)


def _finish_reason(reason: types.FinishReason | None) -> str:
    if reason is None or reason == types.FinishReason.STOP:
        return "stop"
    if reason == types.FinishReason.MAX_TOKENS:
        return "max_tokens"
    return str(reason.value).lower()
