"""Provider tests. The Gemini adapter runs against a fake google-genai client, offline."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from evalharness.providers import (
    FakeProvider,
    GenerationConfig,
    ProviderError,
    RefusalError,
    TransientProviderError,
    make_provider,
)
from evalharness.providers.gemini import GeminiProvider, to_gemini_config


def reply(
    *parts: types.Part, finish: types.FinishReason = types.FinishReason.STOP
) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=list(parts)), finish_reason=finish
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=12, candidates_token_count=7, thoughts_token_count=30
        ),
    )


class FakeGenai:
    """Mimics `client.aio.models.generate_content`, replaying scripted results."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=self._generate))

    async def _generate(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def gemini(script: list[Any]) -> tuple[GeminiProvider, FakeGenai]:
    fake = FakeGenai(script)
    return GeminiProvider(model="gemini-test", client=fake), fake  # type: ignore[arg-type]


def api_error(code: int) -> genai_errors.APIError:
    cls = genai_errors.ClientError if code < 500 else genai_errors.ServerError
    return cls(code, {"error": {"message": "boom", "status": "X"}})


# --- GenerationConfig ---------------------------------------------------------------


def test_config_is_hashable_and_comparable() -> None:
    a = GenerationConfig(thinking_budget=0)
    assert a == GenerationConfig(thinking_budget=0)
    assert hash(a) == hash(GenerationConfig(thinking_budget=0))
    assert a != GenerationConfig(thinking_budget=1024)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"thinking_budget": 100, "thinking_level": "low"},
        {"thinking_budget": -1},
        {"max_output_tokens": 0},
    ],
)
def test_config_rejects_invalid_settings(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        GenerationConfig(**kwargs)


# --- FakeProvider -------------------------------------------------------------------


def test_fake_answers_from_mapping_and_records_calls() -> None:
    fake = FakeProvider({"2+2?": "4"}, default="?")
    config = GenerationConfig(thinking_budget=0)
    first = asyncio.run(fake.complete("2+2?", system="be brief", config=config))
    second = asyncio.run(fake.complete("unknown"))
    assert (first.text, second.text) == ("4", "?")
    assert fake.calls[0].system == "be brief" and fake.calls[0].config == config
    assert len(fake.calls) == 2


def test_fake_answers_from_function_and_replays_failures() -> None:
    fake = FakeProvider(str.upper, failures=[TransientProviderError("429")])
    with pytest.raises(TransientProviderError):
        asyncio.run(fake.complete("hi"))
    assert asyncio.run(fake.complete("hi")).text == "HI"


# --- GeminiProvider -----------------------------------------------------------------


def test_gemini_returns_answer_text_and_usage() -> None:
    provider, fake = gemini([reply(types.Part.from_text(text="Answer: 18"))])
    result = asyncio.run(provider.complete("q", system="sys"))
    assert result.text == "Answer: 18"
    assert result.model == "gemini-test" and result.finish_reason == "stop"
    assert (result.input_tokens, result.output_tokens, result.thinking_tokens) == (12, 7, 30)
    assert fake.calls[0]["contents"] == "q"
    assert fake.calls[0]["config"].system_instruction == "sys"


def test_gemini_drops_thought_parts_from_answer() -> None:
    provider, _ = gemini(
        [reply(types.Part(text="let me think", thought=True), types.Part.from_text(text="42"))]
    )
    assert asyncio.run(provider.complete("q")).text == "42"


def test_gemini_reports_truncation() -> None:
    provider, _ = gemini(
        [reply(types.Part.from_text(text="16 - 3"), finish=types.FinishReason.MAX_TOKENS)]
    )
    result = asyncio.run(provider.complete("q"))
    assert result.finish_reason == "max_tokens" and result.truncated


@pytest.mark.parametrize("code", [429, 500, 503])
def test_gemini_rate_limits_and_server_errors_are_transient(code: int) -> None:
    provider, _ = gemini([api_error(code)])
    with pytest.raises(TransientProviderError):
        asyncio.run(provider.complete("q"))


def test_gemini_call_with_no_reply_times_out_as_transient() -> None:
    cancelled = False

    async def never_replies(**_: Any) -> Any:
        nonlocal cancelled
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled = True
            raise

    models = SimpleNamespace(generate_content=never_replies)
    client: Any = SimpleNamespace(aio=SimpleNamespace(models=models))
    provider = GeminiProvider(model="gemini-test", client=client, timeout_s=0.01)
    with pytest.raises(TransientProviderError, match="no reply"):
        asyncio.run(provider.complete("q"))
    assert cancelled


def test_gemini_lost_connection_is_transient(closed_port: int) -> None:
    options = types.HttpOptions(base_url=f"http://127.0.0.1:{closed_port}")
    client = genai.Client(api_key="test-key", http_options=options)
    with pytest.raises(TransientProviderError, match="no connection"):
        asyncio.run(GeminiProvider(client=client).complete("q"))


def test_gemini_bugs_are_not_hidden_as_connection_errors() -> None:
    provider, _ = gemini([KeyError("bug")])
    with pytest.raises(KeyError):
        asyncio.run(provider.complete("q"))


def test_gemini_bad_request_is_not_transient() -> None:
    provider, _ = gemini([api_error(400)])
    with pytest.raises(ProviderError) as exc:
        asyncio.run(provider.complete("q"))
    assert not isinstance(exc.value, TransientProviderError)


def test_gemini_bad_request_with_thinking_budget_hints_at_thinking_level() -> None:
    provider, _ = gemini([api_error(400)])
    with pytest.raises(ProviderError, match="try thinking_level"):
        asyncio.run(provider.complete("q", config=GenerationConfig(thinking_budget=0)))


def test_gemini_safety_stop_becomes_refusal() -> None:
    provider, _ = gemini([reply(types.Part.from_text(text=""), finish=types.FinishReason.SAFETY)])
    with pytest.raises(RefusalError):
        asyncio.run(provider.complete("q"))


def test_gemini_blocked_prompt_becomes_refusal() -> None:
    provider, _ = gemini([types.GenerateContentResponse(candidates=[])])
    with pytest.raises(RefusalError):
        asyncio.run(provider.complete("q"))


def test_thinking_budget_and_level_map_to_gemini_config() -> None:
    off = to_gemini_config(GenerationConfig(thinking_budget=0, seed=7), None)
    assert off.thinking_config is not None and off.thinking_config.thinking_budget == 0
    assert off.seed == 7 and off.temperature == 0.0 and off.system_instruction is None

    high = to_gemini_config(GenerationConfig(thinking_level="high"), None)
    assert high.thinking_config is not None
    assert high.thinking_config.thinking_level == types.ThinkingLevel.HIGH

    default = to_gemini_config(GenerationConfig(), None)
    assert default.thinking_config is None


# --- make_provider ------------------------------------------------------------------


def test_make_provider_specs() -> None:
    assert make_provider("fake").model == "fake"
    assert make_provider("fake:stub").model == "stub"
    with pytest.raises(ValueError):
        make_provider("nope")
