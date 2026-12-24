"""The LangChain provider, offline: the real chain runs against a fake google-genai client."""

from __future__ import annotations

import asyncio
import builtins
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors
from google.genai import types
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda

from evalharness.cache import cache_key
from evalharness.cli import default_run_dir
from evalharness.providers import (
    GenerationConfig,
    ProviderError,
    RefusalError,
    TransientProviderError,
    make_provider,
)
from evalharness.providers.gemini import to_gemini_config
from evalharness.providers.langchain import LangChainProvider, gemini_chain

pytestmark = pytest.mark.filterwarnings("ignore:.*fixed sampling defaults")

CONFIG = GenerationConfig(max_output_tokens=256, thinking_level="minimal", seed=7)


def reply(
    *parts: types.Part, finish: types.FinishReason = types.FinishReason.STOP
) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        model_version="gemini-3.5-flash-lite",
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=list(parts)), finish_reason=finish
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=12,
            candidates_token_count=7,
            thoughts_token_count=30,
            total_token_count=49,
        ),
    )


def api_error(code: int) -> genai_errors.APIError:
    cls = genai_errors.ClientError if code < 500 else genai_errors.ServerError
    return cls(code, {"error": {"message": "boom", "status": "X"}})


def provider_for(
    result: Any, monkeypatch: pytest.MonkeyPatch, model: str = "gemini-3.5-flash-lite"
) -> tuple[LangChainProvider, list[dict[str, Any]]]:
    """The default chain, with only the network call replaced."""
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    calls: list[dict[str, Any]] = []

    async def generate_content(**request: Any) -> Any:
        calls.append(request)
        if isinstance(result, Exception):
            raise result
        return result

    def build(config: GenerationConfig) -> Runnable[dict[str, Any], Any]:
        chain: Any = gemini_chain(model, config)
        models = SimpleNamespace(generate_content=generate_content)
        chain.last.client = SimpleNamespace(aio=SimpleNamespace(models=models))
        return chain  # type: ignore[no-any-return]

    return LangChainProvider(build_chain=build), calls


def test_answer_and_token_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    thought = types.Part(text="hmm", thought=True)
    provider, _ = provider_for(reply(thought, types.Part(text="Answer: 18")), monkeypatch)
    result = asyncio.run(provider.complete("q", config=CONFIG))
    assert result.text == "Answer: 18"
    assert (result.input_tokens, result.output_tokens, result.thinking_tokens) == (12, 7, 30)
    assert result.finish_reason == "stop"
    assert result.model == "langchain:gemini-3.5-flash-lite"


def test_sends_the_same_settings_as_the_gemini_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    provider, calls = provider_for(reply(types.Part(text="ok")), monkeypatch)
    asyncio.run(provider.complete("q", system="Be brief.", config=CONFIG))
    sent, direct = calls[0]["config"], to_gemini_config(CONFIG, "Be brief.")
    for name in ("max_output_tokens", "seed"):
        assert getattr(sent, name) == getattr(direct, name), name
    assert sent.thinking_config.thinking_level == types.ThinkingLevel.MINIMAL
    assert sent.top_p is None and sent.top_k is None
    assert "Be brief." in str(sent.system_instruction)
    assert sent.http_options.retry_options.attempts == 1


@pytest.mark.parametrize(
    ("model", "sent"), [("gemini-3.5-flash", 0.0), ("gemini-3.5-flash-lite", None)]
)
def test_temperature_is_only_sent_to_models_that_use_it(
    model: str, sent: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Gemini ignores temperature on 3.5 Flash-Lite, so LangChain leaves it out.
    provider, calls = provider_for(reply(types.Part(text="ok")), monkeypatch, model=model)
    asyncio.run(provider.complete("q", config=CONFIG))
    assert calls[0]["config"].temperature == sent


def test_braces_in_a_question_are_sent_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    provider, calls = provider_for(reply(types.Part(text="ok")), monkeypatch)
    question = r"What is \frac{1}{2} of {x}?"
    asyncio.run(provider.complete(question))
    assert calls[0]["contents"][0].parts[0].text == question
    assert len(calls[0]["contents"]) == 1


def test_cut_off_answer_is_marked_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    result = reply(types.Part(text="First, 3"), finish=types.FinishReason.MAX_TOKENS)
    provider, _ = provider_for(result, monkeypatch)
    assert asyncio.run(provider.complete("q")).truncated


@pytest.mark.parametrize("code", [408, 429, 500, 503])
def test_temporary_errors_are_transient(code: int, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, calls = provider_for(api_error(code), monkeypatch)
    with pytest.raises(TransientProviderError):
        asyncio.run(provider.complete("q"))
    assert len(calls) == 1  # the runner retries, not LangChain


def test_lost_connection_is_transient(closed_port: int, monkeypatch: pytest.MonkeyPatch) -> None:
    # A real refused connection: which HTTP library raises it depends on the SDK version.
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", f"http://127.0.0.1:{closed_port}")
    with pytest.raises(TransientProviderError):
        asyncio.run(LangChainProvider().complete("q"))


@pytest.mark.parametrize("code", [400, 401, 404])
def test_other_errors_are_not_transient(code: int, monkeypatch: pytest.MonkeyPatch) -> None:
    provider, _ = provider_for(api_error(code), monkeypatch)
    with pytest.raises(ProviderError) as exc:
        asyncio.run(provider.complete("q"))
    assert not isinstance(exc.value, TransientProviderError)


@pytest.mark.parametrize("finish", [types.FinishReason.SAFETY, types.FinishReason.RECITATION])
def test_declined_answer_is_a_refusal(
    finish: types.FinishReason, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider, _ = provider_for(reply(finish=finish), monkeypatch)
    with pytest.raises(RefusalError):
        asyncio.run(provider.complete("q"))


def test_blocked_prompt_is_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    feedback = types.GenerateContentResponsePromptFeedback(block_reason=types.BlockedReason.SAFETY)
    blocked = types.GenerateContentResponse(prompt_feedback=feedback)
    provider, _ = provider_for(blocked, monkeypatch)
    with pytest.raises(RefusalError, match="blocked"):
        asyncio.run(provider.complete("q"))


def test_no_reply_times_out_as_transient() -> None:
    async def never_replies(_: Any) -> Any:
        await asyncio.sleep(60)

    provider = LangChainProvider(
        build_chain=lambda _: RunnableLambda(never_replies), timeout_s=0.01
    )
    with pytest.raises(TransientProviderError, match="no reply"):
        asyncio.run(provider.complete("q"))


def test_custom_chain() -> None:
    def answer(inputs: dict[str, Any]) -> AIMessage:
        return AIMessage(f"Answer: {len(inputs['prompt'])}")

    chain: Runnable[dict[str, Any], Any] = RunnableLambda(answer)
    provider = LangChainProvider("mine", build_chain=lambda _: chain)
    result = asyncio.run(provider.complete("four"))
    assert (result.text, result.model) == ("Answer: 4", "langchain:mine")


def test_chain_that_does_not_return_a_message() -> None:
    provider = LangChainProvider(build_chain=lambda _: RunnableLambda(lambda _: "text"))
    with pytest.raises(ProviderError, match="returned str"):
        asyncio.run(provider.complete("q"))


def test_never_shares_cached_answers_with_direct_calls() -> None:
    via_chain = make_provider("langchain:gemini-3.5-flash-lite").model
    assert via_chain != "gemini-3.5-flash-lite"
    assert cache_key(via_chain, "q", None, CONFIG) != cache_key(
        "gemini-3.5-flash-lite", "q", None, CONFIG
    )


def test_missing_package_names_the_install_command(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fail(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("langchain_core"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, *args, **kwargs)

    import evalharness.providers as providers

    monkeypatch.delitem(sys.modules, "evalharness.providers.langchain", raising=False)
    monkeypatch.delattr(providers, "langchain", raising=False)
    monkeypatch.setattr(builtins, "__import__", fail)
    with pytest.raises(ValueError, match=r"pip install -e"):
        make_provider("langchain")


def test_run_folder_does_not_overwrite_a_direct_run() -> None:
    direct = default_run_dir("set", "direct", "gemini:gemini-3.5-flash-lite")
    assert direct.parts == ("runs", "set", "direct")
    assert default_run_dir("set", "direct", "langchain:gemini-3.5-flash-lite") != direct
