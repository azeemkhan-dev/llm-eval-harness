"""An offline provider for tests and CI.

It answers from a function or a lookup table, can replay scripted failures, and records
every call so tests can check exactly what the harness sent.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from evalharness.providers.base import DEFAULT_CONFIG, Completion, GenerationConfig

Responder = Callable[[str], str]


@dataclass(frozen=True)
class FakeCall:
    prompt: str
    system: str | None
    config: GenerationConfig


class FakeProvider:
    """Deterministic stand-in for a real model.

    `responder` is either a function of the prompt or a mapping from prompt to answer.
    Prompts missing from a mapping get `default`. `failures` is a queue of exceptions
    raised, in order, before answers are returned again.
    """

    def __init__(
        self,
        responder: Responder | Mapping[str, str] | None = None,
        *,
        model: str = "fake",
        default: str = "",
        failures: list[Exception] | None = None,
    ) -> None:
        if responder is None:
            self._respond: Responder = lambda _prompt: default
        elif callable(responder):
            self._respond = responder
        else:
            table = dict(responder)
            self._respond = lambda prompt: table.get(prompt, default)
        self._model = model
        self._failures = list(failures or [])
        self.calls: list[FakeCall] = []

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
        self.calls.append(FakeCall(prompt=prompt, system=system, config=config))
        if self._failures:
            raise self._failures.pop(0)
        text = self._respond(prompt)
        return Completion(
            text=text,
            model=self._model,
            input_tokens=len(prompt.split()),
            output_tokens=len(text.split()),
        )
