"""The live page's server, offline with the fake provider."""

from __future__ import annotations

import http.client
import json
import threading
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from evalharness.dataset import Item
from evalharness.providers import FakeProvider, ProviderError
from evalharness.web import BusyError, Dashboard, make_server

ITEMS = [
    Item(index=i, question=f"Question {i}?", solution="", reference=Fraction(i)) for i in range(4)
]


def respond(prompt: str) -> str:
    """Right on every question step by step, and on the first two directly."""
    number = int(prompt.split("?")[0].split()[1])
    return f"Answer: {number if 'step by step' in prompt or number < 2 else 99}"


def dashboard(tmp_path: Path, provider: Any = None) -> Dashboard:
    fake = provider or FakeProvider(respond)
    return Dashboard(
        ITEMS, "tiny", cache_path=tmp_path / "cache.jsonl", rpm=0, build_provider=lambda _: fake
    )


def test_runs_both_prompts_and_compares_them(tmp_path: Path) -> None:
    board = dashboard(tmp_path)
    board.start("gemini", 4)
    board.wait(10)
    state = board.snapshot(0, 0)
    assert state["status"] == "done"
    assert [e["condition"] for e in state["events"]] == ["direct"] * 4 + ["step_by_step"] * 4
    result = state["result"]
    assert (result["calls"], result["cached"], result["unanswered"]) == (8, 0, 0)
    c = result["comparison"]
    assert (c["both"], c["only_a"], c["only_b"], c["neither"]) == (2, 0, 2, 0)
    assert c["difference"] == 0.5
    assert c["p"] == 0.5 and not c["significant"]


def test_second_run_comes_from_the_cache(tmp_path: Path) -> None:
    board = dashboard(tmp_path)
    for _ in range(2):
        board.start("gemini", 2)
        board.wait(10)
    state = board.snapshot(2, 0)
    assert state["run"] == 2
    assert (state["result"]["calls"], state["result"]["cached"]) == (0, 4)


def test_snapshot_sends_only_new_events(tmp_path: Path) -> None:
    board = dashboard(tmp_path)
    board.start("gemini", 4)
    board.wait(10)
    assert len(board.snapshot(1, 6)["events"]) == 2
    assert len(board.snapshot(0, 6)["events"]) == 8  # the page was showing an older run


def test_errors_are_reported_not_compared(tmp_path: Path) -> None:
    board = dashboard(tmp_path, FakeProvider(respond, failures=[ProviderError("bad key")] * 8))
    board.start("gemini", 4)
    board.wait(10)
    state = board.snapshot(1, 0)
    assert state["result"]["unanswered"] == 8
    assert "comparison" not in state["result"]
    assert "bad key" in state["events"][0]["error"]


def test_a_provider_that_cannot_start_fails_the_run_only(tmp_path: Path) -> None:
    def broken(_: str) -> Any:
        raise ValueError("no key")

    board = Dashboard(ITEMS, "tiny", cache_path=tmp_path / "c.jsonl", build_provider=broken)
    board.start("gemini", 1)
    board.wait(10)
    assert board.snapshot(1, 0)["error"] == "ValueError: no key"


def test_one_run_at_a_time(tmp_path: Path) -> None:
    release = threading.Event()

    def slow(prompt: str) -> str:
        release.wait(10)
        return respond(prompt)

    board = dashboard(tmp_path, FakeProvider(slow))
    board.start("gemini", 1)
    try:
        with pytest.raises(BusyError):
            board.start("gemini", 1)
    finally:
        release.set()
        board.wait(10)


@pytest.fixture
def server(tmp_path: Path) -> Iterator[tuple[Dashboard, int]]:
    board = dashboard(tmp_path)
    http_server = make_server(board, 0)
    thread = threading.Thread(target=http_server.serve_forever, daemon=True)
    thread.start()
    yield board, http_server.server_address[1]
    http_server.shutdown()
    http_server.server_close()
    thread.join(5)


def call(
    port: int, method: str, path: str, body: Any = None, headers: dict[str, str] | None = None
) -> tuple[int, bytes]:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    data = None if body is None else json.dumps(body)
    connection.request(method, path, data, headers or {})
    response = connection.getresponse()
    result = response.status, response.read()
    connection.close()
    return result


JSON = {"Content-Type": "application/json"}


def test_page_and_run_over_http(server: tuple[Dashboard, int]) -> None:
    board, port = server
    status, page = call(port, "GET", "/")
    assert status == 200 and b"LLM Eval Harness" in page
    assert json.loads(call(port, "GET", "/api/info")[1])["questions"] == 4
    assert call(port, "POST", "/api/run", {"provider": "gemini", "questions": 2}, JSON)[0] == 202
    board.wait(10)
    assert json.loads(call(port, "GET", "/api/state?0,0")[1])["status"] == "done"


@pytest.mark.parametrize(
    "body",
    [{"provider": "other", "questions": 1}, {"provider": "gemini", "questions": 5}, {}, []],
)
def test_bad_requests_are_refused(server: tuple[Dashboard, int], body: Any) -> None:
    assert call(server[1], "POST", "/api/run", body, JSON)[0] == 400


def test_other_sites_cannot_start_a_run(server: tuple[Dashboard, int]) -> None:
    board, port = server
    body = {"provider": "gemini", "questions": 1}
    assert call(port, "POST", "/api/run", body, {"Content-Type": "text/plain"})[0] == 415
    assert call(port, "POST", "/api/run", body, {**JSON, "Host": "evil.example"})[0] == 403
    assert board.snapshot(0, 0)["status"] == "idle"
