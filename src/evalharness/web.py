"""``evalh serve``: a local page that runs both prompts and shows the answers as they arrive.

Answers go to the shared cache, but no run folder is written. The server uses the standard
library and only listens on this computer.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any

from evalharness.cache import CompletionCache
from evalharness.dataset import Item
from evalharness.prompts import DIRECT, STEP_BY_STEP
from evalharness.providers import Provider, make_provider
from evalharness.report import Run, compare_runs
from evalharness.runner import ItemResult, RunSummary, run_condition

PROVIDERS = ("gemini", "langchain")
CONDITIONS = (DIRECT, STEP_BY_STEP)
_LOCAL_HOSTS = {"127.0.0.1", "localhost"}
_MAX_BODY = 10_000


class BusyError(Exception):
    """A run is already going."""


class Dashboard:
    """Holds one run at a time. The page polls `snapshot` while it goes."""

    def __init__(
        self,
        items: Sequence[Item],
        evalset: str,
        *,
        cache_path: Path,
        rpm: float = 12,
        concurrency: int = 4,
        build_provider: Callable[[str], Provider] = make_provider,
    ) -> None:
        self.items = list(items)
        self.evalset = evalset
        self._positions = {item.id: i for i, item in enumerate(self.items)}
        self._cache_path = cache_path
        self._rpm = rpm
        self._concurrency = concurrency
        self._build_provider = build_provider
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._started = 0.0
        self._state: dict[str, Any] = {"run": 0, "status": "idle", "count": 0, "events": []}

    def info(self) -> dict[str, Any]:
        return {"evalset": self.evalset, "questions": len(self.items), "providers": PROVIDERS}

    def start(self, provider: str, count: int) -> None:
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}")
        if not 1 <= count <= len(self.items):
            raise ValueError(f"questions must be between 1 and {len(self.items)}")
        with self._lock:
            if self._state["status"] == "running":
                raise BusyError("a run is already going")
            self._started = time.monotonic()
            self._state = {
                "run": self._state["run"] + 1,
                "status": "running",
                "provider": provider,
                "count": count,
                "events": [],
            }
        self._thread = threading.Thread(target=self._work, args=(provider, count), daemon=True)
        self._thread.start()

    def wait(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def snapshot(self, run: int, after: int) -> dict[str, Any]:
        """The current state, with only the events the page hasn't seen yet."""
        with self._lock:
            state = dict(self._state)
            events = state["events"]
            first = after if run == state["run"] else 0
            state["events"] = events[first:]
            state["next"] = len(events)
            return state

    def _work(self, provider: str, count: int) -> None:
        try:
            result = asyncio.run(self._run(provider, self.items[:count]))
            update = {"status": "done", "result": result}
        except Exception as exc:  # shown on the page; the server keeps going
            update = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        with self._lock:
            self._state.update(update)

    async def _run(self, spec: str, items: list[Item]) -> dict[str, Any]:
        provider = self._build_provider(spec)
        runs, summaries = [], []
        with CompletionCache(self._cache_path) as cache:
            for condition in CONDITIONS:
                summary = await run_condition(
                    items,
                    condition,
                    provider,
                    cache=cache,
                    concurrency=self._concurrency,
                    min_interval_s=60 / self._rpm if self._rpm > 0 else 0.0,
                    on_result=self._record,
                )
                meta = {
                    "evalset": self.evalset,
                    "condition": condition.name,
                    "model": provider.model,
                }
                records = [r.to_json() for r in summary.results]
                runs.append(Run(Path(condition.name), meta, records))
                summaries.append(summary)
        return _result(runs, summaries)

    def _record(self, result: ItemResult) -> None:
        done, grade = result.completion, result.grade
        event = {
            "at": round(time.monotonic() - self._started, 1),
            "condition": result.condition,
            "id": result.item.id,
            "position": self._positions[result.item.id],
            "status": result.status,
            "correct": grade is not None and grade.correct,
            "extracted": None if grade is None or grade.extracted is None else str(grade.extracted),
            "reference": str(result.item.reference),
            "question": result.item.question,
            "response": None if done is None else done.text,
            "output_tokens": 0 if done is None else done.output_tokens,
            "cached": result.cached,
            "error": result.error,
        }
        with self._lock:
            self._state["events"].append(event)


def _result(runs: list[Run], summaries: list[RunSummary]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "model": runs[0].model,
        "calls": sum(s.calls for s in summaries),
        "cached": sum(s.cache_hits for s in summaries),
        "unanswered": sum(len(s.results) - s.count("ok") for s in summaries),
    }
    if any(s.count("ok") == 0 for s in summaries):
        return out  # nothing to compare
    c = compare_runs(*runs)
    out["comparison"] = {
        "paired": c.paired,
        "both": c.counts.both,
        "only_a": c.counts.only_a,
        "only_b": c.counts.only_b,
        "neither": c.counts.neither,
        "a": _accuracy(c.accuracy_a),
        "b": _accuracy(c.accuracy_b),
        "difference": c.bootstrap.difference,
        "low": c.bootstrap.low,
        "high": c.bootstrap.high,
        "p": c.mcnemar.p_value,
        "significant": c.significant,
    }
    return out


def _accuracy(interval: Any) -> dict[str, float]:
    return {"estimate": interval.estimate, "low": interval.low, "high": interval.high}


def make_server(dashboard: Dashboard, port: int) -> ThreadingHTTPServer:
    page = files("evalharness").joinpath("static/index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if not self._is_local():
                return
            path, _, query = self.path.partition("?")
            if path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif path == "/api/info":
                self._json(200, dashboard.info())
            elif path == "/api/state":
                run, _, after = query.partition(",")
                if run.isdecimal() and after.isdecimal():
                    self._json(200, dashboard.snapshot(int(run), int(after)))
                else:
                    self._json(400, {"error": "expected ?<run>,<events seen>"})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._is_local():
                return
            if self.path != "/api/run":
                self._json(404, {"error": "not found"})
                return
            # Browsers won't send this type to another site without asking first, so other
            # pages can't start a run and use up the API quota.
            if self.headers.get_content_type() != "application/json":
                self._json(415, {"error": "expected application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= _MAX_BODY:
                    raise ValueError("bad request size")
                body = json.loads(self.rfile.read(length))
                dashboard.start(str(body["provider"]), int(body["questions"]))
            except BusyError as exc:
                self._json(409, {"error": str(exc)})
            except (ValueError, KeyError, TypeError) as exc:
                self._json(400, {"error": str(exc)})
            else:
                self._json(202, {"ok": True})

        def _is_local(self) -> bool:
            """Refuse other host names, so a website can't point its own domain here."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if host in _LOCAL_HOSTS:
                return True
            self._json(403, {"error": "local access only"})
            return False

        def _json(self, status: int, body: dict[str, Any]) -> None:
            self._send(status, json.dumps(body).encode(), "application/json")

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass  # the page polls several times a second

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
