"""A resumable on-disk cache of model completions.

Each successful call is appended as one JSON line and flushed straight away, so a run
that is killed (or stopped by the daily quota) loses at most the line being written.
On the next start the file is read back, a torn last line is skipped, and only the
missing calls go to the model again.

Only successful completions are stored. A call that ran out of retries is not cached,
so a resumed run tries it again.

The key covers everything that can change the output: the model, the system prompt,
the prompt text and every generation setting.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import IO, Any

from evalharness.providers import Completion, GenerationConfig


def cache_key(model: str, prompt: str, system: str | None, config: GenerationConfig) -> str:
    payload = {
        "model": model,
        "system": system,
        "prompt": prompt,
        "config": dataclasses.asdict(config),
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _completion_to_json(completion: Completion) -> dict[str, Any]:
    return dataclasses.asdict(completion)


def _completion_from_json(raw: dict[str, Any]) -> Completion:
    fields = {f.name for f in dataclasses.fields(Completion)}
    return Completion(**{k: v for k, v in raw.items() if k in fields})


def _ends_with_newline(path: Path) -> bool:
    with path.open("rb") as fh:
        if fh.seek(0, 2) == 0:
            return True
        fh.seek(-1, 2)
        return fh.read(1) == b"\n"


class CompletionCache:
    """Append-only JSONL cache. Open it with ``with CompletionCache(path) as cache:``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._entries: dict[str, Completion] = {}
        self.skipped_lines = 0
        self._fh: IO[str] | None = None
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                    self._entries[raw["key"]] = _completion_from_json(raw["completion"])
                except (json.JSONDecodeError, KeyError, TypeError):
                    # Most likely the last line of a run that was killed mid-write.
                    self.skipped_lines += 1

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def get(self, key: str) -> Completion | None:
        return self._entries.get(key)

    def put(self, key: str, completion: Completion) -> None:
        if self._fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.path.open("a", encoding="utf-8", newline="\n")
            # A torn line has no newline at the end; start on a fresh line after it.
            if not _ends_with_newline(self.path):
                self._fh.write("\n")
        record = {"key": key, "completion": _completion_to_json(completion)}
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()
        self._entries[key] = completion

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> CompletionCache:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
