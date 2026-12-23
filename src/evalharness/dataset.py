"""GSM8K loading, a hash-checked download, and fixed-seed evaluation subsets.

The dataset file is gitignored (it lives under ``data/``). The repo keeps the
evaluation set instead: the item indices a run uses and the SHA-256 of the file they
come from. Loading refuses a file whose hash does not match, so every run uses the
same file.
"""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import IO, Any

from evalharness.extraction import parse_number

# openai/grade-school-math, MIT licence. Pinned to the last commit that changed the
# test split, so the URL and the hash below always match.
GSM8K_COMMIT = "b0bb162abedc65e1fdd8e93ed090fd7598ee68bc"
GSM8K_TEST_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    f"{GSM8K_COMMIT}/grade_school_math/data/test.jsonl"
)
GSM8K_TEST_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
GSM8K_TEST_SIZE = 1319
DEFAULT_DATA_PATH = Path("data/gsm8k/test.jsonl")


class DatasetError(ValueError):
    """The dataset file or an evaluation set is missing, malformed or does not match."""


@dataclass(frozen=True)
class Item:
    """One GSM8K problem. `index` is its line number in the test file (0-based)."""

    index: int
    question: str
    solution: str  # the worked solution, with <<a*b=c>> calculator notes and "#### N"
    reference: Fraction
    variant: str | None = None  # e.g. "number_swap" if the question was rewritten

    @property
    def id(self) -> str:
        suffix = f"-{self.variant}" if self.variant else ""
        return f"gsm8k-test-{self.index:04d}{suffix}"


@dataclass(frozen=True)
class Dataset:
    items: tuple[Item, ...]
    sha256: str
    path: Path

    def __len__(self) -> int:
        return len(self.items)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_reference(solution: str) -> Fraction:
    """The gold answer after ``####``. GSM8K writes some with commas (``1,450,000``)."""
    _, sep, tail = solution.rpartition("####")
    if not sep:
        raise DatasetError("solution has no '#### <answer>' line")
    token = tail.strip().replace("\u2212", "-")
    try:
        return parse_number(token)
    except (ValueError, ZeroDivisionError) as exc:
        raise DatasetError(f"reference answer {token!r} is not a number") from exc


def load_gsm8k(path: Path = DEFAULT_DATA_PATH, *, expected_sha256: str | None = None) -> Dataset:
    """Read a GSM8K JSONL file. Pass `expected_sha256` to refuse any other file."""
    if not path.exists():
        raise DatasetError(f"{path} not found; run `evalh fetch-data` first")
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise DatasetError(f"{path} has sha256 {digest}, expected {expected_sha256}")
    items: list[Item] = []
    with path.open(encoding="utf-8") as fh:
        for index, line in enumerate(fh):
            try:
                row = json.loads(line)
                question, solution = row["question"], row["answer"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise DatasetError(f"{path}:{index + 1}: not a GSM8K row") from exc
            try:
                reference = parse_reference(solution)
            except DatasetError as exc:
                raise DatasetError(f"{path}:{index + 1}: {exc}") from exc
            items.append(Item(index, question, solution, reference))
    return Dataset(tuple(items), digest, path)


Opener = Callable[[str], IO[bytes]]


def _open_url(url: str) -> IO[bytes]:
    response: IO[bytes] = urllib.request.urlopen(url, timeout=60)  # pinned https URL
    return response


def fetch_gsm8k(
    dest: Path = DEFAULT_DATA_PATH,
    *,
    url: str = GSM8K_TEST_URL,
    expected_sha256: str = GSM8K_TEST_SHA256,
    opener: Opener = _open_url,
) -> bool:
    """Download the test split to `dest` and check its hash.

    Returns False without downloading if `dest` already holds the right file. The
    download goes to a temporary name and only replaces `dest` once the hash matches.
    """
    if dest.exists() and sha256_file(dest) == expected_sha256:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with opener(url) as response:
        tmp.write_bytes(response.read())
    digest = sha256_file(tmp)
    if digest != expected_sha256:
        tmp.unlink()
        raise DatasetError(f"downloaded file has sha256 {digest}, expected {expected_sha256}")
    tmp.replace(dest)
    return True


@dataclass(frozen=True)
class EvalSet:
    """A fixed subset of a dataset: which items a run uses, and which file they index."""

    name: str
    dataset_sha256: str
    seed: int
    indices: tuple[int, ...]

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dataset": "gsm8k/test.jsonl",
            "dataset_sha256": self.dataset_sha256,
            "seed": self.seed,
            "size": len(self.indices),
            "indices": list(self.indices),
        }


def make_evalset(dataset: Dataset, n: int, seed: int) -> EvalSet:
    """Draw `n` distinct items with `random.Random(seed)`; indices are stored sorted."""
    if not 0 < n <= len(dataset):
        raise DatasetError(f"cannot sample {n} items from {len(dataset)}")
    indices = sorted(random.Random(seed).sample(range(len(dataset)), n))
    return EvalSet(f"gsm8k_test_{n}_seed{seed}", dataset.sha256, seed, tuple(indices))


def save_evalset(evalset: EvalSet, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evalset.to_json(), indent=1) + "\n", encoding="utf-8", newline="\n")


def load_evalset(path: Path) -> EvalSet:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        indices = tuple(int(i) for i in raw["indices"])
        evalset = EvalSet(raw["name"], raw["dataset_sha256"], int(raw["seed"]), indices)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise DatasetError(f"{path}: not a valid evaluation set") from exc
    if len(set(indices)) != len(indices):
        raise DatasetError(f"{path}: duplicate indices")
    return evalset


def select(dataset: Dataset, evalset: EvalSet) -> list[Item]:
    """The items of `evalset`, refusing a dataset file other than the one it was drawn from."""
    if dataset.sha256 != evalset.dataset_sha256:
        raise DatasetError(
            f"evaluation set {evalset.name} was drawn from sha256 {evalset.dataset_sha256}, "
            f"but {dataset.path} has {dataset.sha256}"
        )
    out_of_range = [i for i in evalset.indices if not 0 <= i < len(dataset)]
    if out_of_range:
        raise DatasetError(f"indices out of range: {out_of_range[:5]}")
    return [dataset.items[i] for i in evalset.indices]
