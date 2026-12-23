"""Turn run output into reports: one condition on its own, or two compared item by item.

A report is built once as plain sections, paragraphs and tables, then written out as
Markdown or as a self-contained HTML page. Both formats always say the same thing.

Accuracy is counted over the items that got an answer back (status ``ok``). Items that
errored or were skipped are listed separately rather than counted as wrong, and the CI
gate refuses to pass a run that has any of them, so a half-finished run can't sneak
through on a good partial score.
"""

from __future__ import annotations

import html
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from evalharness.stats import (
    BootstrapResult,
    Interval,
    McNemarResult,
    PairedCounts,
    clopper_pearson_interval,
    holm_adjust,
    mcnemar_exact,
    paired_bootstrap,
    paired_counts,
    wilson_interval,
)

REASONS = ("correct", "wrong", "no_answer", "truncated")
METHODS = ("answer_line", "boxed", "hashes", "last_number", "none")


class ReportError(Exception):
    """A run directory is missing, unreadable, or can't be compared with another."""


# --- loading ------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    path: Path
    meta: dict[str, Any]
    records: list[dict[str, Any]]

    @property
    def condition(self) -> str:
        return str(self.meta.get("condition", self.path.name))

    @property
    def model(self) -> str:
        return str(self.meta.get("model", "?"))

    @property
    def variant(self) -> str:
        return str(self.meta.get("variant") or "original")

    @property
    def base_evalset(self) -> str | None:
        """The evaluation set the questions come from, before any rewriting."""
        base = self.meta.get("base_evalset") or self.meta.get("evalset")
        return None if base is None else str(base)


def load_run(run_dir: Path) -> Run:
    """Read ``meta.json`` and ``results.jsonl`` from a directory written by ``evalh run``."""
    meta_path = run_dir / "meta.json"
    results_path = run_dir / "results.jsonl"
    for path in (meta_path, results_path):
        if not path.is_file():
            raise ReportError(f"{path} not found (is {run_dir} an `evalh run` output folder?)")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        lines = results_path.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines if line.strip()]
    except json.JSONDecodeError as exc:
        raise ReportError(f"{run_dir}: unreadable run output ({exc})") from exc
    if not isinstance(meta, dict) or not all(isinstance(r, dict) for r in records):
        raise ReportError(f"{run_dir}: unexpected run output format")
    return Run(run_dir, meta, records)


# --- one run ------------------------------------------------------------------------


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


@dataclass(frozen=True)
class RunStats:
    items: int
    ok: int
    errors: int
    skipped: int
    correct: int
    reasons: Counter[str]
    methods: Counter[str]
    mean_output_tokens: float | None
    mean_thinking_tokens: float | None
    mean_latency_s: float | None
    wilson: Interval | None
    clopper_pearson: Interval | None

    @property
    def accuracy(self) -> float | None:
        return self.correct / self.ok if self.ok else None

    @property
    def complete(self) -> bool:
        return self.ok == self.items


def summarize(run: Run) -> RunStats:
    ok = [r for r in run.records if r.get("status") == "ok"]
    correct = sum(bool(r.get("correct")) for r in ok)

    def numbers(key: str) -> list[float]:
        return [float(r[key]) for r in ok if isinstance(r.get(key), int | float)]

    return RunStats(
        items=len(run.records),
        ok=len(ok),
        errors=sum(r.get("status") == "error" for r in run.records),
        skipped=sum(r.get("status") == "skipped" for r in run.records),
        correct=correct,
        reasons=Counter(str(r.get("reason")) for r in ok),
        methods=Counter(str(r.get("method")) for r in ok),
        mean_output_tokens=_mean(numbers("output_tokens")),
        mean_thinking_tokens=_mean(numbers("thinking_tokens")),
        mean_latency_s=_mean(numbers("latency_s")),
        wilson=wilson_interval(correct, len(ok)) if ok else None,
        clopper_pearson=clopper_pearson_interval(correct, len(ok)) if ok else None,
    )


@dataclass(frozen=True)
class GateResult:
    passed: bool
    message: str


def check_gate(stats: RunStats, fail_under_pct: float) -> GateResult:
    """Pass only if the run is complete and its accuracy is at least `fail_under_pct`."""
    if not 0 <= fail_under_pct <= 100:
        raise ValueError(f"--fail-under must be between 0 and 100, got {fail_under_pct}")
    if not stats.complete:
        missing = stats.items - stats.ok
        return GateResult(False, f"gate failed: {missing} of {stats.items} items have no answer")
    accuracy = stats.accuracy
    if accuracy is None:
        return GateResult(False, "gate failed: the run has no items")
    pct = accuracy * 100
    if pct < fail_under_pct:
        return GateResult(False, f"gate failed: accuracy {pct:.1f}% < {fail_under_pct:g}%")
    return GateResult(True, f"gate passed: accuracy {pct:.1f}% >= {fail_under_pct:g}%")


# --- two runs -----------------------------------------------------------------------


@dataclass(frozen=True)
class Comparison:
    a: Run
    b: Run
    paired: int
    excluded: int
    counts: PairedCounts
    mcnemar: McNemarResult
    bootstrap: BootstrapResult
    accuracy_a: Interval
    accuracy_b: Interval
    alpha: float
    warnings: list[str] = field(default_factory=list)

    @property
    def significant(self) -> bool:
        return self.mcnemar.p_value < self.alpha

    @property
    def regression(self) -> bool:
        """B is significantly worse than A."""
        return self.significant and self.counts.only_a > self.counts.only_b


def compare_runs(
    a: Run,
    b: Run,
    *,
    alpha: float = 0.05,
    resamples: int = 10_000,
    seed: int = 0,
) -> Comparison:
    """Compare B with A on the items both runs answered.

    The runs must come from the same evaluation set. A run on rewritten questions can be
    compared with a run on the originals: each rewritten question is paired with its own
    original, and originals without a rewritten version are left out. The bootstrap
    resamples by source question (the GSM8K index).
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")
    for key, value_a, value_b in (
        ("evalset", a.base_evalset, b.base_evalset),
        ("dataset_sha256", a.meta.get("dataset_sha256"), b.meta.get("dataset_sha256")),
    ):
        if value_a != value_b:
            raise ReportError(
                f"runs differ in {key}: {value_a!r} vs {value_b!r}; "
                "only runs on the same evaluation set can be paired"
            )
    warnings = []
    if a.model != b.model:
        warnings.append(f"The runs used different models ({a.model} and {b.model}).")

    # Rewritten questions have their own ids, so those pair up by GSM8K index instead.
    key = "id" if a.variant == b.variant else "index"
    in_a, in_b = ({r[key] for r in run.records} for run in (a, b))
    all_ids = in_a | in_b
    if a.variant != b.variant:
        if a.condition != b.condition:
            warnings.append(
                f"The prompts differ too ({a.condition} and {b.condition}), so a gap can't be "
                "put down to the questions alone."
            )
        all_ids = in_a & in_b
        unmatched = len(in_a ^ in_b)
        if unmatched:
            warnings.append(
                f"{unmatched} question(s) are only in one of the two sets and are left out. "
                "Both accuracies cover the questions the sets share."
            )
    ok_a = {r[key]: r for r in a.records if r.get("status") == "ok"}
    ok_b = {r[key]: r for r in b.records if r.get("status") == "ok"}
    ids = sorted(ok_a.keys() & ok_b.keys())
    if not ids:
        raise ReportError("the two runs have no answered items in common")
    excluded = len(all_ids) - len(ids)
    if excluded:
        warnings.append(
            f"{excluded} item(s) are left out because at least one run has no answer for them."
        )

    xs = [bool(ok_a[i].get("correct")) for i in ids]
    ys = [bool(ok_b[i].get("correct")) for i in ids]
    clusters = [ok_a[i].get("index", i) for i in ids]
    counts = paired_counts(xs, ys)
    return Comparison(
        a=a,
        b=b,
        paired=len(ids),
        excluded=excluded,
        counts=counts,
        mcnemar=mcnemar_exact(counts.only_a, counts.only_b),
        bootstrap=paired_bootstrap(xs, ys, clusters=clusters, resamples=resamples, seed=seed),
        accuracy_a=wilson_interval(sum(xs), len(xs)),
        accuracy_b=wilson_interval(sum(ys), len(ys)),
        alpha=alpha,
        warnings=warnings,
    )


# --- document model -----------------------------------------------------------------


@dataclass(frozen=True)
class Table:
    headers: list[str]
    rows: list[list[str]]


Block = str | Table


@dataclass(frozen=True)
class Section:
    title: str
    blocks: list[Block]


@dataclass(frozen=True)
class Document:
    title: str
    sections: list[Section]


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x * 100:.1f}%"


def _interval(iv: Interval | None) -> str:
    return "-" if iv is None else f"{iv.low * 100:.1f}% to {iv.high * 100:.1f}%"


def _num(x: float | None, digits: int = 1) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _share(count: int, total: int) -> str:
    return f"{count} ({count / total * 100:.1f}%)" if total else str(count)


def _setup_table(run: Run) -> Table:
    config = run.meta.get("config", {})
    rows = [
        ["Evaluation set", str(run.meta.get("evalset", "?"))],
        ["Questions", run.variant],
        ["Condition", run.condition],
        ["Model", run.model],
        ["Prompts version", str(run.meta.get("prompts_version", "?"))],
        ["Thinking level", str(config.get("thinking_level"))],
        ["Max output tokens", str(config.get("max_output_tokens"))],
    ]
    return Table(["Setting", "Value"], rows)


def run_document(run: Run, *, max_failures: int = 20) -> Document:
    stats = summarize(run)
    accuracy = Table(
        ["Measure", "Value"],
        [
            ["Items", str(stats.items)],
            ["Answered", str(stats.ok)],
            ["Errors", str(stats.errors)],
            ["Skipped", str(stats.skipped)],
            ["Correct", str(stats.correct)],
            ["Accuracy", _pct(stats.accuracy)],
            ["95% Wilson interval", _interval(stats.wilson)],
            ["95% Clopper-Pearson interval", _interval(stats.clopper_pearson)],
        ],
    )
    summary_blocks: list[Block] = [accuracy]
    if not stats.complete:
        summary_blocks.append(
            f"This run is incomplete: {stats.items - stats.ok} item(s) have no answer. "
            "Accuracy covers answered items only. Rerun the same command to fill the gaps."
        )

    reasons = Table(
        ["Outcome", "Items"],
        [[reason, _share(stats.reasons[reason], stats.ok)] for reason in REASONS],
    )
    methods = Table(
        ["Found by", "Items"],
        [[method, _share(stats.methods[method], stats.ok)] for method in METHODS],
    )
    cost = Table(
        ["Measure", "Mean per item"],
        [
            ["Output tokens", _num(stats.mean_output_tokens)],
            ["Thinking tokens", _num(stats.mean_thinking_tokens)],
            ["Latency (s)", _num(stats.mean_latency_s, 2)],
        ],
    )
    failures = [r for r in run.records if not (r.get("status") == "ok" and r.get("correct"))]
    failure_rows = [
        [
            str(r.get("id")),
            str(r.get("reason") or r.get("status")),
            str(r.get("reference")),
            str(r.get("extracted") or "-"),
            str(r.get("method") or "-"),
        ]
        for r in failures[:max_failures]
    ]
    failure_blocks: list[Block] = []
    if failure_rows:
        failure_blocks.append(
            Table(["Item", "Outcome", "Reference", "Extracted", "Found by"], failure_rows)
        )
        if len(failures) > max_failures:
            failure_blocks.append(f"Showing {max_failures} of {len(failures)}.")
    else:
        failure_blocks.append("None.")

    return Document(
        f"Run report: {run.condition} on {run.model}",
        [
            Section("Setup", [_setup_table(run)]),
            Section("Accuracy", summary_blocks),
            Section(
                "How answers were graded",
                [
                    reasons,
                    methods,
                    "An answer found by last_number is the harness's guess at what the model "
                    "meant. If many answers were found that way, read some of the responses.",
                ],
            ),
            Section("Cost", [cost]),
            Section("Items not answered correctly", failure_blocks),
        ],
    )


def comparison_document(c: Comparison) -> Document:
    name_a, name_b = c.a.condition, c.b.condition
    if c.a.variant != c.b.variant:
        name_a, name_b = f"{name_a} ({c.a.variant})", f"{name_b} ({c.b.variant})"
    if name_a == name_b:
        name_a, name_b = f"A ({name_a})", f"B ({name_b})"
    level = f"{(1 - c.alpha) * 100:g}%"
    diff = c.bootstrap.difference * 100
    if c.significant:
        better = name_b if diff > 0 else name_a
        verdict = (
            f"{better} is more accurate, by {abs(diff):.1f} points. McNemar's exact test "
            f"gives p = {c.mcnemar.p_value:.4f}, below the {c.alpha:g} threshold."
        )
    else:
        verdict = (
            f"No significant difference: p = {c.mcnemar.p_value:.4f} is not below "
            f"{c.alpha:g}. The observed gap of {diff:+.1f} points could be chance at this "
            "sample size, so neither condition is declared the winner."
        )

    overview = Table(
        ["Condition", "Model", "Correct", "Accuracy", "95% Wilson interval"],
        [
            [
                name_a,
                c.a.model,
                f"{c.counts.both + c.counts.only_a}/{c.paired}",
                _pct(c.accuracy_a.estimate),
                _interval(c.accuracy_a),
            ],
            [
                name_b,
                c.b.model,
                f"{c.counts.both + c.counts.only_b}/{c.paired}",
                _pct(c.accuracy_b.estimate),
                _interval(c.accuracy_b),
            ],
        ],
    )
    table_2x2 = Table(
        ["", f"{name_b} right", f"{name_b} wrong"],
        [
            [f"{name_a} right", str(c.counts.both), str(c.counts.only_a)],
            [f"{name_a} wrong", str(c.counts.only_b), str(c.counts.neither)],
        ],
    )
    tests = Table(
        ["Measure", "Value"],
        [
            ["Paired items", str(c.paired)],
            ["Items where the two disagree", _share(c.counts.discordant, c.paired)],
            [f"Difference ({name_b} minus {name_a})", f"{diff:+.1f} points"],
            [
                f"{level} paired bootstrap interval",
                f"{c.bootstrap.low * 100:+.1f} to {c.bootstrap.high * 100:+.1f} points",
            ],
            ["McNemar exact p-value", f"{c.mcnemar.p_value:.4f}"],
        ],
    )
    notes: list[Block] = [
        f"The bootstrap used {c.bootstrap.resamples:,} resamples of "
        f"{c.bootstrap.clusters} source questions."
    ]
    notes.extend(c.warnings)
    return Document(
        f"Comparison: {name_a} vs {name_b}",
        [
            Section("Result", [verdict, overview]),
            Section("Paired outcomes", [table_2x2]),
            Section("Tests", [tests, *notes]),
        ],
    )


def family_document(comparisons: list[Comparison]) -> Document:
    """Several planned comparisons in one table, with Holm-adjusted p-values."""
    if not comparisons:
        raise ReportError("no comparisons given")
    alpha = comparisons[0].alpha
    adjusted = holm_adjust([c.mcnemar.p_value for c in comparisons])
    rows = []
    notes: list[Block] = []
    for number, (c, p) in enumerate(zip(comparisons, adjusted, strict=True), 1):
        b = c.bootstrap
        rows.append(
            [
                str(number),
                f"{c.a.condition} ({c.a.variant})",
                f"{c.b.condition} ({c.b.variant})",
                str(c.paired),
                _pct(c.accuracy_a.estimate),
                _pct(c.accuracy_b.estimate),
                f"{b.difference * 100:+.1f} ({b.low * 100:+.1f} to {b.high * 100:+.1f})",
                f"{c.counts.only_a} / {c.counts.only_b}",
                f"{c.mcnemar.p_value:.4f}",
                f"{p:.4f}",
                "yes" if p < alpha else "no",
            ]
        )
        notes += [f"Comparison {number}: {warning}" for warning in c.warnings]
    headers = ["#", "A", "B", "Pairs", "A correct", "B correct", "B minus A, points (95% interval)"]
    headers += ["Only A right / only B right", "p", "Holm p", "Significant"]
    return Document(
        f"{len(comparisons)} planned comparisons",
        [
            Section(
                "Results",
                [
                    Table(headers, rows),
                    f"p is McNemar's exact test. Significant means the Holm-adjusted p is below "
                    f"{alpha:g}, which allows for running {len(comparisons)} tests. The bootstrap "
                    "intervals are not adjusted. A result that isn't significant doesn't show "
                    "that there is no difference.",
                    *notes,
                ],
            )
        ],
    )


# --- rendering ----------------------------------------------------------------------


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(doc: Document) -> str:
    out = [f"# {doc.title}", ""]
    for section in doc.sections:
        out += [f"## {section.title}", ""]
        for block in section.blocks:
            if isinstance(block, Table):
                out.append("| " + " | ".join(_md_cell(h) for h in block.headers) + " |")
                out.append("|" + "---|" * len(block.headers))
                for row in block.rows:
                    out.append("| " + " | ".join(_md_cell(c) for c in row) + " |")
            else:
                out.append(block)
            out.append("")
    return "\n".join(out)


_CSS = """
body { font: 15px/1.5 system-ui, sans-serif; max-width: 52rem; margin: 2rem auto;
       padding: 0 1rem; color: #1d1d1f; }
h1 { font-size: 1.5rem; } h2 { font-size: 1.15rem; margin-top: 2rem; }
table { border-collapse: collapse; margin: 0.75rem 0; }
th, td { border: 1px solid #d0d0d5; padding: 0.3rem 0.7rem; text-align: left; }
th { background: #f3f3f6; }
td { font-variant-numeric: tabular-nums; }
""".strip()


def to_html(doc: Document) -> str:
    esc = html.escape
    out = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{esc(doc.title)}</title>",
        f"<style>\n{_CSS}\n</style>",
        "</head>",
        "<body>",
        f"<h1>{esc(doc.title)}</h1>",
    ]
    for section in doc.sections:
        out.append(f"<h2>{esc(section.title)}</h2>")
        for block in section.blocks:
            if isinstance(block, Table):
                out.append("<table>")
                out.append("<tr>" + "".join(f"<th>{esc(h)}</th>" for h in block.headers) + "</tr>")
                for row in block.rows:
                    out.append("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in row) + "</tr>")
                out.append("</table>")
            else:
                out.append(f"<p>{esc(block)}</p>")
    out += ["</body>", "</html>", ""]
    return "\n".join(out)
