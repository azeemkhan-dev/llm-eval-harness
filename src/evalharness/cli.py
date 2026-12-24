"""Command-line entry point: ``evalh``."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from evalharness import __version__
from evalharness.cache import CompletionCache
from evalharness.dataset import (
    DEFAULT_DATA_PATH,
    GSM8K_TEST_SHA256,
    Dataset,
    DatasetError,
    fetch_gsm8k,
    load_evalset,
    load_gsm8k,
    make_evalset,
    save_evalset,
    select,
)
from evalharness.extraction import parse_number
from evalharness.grader import grade_text
from evalharness.judge import (
    JUDGE_CONFIG,
    JUDGE_PROMPT_VERSION,
    JUDGE_TEMPLATE,
    Judgement,
    judge_document,
    judge_run,
)
from evalharness.prompts import CONDITIONS, PROMPTS_VERSION, get_condition
from evalharness.providers import GenerationConfig, ProviderError, make_provider
from evalharness.report import (
    Document,
    ReportError,
    check_gate,
    compare_runs,
    comparison_document,
    family_document,
    load_run,
    run_document,
    summarize,
    to_html,
    to_markdown,
)
from evalharness.runner import ItemResult, RetryPolicy, run_condition
from evalharness.stats import minimum_detectable_effect
from evalharness.variants import (
    VariantSet,
    add_sentences,
    is_variant_file,
    load_distractors,
    load_exclusions,
    load_variant_set,
    make_number_swaps,
    save_variant_set,
    select_variants,
)
from evalharness.web import Dashboard, make_server

DEFAULT_CACHE_PATH = Path("runs/cache/completions.jsonl")
EXIT_STOPPED = 3  # the run stopped early on repeated rate-limit errors; rerun to resume
EXIT_GATE = 4  # a --fail-under or --fail-on-regression check failed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalh",
        description="Evaluate LLM math reasoning on GSM8K with paired significance tests.",
    )
    parser.add_argument("--version", action="version", version=f"evalh {__version__}")
    sub = parser.add_subparsers(dest="command")

    ask = sub.add_parser("ask", help="send one prompt to a provider (a quick live check)")
    ask.add_argument("prompt")
    ask.add_argument(
        "--provider", default="gemini", help="gemini, langchain or fake, plus :<model>"
    )
    ask.add_argument("--system", default=None)
    ask.add_argument("--max-output-tokens", type=int, default=1024)
    thinking = ask.add_mutually_exclusive_group()
    thinking.add_argument("--thinking-budget", type=int, default=None)
    thinking.add_argument("--thinking-level", default=None)

    fetch = sub.add_parser("fetch-data", help="download the GSM8K test split and check its hash")
    fetch.add_argument("--dest", type=Path, default=DEFAULT_DATA_PATH)

    sample = sub.add_parser("sample", help="draw a fixed-seed evaluation set of item indices")
    sample.add_argument("--n", type=int, default=200)
    sample.add_argument("--seed", type=int, required=True)
    sample.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    sample.add_argument("--out", type=Path, default=None, help="default: evalsets/<name>.json")

    swap = sub.add_parser("swap", help="put new numbers into the questions of an evaluation set")
    swap.add_argument("--evalset", type=Path, required=True)
    swap.add_argument("--seed", type=int, required=True)
    swap.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    swap.add_argument("--exclude", type=Path, default=None, help="JSON file: item index to reason")
    swap.add_argument("--out", type=Path, default=None, help="default: evalsets/<name>.json")
    swap.add_argument("--show", action="store_true", help="print each question before and after")

    distract = sub.add_parser(
        "distract", help="add an irrelevant sentence to each question of an evaluation set"
    )
    distract.add_argument("--evalset", type=Path, required=True)
    distract.add_argument(
        "--sentences", type=Path, required=True, help="JSON file: item index to sentence"
    )
    distract.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    distract.add_argument("--out", type=Path, default=None, help="default: evalsets/<name>.json")
    distract.add_argument(
        "--show", action="store_true", help="print each question before and after"
    )

    serve = sub.add_parser("serve", help="compare both prompts on a live local page")
    serve.add_argument(
        "--evalset", type=Path, default=Path("evalsets/gsm8k_test_200_seed2026.json")
    )
    serve.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    serve.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH)
    serve.add_argument("--rpm", type=float, default=12, help="max requests per minute (0 = no cap)")
    serve.add_argument("--concurrency", type=int, default=4)
    serve.add_argument("--port", type=int, default=8000)

    grade = sub.add_parser("grade", help="extract the answer from a response and grade it")
    grade.add_argument("text", help="the model's response")
    grade.add_argument("--reference", required=True, help="the correct answer, e.g. 18")

    run = sub.add_parser("run", help="run one prompt condition over an evaluation set")
    run.add_argument("--evalset", type=Path, required=True)
    run.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
    run.add_argument(
        "--provider", default="gemini", help="gemini, langchain or fake, plus :<model>"
    )
    run.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    run.add_argument("--limit", type=int, default=None, help="only the first N items")
    run.add_argument("--concurrency", type=int, default=4)
    run.add_argument("--rpm", type=float, default=0, help="max requests per minute (0 = no cap)")
    run.add_argument("--max-attempts", type=int, default=5)
    run.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH)
    run.add_argument(
        "--out", type=Path, default=None, help="default: runs/<evalset>/<condition>[_langchain]"
    )

    report = sub.add_parser("report", help="summarise one run as Markdown and/or HTML")
    report.add_argument("run_dir", type=Path, help="a folder written by `evalh run`")
    report.add_argument("--md", type=Path, default=None, help="write Markdown here")
    report.add_argument("--html", type=Path, default=None, help="write HTML here")
    report.add_argument("--max-failures", type=int, default=20, help="wrong items to list")
    report.add_argument(
        "--fail-under",
        type=float,
        default=None,
        metavar="PCT",
        help=f"exit {EXIT_GATE} unless the run is complete and accuracy is at least PCT%%",
    )

    compare = sub.add_parser("compare", help="compare two runs on the same items")
    compare.add_argument("run_a", type=Path, help="baseline run folder")
    compare.add_argument("run_b", type=Path, help="run folder to compare with the baseline")
    compare.add_argument("--md", type=Path, default=None, help="write Markdown here")
    compare.add_argument("--html", type=Path, default=None, help="write HTML here")
    compare.add_argument("--alpha", type=float, default=0.05)
    compare.add_argument("--resamples", type=int, default=10_000)
    compare.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    compare.add_argument(
        "--fail-on-regression",
        action="store_true",
        help=f"exit {EXIT_GATE} if B is significantly less accurate than A",
    )

    family = sub.add_parser(
        "compare-all", help="run several planned comparisons and correct for doing so (Holm)"
    )
    family.add_argument(
        "--pair",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("A", "B"),
        help="two run folders, baseline first; repeat for each comparison",
    )
    family.add_argument("--md", type=Path, default=None, help="write Markdown here")
    family.add_argument("--html", type=Path, default=None, help="write HTML here")
    family.add_argument("--alpha", type=float, default=0.05)
    family.add_argument("--resamples", type=int, default=10_000)
    family.add_argument("--seed", type=int, default=0, help="bootstrap seed")

    judge = sub.add_parser(
        "judge", help="have a model review a run's answers, and check it against the grader"
    )
    judge.add_argument("run_dir", type=Path, help="a folder written by `evalh run`")
    judge.add_argument(
        "--provider", default="gemini", help="gemini, langchain or fake, plus :<model>"
    )
    judge.add_argument("--concurrency", type=int, default=4)
    judge.add_argument("--rpm", type=float, default=0, help="max requests per minute (0 = no cap)")
    judge.add_argument("--max-attempts", type=int, default=5)
    judge.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH)
    judge.add_argument(
        "--only-wrong", action="store_true", help="judge only the answers the grader marked wrong"
    )
    judge.add_argument("--md", type=Path, default=None, help="write Markdown here")
    judge.add_argument("--html", type=Path, default=None, help="write HTML here")

    power = sub.add_parser(
        "power", help="smallest accuracy difference a paired run of N items can detect"
    )
    power.add_argument("--n", type=int, required=True, help="number of paired items")
    power.add_argument(
        "--discordant",
        type=float,
        required=True,
        help="expected share of items the two conditions disagree on, e.g. 0.15",
    )
    power.add_argument("--alpha", type=float, default=0.05)
    power.add_argument("--power", type=float, default=0.8, dest="target_power")
    return parser


def _ask(args: argparse.Namespace) -> int:
    config = GenerationConfig(
        max_output_tokens=args.max_output_tokens,
        thinking_budget=args.thinking_budget,
        thinking_level=args.thinking_level,
    )
    provider = make_provider(args.provider)
    try:
        result = asyncio.run(provider.complete(args.prompt, system=args.system, config=config))
    except ProviderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(result.text)
    print(
        f"[{result.model}] in={result.input_tokens} out={result.output_tokens} "
        f"thinking={result.thinking_tokens} finish={result.finish_reason} "
        f"latency={result.latency_s:.2f}s",
        file=sys.stderr,
    )
    return 0


def _fetch(args: argparse.Namespace) -> int:
    if fetch_gsm8k(args.dest):
        print(f"downloaded {args.dest} (sha256 ok)")
    else:
        print(f"{args.dest} is already present (sha256 ok)")
    return 0


def _sample(args: argparse.Namespace) -> int:
    dataset = load_gsm8k(args.data, expected_sha256=GSM8K_TEST_SHA256)
    evalset = make_evalset(dataset, args.n, args.seed)
    out = args.out or Path("evalsets") / f"{evalset.name}.json"
    save_evalset(evalset, out)
    print(f"wrote {out}: {len(evalset.indices)} of {len(dataset)} items, seed {args.seed}")
    return 0


def _show_variants(dataset: Dataset, variant_set: VariantSet) -> None:
    for item in select_variants(dataset, variant_set):
        before = dataset.items[item.index]
        print(f"{item.id}\n- {before.question}\n  = {before.reference}")
        print(f"+ {item.question}\n  = {item.reference}\n")


def _swap(args: argparse.Namespace) -> int:
    dataset = load_gsm8k(args.data)
    excluded = load_exclusions(args.exclude) if args.exclude is not None else {}
    variant_set = make_number_swaps(dataset, load_evalset(args.evalset), args.seed, excluded)
    out = args.out or Path("evalsets") / f"{variant_set.name}.json"
    save_variant_set(variant_set, out)
    if args.show:
        _show_variants(dataset, variant_set)
    print(f"wrote {out}: {len(variant_set.variants)} questions with new numbers")
    print(f"left out after reading: {len(excluded)}")
    for reason, count in sorted(variant_set.rejected.items(), key=lambda r: -r[1]):
        print(f"rejected, {reason}: {count}")
    return 0


def _distract(args: argparse.Namespace) -> int:
    dataset = load_gsm8k(args.data)
    evalset = load_evalset(args.evalset)
    variant_set = add_sentences(dataset, evalset, load_distractors(args.sentences))
    out = args.out or Path("evalsets") / f"{variant_set.name}.json"
    save_variant_set(variant_set, out)
    if args.show:
        _show_variants(dataset, variant_set)
    print(f"wrote {out}: {len(variant_set.variants)} questions with an irrelevant sentence")
    return 0


def _grade(args: argparse.Namespace) -> int:
    reference: Fraction = parse_number(args.reference)
    result = grade_text(args.text, reference)
    extracted = "-" if result.extracted is None else str(result.extracted)
    print(f"{result.reason}: extracted={extracted} via {result.method}, reference={reference}")
    return 0 if result.correct else 1


def _print_progress(result: ItemResult) -> None:
    if result.status == "ok" and result.grade is not None:
        mark = "cached" if result.cached else f"{result.attempts} call(s)"
        print(f"{result.item.id} {result.grade.reason} ({mark})", file=sys.stderr)
    elif result.status == "error":
        print(f"{result.item.id} error: {result.error}", file=sys.stderr)


def default_run_dir(evalset: str, condition: str, provider: str) -> Path:
    """LangChain runs get their own folder, so they never overwrite a direct run."""
    suffix = "_langchain" if provider.partition(":")[0] == "langchain" else ""
    return Path("runs") / evalset / f"{condition}{suffix}"


def _run(args: argparse.Namespace) -> int:
    condition = get_condition(args.condition)
    dataset = load_gsm8k(args.data)
    if is_variant_file(args.evalset):
        variant_set = load_variant_set(args.evalset)
        items = select_variants(dataset, variant_set)
        name, base, variant = variant_set.name, variant_set.base_evalset, variant_set.kind
    else:
        evalset = load_evalset(args.evalset)
        items = select(dataset, evalset)
        name, base, variant = evalset.name, evalset.name, None
    if args.limit is not None:
        items = items[: args.limit]
    provider = make_provider(args.provider)
    out_dir = args.out or default_run_dir(name, condition.name, args.provider)
    with CompletionCache(args.cache) as cache:
        if cache.skipped_lines:
            print(f"cache: skipped {cache.skipped_lines} unreadable line(s)", file=sys.stderr)
        summary = asyncio.run(
            run_condition(
                items,
                condition,
                provider,
                cache=cache,
                concurrency=args.concurrency,
                retry=RetryPolicy(max_attempts=args.max_attempts),
                min_interval_s=60 / args.rpm if args.rpm > 0 else 0.0,
                on_result=_print_progress,
            )
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for result in summary.results:
            fh.write(json.dumps(result.to_json(), ensure_ascii=False) + "\n")
    ok, errors, skipped = (summary.count(s) for s in ("ok", "error", "skipped"))
    meta = {
        "evalset": name,
        "base_evalset": base,
        "variant": variant,
        "dataset_sha256": dataset.sha256,
        "condition": condition.name,
        "prompts_version": PROMPTS_VERSION,
        "template": condition.template,
        "system": condition.system,
        "config": {
            "temperature": condition.config.temperature,
            "max_output_tokens": condition.config.max_output_tokens,
            "thinking_budget": condition.config.thinking_budget,
            "thinking_level": condition.config.thinking_level,
            "seed": condition.config.seed,
        },
        "model": provider.model,
        "items": len(items),
        "ok": ok,
        "errors": errors,
        "skipped": skipped,
        "correct": summary.correct,
        "cache_hits": summary.cache_hits,
        "calls": summary.calls,
        "stopped_early": summary.stopped_early,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"{condition.name} on {provider.model}: {summary.correct}/{ok} correct "
        f"({errors} errors, {skipped} skipped, {summary.cache_hits} from cache, "
        f"{summary.calls} calls) -> {out_dir}"
    )
    if summary.stopped_early:
        print("stopped early after repeated rate-limit errors; rerun to resume", file=sys.stderr)
        return EXIT_STOPPED
    return 0


def _serve(args: argparse.Namespace) -> int:
    evalset = load_evalset(args.evalset)
    dashboard = Dashboard(
        select(load_gsm8k(args.data), evalset),
        evalset.name,
        cache_path=args.cache,
        rpm=args.rpm,
        concurrency=args.concurrency,
    )
    server = make_server(dashboard, args.port)
    print(f"serving on http://127.0.0.1:{server.server_address[1]} (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _write_document(doc: Document, md_path: Path | None, html_path: Path | None) -> None:
    """Write the requested files; with neither, print the Markdown."""
    if md_path is None and html_path is None:
        print(to_markdown(doc))
        return
    for path, text in ((md_path, to_markdown(doc)), (html_path, to_html(doc))):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote {path}", file=sys.stderr)


def _report(args: argparse.Namespace) -> int:
    run = load_run(args.run_dir)
    _write_document(run_document(run, max_failures=args.max_failures), args.md, args.html)
    if args.fail_under is None:
        return 0
    gate = check_gate(summarize(run), args.fail_under)
    print(gate.message, file=sys.stderr)
    return 0 if gate.passed else EXIT_GATE


def _compare(args: argparse.Namespace) -> int:
    comparison = compare_runs(
        load_run(args.run_a),
        load_run(args.run_b),
        alpha=args.alpha,
        resamples=args.resamples,
        seed=args.seed,
    )
    _write_document(comparison_document(comparison), args.md, args.html)
    if args.fail_on_regression and comparison.regression:
        print(
            f"gate failed: {comparison.b.condition} is significantly less accurate "
            f"(p = {comparison.mcnemar.p_value:.4f})",
            file=sys.stderr,
        )
        return EXIT_GATE
    return 0


def _compare_all(args: argparse.Namespace) -> int:
    comparisons = [
        compare_runs(
            load_run(a), load_run(b), alpha=args.alpha, resamples=args.resamples, seed=args.seed
        )
        for a, b in args.pair
    ]
    _write_document(family_document(comparisons), args.md, args.html)
    return 0


def _print_judgement(result: Judgement) -> None:
    detail = result.error if result.status != "ok" else result.verdict or "unreadable reply"
    print(f"{result.id} {result.status}: {detail}", file=sys.stderr)


def _judge(args: argparse.Namespace) -> int:
    run = load_run(args.run_dir)
    provider = make_provider(args.provider)
    with CompletionCache(args.cache) as cache:
        summary = asyncio.run(
            judge_run(
                run,
                provider,
                cache=cache,
                concurrency=args.concurrency,
                retry=RetryPolicy(max_attempts=args.max_attempts),
                min_interval_s=60 / args.rpm if args.rpm > 0 else 0.0,
                only_wrong=args.only_wrong,
                on_judgement=_print_judgement,
            )
        )
    with (args.run_dir / "judge.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for judgement in summary.judgements:
            fh.write(json.dumps(judgement.to_json(), ensure_ascii=False) + "\n")
    meta = {
        "judge_model": provider.model,
        "judged_model": run.model,
        "prompt_version": JUDGE_PROMPT_VERSION,
        "template": JUDGE_TEMPLATE,
        "config": dataclasses.asdict(JUDGE_CONFIG),
        "only_wrong": args.only_wrong,
        "calls": summary.calls,
        "stopped_early": summary.stopped_early,
    }
    (args.run_dir / "judge_meta.json").write_text(
        json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    doc = judge_document(run, summary, provider.model, only_wrong=args.only_wrong)
    _write_document(doc, args.md, args.html)
    if summary.stopped_early:
        print("stopped early after repeated rate-limit errors; rerun to resume", file=sys.stderr)
        return EXIT_STOPPED
    return 0


def _power(args: argparse.Namespace) -> int:
    mde = minimum_detectable_effect(args.n, args.discordant, args.alpha, args.target_power)
    setting = (
        f"n={args.n}, discordant rate {args.discordant:.0%}, "
        f"alpha={args.alpha}, power={args.target_power:.0%}"
    )
    if mde is None:
        print(f"{setting}: no difference is detectable at this discordant rate")
        return 1
    print(f"{setting}: minimum detectable difference {mde * 100:.1f} percentage points")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    commands = {
        "ask": _ask,
        "fetch-data": _fetch,
        "sample": _sample,
        "swap": _swap,
        "distract": _distract,
        "grade": _grade,
        "run": _run,
        "serve": _serve,
        "report": _report,
        "compare": _compare,
        "compare-all": _compare_all,
        "judge": _judge,
        "power": _power,
    }
    if args.command not in commands:
        parser.print_help()
        return 0
    try:
        return commands[args.command](args)
    except (DatasetError, ReportError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
