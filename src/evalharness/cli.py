"""Command-line entry point: ``evalh``."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence

from evalharness import __version__
from evalharness.providers import GenerationConfig, ProviderError, make_provider


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalh",
        description="Evaluate LLM math reasoning on GSM8K with paired significance tests.",
    )
    parser.add_argument("--version", action="version", version=f"evalh {__version__}")
    sub = parser.add_subparsers(dest="command")

    ask = sub.add_parser("ask", help="send one prompt to a provider (a quick live check)")
    ask.add_argument("prompt")
    ask.add_argument("--provider", default="gemini", help="e.g. gemini, gemini:<model>, fake")
    ask.add_argument("--system", default=None)
    ask.add_argument("--max-output-tokens", type=int, default=1024)
    thinking = ask.add_mutually_exclusive_group()
    thinking.add_argument("--thinking-budget", type=int, default=None)
    thinking.add_argument("--thinking-level", default=None)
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ask":
        return _ask(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
