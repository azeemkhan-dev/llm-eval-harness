"""Command-line entry point: ``evalh``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from evalharness import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalh",
        description="Evaluate LLM math reasoning on GSM8K with paired significance tests.",
    )
    parser.add_argument("--version", action="version", version=f"evalh {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
