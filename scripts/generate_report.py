"""CLI for Phase 12: Automated report generation from measured experiment outputs."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate reports/A1_Report.md and comparison JSON/CSV summaries from actual result files."
    )
    parser.add_argument("--config-dir", default=None, help="Path to YAML configuration directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    print("[Stage 4 Pending] Phase 12 report generator is scheduled for Stage 4.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
