"""CLI for Phase 08 (Methods 2 & 3): Threshold tuning and causal temporal smoothing."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Validation-only confidence threshold tuning (E04) and causal temporal smoothing (E05)."
    )
    parser.add_argument("--config-dir", default=None, help="Path to YAML configuration directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    print("[Stage 3 Pending] Phase 08 optimization pipeline is scheduled for Stage 3.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
