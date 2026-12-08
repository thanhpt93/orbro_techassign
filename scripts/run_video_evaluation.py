"""CLI for Phase 09: Video metadata extraction, event-level evaluation, and demo rendering."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate fire/smoke detection on local MP4/AVI surveillance videos."
    )
    parser.add_argument("--videos-dir", default=None, help="Directory containing input MP4/AVI videos.")
    parser.add_argument("--ground-truth", default=None, help="Optional CSV with video event Ground Truth.")
    parser.add_argument("--config-dir", default=None, help="Path to YAML configuration directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    build_parser().parse_args(argv)
    print("[Stage 4 Pending] Phase 09 video evaluation is scheduled for Stage 4.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
