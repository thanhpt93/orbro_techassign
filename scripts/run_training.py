"""CLI for Phase 08 (Method 1): Fine-tuning selected model with smoke test and OOM recovery."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune the Validation-selected pretrained fire/smoke detector (E03)."
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run a short smoke test before full training.")
    parser.add_argument("--confirm-training", action="store_true", help="Explicit confirmation to launch training.")
    parser.add_argument("--config-dir", default=None, help="Path to YAML configuration directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.confirm_training and not args.smoke_test:
        print("Refusing to start long-running training without --confirm-training or --smoke-test.", file=sys.stderr)
        return 2
    print("[Stage 3 Pending] Phase 08 fine-tuning is scheduled for Stage 3.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
