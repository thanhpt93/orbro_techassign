"""CLI orchestrator with strict stage gates (never starts training or Test access silently)."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run staged ORBRO-Fire-Smoke-Detection-A1 pipeline with explicit safety gates."
    )
    parser.add_argument(
        "--stage",
        choices=["environment", "audit", "validation", "final-test"],
        required=True,
        help=(
            "Pipeline stage to execute. 'validation' never accesses the frozen Test split; "
            "'final-test' requires --confirm-frozen-test."
        ),
    )
    parser.add_argument(
        "--allow-training",
        action="store_true",
        help="Explicit opt-in required before launching fine-tuning.",
    )
    parser.add_argument(
        "--confirm-frozen-test",
        action="store_true",
        help="Explicit opt-in required to evaluate final configurations on the frozen Test set.",
    )
    parser.add_argument("--dataset-root", default=None, help="Override raw dataset directory path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.stage == "environment":
        from scripts.check_environment import main as check_env_main

        return check_env_main([])
    if args.stage == "audit":
        from scripts.prepare_dataset import main as prep_main

        cli_args = ["--audit-only"]
        if args.dataset_root:
            cli_args.extend(["--dataset-root", args.dataset_root])
        return prep_main(cli_args)
    if args.stage == "final-test" and not args.confirm_frozen_test:
        print(
            "Refusing to run 'final-test' stage without explicit --confirm-frozen-test flag.",
            file=sys.stderr,
        )
        return 2
    print(
        f"[Stage '{args.stage}' Pending] Full multi-stage orchestration will activate after "
        "Stages 2-4 modules are implemented.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
