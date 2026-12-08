"""CLI for Phase 04 & 05: Pretrained baseline evaluation (E01, E02) and Validation model selection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fire_smoke.config import load_config
from fire_smoke.evaluate import run_baseline_model_selection
from fire_smoke.utils.io import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate verified pretrained 2-class fire/smoke detection candidates (E01, E02) "
            "using class-aware one-to-one matching and COCO 101-point ranked AP."
        )
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
        help="Dataset split to evaluate (default: val; 'test' requires --confirm-frozen-test).",
    )
    parser.add_argument(
        "--confirm-frozen-test",
        action="store_true",
        help="Explicit opt-in required to evaluate on the frozen Test split.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default=None,
        help="Override execution device (default: from configs/evaluation.yaml).",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Path to YAML configuration directory (default: configs/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for baseline artifacts (default: results/baseline/).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.split == "test" and not args.confirm_frozen_test:
        print(
            "Refusing to access frozen Test split without explicit --confirm-frozen-test flag.",
            file=sys.stderr,
        )
        return 2

    config = load_config(config_dir=args.config_dir, project_root=PROJECT_ROOT)
    logger = setup_logging(
        level=config.project.get("logging", {}).get("level", "INFO"),
        log_file=config.logs_dir / "run_baseline.log",
    )

    result = run_baseline_model_selection(
        config=config,
        split=args.split,
        device_override=args.device,
        output_dir_override=args.output_dir,
    )

    for row in result["comparison_rows"]:
        logger.info(
            "%s %-20s | split=%s | TP=%d FP=%d FN=%d | P=%.4f R=%.4f F1=%.4f | mAP50=%.4f mAP50-95=%.4f",
            row["experiment_id"],
            row["model_id"],
            row["split"],
            row["TP"],
            row["FP"],
            row["FN"],
            row["P"],
            row["R"],
            row["F1"],
            row["mAP50"] or 0.0,
            row["mAP50_95"] or 0.0,
        )

    if result["selected"] is not None:
        sel = result["selected"]
        logger.info(
            "Selected model (Validation only): %s (%s) — mAP50=%.4f, mAP50-95=%.4f",
            sel["model_id"],
            sel["architecture"],
            sel["mAP50"],
            sel["mAP50_95"],
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
