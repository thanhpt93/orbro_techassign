"""CLI for Phase 07: False Positive and False Negative failure analysis on clean Validation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fire_smoke.config import load_config
from fire_smoke.failure_analysis import analyze_failures
from fire_smoke.utils.io import read_json, setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export and categorize False Positive / False Negative failure cases on Validation."
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=None,
        help="Baseline experiment output directory (default: selected model from baseline_summary.json).",
    )
    parser.add_argument(
        "--split",
        choices=["val"],
        default="val",
        help="Dataset split for failure analysis (strictly 'val' to protect frozen Test).",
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
        help="Output directory override.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(config_dir=args.config_dir, project_root=PROJECT_ROOT)
    logger = setup_logging(
        level=config.project.get("logging", {}).get("level", "INFO"),
        log_file=config.logs_dir / "run_failure_analysis.log",
    )

    exp_dir = args.experiment_dir
    if exp_dir is None:
        summary_path = config.results_dir / "baseline" / "baseline_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Baseline summary not found: {summary_path}")
        sel = read_json(summary_path)["selected_model"]
        exp_dir = config.results_dir / "baseline" / f"{sel['experiment_id']}_{sel['model_id']}_{args.split}"

    summary = analyze_failures(
        config=config,
        experiment_dir=exp_dir,
        split=args.split,
        output_dir_override=args.output_dir,
    )
    logger.info(
        "Failure analysis complete for %s (%s): FP=%d (exported %d imgs), FN=%d (exported %d imgs)",
        summary["experiment_id"],
        summary["model_id"],
        summary["total_fp"],
        summary["exported_fp_images"],
        summary["total_fn"],
        summary["exported_fn_images"],
    )
    logger.info("Top FP causes: %s", summary["fp_by_tag"])
    logger.info("Top FN causes: %s", summary["fn_by_tag"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
