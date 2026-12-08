"""CLI for Phase 08 (Method 2): Validation-only confidence threshold calibration (E04)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fire_smoke.config import load_config
from fire_smoke.threshold_tuning import tune_thresholds
from fire_smoke.utils.io import read_json, setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Validation-only confidence threshold tuning (E04) on saved raw predictions."
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=None,
        help=(
            "Evaluation directory containing raw_predictions.json and metrics.json "
            "(default: latest fine-tuned E03 eval_val, falling back to baseline selected model)."
        ),
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        default="E04",
        help="Experiment ID label for the threshold tuning run (default: E04).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory override.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Path to YAML configuration directory (default: configs/).",
    )
    return parser


def _resolve_default_experiment_dir(config) -> Path:
    latest_train = config.results_dir / "training" / "latest_training_summary.json"
    if latest_train.is_file():
        run_dir = Path(read_json(latest_train)["run_dir"])
        eval_dir = run_dir / "eval_val"
        if (eval_dir / "raw_predictions.json").is_file():
            return eval_dir

    baseline_summary = config.results_dir / "baseline" / "baseline_summary.json"
    if baseline_summary.is_file():
        sel = read_json(baseline_summary)["selected_model"]
        return config.results_dir / "baseline" / f"{sel['experiment_id']}_{sel['model_id']}_val"

    raise FileNotFoundError(
        "Could not locate saved raw_predictions.json from E03 training or E02 baseline. "
        "Pass --experiment-dir explicitly."
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(config_dir=args.config_dir, project_root=PROJECT_ROOT)
    logger = setup_logging(
        level=config.project.get("logging", {}).get("level", "INFO"),
        log_file=config.logs_dir / "run_optimization.log",
    )

    exp_dir = args.experiment_dir.resolve() if args.experiment_dir is not None else _resolve_default_experiment_dir(config)
    summary = tune_thresholds(
        config=config,
        experiment_dir=exp_dir,
        split="val",
        output_dir_override=args.output_dir,
        experiment_id=args.experiment_id,
    )

    d = summary["default_operating_point"]
    s = summary["selected_operating_point"]
    logger.info(
        "%s (%s) Default conf=%.2f | TP=%d FP=%d FN=%d | P=%.4f R=%.4f F1=%.4f",
        summary["experiment_id"],
        summary["source_experiment_id"],
        d["threshold"],
        d["tp"],
        d["fp"],
        d["fn"],
        d["precision"],
        d["recall"],
        d["f1"],
    )
    logger.info(
        "%s Selected (%s, %s) | TP=%d FP=%d FN=%d | P=%.4f R=%.4f F1=%.4f",
        summary["experiment_id"],
        s["mode"],
        s["thresholds_by_class"],
        s["tp"],
        s["fp"],
        s["fn"],
        s["precision"],
        s["recall"],
        s["f1"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
