"""CLI for Phase 08 (Method 1): Fine-tuning selected model with smoke test and OOM recovery."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fire_smoke.config import load_config
from fire_smoke.train import evaluate_existing_finetuned_model, run_training
from fire_smoke.utils.io import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune the Validation-selected pretrained fire/smoke detector (E03)."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a short smoke test (default 2 epochs) before full training.",
    )
    parser.add_argument(
        "--confirm-training",
        action="store_true",
        help="Explicit confirmation required to launch full fine-tuning.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted training from existing ultralytics_run/weights/last.pt.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Re-evaluate existing fine-tuned E03 checkpoint on Validation without re-training.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs count.")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override input image size.")
    parser.add_argument("--patience", type=int, default=None, help="Override early stopping patience.")
    parser.add_argument("--workers", type=int, default=None, help="Override DataLoader workers.")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default=None,
        help="Override execution device.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional explicit base weights path (default: Validation-selected E02 checkpoint).",
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        default=None,
        help="Optional experiment ID label (default: E03 or E03_smoke).",
    )
    parser.add_argument(
        "--skip-val-eval",
        action="store_true",
        help="Skip post-training Phase 05 evaluation on clean Validation split.",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Path to YAML configuration directory (default: configs/).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.confirm_training and not args.smoke_test and not args.eval_only:
        print(
            "Refusing to start long-running training without --confirm-training, --smoke-test, or --eval-only.",
            file=sys.stderr,
        )
        return 2

    config = load_config(config_dir=args.config_dir, project_root=PROJECT_ROOT)
    logger = setup_logging(
        level=config.project.get("logging", {}).get("level", "INFO"),
        log_file=config.logs_dir / "run_training.log",
    )

    if args.eval_only:
        summary = evaluate_existing_finetuned_model(
            config=config,
            weights_override=args.weights,
            device_override=args.device,
            experiment_id=args.experiment_id,
        )
    else:
        summary = run_training(
            config=config,
            smoke_test=args.smoke_test,
            resume=args.resume,
            epochs_override=args.epochs,
            batch_override=args.batch,
            imgsz_override=args.imgsz,
            patience_override=args.patience,
            workers_override=args.workers,
            device_override=args.device,
            weights_override=args.weights,
            experiment_id=args.experiment_id,
            run_val_eval=not args.skip_val_eval,
        )

    logger.info(
        "Training %s complete in %.1fs (%d epochs, effective batch=%d) -> %s",
        summary["experiment_id"],
        summary["elapsed_seconds"],
        summary["epochs_completed"],
        summary["effective_batch_size"],
        summary["best_checkpoint_path"],
    )
    ev = summary.get("val_evaluation")
    if ev is not None:
        m = ev["metrics"]
        logger.info(
            "%s Val | TP=%d FP=%d FN=%d | P=%.4f R=%.4f F1=%.4f | mAP50=%.4f mAP50-95=%.4f",
            summary["experiment_id"],
            m["micro"]["tp"],
            m["micro"]["fp"],
            m["micro"]["fn"],
            m["micro"]["precision"],
            m["micro"]["recall"],
            m["micro"]["f1"],
            m["macro"]["mAP50"] or 0.0,
            m["macro"]["mAP50_95"] or 0.0,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
