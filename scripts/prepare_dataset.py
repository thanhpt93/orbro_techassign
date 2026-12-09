"""CLI for Phase 02 (Dataset Audit) and Phase 03 (Safe Group-Based Dataset Splitting)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fire_smoke.config import load_config
from fire_smoke.dataset_audit import run_dataset_audit
from fire_smoke.dataset_split import SplitBlockedError, run_dataset_split
from fire_smoke.utils.io import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit the read-only raw fire & smoke dataset (Phase 02) and perform safe, "
            "group-aware Train/Val/Test splitting (Phase 03)."
        )
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--audit-only",
        action="store_true",
        help="Run Phase 02 read-only dataset audit and visualizations without splitting.",
    )
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Run audit + Phase 03 split planning and leakage checks without writing processed files.",
    )
    mode_group.add_argument(
        "--apply-split",
        action="store_true",
        help="Run audit + materialize processed Train/Val/Test split and verify integrity.",
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Path to raw fire&smoke dataset root (overrides FIRE_SMOKE_DATASET_ROOT and configs/data.yaml).",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Path to YAML configuration directory (default: configs/).",
    )
    parser.add_argument(
        "--copy-mode",
        choices=["copy", "hardlink"],
        default=None,
        help="How to populate data/processed/fire_smoke without modifying raw files (default: from config).",
    )
    parser.add_argument(
        "--group-overrides",
        type=Path,
        default=None,
        help="Optional CSV mapping image_rel_path/filename to manually verified group_id.",
    )
    parser.add_argument(
        "--allow-ambiguous-groups",
        action="store_true",
        help="Explicitly authorize splitting when ambiguous generic filenames (e.g. frame_*.jpg) remain.",
    )
    parser.add_argument(
        "--resolve-val-leakage",
        choices=["report_only", "reallocate_to_train"],
        default=None,
        help="How to handle Train/Val leakage conflicts if detected (default: report_only).",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip generating PNG visualizations during dataset audit.",
    )
    parser.add_argument(
        "--exclude-missing-labels",
        action="store_true",
        help="Exclude images missing a matching .txt label file from the processed split.",
    )
    parser.add_argument(
        "--balance-val-test",
        action="store_true",
        help=(
            "Keep the assigned Train split unchanged and move group-atomic clusters from the "
            "unused Test split into Val so Val and Test have balanced image counts with zero leakage."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_config(
        config_dir=args.config_dir,
        project_root=PROJECT_ROOT,
        dataset_root_override=args.dataset_root,
    )
    logger = setup_logging(
        level=config.project.get("logging", {}).get("level", "INFO"),
        log_file=config.logs_dir / "prepare_dataset.log",
    )

    try:
        if args.audit_only:
            result = run_dataset_audit(
                config=config,
                raw_root_override=args.dataset_root,
                generate_plots=not args.skip_plots,
            )
            totals = result["summary"]["totals"]
            leakage = result["summary"]["leakage"]
            logger.info(
                "Audit complete: %d images, %d labels, %d boxes, %d issues | Train/Val leakage=%s",
                totals["total_images"],
                totals["total_annotation_files"],
                totals["total_bounding_boxes"],
                totals["total_issues"],
                leakage["has_leakage"],
            )
            logger.info("Audit artifacts saved to: %s", result["output_dir"])
            return 0

        split_result = run_dataset_split(
            config=config,
            raw_root_override=args.dataset_root,
            dry_run=args.dry_run,
            materialization_mode=args.copy_mode,
            allow_ambiguous_groups=True if args.allow_ambiguous_groups else None,
            resolve_val_leakage=args.resolve_val_leakage,
            group_overrides_csv=args.group_overrides,
            generate_plots=not args.skip_plots,
            exclude_missing_labels=args.exclude_missing_labels,
            balance_val_test=args.balance_val_test,
        )
        summary = split_result["summary"]
        logger.info("Split status: %s | Manifest hash: %s", summary["status"], summary["manifest_hash"])
        for s_name, stats in summary["splits"].items():
            logger.info(
                "  %s: %d images, %d groups, %d boxes (fire=%d, smoke=%d, neg=%d)",
                s_name,
                stats["images"],
                stats["unique_groups"],
                stats["total_boxes"],
                stats["fire_boxes"],
                stats["smoke_boxes"],
                stats["negative_images"],
            )
        if summary["blockers"]:
            logger.warning("Blockers detected (split not safe to apply yet):")
            for blocker in summary["blockers"]:
                logger.warning("  - %s", blocker)
            return 2
        if summary["verification"] is not None:
            logger.info("Processed dataset verification: %s", summary["verification"]["verified"])
            if not summary["verification"]["verified"]:
                for err in summary["verification"]["errors"]:
                    logger.error("  - %s", err)
                return 3
        return 0
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    except SplitBlockedError as exc:
        logger.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
