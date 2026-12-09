"""One-time final evaluation on the locked Frozen Test split (E02 vs E03 vs E04).

Strictly requires `--confirm-frozen-test` and never re-tunes thresholds on Test:
`E04` applies the exact Validation-locked per-class thresholds (`fire=0.40`, `smoke=0.35`)
loaded from `results/optimized/E04_E03_yolo11s_fire_smoke_finetuned_640_val/threshold_tuning_summary.json`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fire_smoke.config import load_config
from fire_smoke.evaluate import evaluate_model_on_split, load_yolo_split_ground_truth
from fire_smoke.metrics import (
    Detection,
    GroundTruthBox,
    _evaluate_by_object_size,
    compute_confusion_matrix,
    compute_prf,
    match_class_detections_one_to_one,
)
from fire_smoke.model_registry import load_verified_model_metadata
from fire_smoke.utils.io import ensure_dir, read_json, setup_logging, write_csv, write_json, write_text


def _load_raw_detections(raw_json_path: Path) -> list[Detection]:
    payload = read_json(raw_json_path)
    items = (
        payload
        if isinstance(payload, list)
        else payload.get("predictions", payload.get("detections", []))
    )
    detections: list[Detection] = []
    for item in items:
        cid = item.get("canonical_class_id", item.get("class_id"))
        if "bbox_xyxy" in item:
            bbox = tuple(float(v) for v in item["bbox_xyxy"])
        else:
            bbox = (
                float(item["x1"]),
                float(item["y1"]),
                float(item["x2"]),
                float(item["y2"]),
            )
        detections.append(
            Detection(
                image_id=str(item["image_id"]),
                class_id=int(cid),
                confidence=float(item["confidence"]),
                bbox_xyxy=bbox,
            )
        )
    if not detections:
        raise RuntimeError(f"Loaded 0 detections from {raw_json_path}; check schema.")
    return detections


def _evaluate_per_class_operating_point(
    *,
    raw_predictions: list[Detection],
    ground_truths: list[GroundTruthBox],
    image_dimensions: dict[str, tuple[int, int]],
    canonical_classes: dict[int, str],
    thresholds_by_class: dict[str, float],
    e03_metrics: dict[str, Any],
    eval_iou_threshold: float,
    pixel_small_max: float,
    pixel_medium_max: float,
    ratio_small_max: float,
    ratio_medium_max: float,
) -> dict[str, Any]:
    """Evaluate exact per-class confidence thresholds on saved raw predictions (zero test tuning)."""
    class_ids = sorted(canonical_classes.keys())
    filtered_all: list[Detection] = []
    per_class: dict[str, dict[str, Any]] = {}

    micro_tp = 0
    micro_fp = 0
    micro_fn = 0
    macro_p: list[float] = []
    macro_r: list[float] = []
    macro_f1: list[float] = []

    for cid in class_ids:
        cname = canonical_classes[cid]
        thr = float(thresholds_by_class[cname])
        c_gts = [g for g in ground_truths if g.class_id == cid]
        c_preds_all = [p for p in raw_predictions if p.class_id == cid]
        c_preds_op = [p for p in c_preds_all if p.confidence >= thr]
        filtered_all.extend(c_preds_op)

        tp_op, fp_op, _ = match_class_detections_one_to_one(
            c_preds_op, c_gts, iou_threshold=eval_iou_threshold
        )
        tp_cnt = int(tp_op.sum())
        fp_cnt = int(fp_op.sum())
        fn_cnt = len(c_gts) - tp_cnt
        prf = compute_prf(tp_cnt, fp_cnt, fn_cnt)

        micro_tp += tp_cnt
        micro_fp += fp_cnt
        micro_fn += fn_cnt
        if len(c_gts) > 0:
            macro_p.append(prf["precision"])
            macro_r.append(prf["recall"])
            macro_f1.append(prf["f1"])

        e03_cls = e03_metrics["per_class"][cname]
        per_class[cname] = {
            "class_id": cid,
            "threshold": thr,
            "gt_count": len(c_gts),
            "pred_count_at_conf": len(c_preds_op),
            "raw_pred_count": len(c_preds_all),
            "tp": tp_cnt,
            "fp": fp_cnt,
            "fn": fn_cnt,
            "precision": prf["precision"],
            "recall": prf["recall"],
            "f1": prf["f1"],
            # Threshold-independent ranked AP carried identically from E03 full predictions
            "ap50": e03_cls["ap50"],
            "ap50_95": e03_cls["ap50_95"],
            "ap_by_iou": e03_cls["ap_by_iou"],
        }

    micro_prf = compute_prf(micro_tp, micro_fp, micro_fn)
    confusion = compute_confusion_matrix(
        predictions=filtered_all,
        ground_truths=ground_truths,
        canonical_classes=canonical_classes,
        conf_threshold=0.0,
        eval_iou_threshold=eval_iou_threshold,
    )
    by_size_pixel = _evaluate_by_object_size(
        predictions=filtered_all,
        ground_truths=ground_truths,
        image_dimensions=image_dimensions,
        canonical_classes=canonical_classes,
        conf_threshold=0.0,
        eval_iou_threshold=eval_iou_threshold,
        mode="pixel_area",
        small_max=pixel_small_max,
        medium_max=pixel_medium_max,
    )
    by_size_ratio = _evaluate_by_object_size(
        predictions=filtered_all,
        ground_truths=ground_truths,
        image_dimensions=image_dimensions,
        canonical_classes=canonical_classes,
        conf_threshold=0.0,
        eval_iou_threshold=eval_iou_threshold,
        mode="area_ratio",
        small_max=ratio_small_max,
        medium_max=ratio_medium_max,
    )

    return {
        "protocol": {
            "thresholds_by_class": thresholds_by_class,
            "eval_iou_threshold": eval_iou_threshold,
            "map_iou_thresholds": e03_metrics["protocol"]["map_iou_thresholds"],
            "ap_interpolation": e03_metrics["protocol"]["ap_interpolation"],
            "matching": e03_metrics["protocol"]["matching"],
        },
        "counts": {
            "total_images": len(image_dimensions),
            "total_ground_truths": len(ground_truths),
            "total_raw_predictions": len(raw_predictions),
            "total_predictions_at_conf": len(filtered_all),
        },
        "micro": {
            "tp": micro_tp,
            "fp": micro_fp,
            "fn": micro_fn,
            **micro_prf,
        },
        "macro": {
            "precision": round(sum(macro_p) / len(macro_p), 6) if macro_p else None,
            "recall": round(sum(macro_r) / len(macro_r), 6) if macro_r else None,
            "f1": round(sum(macro_f1) / len(macro_f1), 6) if macro_f1 else None,
            "mAP50": e03_metrics["macro"]["mAP50"],
            "mAP50_95": e03_metrics["macro"]["mAP50_95"],
        },
        "per_class": per_class,
        "confusion_matrix": confusion,
        "by_object_size": {
            "pixel_area": by_size_pixel,
            "area_ratio": by_size_ratio,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "One-time final evaluation of E02 (Baseline), E03 (Fine-Tuned), and E04 "
            "(Val-locked per-class thresholds) on the Frozen Test split."
        )
    )
    parser.add_argument(
        "--confirm-frozen-test",
        action="store_true",
        help="Explicit opt-in required to unlock and evaluate the Frozen Test split.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default=None,
        help="Override execution device (default: from configs/evaluation.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: results/frozen_test/).",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Path to YAML configuration directory (default: configs/).",
    )
    parser.add_argument(
        "--reuse-cached",
        action="store_true",
        help="Reuse existing E02/E03 metrics.json & raw_predictions.json under output-dir if present.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.confirm_frozen_test:
        print(
            "Refusing to access Frozen Test split without explicit --confirm-frozen-test flag.",
            file=sys.stderr,
        )
        return 2

    config = load_config(config_dir=args.config_dir, project_root=PROJECT_ROOT)
    logger = setup_logging(
        level=config.project.get("logging", {}).get("level", "INFO"),
        log_file=config.logs_dir / "run_frozen_test.log",
    )

    out_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else config.results_dir / "frozen_test"
    )
    ensure_dir(out_dir)

    # 1. Resolve E02 baseline metadata
    meta_payload = load_verified_model_metadata(config.results_dir / "baseline" / "model_metadata.json")
    e02_entry = next(
        (m for m in meta_payload.get("models", []) if m.get("id") == "yolo11s_fire_smoke"),
        None,
    )
    if e02_entry is None:
        raise RuntimeError("Could not find yolo11s_fire_smoke in results/baseline/model_metadata.json")

    # 2. Resolve E03 fine-tuned metadata
    train_summary = read_json(config.results_dir / "training" / "latest_training_summary.json")
    ckpt_info = train_summary["checkpoint_inspection"]
    e03_entry: dict[str, Any] = {
        "id": train_summary["finetuned_model_id"],
        "architecture": train_summary["model_architecture"],
        "source_repo": f"local_finetuned_from:{e02_entry['source_repo']}",
        "checkpoint_filename": Path(train_summary["best_checkpoint_path"]).name,
        "local_path": train_summary["best_checkpoint_path"],
        "revision": "finetuned_30ep_640",
        "sha256": train_summary["best_checkpoint_sha256"],
        "file_size_mb": ckpt_info["file_size_mb"],
        "num_parameters": ckpt_info["num_parameters"],
        "raw_class_mapping": ckpt_info["raw_class_mapping"],
        "raw_to_canonical_id": ckpt_info["raw_to_canonical_id"],
        "missing_canonical_classes": ckpt_info.get("missing_canonical_classes", []),
        "compatible": True,
        "license": e02_entry.get("license", "unspecified"),
    }

    # 3. Resolve Validation-locked E04 thresholds (strictly from Val, never tuned on Test)
    e04_val_summary_path = (
        config.results_dir
        / "optimized"
        / "E04_E03_yolo11s_fire_smoke_finetuned_640_val"
        / "threshold_tuning_summary.json"
    )
    e04_val_summary = read_json(e04_val_summary_path)
    e04_thresholds = {
        str(k): float(v)
        for k, v in e04_val_summary["best_per_class"]["thresholds_by_class"].items()
    }
    logger.info("Loaded Validation-locked E04 per-class thresholds: %s", e04_thresholds)

    # 4. Run E02 & E03 once on Frozen Test (or reuse cached results)
    e02_dir = out_dir / "E02_yolo11s_fire_smoke_test"
    if args.reuse_cached and (e02_dir / "metrics.json").is_file():
        logger.info("Reusing cached E02 Frozen Test metrics from %s", e02_dir / "metrics.json")
        e02_res = read_json(e02_dir / "metrics.json")
    else:
        logger.info("Running one-time Frozen Test evaluation for E02 (Baseline YOLO11s)...")
        e02_res = evaluate_model_on_split(
            config=config,
            experiment_id="E02",
            model_entry=e02_entry,
            split="test",
            output_dir=e02_dir,
            device_override=args.device,
        )

    e03_dir = out_dir / "E03_yolo11s_fire_smoke_finetuned_640_test"
    if args.reuse_cached and (e03_dir / "metrics.json").is_file() and (e03_dir / "raw_predictions.json").is_file():
        logger.info("Reusing cached E03 Frozen Test metrics from %s", e03_dir / "metrics.json")
        e03_res = read_json(e03_dir / "metrics.json")
    else:
        logger.info("Running one-time Frozen Test evaluation for E03 (Fine-Tuned YOLO11s)...")
        e03_res = evaluate_model_on_split(
            config=config,
            experiment_id="E03",
            model_entry=e03_entry,
            split="test",
            output_dir=e03_dir,
            device_override=args.device,
        )

    # 5. Evaluate E04 on saved E03 Frozen Test raw predictions using Val-locked thresholds
    logger.info("Applying Validation-locked E04 thresholds (%s) to E03 Frozen Test predictions...", e04_thresholds)
    _, gts, dims = load_yolo_split_ground_truth(
        processed_root=config.processed_dataset_root,
        split="test",
        canonical_classes=config.canonical_classes,
    )
    e03_raw_preds = _load_raw_detections(e03_dir / "raw_predictions.json")
    eval_cfg = config.evaluation.get("evaluation", {})
    audit_size_cfg = config.data.get("audit", {}).get("size_definitions", {})
    e04_metrics = _evaluate_per_class_operating_point(
        raw_predictions=e03_raw_preds,
        ground_truths=gts,
        image_dimensions=dims,
        canonical_classes=config.canonical_classes,
        thresholds_by_class=e04_thresholds,
        e03_metrics=e03_res["metrics"],
        eval_iou_threshold=float(eval_cfg.get("eval_iou_threshold", 0.50)),
        pixel_small_max=float(audit_size_cfg.get("pixel_area_small_max", 1024)),
        pixel_medium_max=float(audit_size_cfg.get("pixel_area_medium_max", 9216)),
        ratio_small_max=float(audit_size_cfg.get("area_ratio_small_max", 0.01)),
        ratio_medium_max=float(audit_size_cfg.get("area_ratio_medium_max", 0.05)),
    )

    e04_dir = out_dir / "E04_per_class_threshold_test"
    ensure_dir(e04_dir)
    e04_res = {
        "experiment_id": "E04",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "split": "test",
        "dataset_manifest_hash": e03_res["dataset_manifest_hash"],
        "config_hash": e03_res["config_hash"],
        "thresholds_source": str(e04_val_summary_path),
        "thresholds_by_class": e04_thresholds,
        "model": e03_res["model"],
        "metrics": e04_metrics,
    }
    write_json(e04_dir / "metrics.json", e04_res)

    # 6. Build comparison table, summary JSON, and Markdown report
    def _row(exp_id: str, label: str, thr_str: str, m: dict[str, Any]) -> dict[str, Any]:
        return {
            "experiment_id": exp_id,
            "label": label,
            "thresholds": thr_str,
            "TP": m["micro"]["tp"],
            "FP": m["micro"]["fp"],
            "FN": m["micro"]["fn"],
            "P": m["micro"]["precision"],
            "R": m["micro"]["recall"],
            "F1": m["micro"]["f1"],
            "mAP50": m["macro"]["mAP50"],
            "mAP50_95": m["macro"]["mAP50_95"],
            "fire_P": m["per_class"]["fire"]["precision"],
            "fire_R": m["per_class"]["fire"]["recall"],
            "fire_F1": m["per_class"]["fire"]["f1"],
            "fire_AP50": m["per_class"]["fire"]["ap50"],
            "smoke_P": m["per_class"]["smoke"]["precision"],
            "smoke_R": m["per_class"]["smoke"]["recall"],
            "smoke_F1": m["per_class"]["smoke"]["f1"],
            "smoke_AP50": m["per_class"]["smoke"]["ap50"],
        }

    rows = [
        _row("E02", "YOLO11s Baseline", "0.25 / 0.25", e02_res["metrics"]),
        _row("E03", "YOLO11s Fine-Tuned (30ep, 640px)", "0.25 / 0.25", e03_res["metrics"]),
        _row(
            "E04",
            "E03 + Val-Locked Per-Class Thresholds",
            f"{e04_thresholds['fire']:.2f} / {e04_thresholds['smoke']:.2f}",
            e04_metrics,
        ),
    ]
    write_csv(out_dir / "frozen_test_comparison.csv", rows, fieldnames=list(rows[0].keys()))

    split_summary = read_json(config.manifests_dir / "split_summary.json")
    summary_payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "split": "test",
        "dataset_manifest_hash": split_summary.get("manifest_hash"),
        "test_manifest_hash": split_summary.get("test_manifest_hash"),
        "total_images": e02_res["metrics"]["counts"]["total_images"],
        "total_ground_truths": e02_res["metrics"]["counts"]["total_ground_truths"],
        "val_locked_e04_thresholds": e04_thresholds,
        "comparison": rows,
        "size_buckets": {
            "E02_pixel_area": e02_res["metrics"]["by_object_size"]["pixel_area"],
            "E03_pixel_area": e03_res["metrics"]["by_object_size"]["pixel_area"],
            "E04_pixel_area": e04_metrics["by_object_size"]["pixel_area"],
            "E02_area_ratio": e02_res["metrics"]["by_object_size"]["area_ratio"],
            "E03_area_ratio": e03_res["metrics"]["by_object_size"]["area_ratio"],
            "E04_area_ratio": e04_metrics["by_object_size"]["area_ratio"],
        },
        "confusion_matrices": {
            "E02": e02_res["metrics"]["confusion_matrix"],
            "E03": e03_res["metrics"]["confusion_matrix"],
            "E04": e04_metrics["confusion_matrix"],
        },
    }
    write_json(out_dir / "frozen_test_summary.json", summary_payload)

    lines = [
        "# One-Time Frozen Test Evaluation Report (E02 vs E03 vs E04)",
        "",
        f"- **Split:** `test` (`{summary_payload['total_images']}` images, `{summary_payload['total_ground_truths']}` GT boxes)",
        f"- **Test Manifest Hash:** `{summary_payload['test_manifest_hash']}`",
        f"- **E04 Thresholds (Val-locked, zero tuning on Test):** `fire={e04_thresholds['fire']:.2f}`, `smoke={e04_thresholds['smoke']:.2f}`",
        "",
        "| Exp | Model / Operating Point | Thresholds | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['experiment_id']}` | {r['label']} | `{r['thresholds']}` | "
            f"{r['TP']} | {r['FP']} | {r['FN']} | {r['P']:.4f} | {r['R']:.4f} | {r['F1']:.4f} | "
            f"{r['mAP50']:.4f} | {r['mAP50_95']:.4f} |"
        )
    write_text(out_dir / "frozen_test_report.md", "\n".join(lines) + "\n")

    for r in rows:
        logger.info(
            "FROZEN TEST %s (%s) | TP=%d FP=%d FN=%d | P=%.4f R=%.4f F1=%.4f | mAP50=%.4f mAP50-95=%.4f",
            r["experiment_id"],
            r["thresholds"],
            r["TP"],
            r["FP"],
            r["FN"],
            r["P"],
            r["R"],
            r["F1"],
            r["mAP50"],
            r["mAP50_95"],
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
