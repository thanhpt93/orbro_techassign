"""Phase 07: False Positive and False Negative export, taxonomy tagging, and visualization.

Consumes saved raw predictions from Phase 05 (without re-running inference) to guarantee
100% numeric consistency with reported Validation TP/FP/FN counts, classifies every FP
and FN into actionable error categories, exports annotated overlays, and builds summary
contact sheets and charts to guide Phase 08 optimization.
"""

from __future__ import annotations

import datetime as dt
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fire_smoke.config import AppConfig
from fire_smoke.evaluate import load_yolo_split_ground_truth
from fire_smoke.metrics import (
    Detection,
    GroundTruthBox,
    compute_iou,
    match_class_detections_one_to_one,
)
from fire_smoke.utils.io import ensure_dir, read_json, write_csv, write_json, write_text

_SITE_RE = re.compile(r"^\d{4}_(?:FL|SM)_([A-Z0-9]+)_\d+", re.IGNORECASE)


def extract_site_code(image_id: str) -> str:
    """Extract site code from structured CCTV filename, or 'OTHER' if unstructured."""
    m = _SITE_RE.match(image_id)
    return m.group(1).upper() if m else "OTHER"


def _patch_brightness_and_contrast(
    img_bgr: np.ndarray, bbox_xyxy: tuple[float, float, float, float]
) -> tuple[float, float, float]:
    """Return (v_mean, v_std, bright_frac) in HSV V-channel for a bounding box patch."""
    h, w = img_bgr.shape[:2]
    x1 = max(0, min(w - 1, int(round(bbox_xyxy[0]))))
    y1 = max(0, min(h - 1, int(round(bbox_xyxy[1]))))
    x2 = max(x1 + 1, min(w, int(round(bbox_xyxy[2]))))
    y2 = max(y1 + 1, min(h, int(round(bbox_xyxy[3]))))
    patch = img_bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0, 0.0, 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32)
    return float(v.mean()), float(v.std()), float((v >= 230).mean())


def classify_fp_reason(
    *,
    class_name: str,
    area_ratio: float,
    best_same_class_iou: float,
    best_other_class_iou: float,
    is_duplicate_on_matched_gt: bool,
    v_mean: float,
    v_std: float,
    bright_frac: float,
) -> str:
    """Assign primary failure-taxonomy tag to a False Positive box."""
    if is_duplicate_on_matched_gt:
        return "incorrect_bbox_localization"
    if best_other_class_iou >= 0.50:
        return "incorrect_class_prediction"
    if 0.10 <= best_same_class_iou < 0.50:
        return "incorrect_bbox_localization"
    if class_name == "fire":
        if bright_frac >= 0.15 or v_mean >= 195.0:
            return "artificial_lighting"
        if area_ratio < 0.01:
            return "small_fire_region"
        return "background_clutter"
    # smoke
    if v_std < 28.0:
        return "low_contrast"
    if area_ratio < 0.01:
        return "small_or_distant_smoke"
    return "background_clutter"


def classify_fn_reason(
    *,
    class_name: str,
    area_ratio: float,
    max_raw_conf_at_iou50: float,
    best_pred_iou_at_conf25: float,
    best_other_class_iou_at_conf25: float,
    v_mean: float,
    v_std: float,
) -> str:
    """Assign primary failure-taxonomy tag to a False Negative (missed GT) box."""
    if best_other_class_iou_at_conf25 >= 0.50:
        return "incorrect_class_prediction"
    if 0.10 <= best_pred_iou_at_conf25 < 0.50:
        return "incorrect_bbox_localization"
    if max_raw_conf_at_iou50 >= 0.05:
        return "below_conf_threshold_near_miss"
    if area_ratio < 0.01:
        return "small_fire_region" if class_name == "fire" else "small_or_distant_smoke"
    if v_mean < 65.0:
        return "poor_illumination"
    if v_std < 25.0:
        return "low_contrast"
    return "missed_detection_other"


def _draw_failure_overlay(
    img_bgr: np.ndarray,
    gts: list[GroundTruthBox],
    fps: list[tuple[Detection, str]],
    fns: list[tuple[GroundTruthBox, str]],
    canonical_classes: dict[int, str],
) -> np.ndarray:
    """Draw GT (green), FP (red), and missed FN (orange/yellow) boxes onto an image copy."""
    canvas = img_bgr.copy()
    fn_set = {id(g) for g, _ in fns}

    # Draw matched GTs in green, missed GTs (FN) in bright orange-yellow
    for g in gts:
        x1, y1, x2, y2 = [int(round(v)) for v in g.bbox_xyxy]
        cname = canonical_classes.get(g.class_id, str(g.class_id))
        if id(g) in fn_set:
            color = (0, 180, 255)  # Orange-yellow in BGR for FN
            lbl = f"FN:{cname}"
        else:
            color = (40, 200, 40)  # Green for matched GT
            lbl = f"GT:{cname}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            canvas,
            lbl,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

    # Draw FPs in crimson red
    for det, tag in fps:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        cname = canonical_classes.get(det.class_id, str(det.class_id))
        color = (30, 30, 240)  # Red in BGR
        lbl = f"FP:{cname} {det.confidence:.2f} ({tag})"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            canvas,
            lbl,
            (x1, min(canvas.shape[0] - 10, y2 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
    return canvas


def _save_contact_sheet(
    image_entries: list[tuple[Path, str]],
    output_path: Path,
    title: str,
    ncols: int = 3,
    max_items: int = 12,
) -> None:
    """Render a compact contact sheet of annotated failure examples."""
    items = image_entries[:max_items]
    if not items:
        return
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.4 * nrows), dpi=130)
    axes_arr = np.atleast_1d(axes).ravel()
    for ax in axes_arr:
        ax.axis("off")

    for ax, (img_path, caption) in zip(axes_arr, items):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(caption, fontsize=8.5)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_failure_breakdown(
    fp_by_tag: dict[str, int],
    fn_by_tag: dict[str, int],
    site_errors: dict[str, dict[str, int]],
    output_path: Path,
) -> None:
    """Create 3-panel summary chart: FP causes, FN causes, and FP/FN by site."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), dpi=150)

    # Panel 1: FP taxonomy
    fp_items = sorted(fp_by_tag.items(), key=lambda kv: kv[1], reverse=True)
    ax0 = axes[0]
    ax0.barh([k for k, _ in fp_items][::-1], [v for _, v in fp_items][::-1], color="#c53030")
    ax0.set_title(f"False Positives by Cause (n={sum(fp_by_tag.values())})")
    ax0.set_xlabel("Count")
    ax0.grid(axis="x", linestyle="--", alpha=0.4)

    # Panel 2: FN taxonomy
    fn_items = sorted(fn_by_tag.items(), key=lambda kv: kv[1], reverse=True)
    ax1 = axes[1]
    ax1.barh([k for k, _ in fn_items][::-1], [v for _, v in fn_items][::-1], color="#dd6b20")
    ax1.set_title(f"False Negatives by Cause (n={sum(fn_by_tag.values())})")
    ax1.set_xlabel("Count")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    # Panel 3: FP & FN by site
    sites = sorted(site_errors.keys(), key=lambda s: site_errors[s]["fp"] + site_errors[s]["fn"], reverse=True)
    x = np.arange(len(sites))
    w = 0.36
    ax2 = axes[2]
    ax2.bar(x - w / 2, [site_errors[s]["fp"] for s in sites], w, label="FP", color="#c53030")
    ax2.bar(x + w / 2, [site_errors[s]["fn"] for s in sites], w, label="FN", color="#dd6b20")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sites, fontsize=9)
    ax2.set_title("Validation Errors by Camera Site")
    ax2.set_ylabel("Count")
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def analyze_failures(
    config: AppConfig,
    experiment_dir: Path,
    split: str = "val",
    output_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Run Phase 07 FP/FN export, taxonomy classification, and visualization on saved predictions."""
    raw_pred_path = experiment_dir / "raw_predictions.json"
    metrics_path = experiment_dir / "metrics.json"
    if not raw_pred_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(
            f"Expected raw_predictions.json and metrics.json under {experiment_dir}"
        )

    metrics_payload = read_json(metrics_path)
    raw_payload = read_json(raw_pred_path)
    exp_id = str(metrics_payload["experiment_id"])
    model_id = str(metrics_payload["model"]["id"])
    arch = str(metrics_payload["model"]["architecture"])

    eval_cfg = config.evaluation.get("evaluation", {})
    fa_cfg = config.evaluation.get("failure_analysis", {})
    conf_thr = float(eval_cfg.get("conf_threshold", 0.25))
    eval_iou = float(eval_cfg.get("eval_iou_threshold", 0.50))
    max_fp = int(fa_cfg.get("max_exported_fp", 50))
    max_fn = int(fa_cfg.get("max_exported_fn", 50))

    base_out = (
        output_dir_override.resolve()
        if output_dir_override is not None
        else config.resolve_path(fa_cfg.get("output_dir", "results/failure_cases"))
        / f"{exp_id}_{model_id}_{split}"
    )
    fp_img_dir = ensure_dir(base_out / "fp_images")
    fn_img_dir = ensure_dir(base_out / "fn_images")

    canonical = config.canonical_classes
    image_paths, gts, dims = load_yolo_split_ground_truth(
        processed_root=config.processed_dataset_root,
        split=split,
        canonical_classes=canonical,
    )
    path_by_id = {p.name: p for p in image_paths}

    # Reconstruct Detection objects from raw_predictions.json
    all_raw_preds: list[Detection] = [
        Detection(
            image_id=str(row["image_id"]),
            class_id=int(row["canonical_class_id"]),
            confidence=float(row["confidence"]),
            bbox_xyxy=(float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
        )
        for row in raw_payload.get("predictions", [])
    ]
    thr_preds = [p for p in all_raw_preds if p.confidence >= conf_thr]

    # Group GT and predictions by image for fast geometric lookups
    gts_by_img: dict[str, list[GroundTruthBox]] = defaultdict(list)
    for g in gts:
        gts_by_img[g.image_id].append(g)

    raw_preds_by_img: dict[str, list[Detection]] = defaultdict(list)
    for p in all_raw_preds:
        raw_preds_by_img[p.image_id].append(p)

    thr_preds_by_img: dict[str, list[Detection]] = defaultdict(list)
    for p in thr_preds:
        thr_preds_by_img[p.image_id].append(p)

    # Exact class-aware one-to-one matching (identical to Phase 05 metrics.py)
    fp_records: list[dict[str, Any]] = []
    fn_records: list[dict[str, Any]] = []
    fp_by_img_overlay: dict[str, list[tuple[Detection, str]]] = defaultdict(list)
    fn_by_img_overlay: dict[str, list[tuple[GroundTruthBox, str]]] = defaultdict(list)

    # Cache decoded images on demand for patch luminance/contrast analysis
    img_cache: dict[str, np.ndarray] = {}

    def _get_img(img_id: str) -> np.ndarray:
        if img_id not in img_cache:
            arr = cv2.imread(str(path_by_id[img_id]))
            img_cache[img_id] = arr if arr is not None else np.zeros((10, 10, 3), dtype=np.uint8)
        return img_cache[img_id]

    for cid, cname in sorted(canonical.items()):
        cls_gts = [g for g in gts if g.class_id == cid]
        cls_preds = sorted(
            [p for p in thr_preds if p.class_id == cid],
            key=lambda d: d.confidence,
            reverse=True,
        )
        tp_flags, fp_flags, matches = match_class_detections_one_to_one(
            cls_preds, cls_gts, iou_threshold=eval_iou
        )
        matched_gt_indices = {m[1] for m in matches}

        # Build per-image matched GT boxes for duplicate detection diagnosis
        matched_gts_by_img: dict[str, list[GroundTruthBox]] = defaultdict(list)
        for gt_idx in matched_gt_indices:
            matched_gts_by_img[cls_gts[gt_idx].image_id].append(cls_gts[gt_idx])

        # --- Process every False Positive ---
        for pred, is_fp in zip(cls_preds, fp_flags):
            if is_fp <= 0.0:
                continue
            img_id = pred.image_id
            w, h = dims[img_id]
            box_area = max(0.0, pred.bbox_xyxy[2] - pred.bbox_xyxy[0]) * max(
                0.0, pred.bbox_xyxy[3] - pred.bbox_xyxy[1]
            )
            area_ratio = box_area / float(w * h) if w * h > 0 else 0.0

            img_gts = gts_by_img.get(img_id, [])
            same_ious = [compute_iou(pred.bbox_xyxy, g.bbox_xyxy) for g in img_gts if g.class_id == cid]
            other_ious = [compute_iou(pred.bbox_xyxy, g.bbox_xyxy) for g in img_gts if g.class_id != cid]
            best_same = max(same_ious) if same_ious else 0.0
            best_other = max(other_ious) if other_ious else 0.0
            is_dup = any(
                compute_iou(pred.bbox_xyxy, g.bbox_xyxy) >= eval_iou
                for g in matched_gts_by_img.get(img_id, [])
            )

            v_mean, v_std, bright_frac = _patch_brightness_and_contrast(_get_img(img_id), pred.bbox_xyxy)
            tag = classify_fp_reason(
                class_name=cname,
                area_ratio=area_ratio,
                best_same_class_iou=best_same,
                best_other_class_iou=best_other,
                is_duplicate_on_matched_gt=is_dup,
                v_mean=v_mean,
                v_std=v_std,
                bright_frac=bright_frac,
            )
            fp_records.append(
                {
                    "image_id": img_id,
                    "site": extract_site_code(img_id),
                    "class_name": cname,
                    "confidence": round(pred.confidence, 4),
                    "area_ratio": round(area_ratio, 6),
                    "best_same_class_iou": round(best_same, 4),
                    "best_other_class_iou": round(best_other, 4),
                    "is_duplicate_gt": is_dup,
                    "v_mean": round(v_mean, 1),
                    "v_std": round(v_std, 1),
                    "primary_tag": tag,
                    "x1": round(pred.bbox_xyxy[0], 1),
                    "y1": round(pred.bbox_xyxy[1], 1),
                    "x2": round(pred.bbox_xyxy[2], 1),
                    "y2": round(pred.bbox_xyxy[3], 1),
                }
            )
            fp_by_img_overlay[img_id].append((pred, tag))

        # --- Process every False Negative ---
        for gt_idx, gt in enumerate(cls_gts):
            if gt_idx in matched_gt_indices:
                continue
            img_id = gt.image_id
            raw_same = [p for p in raw_preds_by_img.get(img_id, []) if p.class_id == cid]
            thr_same = [p for p in thr_preds_by_img.get(img_id, []) if p.class_id == cid]
            thr_other = [p for p in thr_preds_by_img.get(img_id, []) if p.class_id != cid]

            max_raw_conf_50 = max(
                (p.confidence for p in raw_same if compute_iou(p.bbox_xyxy, gt.bbox_xyxy) >= eval_iou),
                default=0.0,
            )
            best_iou_25 = max(
                (compute_iou(p.bbox_xyxy, gt.bbox_xyxy) for p in thr_same),
                default=0.0,
            )
            best_other_25 = max(
                (compute_iou(p.bbox_xyxy, gt.bbox_xyxy) for p in thr_other),
                default=0.0,
            )
            v_mean, v_std, _ = _patch_brightness_and_contrast(_get_img(img_id), gt.bbox_xyxy)
            tag = classify_fn_reason(
                class_name=cname,
                area_ratio=gt.area_ratio,
                max_raw_conf_at_iou50=max_raw_conf_50,
                best_pred_iou_at_conf25=best_iou_25,
                best_other_class_iou_at_conf25=best_other_25,
                v_mean=v_mean,
                v_std=v_std,
            )
            fn_records.append(
                {
                    "image_id": img_id,
                    "site": extract_site_code(img_id),
                    "class_name": cname,
                    "area_ratio": round(gt.area_ratio, 6),
                    "pixel_area": round(gt.pixel_area, 1),
                    "max_raw_conf_at_iou50": round(max_raw_conf_50, 4),
                    "best_pred_iou_at_conf25": round(best_iou_25, 4),
                    "best_other_class_iou_at_conf25": round(best_other_25, 4),
                    "v_mean": round(v_mean, 1),
                    "v_std": round(v_std, 1),
                    "primary_tag": tag,
                    "x1": round(gt.bbox_xyxy[0], 1),
                    "y1": round(gt.bbox_xyxy[1], 1),
                    "x2": round(gt.bbox_xyxy[2], 1),
                    "y2": round(gt.bbox_xyxy[3], 1),
                }
            )
            fn_by_img_overlay[img_id].append((gt, tag))

    # Sort FPs by highest confidence first; FNs by smallest max_raw_conf (hardest misses) then largest area
    fp_records.sort(key=lambda r: r["confidence"], reverse=True)
    fn_records.sort(key=lambda r: (r["max_raw_conf_at_iou50"], -r["area_ratio"]))

    write_csv(base_out / "fp_cases.csv", fp_records, fieldnames=list(fp_records[0].keys()) if fp_records else ["image_id"])
    write_csv(base_out / "fn_cases.csv", fn_records, fieldnames=list(fn_records[0].keys()) if fn_records else ["image_id"])

    # Export top visual overlays (deduplicated by image so each exported image is distinct)
    exported_fp_imgs: list[tuple[Path, str]] = []
    seen_fp_ids: set[str] = set()
    for rec in fp_records:
        img_id = rec["image_id"]
        if img_id in seen_fp_ids:
            continue
        seen_fp_ids.add(img_id)
        overlay = _draw_failure_overlay(
            _get_img(img_id),
            gts_by_img.get(img_id, []),
            fp_by_img_overlay.get(img_id, []),
            fn_by_img_overlay.get(img_id, []),
            canonical,
        )
        out_p = fp_img_dir / f"FP_{len(exported_fp_imgs)+1:02d}_{Path(img_id).stem}.jpg"
        cv2.imwrite(str(out_p), overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        exported_fp_imgs.append(
            (out_p, f"{Path(img_id).stem} | {rec['class_name']} c={rec['confidence']:.2f} [{rec['primary_tag']}]")
        )
        if len(exported_fp_imgs) >= max_fp:
            break

    exported_fn_imgs: list[tuple[Path, str]] = []
    seen_fn_ids: set[str] = set()
    for rec in fn_records:
        img_id = rec["image_id"]
        if img_id in seen_fn_ids:
            continue
        seen_fn_ids.add(img_id)
        overlay = _draw_failure_overlay(
            _get_img(img_id),
            gts_by_img.get(img_id, []),
            fp_by_img_overlay.get(img_id, []),
            fn_by_img_overlay.get(img_id, []),
            canonical,
        )
        out_p = fn_img_dir / f"FN_{len(exported_fn_imgs)+1:02d}_{Path(img_id).stem}.jpg"
        cv2.imwrite(str(out_p), overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        exported_fn_imgs.append(
            (out_p, f"{Path(img_id).stem} | {rec['class_name']} area={rec['area_ratio']*100:.2f}% [{rec['primary_tag']}]")
        )
        if len(exported_fn_imgs) >= max_fn:
            break

    # Aggregate statistics
    fp_by_tag = dict(Counter(r["primary_tag"] for r in fp_records))
    fn_by_tag = dict(Counter(r["primary_tag"] for r in fn_records))
    fp_by_class = dict(Counter(r["class_name"] for r in fp_records))
    fn_by_class = dict(Counter(r["class_name"] for r in fn_records))

    site_errors: dict[str, dict[str, int]] = {}
    all_sites = sorted({extract_site_code(p.name) for p in image_paths})
    for s in all_sites:
        s_imgs = sum(1 for p in image_paths if extract_site_code(p.name) == s)
        s_fp = sum(1 for r in fp_records if r["site"] == s)
        s_fn = sum(1 for r in fn_records if r["site"] == s)
        site_errors[s] = {"images": s_imgs, "fp": s_fp, "fn": s_fn}

    # Confidence distribution of FPs (shows how much threshold tuning cuts FPs)
    fp_conf_bins = {
        "0.25_to_0.40": sum(1 for r in fp_records if 0.25 <= r["confidence"] < 0.40),
        "0.40_to_0.60": sum(1 for r in fp_records if 0.40 <= r["confidence"] < 0.60),
        "0.60_to_0.80": sum(1 for r in fp_records if 0.60 <= r["confidence"] < 0.80),
        "0.80_to_1.00": sum(1 for r in fp_records if r["confidence"] >= 0.80),
    }

    _save_contact_sheet(
        exported_fp_imgs,
        base_out / "fp_top_grid.png",
        title=f"{exp_id} ({arch}) — Top 12 Highest-Confidence False Positives (Clean Val)",
    )
    _save_contact_sheet(
        exported_fn_imgs,
        base_out / "fn_top_grid.png",
        title=f"{exp_id} ({arch}) — Top 12 Hardest False Negatives (Clean Val)",
    )
    _plot_failure_breakdown(fp_by_tag, fn_by_tag, site_errors, base_out / "failure_breakdown.png")

    summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "experiment_id": exp_id,
        "model_id": model_id,
        "architecture": arch,
        "split": split,
        "conf_threshold": conf_thr,
        "eval_iou_threshold": eval_iou,
        "total_images": len(image_paths),
        "total_gt_boxes": len(gts),
        "total_fp": len(fp_records),
        "total_fn": len(fn_records),
        "exported_fp_images": len(exported_fp_imgs),
        "exported_fn_images": len(exported_fn_imgs),
        "fp_by_class": fp_by_class,
        "fn_by_class": fn_by_class,
        "fp_by_tag": fp_by_tag,
        "fn_by_tag": fn_by_tag,
        "fp_confidence_bins": fp_conf_bins,
        "errors_by_site": site_errors,
    }
    write_json(base_out / "failure_summary.json", summary)
    write_text(base_out / "failure_analysis.md", _render_failure_markdown(summary))
    return summary


def _render_failure_markdown(summary: dict[str, Any]) -> str:
    lines = [
        f"# Phase 07 — Failure Case Analysis (`{summary['experiment_id']}` {summary['architecture']}, Clean `{summary['split']}`)",
        "",
        f"- **Generated (UTC):** `{summary['timestamp_utc']}`",
        f"- **Evaluated Set:** `{summary['total_images']}` images, `{summary['total_gt_boxes']}` GT boxes (`conf >= {summary['conf_threshold']}`, `eval_iou = {summary['eval_iou_threshold']}`).",
        f"- **Exact Failure Totals:** **`FP = {summary['total_fp']}`** (`{summary['exported_fp_images']}` distinct images exported), **`FN = {summary['total_fn']}`** (`{summary['exported_fn_images']}` distinct images exported).",
        "",
        "## 1. False Positive Breakdown by Cause",
        "",
        "| Failure Tag | Count | Share (%) |",
        "|---|---:|---:|",
    ]
    total_fp = max(1, summary["total_fp"])
    for tag, cnt in sorted(summary["fp_by_tag"].items(), key=lambda kv: kv[1], reverse=True):
        lines.append(f"| `{tag}` | {cnt} | {100.0 * cnt / total_fp:.1f}% |")

    lines.extend(
        [
            "",
            "**FP Confidence Distribution:**",
            "",
            "| Confidence Range | FP Count | Share (%) |",
            "|---|---:|---:|",
        ]
    )
    for k, v in summary["fp_confidence_bins"].items():
        lines.append(f"| `{k}` | {v} | {100.0 * v / total_fp:.1f}% |")

    lines.extend(
        [
            "",
            "## 2. False Negative Breakdown by Cause",
            "",
            "| Failure Tag | Count | Share (%) |",
            "|---|---:|---:|",
        ]
    )
    total_fn = max(1, summary["total_fn"])
    for tag, cnt in sorted(summary["fn_by_tag"].items(), key=lambda kv: kv[1], reverse=True):
        lines.append(f"| `{tag}` | {cnt} | {100.0 * cnt / total_fn:.1f}% |")

    lines.extend(
        [
            "",
            "## 3. Error Concentration by Camera Site",
            "",
            "| Site | Val Images | FP | FN | FP / Image | FN / Image |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for site, st in sorted(
        summary["errors_by_site"].items(),
        key=lambda kv: kv[1]["fp"] + kv[1]["fn"],
        reverse=True,
    ):
        n_img = max(1, st["images"])
        lines.append(
            f"| `{site}` | {st['images']} | {st['fp']} | {st['fn']} | {st['fp']/n_img:.2f} | {st['fn']/n_img:.2f} |"
        )
    lines.append("")
    return "\n".join(lines)
