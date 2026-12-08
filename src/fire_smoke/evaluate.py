"""Phase 04 & 05: Reproducible baseline evaluation and Validation-only model selection."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from fire_smoke.config import AppConfig
from fire_smoke.inference import run_image_directory_inference
from fire_smoke.metrics import GroundTruthBox, evaluate_detections
from fire_smoke.model_registry import list_candidate_models, load_verified_model_metadata
from fire_smoke.utils.io import ensure_dir, read_json, write_csv, write_json, write_text
from fire_smoke.utils.yolo import parse_yolo_label_file


def load_yolo_split_ground_truth(
    processed_root: Path,
    split: str,
    canonical_classes: dict[int, str],
    image_extensions: set[str] | None = None,
) -> tuple[list[Path], list[GroundTruthBox], dict[str, tuple[int, int]]]:
    """Load sorted image paths, Ground Truth pixel boxes, and image sizes for a split."""
    exts = image_extensions or {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images_dir = processed_root / split / "images"
    labels_dir = processed_root / split / "labels"
    if not images_dir.is_dir() or not labels_dir.is_dir():
        raise FileNotFoundError(
            f"Processed split '{split}' not found under {processed_root}. "
            "Run `python scripts/prepare_dataset.py --apply-split` first."
        )

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
    )
    valid_ids = set(canonical_classes.keys())
    gts: list[GroundTruthBox] = []
    dims: dict[str, tuple[int, int]] = {}

    for img_path in image_paths:
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
        dims[img_path.name] = (w, h)

        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.is_file():
            continue
        boxes, _, _ = parse_yolo_label_file(lbl_path, valid_class_ids=valid_ids)
        for box in boxes:
            gts.append(
                GroundTruthBox(
                    image_id=img_path.name,
                    class_id=box.class_id,
                    bbox_xyxy=box.to_xyxy(w, h),
                    img_width=w,
                    img_height=h,
                )
            )

    return image_paths, gts, dims


def evaluate_model_on_split(
    *,
    config: AppConfig,
    experiment_id: str,
    model_entry: dict[str, Any],
    split: str,
    output_dir: Path,
    device_override: str | None = None,
    conf_threshold_override: float | None = None,
) -> dict[str, Any]:
    """Evaluate a verified model checkpoint on a processed split and save all artifacts."""
    ensure_dir(output_dir)

    eval_cfg = config.evaluation.get("evaluation", {})
    audit_size_cfg = config.data.get("audit", {}).get("size_definitions", {})

    imgsz = int(eval_cfg.get("imgsz", 640))
    batch_size = int(eval_cfg.get("batch_size", 1))
    conf_thr = (
        float(conf_threshold_override)
        if conf_threshold_override is not None
        else float(eval_cfg.get("conf_threshold", 0.25))
    )
    eval_iou = float(eval_cfg.get("eval_iou_threshold", 0.50))
    nms_iou = float(eval_cfg.get("nms_iou_threshold", 0.70))
    map_ious = [
        float(v)
        for v in eval_cfg.get(
            "map_iou_thresholds",
            [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95],
        )
    ]
    seed = int(eval_cfg.get("seed", config.seed))
    device = device_override or str(eval_cfg.get("device", "auto"))

    ckpt_path = config.resolve_path(model_entry["local_path"])
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    image_paths, gts, dims = load_yolo_split_ground_truth(
        processed_root=config.processed_dataset_root,
        split=split,
        canonical_classes=config.canonical_classes,
    )

    inf_out = run_image_directory_inference(
        checkpoint_path=ckpt_path,
        image_paths=image_paths,
        raw_to_canonical_id={int(k): int(v) for k, v in model_entry["raw_to_canonical_id"].items()},
        canonical_classes=config.canonical_classes,
        output_dir=output_dir,
        imgsz=imgsz,
        batch_size=batch_size,
        nms_iou_threshold=nms_iou,
        raw_conf_threshold=0.001,
        device=device,
        seed=seed,
    )

    metrics = evaluate_detections(
        predictions=inf_out["detections"],
        ground_truths=gts,
        image_dimensions=dims,
        canonical_classes=config.canonical_classes,
        conf_threshold=conf_thr,
        eval_iou_threshold=eval_iou,
        map_iou_thresholds=map_ious,
        pixel_small_max=float(audit_size_cfg.get("pixel_area_small_max", 1024)),
        pixel_medium_max=float(audit_size_cfg.get("pixel_area_medium_max", 9216)),
        ratio_small_max=float(audit_size_cfg.get("area_ratio_small_max", 0.01)),
        ratio_medium_max=float(audit_size_cfg.get("area_ratio_medium_max", 0.05)),
    )

    split_summary_path = config.manifests_dir / "split_summary.json"
    manifest_hash = None
    if split_summary_path.is_file():
        manifest_hash = read_json(split_summary_path).get("manifest_hash")

    result_payload = {
        "experiment_id": experiment_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "split": split,
        "dataset_manifest_hash": manifest_hash,
        "config_hash": config.config_hash(),
        "model": {
            "id": model_entry["id"],
            "architecture": model_entry["architecture"],
            "source_repo": model_entry["source_repo"],
            "checkpoint_filename": model_entry["checkpoint_filename"],
            "revision": model_entry["revision"],
            "sha256": model_entry["sha256"],
            "file_size_mb": model_entry["file_size_mb"],
            "num_parameters": model_entry["num_parameters"],
            "raw_class_mapping": model_entry["raw_class_mapping"],
            "raw_to_canonical_id": model_entry["raw_to_canonical_id"],
            "missing_canonical_classes": model_entry.get("missing_canonical_classes", []),
            "compatible": bool(model_entry.get("compatible", False)),
            "license": model_entry["license"],
        },
        "inference": inf_out["metadata"],
        "metrics": metrics,
    }

    write_json(output_dir / "metrics.json", result_payload)
    config.save_snapshot(output_dir / "config_snapshot.json")
    return result_payload


def run_baseline_model_selection(
    config: AppConfig,
    split: str = "val",
    device_override: str | None = None,
    output_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Evaluate strictly compatible 2-class candidate models and generate Validation selection report."""
    baseline_dir = (
        output_dir_override.resolve()
        if output_dir_override is not None
        else config.results_dir / "baseline"
    )
    ensure_dir(baseline_dir)

    meta_payload = load_verified_model_metadata(baseline_dir / "model_metadata.json")
    models_meta = meta_payload.get("models", [])
    cfg_exp_ids = {
        str(c["id"]): str(c.get("experiment_id"))
        for c in list_candidate_models(config)
        if c.get("experiment_id")
    }

    # Strictly enforce full 2-class compatibility (both fire and smoke must be supported)
    evaluable_models = [
        m
        for m in models_meta
        if bool(m.get("compatible")) and m.get("local_path") and m.get("task") == "detect"
    ]
    if not evaluable_models:
        raise RuntimeError(
            "No fully compatible 2-class pretrained detection models found in model_metadata.json. "
            "Check blockers in results/baseline/model_metadata.json."
        )

    experiment_results: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []

    for idx, model_entry in enumerate(evaluable_models, start=1):
        exp_id = cfg_exp_ids.get(str(model_entry["id"]), f"E{idx:02d}")
        exp_dir = baseline_dir / f"{exp_id}_{model_entry['id']}_{split}"
        res = evaluate_model_on_split(
            config=config,
            experiment_id=exp_id,
            model_entry=model_entry,
            split=split,
            output_dir=exp_dir,
            device_override=device_override,
        )
        experiment_results.append(res)

        m = res["metrics"]
        comparison_rows.append(
            {
                "experiment_id": exp_id,
                "split": split,
                "model_id": model_entry["id"],
                "architecture": model_entry["architecture"],
                "TP": m["micro"]["tp"],
                "FP": m["micro"]["fp"],
                "FN": m["micro"]["fn"],
                "P": m["micro"]["precision"],
                "R": m["micro"]["recall"],
                "F1": m["micro"]["f1"],
                "mAP50": m["macro"]["mAP50"],
                "mAP50_95": m["macro"]["mAP50_95"],
            }
        )

    csv_path = baseline_dir / ("model_comparison.csv" if split == "val" else f"model_comparison_{split}.csv")
    write_csv(
        csv_path,
        comparison_rows,
        fieldnames=list(comparison_rows[0].keys()),
    )

    # Select winning candidate strictly on Validation split
    selected: dict[str, Any] | None = None
    if split == "val":
        # Primary criterion: highest mAP50-95; tie-breakers: mAP50, F1, R
        ranked = sorted(
            comparison_rows,
            key=lambda r: (
                float(r["mAP50_95"] or 0.0),
                float(r["mAP50"] or 0.0),
                float(r["F1"] or 0.0),
                float(r["R"] or 0.0),
            ),
            reverse=True,
        )
        selected = ranked[0]
        selection_md = _render_model_selection_markdown(
            meta_payload=meta_payload,
            comparison_rows=comparison_rows,
            selected_row=selected,
        )
        write_text(baseline_dir / "model_selection.md", selection_md)
        write_json(
            baseline_dir / "baseline_summary.json",
            {
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "split": split,
                "selection_criterion": (
                    "Full 2-class compatibility (fire + smoke) enforced; ranked by highest Validation "
                    "mAP50-95 (tie-breakers: mAP50, F1, R)"
                ),
                "selected_model": selected,
                "candidates": comparison_rows,
            },
        )

    return {
        "split": split,
        "selected": selected,
        "comparison_rows": comparison_rows,
        "experiments": experiment_results,
        "csv_path": csv_path,
    }


def _fmt_pct(v: Any) -> str:
    if v is None:
        return "N/A"
    return f"{float(v):.4f}"


def _render_model_selection_markdown(
    *,
    meta_payload: dict[str, Any],
    comparison_rows: list[dict[str, Any]],
    selected_row: dict[str, Any],
) -> str:
    lines: list[str] = [
        "# Phase 04 & 05 — Pretrained Model Selection (Validation Only)",
        "",
        f"- **Generated (UTC):** `{dt.datetime.now(dt.timezone.utc).isoformat()}`",
        "- **Selection Split:** Clean Validation (`data/processed/fire_smoke/val`, strictly scene-disjoint `681` images; frozen Test split NOT accessed).",
        "- **Evaluation Protocol:** `640x640`, `batch=1`, `conf=0.25`, `eval_iou=0.50`, `nms_iou=0.70`, `seed=42`, class-aware one-to-one matching, COCO 101-point ranked AP. Only verified 2-class (`fire` + `smoke`) checkpoints are included.",
        "",
        "## 1. Verified 2-Class Candidate Checkpoint Provenance",
        "",
        "| Model ID | Architecture | Checkpoint | Revision (short) | Size (MB) | Params | Raw Names -> Canonical | License |",
        "|---|---|---|---|---:|---:|---|---|",
    ]
    for m in meta_payload.get("models", []):
        if not m.get("compatible"):
            continue
        rev = (m.get("revision") or "N/A")[:10]
        raw_map = m.get("raw_class_mapping") or {}
        norm_map = m.get("raw_to_canonical_id") or {}
        lines.append(
            f"| `{m['id']}` | {m['architecture']} | `{m.get('checkpoint_filename')}` | `{rev}` | "
            f"{m.get('file_size_mb')} | {m.get('num_parameters')} | "
            f"`{raw_map}` -> `{norm_map}` | {m.get('license')} |"
        )

    lines.extend(
        [
            "",
            "## 2. Validation Comparison Summary (E01 vs E02)",
            "",
            "| Exp | Model | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in comparison_rows:
        lines.append(
            f"| `{r['experiment_id']}` | `{r['model_id']}` ({r['architecture']}) | "
            f"{r['TP']} | {r['FP']} | {r['FN']} | {_fmt_pct(r['P'])} | "
            f"{_fmt_pct(r['R'])} | {_fmt_pct(r['F1'])} | "
            f"{_fmt_pct(r['mAP50'])} | **{_fmt_pct(r['mAP50_95'])}** |"
        )

    lines.extend(
        [
            "",
            "## 3. Selected Baseline Model",
            "",
            f"- **Selected Model:** `{selected_row['model_id']}` (`{selected_row['architecture']}`, experiment `{selected_row['experiment_id']}`)",
            "- **Selection Criterion:** Full 2-class (`fire` + `smoke`) compatibility enforced; ranked by highest Validation `mAP50-95` (tie-breakers: `mAP50`, `F1`, `R`).",
            f"- **Measured Validation Metrics:** `TP = {selected_row['TP']}`, `FP = {selected_row['FP']}`, `FN = {selected_row['FN']}`, "
            f"`P = {_fmt_pct(selected_row['P'])}`, `R = {_fmt_pct(selected_row['R'])}`, `F1 = {_fmt_pct(selected_row['F1'])}`, "
            f"`mAP50 = {_fmt_pct(selected_row['mAP50'])}`, `mAP50-95 = {_fmt_pct(selected_row['mAP50_95'])}`.",
            "",
        ]
    )
    return "\n".join(lines)
