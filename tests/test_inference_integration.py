"""Integration tests for Phase 04 & 05 model loading, inference, and evaluation pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from fire_smoke.config import load_config
from fire_smoke.evaluate import load_yolo_split_ground_truth
from fire_smoke.inference import run_image_directory_inference
from fire_smoke.metrics import evaluate_detections
from fire_smoke.model_registry import load_verified_model_metadata

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_frozen_test_split_guard_in_run_baseline_cli() -> None:
    """Verify scripts/run_baseline.py refuses --split test without --confirm-frozen-test."""
    import importlib.util

    script_path = PROJECT_ROOT / "scripts" / "run_baseline.py"
    spec = importlib.util.spec_from_file_location("run_baseline_cli", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rc = mod.main(["--split", "test"])
    assert rc == 2


def test_end_to_end_pretrained_inference_on_two_val_images(tmp_path: Path) -> None:
    """Smoke-test real checkpoint loading, canonical class mapping, and metric computation."""
    meta_path = PROJECT_ROOT / "results" / "baseline" / "model_metadata.json"
    if not meta_path.is_file():
        pytest.skip("model_metadata.json not generated yet")

    meta = load_verified_model_metadata(meta_path)
    compatible = [m for m in meta.get("models", []) if m.get("compatible") and m.get("local_path")]
    if not compatible:
        pytest.skip("No compatible pretrained checkpoint downloaded locally")

    config = load_config(project_root=PROJECT_ROOT)
    val_images_dir = config.processed_dataset_root / "val" / "images"
    if not val_images_dir.is_dir():
        pytest.skip("Processed val split not materialized locally")

    model_entry = compatible[0]
    ckpt_path = config.resolve_path(model_entry["local_path"])
    if not ckpt_path.is_file():
        pytest.skip(f"Checkpoint file missing: {ckpt_path}")

    all_paths, all_gts, all_dims = load_yolo_split_ground_truth(
        processed_root=config.processed_dataset_root,
        split="val",
        canonical_classes=config.canonical_classes,
    )
    sample_paths = all_paths[:2]
    sample_ids = {p.name for p in sample_paths}
    sample_gts = [g for g in all_gts if g.image_id in sample_ids]
    sample_dims = {k: v for k, v in all_dims.items() if k in sample_ids}

    inf_out = run_image_directory_inference(
        checkpoint_path=ckpt_path,
        image_paths=sample_paths,
        raw_to_canonical_id={int(k): int(v) for k, v in model_entry["raw_to_canonical_id"].items()},
        canonical_classes=config.canonical_classes,
        output_dir=tmp_path,
        imgsz=640,
        batch_size=1,
        nms_iou_threshold=0.70,
        raw_conf_threshold=0.001,
        device="auto",
        seed=42,
    )

    assert inf_out["metadata"]["num_images"] == 2
    assert (tmp_path / "raw_predictions.csv").is_file()
    assert (tmp_path / "raw_predictions.json").is_file()
    # All normalized predictions must strictly belong to canonical IDs {0, 1}
    assert all(d.class_id in {0, 1} for d in inf_out["detections"])

    metrics = evaluate_detections(
        predictions=inf_out["detections"],
        ground_truths=sample_gts,
        image_dimensions=sample_dims,
        canonical_classes=config.canonical_classes,
        conf_threshold=0.25,
        eval_iou_threshold=0.50,
    )
    assert set(metrics["per_class"].keys()) == {"fire", "smoke"}
    assert metrics["micro"]["tp"] + metrics["micro"]["fn"] == len(sample_gts)
    assert sum(c["gt_count"] for c in metrics["per_class"].values()) == len(sample_gts)
