"""Unit tests for Phase 02 dataset audit, grouping, duplicate & leakage detection (synthetic fixtures)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from fire_smoke.config import find_project_root, load_config
from fire_smoke.dataset_audit import infer_video_group, run_dataset_audit


def _save_synthetic_image(path: Path, seed: int, size: tuple[int, int] = (160, 120)) -> None:
    rng = np.random.default_rng(seed)
    # Create structured gradients + noise so distinct images have distinct dHashes
    w, h = size
    x = np.linspace(0, 255, w, dtype=np.float32)
    y = np.linspace(0, 255, h, dtype=np.float32)
    xv, yv = np.meshgrid(x, y)
    r = ((xv * ((seed % 5) + 1) + yv * ((seed % 3) + 1)) % 255).astype(np.uint8)
    g = ((xv * ((seed % 4) + 2) - yv * ((seed % 6) + 1)) % 255).astype(np.uint8)
    b = rng.integers(0, 255, size=(h, w), dtype=np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_infer_video_group_patterns() -> None:
    g1 = infer_video_group("5136_SM_ENB_00001.jpg")
    g2 = infer_video_group("5136_SM_ENB_00121.jpg")
    assert g1.group_id == "5136_SM_ENB"
    assert g2.group_id == "5136_SM_ENB"
    assert g1.confidence == "verified"
    assert g1.is_ambiguous is False

    g_generic = infer_video_group("frame_720.jpg")
    assert g_generic.is_ambiguous is True
    assert g_generic.confidence == "ambiguous"
    assert g_generic.group_id.startswith("ambiguous::")

    g_generic2 = infer_video_group("frame_730.jpg")
    assert g_generic2.is_ambiguous is True
    assert g_generic2.group_id != g_generic.group_id

    g_single = infer_video_group("Inf_smoke_white_dark.jpg")
    assert g_single.confidence == "singleton"
    assert g_single.is_ambiguous is False


def test_dataset_audit_detects_issues_duplicates_and_leakage(tmp_path: Path) -> None:
    raw = tmp_path / "fire&smoke"
    tr_img = raw / "Train" / "Train" / "images"
    tr_lbl = raw / "Train" / "Train" / "labels"
    va_img = raw / "Val" / "Val" / "images"
    va_lbl = raw / "Val" / "Val" / "labels"
    for d in (tr_img, tr_lbl, va_img, va_lbl):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Valid structured video group in Train (positive + negative)
    _save_synthetic_image(tr_img / "5136_SM_ENB_00001.png", seed=10)
    (tr_lbl / "5136_SM_ENB_00001.txt").write_text("0 0.5 0.5 0.1 0.1\n1 0.4 0.4 0.4 0.5\n", encoding="utf-8")

    _save_synthetic_image(tr_img / "5136_SM_ENB_00002.png", seed=11)
    (tr_lbl / "5136_SM_ENB_00002.txt").write_text("", encoding="utf-8")  # negative image

    # 2. Ambiguous generic filename in Train + invalid bbox line
    _save_synthetic_image(tr_img / "frame_720.png", seed=12)
    (tr_lbl / "frame_720.txt").write_text("9 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # 3. Missing annotation in Train
    _save_synthetic_image(tr_img / "4929_FL_VTSP_00001.png", seed=13)

    # 4. Corrupted image in Train
    (tr_img / "corrupt_clip_0001.png").write_bytes(b"not-a-valid-image")
    (tr_lbl / "corrupt_clip_0001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # 5. Orphan label in Train
    (tr_lbl / "orphan_0001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # 6. Val image that shares verified video group + exact duplicate of Train image
    exact_bytes = (tr_img / "5136_SM_ENB_00001.png").read_bytes()
    (va_img / "5136_SM_ENB_00099.png").write_bytes(exact_bytes)
    (va_lbl / "5136_SM_ENB_00099.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    # 7. Near-duplicate of Train image in Val (slight brightness tweak, different SHA-256)
    with Image.open(tr_img / "5136_SM_ENB_00002.png") as im:
        arr = np.asarray(im, dtype=np.int16)
        tweaked = np.clip(arr + 2, 0, 255).astype(np.uint8)
        Image.fromarray(tweaked, mode="RGB").save(va_img / "val_near_dup_0001.png", format="PNG")
    (va_lbl / "val_near_dup_0001.txt").write_text("1 0.5 0.5 0.3 0.3\n", encoding="utf-8")

    cfg = load_config(project_root=find_project_root(), dataset_root_override=raw)
    out_dir = tmp_path / "audit_out"
    result = run_dataset_audit(cfg, raw_root_override=raw, output_dir_override=out_dir, generate_plots=True)

    summary = result["summary"]
    assert summary["splits"]["train"]["total_images"] == 5
    assert summary["splits"]["val"]["total_images"] == 2
    assert summary["totals"]["total_corrupted_images"] == 1
    assert summary["totals"]["total_missing_annotations"] == 1
    assert summary["totals"]["total_orphan_annotations"] == 1
    assert summary["totals"]["total_negative_images"] == 1
    assert summary["grouping"]["ambiguous_images"] == 1

    # Leakage assertions
    assert summary["leakage"]["has_leakage"] is True
    assert summary["leakage"]["exact_sha256_cross_split_pairs"] == 1
    assert summary["leakage"]["near_duplicate_cross_split_pairs"] >= 1
    assert "5136_SM_ENB" in summary["leakage"]["shared_verified_groups"]

    # Check all required files and figures exist
    expected_files = [
        "dataset_summary.json",
        "dataset_summary.csv",
        "class_distribution.csv",
        "bbox_statistics.csv",
        "dataset_issues.csv",
        "duplicate_images.csv",
        "group_manifest.csv",
        "dataset_analysis.md",
    ]
    for fname in expected_files:
        assert (out_dir / fname).is_file(), f"Missing audit output: {fname}"

    figures_dir = out_dir / "figures"
    assert len(list(figures_dir.glob("*.png"))) == 7
