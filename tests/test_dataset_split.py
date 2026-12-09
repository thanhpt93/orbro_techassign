"""Unit tests for Phase 03 safe group-based dataset splitting and leakage gates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fire_smoke.config import find_project_root, load_config
from fire_smoke.dataset_split import SplitBlockedError, run_dataset_split


def _make_distinct_image(path: Path, idx: int) -> None:
    """Generate synthetic images with distinct low-frequency gradients so dHashes differ."""
    w, h = 128, 96
    rng = np.random.default_rng(1000 + idx * 97)
    # Random 8x8 coarse block pattern upscaled to guarantee distinct perceptual hashes
    coarse = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    img = Image.fromarray(coarse, mode="RGB").resize((w, h), resample=Image.Resampling.BILINEAR)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")


def _build_clean_synthetic_dataset(root: Path) -> None:
    tr_img = root / "Train" / "Train" / "images"
    tr_lbl = root / "Train" / "Train" / "labels"
    va_img = root / "Val" / "Val" / "images"
    va_lbl = root / "Val" / "Val" / "labels"

    idx = 0
    # 10 distinct verified video groups in Train, 3 frames each (30 images total)
    for g in range(10):
        for frame in range(3):
            idx += 1
            stem = f"clip{g:02d}_CAM_{frame:04d}"
            _make_distinct_image(tr_img / f"{stem}.png", idx)
            if frame == 2 and g % 3 == 0:
                label_text = ""  # negative sample
            elif g % 2 == 0:
                label_text = "0 0.5 0.5 0.15 0.20\n"
            else:
                label_text = "1 0.5 0.5 0.35 0.40\n"
            tr_lbl.mkdir(parents=True, exist_ok=True)
            (tr_lbl / f"{stem}.txt").write_text(label_text, encoding="utf-8")

    # 2 distinct verified video groups in Val (6 images total), no overlap with Train
    for g in range(2):
        for frame in range(3):
            idx += 1
            stem = f"valclip{g:02d}_CAM_{frame:04d}"
            _make_distinct_image(va_img / f"{stem}.png", idx)
            va_lbl.mkdir(parents=True, exist_ok=True)
            (va_lbl / f"{stem}.txt").write_text("0 0.4 0.4 0.1 0.1\n1 0.6 0.6 0.3 0.3\n", encoding="utf-8")


def test_clean_group_split_reproducible_and_verified(tmp_path: Path) -> None:
    raw = tmp_path / "raw_ds"
    _build_clean_synthetic_dataset(raw)
    cfg = load_config(project_root=find_project_root(), dataset_root_override=raw)

    # Dry-run must NOT create processed dataset directory
    proc_dir = tmp_path / "processed"
    man_dir = tmp_path / "manifests"
    audit_dir = tmp_path / "audit"
    dry_res = run_dataset_split(
        cfg,
        raw_root_override=raw,
        processed_root_override=proc_dir,
        manifests_dir_override=man_dir,
        audit_output_dir_override=audit_dir,
        dry_run=True,
        generate_plots=False,
    )
    assert dry_res["summary"]["status"] == "dry_run_ready"
    assert not proc_dir.exists()

    # Apply split twice -> identical manifest_hash & test_manifest_hash
    res1 = run_dataset_split(
        cfg,
        raw_root_override=raw,
        processed_root_override=proc_dir,
        manifests_dir_override=man_dir,
        audit_output_dir_override=audit_dir,
        dry_run=False,
        generate_plots=False,
    )
    res2 = run_dataset_split(
        cfg,
        raw_root_override=raw,
        processed_root_override=proc_dir,
        manifests_dir_override=man_dir,
        audit_output_dir_override=audit_dir,
        dry_run=False,
        generate_plots=False,
    )
    assert res1["summary"]["status"] == "applied"
    assert res1["summary"]["test_set_frozen"] is True
    assert res1["summary"]["manifest_hash"] == res2["summary"]["manifest_hash"]
    assert res1["summary"]["test_manifest_hash"] == res2["summary"]["test_manifest_hash"]
    assert res1["verification"]["verified"] is True

    # Verify 80/20 split of 30 Train images (10 groups -> 8 train groups = 24 imgs, 2 test groups = 6 imgs)
    assert res1["summary"]["splits"]["train"]["images"] == 24
    assert res1["summary"]["splits"]["test"]["images"] == 6
    assert res1["summary"]["splits"]["val"]["images"] == 6

    # Verify zero group leakage between train, val, and test
    group_splits: dict[str, set[str]] = {}
    for row in res1["manifest_rows"]:
        group_splits.setdefault(row["group_id"], set()).add(row["assigned_split"])
    assert all(len(s) == 1 for s in group_splits.values())

    # Verify required outputs exist and raw files remain untouched
    assert (proc_dir / "data.yaml").is_file()
    assert (man_dir / "split_manifest.csv").is_file()
    assert (man_dir / "split_summary.json").is_file()
    assert (man_dir / "leakage_report.csv").is_file()
    assert (man_dir / "dataset_checksums.csv").is_file()
    assert len(list((raw / "Train" / "Train" / "images").glob("*.png"))) == 30


def test_split_blocks_on_ambiguous_groups_and_resolves_with_override(tmp_path: Path) -> None:
    raw = tmp_path / "raw_ambig"
    _build_clean_synthetic_dataset(raw)
    # Add an ambiguous generic filename
    _make_distinct_image(raw / "Train" / "Train" / "images" / "frame_720.png", idx=999)
    (raw / "Train" / "Train" / "labels" / "frame_720.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    cfg = load_config(project_root=find_project_root(), dataset_root_override=raw)
    proc_dir = tmp_path / "processed"
    man_dir = tmp_path / "manifests"
    audit_dir = tmp_path / "audit"

    with pytest.raises(SplitBlockedError, match="ambiguous"):
        run_dataset_split(
            cfg,
            raw_root_override=raw,
            processed_root_override=proc_dir,
            manifests_dir_override=man_dir,
            audit_output_dir_override=audit_dir,
            dry_run=False,
            generate_plots=False,
        )

    # Supply manual group override CSV to resolve ambiguity cleanly
    override_csv = tmp_path / "overrides.csv"
    override_csv.write_text("filename,group_id\nframe_720.png,verified_cam_manual_01\n", encoding="utf-8")

    res = run_dataset_split(
        cfg,
        raw_root_override=raw,
        processed_root_override=proc_dir,
        manifests_dir_override=man_dir,
        audit_output_dir_override=audit_dir,
        dry_run=False,
        group_overrides_csv=override_csv,
        generate_plots=False,
    )
    assert res["summary"]["status"] == "applied"
    assert res["verification"]["verified"] is True


def test_split_blocks_on_train_val_leakage_and_supports_explicit_reallocation(tmp_path: Path) -> None:
    raw = tmp_path / "raw_leak"
    _build_clean_synthetic_dataset(raw)

    # Inject a Train video group frame into Val (shared verified group leakage)
    _make_distinct_image(raw / "Val" / "Val" / "images" / "clip00_CAM_0099.png", idx=888)
    (raw / "Val" / "Val" / "labels" / "clip00_CAM_0099.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    cfg = load_config(project_root=find_project_root(), dataset_root_override=raw)
    proc_dir = tmp_path / "processed"
    man_dir = tmp_path / "manifests"
    audit_dir = tmp_path / "audit"

    # Default policy refuses to proceed silently
    with pytest.raises(SplitBlockedError, match="leakage"):
        run_dataset_split(
            cfg,
            raw_root_override=raw,
            processed_root_override=proc_dir,
            manifests_dir_override=man_dir,
            audit_output_dir_override=audit_dir,
            dry_run=False,
            generate_plots=False,
        )

    # Explicit resolution moves leaking Val frame into Train pool in processed copy (raw untouched)
    res = run_dataset_split(
        cfg,
        raw_root_override=raw,
        processed_root_override=proc_dir,
        manifests_dir_override=man_dir,
        audit_output_dir_override=audit_dir,
        dry_run=False,
        resolve_val_leakage="reallocate_to_train",
        generate_plots=False,
    )
    assert res["summary"]["status"] == "applied"
    assert res["summary"]["reallocated_from_val_count"] == 1
    assert res["verification"]["verified"] is True
    assert res["verification"]["cross_split_verified_groups"] == 0
    # Raw Val file must still exist untouched
    assert (raw / "Val" / "Val" / "images" / "clip00_CAM_0099.png").is_file()


def test_structured_site_clips_achieve_accurate_80_20_ratio(tmp_path: Path) -> None:
    raw = tmp_path / "raw_sites"
    tr_img = raw / "Train" / "Train" / "images"
    tr_lbl = raw / "Train" / "Train" / "labels"
    va_img = raw / "Val" / "Val" / "images"
    va_lbl = raw / "Val" / "Val" / "labels"
    for d in (tr_img, tr_lbl, va_img, va_lbl):
        d.mkdir(parents=True, exist_ok=True)

    sites = ["GAH", "ENB", "FWW", "OLMF"]
    idx = 0
    # 40 unique 4-digit clip IDs across 4 sites, 2 frames each (80 Train images)
    for clip_id in range(40):
        site = sites[clip_id % len(sites)]
        cls_tag = "FL" if clip_id % 2 == 0 else "SM"
        lbl_line = "0 0.5 0.5 0.1 0.1\n" if clip_id % 2 == 0 else "1 0.5 0.5 0.4 0.4\n"
        for f in (1, 121):
            idx += 1
            stem = f"{clip_id:04d}_{cls_tag}_{site}_{f:05d}"
            _make_distinct_image(tr_img / f"{stem}.png", idx)
            (tr_lbl / f"{stem}.txt").write_text(lbl_line, encoding="utf-8")

    # 4 Val images in distinct clip IDs
    for clip_id in range(9000, 9002):
        for f in (1, 121):
            idx += 1
            stem = f"{clip_id:04d}_FL_RE_{f:05d}"
            _make_distinct_image(va_img / f"{stem}.png", idx)
            (va_lbl / f"{stem}.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    cfg = load_config(project_root=find_project_root(), dataset_root_override=raw)
    res = run_dataset_split(
        cfg,
        raw_root_override=raw,
        processed_root_override=tmp_path / "proc",
        manifests_dir_override=tmp_path / "man",
        audit_output_dir_override=tmp_path / "audit",
        dry_run=True,
        generate_plots=False,
    )
    assert res["summary"]["status"] == "dry_run_ready"
    tr_n = res["summary"]["splits"]["train"]["images"]
    te_n = res["summary"]["splits"]["test"]["images"]
    assert tr_n + te_n == 80
    assert 0.77 <= (tr_n / 80.0) <= 0.83
    assert 0.17 <= (te_n / 80.0) <= 0.23


def test_reallocate_val_leakage_moves_entire_val_video_group_atomically(tmp_path: Path) -> None:
    raw = tmp_path / "raw_atomic_val"
    _build_clean_synthetic_dataset(raw)

    # Make ONE frame of valclip00_CAM an exact duplicate of a Train image, while leaving the other
    # 2 frames of valclip00_CAM visually distinct. Atomic closure must move ALL 3 frames of valclip00_CAM
    # so valclip00_CAM is never split between Train/Test and Val.
    train_sample = next((raw / "Train" / "Train" / "images").glob("*.png"))
    val_target = raw / "Val" / "Val" / "images" / "valclip00_CAM_0000.png"
    val_target.write_bytes(train_sample.read_bytes())

    cfg = load_config(project_root=find_project_root(), dataset_root_override=raw)
    res = run_dataset_split(
        cfg,
        raw_root_override=raw,
        processed_root_override=tmp_path / "proc",
        manifests_dir_override=tmp_path / "man",
        audit_output_dir_override=tmp_path / "audit",
        dry_run=False,
        resolve_val_leakage="reallocate_to_train",
        generate_plots=False,
    )
    assert res["summary"]["status"] == "applied"
    assert res["summary"]["reallocated_from_val_count"] == 3
    assert res["summary"]["splits"]["val"]["images"] == 3
    assert res["verification"]["verified"] is True
    assert res["verification"]["cross_split_verified_groups"] == 0
    assert res["verification"]["cross_split_exact_duplicates"] == 0


def test_balance_val_test_preserves_train_and_balances_val_test_without_leakage(tmp_path: Path) -> None:
    raw = tmp_path / "raw_bal"
    tr_img = raw / "Train" / "Train" / "images"
    tr_lbl = raw / "Train" / "Train" / "labels"
    va_img = raw / "Val" / "Val" / "images"
    va_lbl = raw / "Val" / "Val" / "labels"
    for d in (tr_img, tr_lbl, va_img, va_lbl):
        d.mkdir(parents=True, exist_ok=True)

    idx = 0
    # 50 Train groups x 2 frames = 100 images -> 80 Train / 20 Test initially
    for clip_id in range(50):
        cls_tag = "FL" if clip_id % 2 == 0 else "SM"
        lbl_line = "0 0.5 0.5 0.1 0.1\n" if clip_id % 2 == 0 else "1 0.5 0.5 0.4 0.4\n"
        for f in (1, 121):
            idx += 1
            stem = f"{clip_id:04d}_{cls_tag}_GAH_{f:05d}"
            _make_distinct_image(tr_img / f"{stem}.png", idx)
            (tr_lbl / f"{stem}.txt").write_text(lbl_line, encoding="utf-8")

    # 2 Val groups x 2 frames = 4 images initially (much smaller than 20 Test images)
    for clip_id in range(9000, 9002):
        for f in (1, 121):
            idx += 1
            stem = f"{clip_id:04d}_SM_ENB_{f:05d}"
            _make_distinct_image(va_img / f"{stem}.png", idx)
            (va_lbl / f"{stem}.txt").write_text("1 0.5 0.5 0.4 0.4\n", encoding="utf-8")

    cfg = load_config(project_root=find_project_root(), dataset_root_override=raw)
    base = run_dataset_split(
        cfg,
        raw_root_override=raw,
        processed_root_override=tmp_path / "proc_base",
        manifests_dir_override=tmp_path / "man_base",
        audit_output_dir_override=tmp_path / "audit_base",
        dry_run=False,
        generate_plots=False,
        balance_val_test=False,
    )
    bal = run_dataset_split(
        cfg,
        raw_root_override=raw,
        processed_root_override=tmp_path / "proc_bal",
        manifests_dir_override=tmp_path / "man_bal",
        audit_output_dir_override=tmp_path / "audit_bal",
        dry_run=False,
        generate_plots=False,
        balance_val_test=True,
    )

    base_train = {r["filename"] for r in base["manifest_rows"] if r["assigned_split"] == "train"}
    bal_train = {r["filename"] for r in bal["manifest_rows"] if r["assigned_split"] == "train"}
    assert base_train == bal_train
    assert bal["summary"]["balance_val_test"] is True
    assert bal["summary"]["rebalanced_from_test_to_val_count"] > 0
    val_n = bal["summary"]["splits"]["val"]["images"]
    test_n = bal["summary"]["splits"]["test"]["images"]
    assert val_n + test_n == base["summary"]["splits"]["val"]["images"] + base["summary"]["splits"]["test"]["images"]
    assert abs(val_n - test_n) <= 4
    assert bal["verification"]["verified"] is True
    assert bal["verification"]["cross_split_verified_groups"] == 0
    assert bal["verification"]["cross_split_exact_duplicates"] == 0
