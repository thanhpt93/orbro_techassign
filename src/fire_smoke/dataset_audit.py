"""Phase 02: Comprehensive read-only dataset audit and leakage inspection.

Never modifies, deletes, or overwrites any files inside the raw dataset.
"""

from __future__ import annotations

import datetime as dt
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = False

from fire_smoke.config import AppConfig
from fire_smoke.utils.hashing import compute_dhash, format_hex_hash, sha256_file
from fire_smoke.utils.io import ensure_dir, write_csv, write_json, write_text
from fire_smoke.utils.yolo import (
    YoloBox,
    classify_object_size_pixel,
    classify_object_size_ratio,
    parse_yolo_label_file,
)

# Precomputed 8-bit popcount lookup table for fast vectorized Hamming distance on 64-bit hashes
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

# Matches structured names ending in a numeric frame/index token separated by _ or -
# Example: 5136_SM_ENB_00001 -> prefix="5136_SM_ENB", frame_idx="00001"
_TRAILING_INDEX_RE = re.compile(r"^(?P<prefix>.+?)[_-](?P<index>\d{1,8})$")
# Matches names like frame0001 or img123
_COMPACT_GENERIC_RE = re.compile(r"^(?P<prefix>[a-zA-Z]+)(?P<index>\d{1,8})$")


@dataclass(frozen=True)
class SplitPaths:
    """Resolved image and label directories for one raw split (train or val)."""

    split_name: str
    images_dir: Path
    labels_dir: Path


@dataclass
class GroupInference:
    """Inferred video/event group assignment for a single image filename."""

    group_id: str
    candidate_prefix: str
    frame_index: str | None
    confidence: str  # "verified", "singleton", "ambiguous"
    is_ambiguous: bool
    reason: str


def infer_video_group(
    filename: str,
    ambiguous_generic_prefixes: set[str] | None = None,
) -> GroupInference:
    """Infer potential video/event group from an image filename.

    - Structured prefixes with trailing numeric indices (e.g. ``5136_SM_ENB_00001.jpg``)
      are assigned to group ``5136_SM_ENB`` with ``confidence="verified"``.
    - Generic stems (e.g. ``frame_720.jpg``, ``img_001.jpg``) are explicitly marked
      ``is_ambiguous=True`` so unrelated videos are never silently merged or split.
    - Non-indexed descriptive filenames (e.g. ``Inf_smoke_white_dark.jpg``) become
      singletons unless grouped via an explicit manual override manifest.
    """
    generic = {
        p.lower()
        for p in (
            ambiguous_generic_prefixes
            or {
                "frame",
                "img",
                "image",
                "pic",
                "photo",
                "capture",
                "snapshot",
                "sample",
                "vid",
                "video",
                "screenshot",
            }
        )
    }
    stem = Path(filename).stem

    match = _TRAILING_INDEX_RE.match(stem)
    if match:
        prefix = match.group("prefix")
        frame_idx = match.group("index")
        prefix_lower = prefix.lower()
        # Strip trailing generic tokens like "video_frame" if the entire prefix is generic
        prefix_tokens = [tok for tok in re.split(r"[_\-\s]+", prefix_lower) if tok]
        if prefix_lower in generic or (prefix_tokens and all(t in generic for t in prefix_tokens)):
            return GroupInference(
                group_id=f"ambiguous::{stem}",
                candidate_prefix=prefix,
                frame_index=frame_idx,
                confidence="ambiguous",
                is_ambiguous=True,
                reason=(
                    f"Generic filename prefix '{prefix}' does not prove shared video provenance; "
                    "flagged for manual verification."
                ),
            )
        # Also flag purely numeric prefixes (e.g. 001_002) as ambiguous
        if prefix.isdigit():
            return GroupInference(
                group_id=f"ambiguous::{stem}",
                candidate_prefix=prefix,
                frame_index=frame_idx,
                confidence="ambiguous",
                is_ambiguous=True,
                reason=(
                    f"Purely numeric prefix '{prefix}' is ambiguous; flagged for manual verification."
                ),
            )
        return GroupInference(
            group_id=prefix,
            candidate_prefix=prefix,
            frame_index=frame_idx,
            confidence="verified",
            is_ambiguous=False,
            reason="Structured video/event prefix with trailing numeric frame index.",
        )

    compact_match = _COMPACT_GENERIC_RE.match(stem)
    if compact_match and compact_match.group("prefix").lower() in generic:
        prefix = compact_match.group("prefix")
        frame_idx = compact_match.group("index")
        return GroupInference(
            group_id=f"ambiguous::{stem}",
            candidate_prefix=prefix,
            frame_index=frame_idx,
            confidence="ambiguous",
            is_ambiguous=True,
            reason=(
                f"Compact generic filename prefix '{prefix}' does not prove shared video provenance; "
                "flagged for manual verification."
            ),
        )

    return GroupInference(
        group_id=stem,
        candidate_prefix=stem,
        frame_index=None,
        confidence="singleton",
        is_ambiguous=False,
        reason="No trailing frame index detected; treated as independent singleton image.",
    )


def discover_raw_splits(raw_root: Path, data_cfg: dict[str, Any]) -> dict[str, SplitPaths]:
    """Locate Train and Validation image/label directories without modifying files."""
    if not raw_root.exists():
        raise FileNotFoundError(
            f"Raw dataset directory does not exist: {raw_root}\n"
            "Supply the dataset path via --dataset-root <path>, environment variable "
            "FIRE_SMOKE_DATASET_ROOT, or dataset.raw_root in configs/data.yaml."
        )

    candidates = data_cfg.get("dataset", {}).get(
        "split_candidates",
        {
            "train": [
                {"images": "Train/Train/images", "labels": "Train/Train/labels"},
                {"images": "Train/images", "labels": "Train/labels"},
                {"images": "train/images", "labels": "train/labels"},
            ],
            "val": [
                {"images": "Val/Val/images", "labels": "Val/Val/labels"},
                {"images": "Val/images", "labels": "Val/labels"},
                {"images": "val/images", "labels": "val/labels"},
            ],
        },
    )

    resolved: dict[str, SplitPaths] = {}
    for split_name in ("train", "val"):
        split_opts = candidates.get(split_name, [])
        found: SplitPaths | None = None
        for opt in split_opts:
            img_dir = raw_root / opt["images"]
            lbl_dir = raw_root / opt["labels"]
            if img_dir.is_dir() and lbl_dir.is_dir():
                found = SplitPaths(split_name=split_name, images_dir=img_dir, labels_dir=lbl_dir)
                break
        if found is None:
            tried = [f"({o['images']}, {o['labels']})" for o in split_opts]
            raise FileNotFoundError(
                f"Could not find '{split_name}' images/labels directories under {raw_root}. "
                f"Checked: {', '.join(tried)}"
            )
        resolved[split_name] = found
    return resolved


def _find_near_duplicate_pairs(
    records: list[dict[str, Any]],
    hamming_threshold: int,
) -> list[dict[str, Any]]:
    """Find near-duplicate image pairs via fast vectorized Hamming distance on 64-bit dHashes.

    Excludes exact SHA-256 duplicates (already reported separately).
    """
    valid = [r for r in records if r["dhash_int"] is not None]
    n = len(valid)
    if n < 2:
        return []

    hashes = np.array([int(r["dhash_int"]) for r in valid], dtype=np.uint64)
    pairs: list[dict[str, Any]] = []

    # Process in row blocks to keep memory bounded even for large datasets
    block_size = 512
    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        block_hashes = hashes[start:end]
        for local_idx, i in enumerate(range(start, end)):
            if i + 1 >= n:
                continue
            xor_vals = np.bitwise_xor(block_hashes[local_idx], hashes[i + 1 :])
            # View uint64 array as 8 bytes per element and sum LUT popcounts
            byte_view = xor_vals.view(np.uint8).reshape(-1, 8)
            dists = _POPCOUNT_LUT[byte_view].sum(axis=1)
            matches = np.nonzero(dists <= hamming_threshold)[0]
            for rel_j in matches:
                j = i + 1 + int(rel_j)
                rec_a = valid[i]
                rec_b = valid[j]
                if rec_a["sha256"] == rec_b["sha256"]:
                    continue
                is_cross_split = rec_a["split"] != rec_b["split"]
                pairs.append(
                    {
                        "duplicate_type": "near_duplicate_dhash",
                        "hamming_distance": int(dists[rel_j]),
                        "cross_split_leakage": is_cross_split,
                        "split_a": rec_a["split"],
                        "filename_a": rec_a["filename"],
                        "rel_path_a": rec_a["image_rel_path"],
                        "sha256_a": rec_a["sha256"],
                        "split_b": rec_b["split"],
                        "filename_b": rec_b["filename"],
                        "rel_path_b": rec_b["image_rel_path"],
                        "sha256_b": rec_b["sha256"],
                    }
                )
    return pairs


def _compute_numeric_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "p25": None,
            "median": None,
            "mean": None,
            "p75": None,
            "p95": None,
            "max": None,
            "std": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 6),
        "p25": round(float(np.percentile(arr, 25)), 6),
        "median": round(float(np.median(arr)), 6),
        "mean": round(float(np.mean(arr)), 6),
        "p75": round(float(np.percentile(arr, 75)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "max": round(float(np.max(arr)), 6),
        "std": round(float(np.std(arr)), 6),
    }


def _inspect_image_file(img_path: Path, hash_size: int) -> dict[str, Any]:
    """Read image once, compute SHA-256, verify full decode integrity, and compute dHash."""
    img_sha256 = sha256_file(img_path)
    file_size = img_path.stat().st_size
    try:
        with Image.open(img_path) as loaded:
            img_format = loaded.format
            loaded = ImageOps.exif_transpose(loaded)
            loaded.load()
            width, height = loaded.size
            img_mode = loaded.mode
            dhash_int = compute_dhash(loaded, hash_size=hash_size)
            dhash_hex = format_hex_hash(dhash_int, hash_size=hash_size)
        return {
            "sha256": img_sha256,
            "file_size_bytes": file_size,
            "width": width,
            "height": height,
            "image_format": img_format,
            "image_mode": img_mode,
            "dhash_int": dhash_int,
            "dhash_hex": dhash_hex,
            "is_corrupted": False,
            "error": None,
        }
    except Exception as exc:
        return {
            "sha256": img_sha256,
            "file_size_bytes": file_size,
            "width": None,
            "height": None,
            "image_format": None,
            "image_mode": None,
            "dhash_int": None,
            "dhash_hex": None,
            "is_corrupted": True,
            "error": str(exc),
        }


def run_dataset_audit(
    config: AppConfig,
    raw_root_override: Path | None = None,
    output_dir_override: Path | None = None,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Execute the full Phase 02 dataset audit and write all analysis artifacts."""
    raw_root = raw_root_override.resolve() if raw_root_override else config.raw_dataset_root
    output_dir = output_dir_override.resolve() if output_dir_override else config.audit_output_dir
    ensure_dir(output_dir)

    data_cfg = config.data
    audit_cfg = data_cfg.get("audit", {})
    canonical_classes = config.canonical_classes
    valid_class_ids = set(canonical_classes.keys())

    image_exts = {
        ext.lower()
        for ext in data_cfg.get("dataset", {}).get(
            "image_extensions", [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
        )
    }
    label_ext = str(data_cfg.get("dataset", {}).get("label_extension", ".txt")).lower()
    hash_size = int(audit_cfg.get("perceptual_hash_size", 8))
    hamming_threshold = int(audit_cfg.get("near_duplicate_hamming_threshold", 6))
    ambiguous_prefixes = set(audit_cfg.get("ambiguous_generic_prefixes", []))

    size_cfg = audit_cfg.get("size_definitions", {})
    px_small_max = float(size_cfg.get("pixel_area_small_max", 1024))
    px_medium_max = float(size_cfg.get("pixel_area_medium_max", 9216))
    ratio_small_max = float(size_cfg.get("area_ratio_small_max", 0.01))
    ratio_medium_max = float(size_cfg.get("area_ratio_medium_max", 0.05))

    splits = discover_raw_splits(raw_root, data_cfg)

    image_records: list[dict[str, Any]] = []
    bbox_records: list[dict[str, Any]] = []
    issue_records: list[dict[str, Any]] = []
    split_counters: dict[str, dict[str, Any]] = {}

    filename_occurrences: dict[str, list[dict[str, str]]] = defaultdict(list)

    for split_name, sp in splits.items():
        all_img_files = sorted(
            p for p in sp.images_dir.rglob("*") if p.is_file() and p.suffix.lower() in image_exts
        )
        all_lbl_files = sorted(
            p for p in sp.labels_dir.rglob("*") if p.is_file() and p.suffix.lower() == label_ext
        )

        # Index labels by stem (detect duplicate stems in same split too)
        lbl_by_stem: dict[str, list[Path]] = defaultdict(list)
        for lbl_path in all_lbl_files:
            lbl_by_stem[lbl_path.stem].append(lbl_path)
            if len(lbl_by_stem[lbl_path.stem]) > 1:
                issue_records.append(
                    {
                        "split": split_name,
                        "issue_type": "duplicate_label_filename",
                        "severity": "error",
                        "filename": lbl_path.name,
                        "rel_path": lbl_path.relative_to(raw_root).as_posix(),
                        "line_number": "",
                        "detail": f"Multiple label files share stem '{lbl_path.stem}' in {split_name}.",
                    }
                )

        img_stems_seen: dict[str, list[Path]] = defaultdict(list)
        corrupted_count = 0
        missing_label_count = 0
        empty_label_count = 0
        valid_labeled_images = 0
        positive_images = 0
        negative_images = 0
        images_with_label_errors = 0

        max_workers = min(8, max(1, os.cpu_count() or 4))
        if len(all_img_files) > 16 and max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                inspected_list = list(
                    pool.map(lambda p: _inspect_image_file(p, hash_size), all_img_files)
                )
        else:
            inspected_list = [_inspect_image_file(p, hash_size) for p in all_img_files]

        for img_path, img_meta in zip(all_img_files, inspected_list):
            rel_img = img_path.relative_to(raw_root).as_posix()
            stem = img_path.stem
            img_stems_seen[stem].append(img_path)
            filename_occurrences[img_path.name.lower()].append(
                {"split": split_name, "filename": img_path.name, "rel_path": rel_img}
            )
            if len(img_stems_seen[stem]) > 1:
                issue_records.append(
                    {
                        "split": split_name,
                        "issue_type": "duplicate_image_stem_in_split",
                        "severity": "error",
                        "filename": img_path.name,
                        "rel_path": rel_img,
                        "line_number": "",
                        "detail": f"Multiple images share stem '{stem}' in {split_name}.",
                    }
                )

            img_sha256 = img_meta["sha256"]
            width = img_meta["width"]
            height = img_meta["height"]
            img_format = img_meta["image_format"]
            img_mode = img_meta["image_mode"]
            dhash_int = img_meta["dhash_int"]
            dhash_hex = img_meta["dhash_hex"]
            is_corrupted = img_meta["is_corrupted"]
            if is_corrupted:
                corrupted_count += 1
                issue_records.append(
                    {
                        "split": split_name,
                        "issue_type": "corrupted_image",
                        "severity": "error",
                        "filename": img_path.name,
                        "rel_path": rel_img,
                        "line_number": "",
                        "detail": f"Image failed integrity check: {img_meta['error']}",
                    }
                )

            lbl_candidates = lbl_by_stem.get(stem, [])
            label_path = lbl_candidates[0] if lbl_candidates else None
            rel_lbl = label_path.relative_to(raw_root).as_posix() if label_path else ""

            boxes: list[YoloBox] = []
            label_issues = []
            is_empty_label = False
            has_label = label_path is not None

            if not has_label:
                missing_label_count += 1
                issue_records.append(
                    {
                        "split": split_name,
                        "issue_type": "missing_annotation",
                        "severity": "error",
                        "filename": img_path.name,
                        "rel_path": rel_img,
                        "line_number": "",
                        "detail": f"No matching '{stem}{label_ext}' label file found.",
                    }
                )
            else:
                assert label_path is not None
                boxes, label_issues, is_empty_label = parse_yolo_label_file(
                    label_path, valid_class_ids=valid_class_ids
                )
                if is_empty_label:
                    empty_label_count += 1
                    negative_images += 1
                    valid_labeled_images += 1
                elif label_issues:
                    images_with_label_errors += 1
                    for l_issue in label_issues:
                        issue_records.append(
                            {
                                "split": split_name,
                                "issue_type": l_issue.issue_type,
                                "severity": "error",
                                "filename": label_path.name,
                                "rel_path": rel_lbl,
                                "line_number": l_issue.line_number,
                                "detail": f"{l_issue.detail} | raw='{l_issue.raw_line}'",
                            }
                        )
                    if boxes:
                        positive_images += 1
                else:
                    valid_labeled_images += 1
                    if boxes:
                        positive_images += 1
                    else:
                        negative_images += 1

            group_info = infer_video_group(img_path.name, ambiguous_prefixes)
            if group_info.is_ambiguous:
                issue_records.append(
                    {
                        "split": split_name,
                        "issue_type": "ambiguous_video_group",
                        "severity": "warning",
                        "filename": img_path.name,
                        "rel_path": rel_img,
                        "line_number": "",
                        "detail": group_info.reason,
                    }
                )

            class_counts_img = Counter(b.class_id for b in boxes)
            for box in boxes:
                pixel_area = (
                    box.pixel_area(width, height) if (width is not None and height is not None) else None
                )
                size_bucket_px = (
                    classify_object_size_pixel(pixel_area, px_small_max, px_medium_max)
                    if pixel_area is not None
                    else "unknown"
                )
                size_bucket_ratio = classify_object_size_ratio(
                    box.area_ratio, ratio_small_max, ratio_medium_max
                )
                bbox_records.append(
                    {
                        "split": split_name,
                        "filename": img_path.name,
                        "image_rel_path": rel_img,
                        "class_id": box.class_id,
                        "class_name": canonical_classes.get(box.class_id, f"class_{box.class_id}"),
                        "x_center": round(box.x_center, 6),
                        "y_center": round(box.y_center, 6),
                        "width_norm": round(box.width, 6),
                        "height_norm": round(box.height, 6),
                        "area_ratio": round(box.area_ratio, 8),
                        "aspect_ratio": round(box.aspect_ratio, 6),
                        "img_width": width,
                        "img_height": height,
                        "pixel_area": round(pixel_area, 2) if pixel_area is not None else None,
                        "size_bucket_pixel": size_bucket_px,
                        "size_bucket_ratio": size_bucket_ratio,
                    }
                )

            image_records.append(
                {
                    "split": split_name,
                    "filename": img_path.name,
                    "stem": stem,
                    "image_rel_path": rel_img,
                    "image_abs_path": str(img_path),
                    "label_rel_path": rel_lbl,
                    "label_abs_path": str(label_path) if label_path else "",
                    "has_label": has_label,
                    "is_empty_label": is_empty_label,
                    "is_negative": has_label and len(boxes) == 0 and len(label_issues) == 0,
                    "is_corrupted": is_corrupted,
                    "num_boxes": len(boxes),
                    "num_label_issues": len(label_issues),
                    "fire_boxes": class_counts_img.get(0, 0),
                    "smoke_boxes": class_counts_img.get(1, 0),
                    "width": width,
                    "height": height,
                    "resolution": f"{width}x{height}" if (width and height) else "corrupted",
                    "image_format": img_format,
                    "image_mode": img_mode,
                    "file_size_bytes": img_path.stat().st_size,
                    "sha256": img_sha256,
                    "dhash_int": dhash_int,
                    "dhash_hex": dhash_hex or "",
                    "group_id": group_info.group_id,
                    "candidate_prefix": group_info.candidate_prefix,
                    "frame_index": group_info.frame_index or "",
                    "group_confidence": group_info.confidence,
                    "is_ambiguous_group": group_info.is_ambiguous,
                    "group_reason": group_info.reason,
                }
            )

        # Orphan annotation files (label without image)
        orphan_count = 0
        for lbl_path in all_lbl_files:
            if lbl_path.stem not in img_stems_seen:
                orphan_count += 1
                issue_records.append(
                    {
                        "split": split_name,
                        "issue_type": "orphan_annotation",
                        "severity": "warning",
                        "filename": lbl_path.name,
                        "rel_path": lbl_path.relative_to(raw_root).as_posix(),
                        "line_number": "",
                        "detail": f"Annotation file has no matching image stem '{lbl_path.stem}'.",
                    }
                )

        split_counters[split_name] = {
            "images_dir": sp.images_dir.relative_to(raw_root).as_posix(),
            "labels_dir": sp.labels_dir.relative_to(raw_root).as_posix(),
            "total_images": len(all_img_files),
            "total_annotation_files": len(all_lbl_files),
            "matched_pairs": len(all_img_files) - missing_label_count,
            "missing_annotations": missing_label_count,
            "orphan_annotations": orphan_count,
            "corrupted_images": corrupted_count,
            "empty_annotation_files": empty_label_count,
            "positive_images": positive_images,
            "negative_images": negative_images,
            "images_with_label_errors": images_with_label_errors,
            "valid_labeled_images": valid_labeled_images,
        }

    # Check duplicate filenames across splits or within dataset
    duplicate_filename_count = 0
    for fname_lower, occs in sorted(filename_occurrences.items()):
        if len(occs) > 1:
            duplicate_filename_count += 1
            splits_involved = sorted({o["split"] for o in occs})
            is_cross = len(splits_involved) > 1
            issue_records.append(
                {
                    "split": ",".join(splits_involved),
                    "issue_type": (
                        "duplicate_filename_cross_split" if is_cross else "duplicate_filename"
                    ),
                    "severity": "error" if is_cross else "warning",
                    "filename": occs[0]["filename"],
                    "rel_path": "; ".join(o["rel_path"] for o in occs),
                    "line_number": "",
                    "detail": (
                        f"Filename appears {len(occs)} times across splits {splits_involved}."
                    ),
                }
            )

    # Exact duplicate detection via SHA-256
    by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in image_records:
        by_sha[rec["sha256"]].append(rec)

    duplicate_rows: list[dict[str, Any]] = []
    exact_dup_groups = 0
    exact_cross_split_pairs = 0
    for sha_val, recs in sorted(by_sha.items()):
        if len(recs) < 2:
            continue
        exact_dup_groups += 1
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                ra, rb = recs[i], recs[j]
                is_cross = ra["split"] != rb["split"]
                if is_cross:
                    exact_cross_split_pairs += 1
                duplicate_rows.append(
                    {
                        "duplicate_type": "exact_sha256",
                        "hamming_distance": 0,
                        "cross_split_leakage": is_cross,
                        "split_a": ra["split"],
                        "filename_a": ra["filename"],
                        "rel_path_a": ra["image_rel_path"],
                        "sha256_a": ra["sha256"],
                        "split_b": rb["split"],
                        "filename_b": rb["filename"],
                        "rel_path_b": rb["image_rel_path"],
                        "sha256_b": rb["sha256"],
                    }
                )

    # Near-duplicate detection via perceptual dHash
    near_dup_rows = _find_near_duplicate_pairs(image_records, hamming_threshold=hamming_threshold)
    near_cross_split_pairs = sum(1 for row in near_dup_rows if row["cross_split_leakage"])
    duplicate_rows.extend(near_dup_rows)

    # Group-level cross-split leakage (verified groups appearing in both Train and Val)
    group_splits: dict[str, set[str]] = defaultdict(set)
    group_counts: Counter[str] = Counter()
    group_ambiguous_flag: dict[str, bool] = {}
    for rec in image_records:
        gid = rec["group_id"]
        group_splits[gid].add(rec["split"])
        group_counts[gid] += 1
        group_ambiguous_flag[gid] = rec["is_ambiguous_group"]

    shared_verified_groups: list[str] = []
    for gid, s_set in sorted(group_splits.items()):
        if len(s_set) > 1 and not group_ambiguous_flag.get(gid, False):
            shared_verified_groups.append(gid)
            issue_records.append(
                {
                    "split": "train,val",
                    "issue_type": "shared_video_group_leakage",
                    "severity": "error",
                    "filename": gid,
                    "rel_path": "",
                    "line_number": "",
                    "detail": (
                        f"Verified video/event group '{gid}' ({group_counts[gid]} images) "
                        "appears in both Train and Val splits."
                    ),
                }
            )

    if exact_cross_split_pairs > 0:
        issue_records.append(
            {
                "split": "train,val",
                "issue_type": "exact_duplicate_cross_split_leakage",
                "severity": "error",
                "filename": "",
                "rel_path": "",
                "line_number": "",
                "detail": f"{exact_cross_split_pairs} exact SHA-256 duplicate pair(s) span Train and Val.",
            }
        )

    if near_cross_split_pairs > 0:
        issue_records.append(
            {
                "split": "train,val",
                "issue_type": "near_duplicate_cross_split_leakage",
                "severity": "warning",
                "filename": "",
                "rel_path": "",
                "line_number": "",
                "detail": (
                    f"{near_cross_split_pairs} perceptual near-duplicate pair(s) "
                    f"(dHash Hamming <= {hamming_threshold}) span Train and Val."
                ),
            }
        )

    # Aggregate class distribution
    class_dist_rows: list[dict[str, Any]] = []
    for split_name in ("train", "val", "all"):
        split_boxes = (
            bbox_records
            if split_name == "all"
            else [b for b in bbox_records if b["split"] == split_name]
        )
        split_imgs = (
            image_records
            if split_name == "all"
            else [r for r in image_records if r["split"] == split_name]
        )
        total_b = len(split_boxes)
        total_i = len(split_imgs)
        for cid, cname in sorted(canonical_classes.items()):
            c_boxes = [b for b in split_boxes if b["class_id"] == cid]
            imgs_with_class = len({(b["split"], b["image_rel_path"]) for b in c_boxes})
            class_dist_rows.append(
                {
                    "split": split_name,
                    "class_id": cid,
                    "class_name": cname,
                    "box_count": len(c_boxes),
                    "box_share_pct": round((100.0 * len(c_boxes) / total_b), 2) if total_b else 0.0,
                    "image_count_with_class": imgs_with_class,
                    "image_share_pct": (
                        round((100.0 * imgs_with_class / total_i), 2) if total_i else 0.0
                    ),
                }
            )

    # Aggregate bbox statistics per split and class
    bbox_stats_rows: list[dict[str, Any]] = []
    for split_name in ("train", "val", "all"):
        split_boxes = (
            bbox_records
            if split_name == "all"
            else [b for b in bbox_records if b["split"] == split_name]
        )
        class_groups: list[tuple[str, list[dict[str, Any]]]] = [("all", split_boxes)]
        for cid, cname in sorted(canonical_classes.items()):
            class_groups.append((cname, [b for b in split_boxes if b["class_id"] == cid]))
        for cname, subset in class_groups:
            area_ratios = [float(b["area_ratio"]) for b in subset]
            pixel_areas = [float(b["pixel_area"]) for b in subset if b["pixel_area"] is not None]
            aspect_ratios = [float(b["aspect_ratio"]) for b in subset]
            px_buckets = Counter(b["size_bucket_pixel"] for b in subset)
            ratio_buckets = Counter(b["size_bucket_ratio"] for b in subset)
            ar_stats = _compute_numeric_stats(area_ratios)
            px_stats = _compute_numeric_stats(pixel_areas)
            asp_stats = _compute_numeric_stats(aspect_ratios)
            bbox_stats_rows.append(
                {
                    "split": split_name,
                    "class_name": cname,
                    "box_count": len(subset),
                    "area_ratio_min": ar_stats["min"],
                    "area_ratio_median": ar_stats["median"],
                    "area_ratio_mean": ar_stats["mean"],
                    "area_ratio_p95": ar_stats["p95"],
                    "area_ratio_max": ar_stats["max"],
                    "pixel_area_min": px_stats["min"],
                    "pixel_area_median": px_stats["median"],
                    "pixel_area_mean": px_stats["mean"],
                    "pixel_area_max": px_stats["max"],
                    "aspect_ratio_median": asp_stats["median"],
                    "pixel_small_count": px_buckets.get("small", 0),
                    "pixel_medium_count": px_buckets.get("medium", 0),
                    "pixel_large_count": px_buckets.get("large", 0),
                    "ratio_small_count": ratio_buckets.get("small", 0),
                    "ratio_medium_count": ratio_buckets.get("medium", 0),
                    "ratio_large_count": ratio_buckets.get("large", 0),
                }
            )

    # Resolution & boxes-per-image distributions
    resolution_counts = Counter(r["resolution"] for r in image_records)
    boxes_per_image = [int(r["num_boxes"]) for r in image_records]
    issue_type_counts = Counter(i["issue_type"] for i in issue_records)

    ambiguous_images_count = sum(1 for r in image_records if r["is_ambiguous_group"])
    verified_group_ids = sorted(
        {r["group_id"] for r in image_records if r["group_confidence"] == "verified"}
    )
    singleton_group_ids = sorted(
        {r["group_id"] for r in image_records if r["group_confidence"] == "singleton"}
    )

    leakage_summary = {
        "has_leakage": bool(
            exact_cross_split_pairs > 0
            or near_cross_split_pairs > 0
            or len(shared_verified_groups) > 0
        ),
        "exact_sha256_cross_split_pairs": exact_cross_split_pairs,
        "near_duplicate_cross_split_pairs": near_cross_split_pairs,
        "shared_verified_groups": shared_verified_groups,
        "shared_verified_group_count": len(shared_verified_groups),
        "duplicate_filenames_across_or_within_splits": duplicate_filename_count,
    }

    summary: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "raw_dataset_root": str(raw_root),
        "canonical_classes": canonical_classes,
        "size_definitions": {
            "pixel_area": {
                "small": f"< {int(px_small_max)} px^2 (32x32)",
                "medium": f"{int(px_small_max)} to < {int(px_medium_max)} px^2 (32x32 to 96x96)",
                "large": f">= {int(px_medium_max)} px^2 (96x96+)",
            },
            "area_ratio": {
                "small": f"< {ratio_small_max:.2%} of frame area",
                "medium": f"{ratio_small_max:.2%} to < {ratio_medium_max:.2%} of frame area",
                "large": f">= {ratio_medium_max:.2%} of frame area",
            },
        },
        "totals": {
            "total_images": len(image_records),
            "total_annotation_files": sum(s["total_annotation_files"] for s in split_counters.values()),
            "total_bounding_boxes": len(bbox_records),
            "total_positive_images": sum(s["positive_images"] for s in split_counters.values()),
            "total_negative_images": sum(s["negative_images"] for s in split_counters.values()),
            "total_corrupted_images": sum(s["corrupted_images"] for s in split_counters.values()),
            "total_missing_annotations": sum(s["missing_annotations"] for s in split_counters.values()),
            "total_orphan_annotations": sum(s["orphan_annotations"] for s in split_counters.values()),
            "total_empty_annotation_files": sum(
                s["empty_annotation_files"] for s in split_counters.values()
            ),
            "total_issues": len(issue_records),
        },
        "splits": split_counters,
        "duplicates": {
            "exact_sha256_groups": exact_dup_groups,
            "exact_sha256_pairs": sum(
                1 for d in duplicate_rows if d["duplicate_type"] == "exact_sha256"
            ),
            "near_duplicate_pairs": len(near_dup_rows),
            "near_duplicate_hamming_threshold": hamming_threshold,
        },
        "leakage": leakage_summary,
        "grouping": {
            "unique_groups_total": len(group_splits),
            "verified_video_groups": len(verified_group_ids),
            "singleton_images": len(singleton_group_ids),
            "ambiguous_images": ambiguous_images_count,
        },
        "boxes_per_image_stats": _compute_numeric_stats([float(v) for v in boxes_per_image]),
        "resolution_distribution": dict(resolution_counts.most_common()),
        "issue_counts": dict(sorted(issue_type_counts.items())),
        "class_distribution": class_dist_rows,
        "bbox_statistics": bbox_stats_rows,
    }

    # Write required Phase 02 outputs
    write_json(output_dir / "dataset_summary.json", summary)

    summary_csv_rows = []
    for split_name, sc in split_counters.items():
        summary_csv_rows.append({"split": split_name, **sc})
    summary_csv_rows.append(
        {
            "split": "all",
            "images_dir": "",
            "labels_dir": "",
            "total_images": summary["totals"]["total_images"],
            "total_annotation_files": summary["totals"]["total_annotation_files"],
            "matched_pairs": sum(s["matched_pairs"] for s in split_counters.values()),
            "missing_annotations": summary["totals"]["total_missing_annotations"],
            "orphan_annotations": summary["totals"]["total_orphan_annotations"],
            "corrupted_images": summary["totals"]["total_corrupted_images"],
            "empty_annotation_files": summary["totals"]["total_empty_annotation_files"],
            "positive_images": summary["totals"]["total_positive_images"],
            "negative_images": summary["totals"]["total_negative_images"],
            "images_with_label_errors": sum(
                s["images_with_label_errors"] for s in split_counters.values()
            ),
            "valid_labeled_images": sum(s["valid_labeled_images"] for s in split_counters.values()),
        }
    )
    write_csv(
        output_dir / "dataset_summary.csv",
        summary_csv_rows,
        fieldnames=[
            "split",
            "images_dir",
            "labels_dir",
            "total_images",
            "total_annotation_files",
            "matched_pairs",
            "missing_annotations",
            "orphan_annotations",
            "corrupted_images",
            "empty_annotation_files",
            "positive_images",
            "negative_images",
            "images_with_label_errors",
            "valid_labeled_images",
        ],
    )

    write_csv(
        output_dir / "class_distribution.csv",
        class_dist_rows,
        fieldnames=[
            "split",
            "class_id",
            "class_name",
            "box_count",
            "box_share_pct",
            "image_count_with_class",
            "image_share_pct",
        ],
    )

    write_csv(
        output_dir / "bbox_statistics.csv",
        bbox_stats_rows,
        fieldnames=[
            "split",
            "class_name",
            "box_count",
            "area_ratio_min",
            "area_ratio_median",
            "area_ratio_mean",
            "area_ratio_p95",
            "area_ratio_max",
            "pixel_area_min",
            "pixel_area_median",
            "pixel_area_mean",
            "pixel_area_max",
            "aspect_ratio_median",
            "pixel_small_count",
            "pixel_medium_count",
            "pixel_large_count",
            "ratio_small_count",
            "ratio_medium_count",
            "ratio_large_count",
        ],
    )

    write_csv(
        output_dir / "dataset_issues.csv",
        issue_records,
        fieldnames=[
            "split",
            "issue_type",
            "severity",
            "filename",
            "rel_path",
            "line_number",
            "detail",
        ],
    )

    write_csv(
        output_dir / "duplicate_images.csv",
        duplicate_rows,
        fieldnames=[
            "duplicate_type",
            "hamming_distance",
            "cross_split_leakage",
            "split_a",
            "filename_a",
            "rel_path_a",
            "sha256_a",
            "split_b",
            "filename_b",
            "rel_path_b",
            "sha256_b",
        ],
    )

    group_manifest_rows = [
        {
            "split": r["split"],
            "filename": r["filename"],
            "image_rel_path": r["image_rel_path"],
            "label_rel_path": r["label_rel_path"],
            "group_id": r["group_id"],
            "candidate_prefix": r["candidate_prefix"],
            "frame_index": r["frame_index"],
            "group_confidence": r["group_confidence"],
            "is_ambiguous_group": r["is_ambiguous_group"],
            "group_size": group_counts[r["group_id"]],
            "group_spans_splits": len(group_splits[r["group_id"]]) > 1,
            "num_boxes": r["num_boxes"],
            "fire_boxes": r["fire_boxes"],
            "smoke_boxes": r["smoke_boxes"],
            "is_negative": r["is_negative"],
            "is_corrupted": r["is_corrupted"],
            "sha256": r["sha256"],
            "dhash_hex": r["dhash_hex"],
            "group_reason": r["group_reason"],
        }
        for r in image_records
    ]
    write_csv(
        output_dir / "group_manifest.csv",
        group_manifest_rows,
        fieldnames=[
            "split",
            "filename",
            "image_rel_path",
            "label_rel_path",
            "group_id",
            "candidate_prefix",
            "frame_index",
            "group_confidence",
            "is_ambiguous_group",
            "group_size",
            "group_spans_splits",
            "num_boxes",
            "fire_boxes",
            "smoke_boxes",
            "is_negative",
            "is_corrupted",
            "sha256",
            "dhash_hex",
            "group_reason",
        ],
    )

    generated_figures: list[str] = []
    if generate_plots:
        from fire_smoke.dataset_visualization import generate_dataset_visualizations

        generated_figures = [
            p.name
            for p in generate_dataset_visualizations(
                summary=summary,
                image_records=image_records,
                bbox_records=bbox_records,
                issue_records=issue_records,
                canonical_classes=canonical_classes,
                output_dir=output_dir / "figures",
                sample_count=int(audit_cfg.get("sample_visualization_count", 12)),
                seed=int(audit_cfg.get("sample_visualization_seed", 42)),
            )
        ]

    summary["generated_figures"] = generated_figures
    write_json(output_dir / "dataset_summary.json", summary)
    write_text(
        output_dir / "dataset_analysis.md",
        render_dataset_analysis_markdown(summary),
    )

    return {
        "summary": summary,
        "image_records": image_records,
        "bbox_records": bbox_records,
        "issue_records": issue_records,
        "duplicate_rows": duplicate_rows,
        "group_manifest_rows": group_manifest_rows,
        "output_dir": output_dir,
    }


def render_dataset_analysis_markdown(summary: dict[str, Any]) -> str:
    """Render Phase 02 dataset audit findings into Markdown."""
    totals = summary["totals"]
    leakage = summary["leakage"]
    grouping = summary["grouping"]
    dups = summary["duplicates"]
    size_defs = summary["size_definitions"]

    lines: list[str] = [
        "# Dataset Audit & Quality Validation Report",
        "",
        f"- **Generated (UTC):** `{summary['timestamp_utc']}`",
        f"- **Raw Dataset Root:** `{summary['raw_dataset_root']}`",
        f"- **Canonical Classes:** `{summary['canonical_classes']}`",
        "",
        "## 1. Split Overview",
        "",
        "| Split | Images | Labels | Matched | Missing Labels | Orphan Labels | Corrupted | Empty Labels (Negatives) | Label Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split_name, sc in summary["splits"].items():
        lines.append(
            f"| {split_name} | {sc['total_images']} | {sc['total_annotation_files']} | "
            f"{sc['matched_pairs']} | {sc['missing_annotations']} | {sc['orphan_annotations']} | "
            f"{sc['corrupted_images']} | {sc['empty_annotation_files']} | {sc['images_with_label_errors']} |"
        )
    lines.extend(
        [
            f"| **Total** | **{totals['total_images']}** | **{totals['total_annotation_files']}** | "
            f"**{totals['total_images'] - totals['total_missing_annotations']}** | "
            f"**{totals['total_missing_annotations']}** | **{totals['total_orphan_annotations']}** | "
            f"**{totals['total_corrupted_images']}** | **{totals['total_empty_annotation_files']}** | "
            f"**{sum(s['images_with_label_errors'] for s in summary['splits'].values())}** |",
            "",
            "## 2. Class Distribution",
            "",
            "| Split | Class ID | Class Name | Boxes | Box Share (%) | Images With Class | Image Share (%) |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for row in summary["class_distribution"]:
        lines.append(
            f"| {row['split']} | {row['class_id']} | {row['class_name']} | "
            f"{row['box_count']} | {row['box_share_pct']:.2f}% | "
            f"{row['image_count_with_class']} | {row['image_share_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Bounding Box Size Definitions & Statistics",
            "",
            f"- **Pixel-area buckets (COCO-inspired):** Small `{size_defs['pixel_area']['small']}`, "
            f"Medium `{size_defs['pixel_area']['medium']}`, Large `{size_defs['pixel_area']['large']}`.",
            f"- **Area-ratio buckets (`w * h`):** Small `{size_defs['area_ratio']['small']}`, "
            f"Medium `{size_defs['area_ratio']['medium']}`, Large `{size_defs['area_ratio']['large']}`.",
            "",
            "| Split | Class | Boxes | Area Ratio Median | Area Ratio Min / Max | Small (px) | Medium (px) | Large (px) |",
            "|---|---|---:|---:|---|---:|---:|---:|",
        ]
    )
    for row in summary["bbox_statistics"]:
        if row["split"] == "all" or row["class_name"] == "all":
            med = f"{row['area_ratio_median']:.5f}" if row["area_ratio_median"] is not None else "N/A"
            rng = (
                f"{row['area_ratio_min']:.5f} / {row['area_ratio_max']:.5f}"
                if row["area_ratio_min"] is not None
                else "N/A"
            )
            lines.append(
                f"| {row['split']} | {row['class_name']} | {row['box_count']} | {med} | {rng} | "
                f"{row['pixel_small_count']} | {row['pixel_medium_count']} | {row['pixel_large_count']} |"
            )

    lines.extend(
        [
            "",
            "## 4. Duplicate, Grouping & Leakage Findings",
            "",
            f"- **Exact SHA-256 Duplicate Pairs:** `{dups['exact_sha256_pairs']}` "
            f"(Cross-split Train/Val leakage: `{leakage['exact_sha256_cross_split_pairs']}`)",
            f"- **Near-Duplicate Pairs (dHash Hamming <= {dups['near_duplicate_hamming_threshold']}):** "
            f"`{dups['near_duplicate_pairs']}` "
            f"(Cross-split Train/Val leakage: `{leakage['near_duplicate_cross_split_pairs']}`)",
            f"- **Verified Video/Event Groups:** `{grouping['verified_video_groups']}` "
            f"(Shared across Train/Val: `{leakage['shared_verified_group_count']}`)",
            f"- **Singleton Images:** `{grouping['singleton_images']}`",
            f"- **Ambiguous Group Images (Manual Review Required):** `{grouping['ambiguous_images']}`",
            f"- **Overall Train/Val Leakage Detected:** `{'YES' if leakage['has_leakage'] else 'NO'}`",
            "",
            "## 5. Detected Issues Summary",
            "",
        ]
    )
    if summary["issue_counts"]:
        lines.extend(["| Issue Type | Count |", "|---|---:|"])
        for itype, count in summary["issue_counts"].items():
            lines.append(f"| `{itype}` | {count} |")
    else:
        lines.append("No dataset issues were detected.")

    if summary.get("generated_figures"):
        lines.extend(["", "## 6. Generated Figures", ""])
        for fig in summary["generated_figures"]:
            lines.append(f"- `figures/{fig}`")

    lines.append("")
    return "\n".join(lines)
