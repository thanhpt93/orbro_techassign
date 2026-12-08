"""Phase 02: Dataset audit visualizations generated from actual audit outputs."""

from __future__ import annotations

import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image, ImageOps

from fire_smoke.utils.io import ensure_dir
from fire_smoke.utils.yolo import parse_yolo_label_file

CLASS_COLORS = {
    0: "#E53935",  # fire - red
    1: "#1E88E5",  # smoke - blue
}


def generate_dataset_visualizations(
    summary: dict[str, Any],
    image_records: list[dict[str, Any]],
    bbox_records: list[dict[str, Any]],
    issue_records: list[dict[str, Any]],
    canonical_classes: dict[int, str],
    output_dir: Path,
    sample_count: int = 12,
    seed: int = 42,
) -> list[Path]:
    """Generate all Phase 02 dataset analysis plots and return saved paths."""
    ensure_dir(output_dir)
    sns.set_theme(style="whitegrid")
    saved: list[Path] = []

    saved.append(_plot_split_distribution(summary, output_dir / "split_distribution.png"))
    saved.append(_plot_class_distribution(summary, output_dir / "class_distribution.png"))
    saved.append(_plot_bbox_area_distribution(bbox_records, output_dir / "bbox_area_distribution.png"))
    saved.append(
        _plot_object_size_distribution(summary, bbox_records, output_dir / "object_size_distribution.png")
    )
    saved.append(
        _plot_resolution_distribution(image_records, output_dir / "resolution_distribution.png")
    )
    saved.append(
        _plot_annotated_samples(
            image_records=image_records,
            canonical_classes=canonical_classes,
            output_path=output_dir / "annotated_samples.png",
            sample_count=sample_count,
            seed=seed,
        )
    )
    saved.append(_plot_issue_summary(issue_records, output_dir / "dataset_issues_summary.png"))

    return saved


def _plot_split_distribution(summary: dict[str, Any], output_path: Path) -> Path:
    splits = list(summary["splits"].keys())
    pos_counts = [summary["splits"][s]["positive_images"] for s in splits]
    neg_counts = [summary["splits"][s]["negative_images"] for s in splits]
    other_counts = [
        max(0, summary["splits"][s]["total_images"] - pos_counts[i] - neg_counts[i])
        for i, s in enumerate(splits)
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(splits))
    ax.bar(x, pos_counts, label="Positive (has boxes)", color="#2E7D32")
    ax.bar(x, neg_counts, bottom=pos_counts, label="Negative (empty label)", color="#78909C")
    bottom_other = [p + n for p, n in zip(pos_counts, neg_counts)]
    if any(other_counts):
        ax.bar(x, other_counts, bottom=bottom_other, label="Missing/Error", color="#EF6C00")

    for idx, split in enumerate(splits):
        total = summary["splits"][split]["total_images"]
        ax.text(idx, total + max(1, total * 0.02), str(total), ha="center", va="bottom", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([s.upper() for s in splits])
    ax.set_ylabel("Number of Images")
    ax.set_title("Train / Validation Image Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _plot_class_distribution(summary: dict[str, Any], output_path: Path) -> Path:
    rows = [r for r in summary["class_distribution"] if r["split"] in ("train", "val")]
    classes = sorted({r["class_name"] for r in rows})
    splits = ["train", "val"]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(classes))
    width = 0.35
    for idx, split in enumerate(splits):
        counts = [
            next((r["box_count"] for r in rows if r["split"] == split and r["class_name"] == c), 0)
            for c in classes
        ]
        bars = ax.bar(x + (idx - 0.5) * width, counts, width, label=split.upper())
        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                count + max(0.5, count * 0.02),
                str(count),
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Bounding Box Count")
    ax.set_title("Fire vs Smoke Instance Distribution by Split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _plot_bbox_area_distribution(bbox_records: list[dict[str, Any]], output_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if not bbox_records:
        ax.text(0.5, 0.5, "No valid bounding boxes found", ha="center", va="center")
    else:
        classes = sorted({b["class_name"] for b in bbox_records})
        for cname in classes:
            areas = [float(b["area_ratio"]) * 100.0 for b in bbox_records if b["class_name"] == cname]
            if areas:
                ax.hist(areas, bins=30, alpha=0.6, label=f"{cname} (n={len(areas)})")
        ax.set_xlabel("Bounding Box Area (% of Image Area)")
        ax.set_ylabel("Count")
        ax.set_title("Bounding Box Relative Area Distribution")
        ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _plot_object_size_distribution(
    summary: dict[str, Any],
    bbox_records: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    buckets = ["small", "medium", "large"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    classes = sorted({b["class_name"] for b in bbox_records}) or ["fire", "smoke"]
    x = np.arange(len(buckets))
    width = 0.35

    for panel_idx, (field_key, title) in enumerate(
        [
            ("size_bucket_pixel", "Pixel Area (COCO: <32², <96², >=96² px²)"),
            ("size_bucket_ratio", "Frame Area Ratio (<1%, 1-5%, >=5%)"),
        ]
    ):
        ax = axes[panel_idx]
        for c_idx, cname in enumerate(classes):
            subset = [b for b in bbox_records if b["class_name"] == cname]
            cnt = Counter(b[field_key] for b in subset)
            vals = [cnt.get(bk, 0) for bk in buckets]
            offset = (c_idx - (len(classes) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width, label=cname)
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + max(0.3, v * 0.02),
                    str(v),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([b.capitalize() for b in buckets])
        ax.set_ylabel("Bounding Box Count")
        ax.set_title(title, fontsize=10)
        ax.legend()

    fig.suptitle("Small / Medium / Large Object Size Distribution", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _plot_resolution_distribution(image_records: list[dict[str, Any]], output_path: Path) -> Path:
    res_counts = Counter(r["resolution"] for r in image_records)
    top_res = res_counts.most_common(15)

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    if not top_res:
        ax.text(0.5, 0.5, "No images found", ha="center", va="center")
    else:
        labels = [k for k, _ in top_res][::-1]
        values = [v for _, v in top_res][::-1]
        ax.barh(labels, values, color="#3949AB")
        for idx, val in enumerate(values):
            ax.text(val + max(0.2, val * 0.01), idx, str(val), va="center", fontsize=9)
        ax.set_xlabel("Number of Images")
        ax.set_title("Top Image Resolutions (Width x Height)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _plot_annotated_samples(
    image_records: list[dict[str, Any]],
    canonical_classes: dict[int, str],
    output_path: Path,
    sample_count: int = 12,
    seed: int = 42,
) -> Path:
    candidates = [r for r in image_records if not r["is_corrupted"] and r["image_abs_path"]]
    rng = random.Random(seed)
    chosen = rng.sample(candidates, min(sample_count, len(candidates))) if candidates else []

    if not chosen:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No valid images available for sample preview", ha="center", va="center")
        ax.axis("off")
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    cols = min(4, len(chosen))
    rows = math.ceil(len(chosen) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.4 * rows))
    axes_list = list(np.atleast_1d(axes).ravel())

    for ax, rec in zip(axes_list, chosen):
        img_path = Path(rec["image_abs_path"])
        lbl_path = Path(rec["label_abs_path"]) if rec["label_abs_path"] else None
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            ax.imshow(im)

        if lbl_path and lbl_path.is_file():
            boxes, _, _ = parse_yolo_label_file(lbl_path, valid_class_ids=set(canonical_classes))
            for box in boxes:
                x1, y1, x2, y2 = box.to_xyxy(w, h)
                color = CLASS_COLORS.get(box.class_id, "#FFB300")
                rect = patches.Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    linewidth=1.6,
                    edgecolor=color,
                    facecolor="none",
                )
                ax.add_patch(rect)
                cname = canonical_classes.get(box.class_id, str(box.class_id))
                ax.text(
                    max(0, x1),
                    max(10, y1 - 3),
                    cname,
                    color="white",
                    fontsize=7,
                    bbox={"facecolor": color, "alpha": 0.75, "pad": 1, "edgecolor": "none"},
                )

        ax.set_title(f"[{rec['split']}] {rec['filename']} (n={rec['num_boxes']})", fontsize=8)
        ax.axis("off")

    for ax in axes_list[len(chosen) :]:
        ax.axis("off")

    fig.suptitle(f"Random Annotated Dataset Samples (seed={seed})", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _plot_issue_summary(issue_records: list[dict[str, Any]], output_path: Path) -> Path:
    counts = Counter(i["issue_type"] for i in issue_records)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    if not counts:
        ax.text(0.5, 0.5, "No dataset issues detected", ha="center", va="center", fontsize=12)
        ax.axis("off")
    else:
        items = counts.most_common()
        labels = [k for k, _ in items][::-1]
        vals = [v for _, v in items][::-1]
        ax.barh(labels, vals, color="#D84315")
        for idx, v in enumerate(vals):
            ax.text(v + max(0.2, v * 0.01), idx, str(v), va="center", fontsize=9)
        ax.set_xlabel("Occurrences")
        ax.set_title("Dataset Quality Issues Summary")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
