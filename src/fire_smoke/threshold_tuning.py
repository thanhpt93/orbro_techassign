"""Phase 08 (Method 2): Validation-only confidence threshold sweep and operating-point selection.

Consumes saved raw predictions (conf >= 0.001) on the clean Validation split without
re-running GPU inference and strictly refuses to tune on the frozen Test split.
Evaluates both global and per-class (fire/smoke) threshold grids using exact class-aware
one-to-one Ground Truth matching identical to Phase 05 metrics.py.
"""

from __future__ import annotations

import datetime as dt
import itertools
from pathlib import Path
from typing import Any, Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fire_smoke.config import AppConfig
from fire_smoke.evaluate import load_yolo_split_ground_truth
from fire_smoke.metrics import (
    Detection,
    GroundTruthBox,
    compute_prf,
    match_class_detections_one_to_one,
)
from fire_smoke.utils.io import ensure_dir, read_json, write_csv, write_json, write_text


def build_threshold_grid(
    min_threshold: float = 0.10,
    max_threshold: float = 0.90,
    step: float = 0.05,
) -> list[float]:
    """Generate deterministic rounded threshold sweep values inclusive of endpoints."""
    if step <= 0:
        raise ValueError("step must be positive")
    if max_threshold < min_threshold:
        raise ValueError("max_threshold must be >= min_threshold")
    n_steps = int(round((max_threshold - min_threshold) / step))
    grid = [round(min_threshold + i * step, 4) for i in range(n_steps + 1)]
    grid = [t for t in grid if t <= max_threshold + 1e-9]
    return grid


def _score_single_class_at_threshold(
    cls_preds: list[Detection],
    cls_gts: list[GroundTruthBox],
    threshold: float,
    eval_iou_threshold: float,
) -> dict[str, Any]:
    """Compute exact TP, FP, FN, P, R, F1 for one class at one confidence threshold."""
    filtered = [p for p in cls_preds if p.confidence >= threshold]
    tp_flags, fp_flags, _ = match_class_detections_one_to_one(
        filtered, cls_gts, iou_threshold=eval_iou_threshold
    )
    tp = int(tp_flags.sum())
    fp = int(fp_flags.sum())
    fn = len(cls_gts) - tp
    prf = compute_prf(tp, fp, fn)
    return {
        "threshold": round(float(threshold), 4),
        "gt_count": len(cls_gts),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        **prf,
    }


def _select_best_row(
    rows: list[dict[str, Any]],
    *,
    objective: str = "max_f1",
    min_precision_constraint: float = 0.80,
    min_recall_constraint: float = 0.80,
) -> dict[str, Any] | None:
    """Select optimal operating point according to the configured objective."""
    if not rows:
        return None
    if objective == "max_f1":
        return max(
            rows,
            key=lambda r: (
                float(r["f1"]),
                float(r["recall"]),
                float(r["precision"]),
                -int(r["fp"]),
            ),
        )
    if objective == "max_recall_at_min_precision":
        feasible = [r for r in rows if float(r["precision"]) >= min_precision_constraint]
        if not feasible:
            return None
        return max(
            feasible,
            key=lambda r: (float(r["recall"]), float(r["f1"]), float(r["precision"])),
        )
    if objective == "min_false_alarms_at_min_recall":
        feasible = [r for r in rows if float(r["recall"]) >= min_recall_constraint]
        if not feasible:
            return None
        return max(
            feasible,
            key=lambda r: (-int(r["fp"]), float(r["precision"]), float(r["f1"])),
        )
    raise ValueError(f"Unsupported threshold tuning objective: {objective}")


def sweep_thresholds_in_memory(
    *,
    predictions: list[Detection],
    ground_truths: list[GroundTruthBox],
    canonical_classes: dict[int, str],
    thresholds: Sequence[float],
    eval_iou_threshold: float = 0.50,
    objective: str = "max_f1",
    min_precision_constraint: float = 0.80,
    min_recall_constraint: float = 0.80,
) -> dict[str, Any]:
    """Run exact global and per-class confidence threshold sweeps in memory."""
    class_ids = sorted(canonical_classes.keys())
    thr_list = [round(float(t), 4) for t in thresholds]

    # Precompute exact per-class (tp, fp, fn) at each candidate threshold (independent per class)
    per_class_table: dict[int, dict[float, dict[str, Any]]] = {}
    per_class_rows: list[dict[str, Any]] = []
    for cid in class_ids:
        cname = canonical_classes[cid]
        c_preds = [p for p in predictions if p.class_id == cid]
        c_gts = [g for g in ground_truths if g.class_id == cid]
        per_class_table[cid] = {}
        for t in thr_list:
            row = _score_single_class_at_threshold(c_preds, c_gts, t, eval_iou_threshold)
            per_class_table[cid][t] = row
            per_class_rows.append({"class_id": cid, "class_name": cname, **row})

    # 1. Global threshold sweep (same threshold across all classes)
    global_rows: list[dict[str, Any]] = []
    for t in thr_list:
        tp = sum(per_class_table[cid][t]["tp"] for cid in class_ids)
        fp = sum(per_class_table[cid][t]["fp"] for cid in class_ids)
        fn = sum(per_class_table[cid][t]["fn"] for cid in class_ids)
        prf = compute_prf(tp, fp, fn)
        row: dict[str, Any] = {
            "threshold": t,
            "thresholds_by_class": {canonical_classes[cid]: t for cid in class_ids},
            "tp": tp,
            "fp": fp,
            "fn": fn,
            **prf,
        }
        for cid in class_ids:
            cname = canonical_classes[cid]
            row[f"{cname}_p"] = per_class_table[cid][t]["precision"]
            row[f"{cname}_r"] = per_class_table[cid][t]["recall"]
            row[f"{cname}_f1"] = per_class_table[cid][t]["f1"]
        global_rows.append(row)

    # 2. Full Cartesian per-class threshold grid (exact micro aggregation in O(1) per combo)
    grid_rows: list[dict[str, Any]] = []
    for combo in itertools.product(thr_list, repeat=len(class_ids)):
        tp = sum(per_class_table[cid][t]["tp"] for cid, t in zip(class_ids, combo))
        fp = sum(per_class_table[cid][t]["fp"] for cid, t in zip(class_ids, combo))
        fn = sum(per_class_table[cid][t]["fn"] for cid, t in zip(class_ids, combo))
        prf = compute_prf(tp, fp, fn)
        thr_map = {canonical_classes[cid]: t for cid, t in zip(class_ids, combo)}
        row_pc: dict[str, Any] = {
            "thresholds_by_class": thr_map,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            **prf,
        }
        for cid, t in zip(class_ids, combo):
            cname = canonical_classes[cid]
            row_pc[f"{cname}_threshold"] = t
            row_pc[f"{cname}_tp"] = per_class_table[cid][t]["tp"]
            row_pc[f"{cname}_fp"] = per_class_table[cid][t]["fp"]
            row_pc[f"{cname}_fn"] = per_class_table[cid][t]["fn"]
            row_pc[f"{cname}_f1"] = per_class_table[cid][t]["f1"]
        grid_rows.append(row_pc)

    # Independent per-class max-F1 thresholds (informational)
    best_single_class: dict[str, dict[str, Any]] = {}
    for cid in class_ids:
        cname = canonical_classes[cid]
        c_rows = [per_class_table[cid][t] for t in thr_list]
        best_single_class[cname] = _select_best_row(c_rows, objective="max_f1") or {}

    best_global = _select_best_row(
        global_rows,
        objective=objective,
        min_precision_constraint=min_precision_constraint,
        min_recall_constraint=min_recall_constraint,
    )
    best_per_class = _select_best_row(
        grid_rows,
        objective=objective,
        min_precision_constraint=min_precision_constraint,
        min_recall_constraint=min_recall_constraint,
    )

    constrained = {
        "global_max_recall_at_min_precision": _select_best_row(
            global_rows,
            objective="max_recall_at_min_precision",
            min_precision_constraint=min_precision_constraint,
        ),
        "global_min_false_alarms_at_min_recall": _select_best_row(
            global_rows,
            objective="min_false_alarms_at_min_recall",
            min_recall_constraint=min_recall_constraint,
        ),
        "per_class_max_recall_at_min_precision": _select_best_row(
            grid_rows,
            objective="max_recall_at_min_precision",
            min_precision_constraint=min_precision_constraint,
        ),
        "per_class_min_false_alarms_at_min_recall": _select_best_row(
            grid_rows,
            objective="min_false_alarms_at_min_recall",
            min_recall_constraint=min_recall_constraint,
        ),
    }

    return {
        "thresholds": thr_list,
        "global_rows": global_rows,
        "per_class_rows": per_class_rows,
        "grid_rows": grid_rows,
        "best_single_class": best_single_class,
        "best_global": best_global,
        "best_per_class": best_per_class,
        "constrained": constrained,
    }


def _plot_threshold_curves(
    *,
    sweep: dict[str, Any],
    default_conf: float,
    output_path: Path,
    title: str,
) -> None:
    """Create a 3-panel plot: Global P/R/F1, Per-Class F1, and 2D (fire x smoke) Micro-F1 heatmap."""
    global_rows = sweep["global_rows"]
    thrs = [r["threshold"] for r in global_rows]
    p_vals = [r["precision"] for r in global_rows]
    r_vals = [r["recall"] for r in global_rows]
    f1_vals = [r["f1"] for r in global_rows]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=150)

    # Panel 1: Global Precision / Recall / F1
    ax0 = axes[0]
    ax0.plot(thrs, p_vals, marker="o", markersize=4, label="Precision", color="#2b6cb0", linewidth=2)
    ax0.plot(thrs, r_vals, marker="s", markersize=4, label="Recall", color="#2f855a", linewidth=2)
    ax0.plot(thrs, f1_vals, marker="^", markersize=5, label="F1", color="#c53030", linewidth=2.2)
    ax0.axvline(default_conf, color="#718096", linestyle=":", linewidth=1.3, label=f"Default ({default_conf:.2f})")
    if sweep["best_global"] is not None:
        bg_t = sweep["best_global"]["threshold"]
        bg_f1 = sweep["best_global"]["f1"]
        ax0.axvline(bg_t, color="#c53030", linestyle="--", linewidth=1.3, label=f"Best Global ({bg_t:.2f}, F1={bg_f1:.3f})")
    ax0.set_title("Global Confidence Threshold Sweep")
    ax0.set_xlabel("Confidence Threshold")
    ax0.set_ylabel("Score")
    ax0.set_ylim(0.0, 1.02)
    ax0.grid(True, linestyle="--", alpha=0.4)
    ax0.legend(fontsize=7.8, loc="lower left")

    # Panel 2: Per-Class F1 vs Threshold
    ax1 = axes[1]
    if "fire_f1" in global_rows[0]:
        ax1.plot(thrs, [r["fire_f1"] for r in global_rows], marker="o", markersize=4, label="Fire F1", color="#dd6b20", linewidth=2)
    if "smoke_f1" in global_rows[0]:
        ax1.plot(thrs, [r["smoke_f1"] for r in global_rows], marker="s", markersize=4, label="Smoke F1", color="#4a5568", linewidth=2)
    ax1.axvline(default_conf, color="#718096", linestyle=":", linewidth=1.3, label=f"Default ({default_conf:.2f})")
    ax1.set_title("Per-Class F1 vs Confidence Threshold")
    ax1.set_xlabel("Confidence Threshold")
    ax1.set_ylabel("Class F1")
    ax1.set_ylim(0.0, 1.02)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    # Panel 3: 2D Micro-F1 Heatmap (fire_threshold x smoke_threshold)
    ax2 = axes[2]
    n = len(thrs)
    thr_to_idx = {t: i for i, t in enumerate(thrs)}
    heat = np.zeros((n, n), dtype=np.float64)
    has_2d = all("fire_threshold" in r and "smoke_threshold" in r for r in sweep["grid_rows"])
    if has_2d:
        for r in sweep["grid_rows"]:
            fi = thr_to_idx[r["fire_threshold"]]
            si = thr_to_idx[r["smoke_threshold"]]
            heat[fi, si] = r["f1"]
        im = ax2.imshow(heat, origin="lower", aspect="auto", cmap="viridis")
        tick_step = max(1, n // 8)
        tick_idx = list(range(0, n, tick_step))
        ax2.set_xticks(tick_idx)
        ax2.set_xticklabels([f"{thrs[i]:.2f}" for i in tick_idx], rotation=45, fontsize=8)
        ax2.set_yticks(tick_idx)
        ax2.set_yticklabels([f"{thrs[i]:.2f}" for i in tick_idx], fontsize=8)
        ax2.set_xlabel("Smoke Threshold")
        ax2.set_ylabel("Fire Threshold")
        ax2.set_title("Per-Class Grid Micro-F1 Heatmap")
        if sweep["best_per_class"] is not None:
            bf = thr_to_idx[sweep["best_per_class"]["fire_threshold"]]
            bs = thr_to_idx[sweep["best_per_class"]["smoke_threshold"]]
            ax2.scatter([bs], [bf], color="red", marker="*", s=140, edgecolor="white", linewidth=0.8, label="Best Per-Class")
            ax2.legend(fontsize=8, loc="upper right")
        fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Micro F1")
    else:
        ax2.axis("off")

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _render_tuning_markdown(summary: dict[str, Any]) -> str:
    """Render concise Markdown report for Phase 08 Method 2 (E04 Threshold Tuning)."""
    default_op = summary["default_operating_point"]
    best_g = summary["best_global"]
    best_pc = summary["best_per_class"]
    selected = summary["selected_operating_point"]
    mAP50 = summary.get("mAP50")
    mAP50_95 = summary.get("mAP50_95")
    map50_str = f"{mAP50:.4f}" if mAP50 is not None else "N/A"
    map95_str = f"{mAP50_95:.4f}" if mAP50_95 is not None else "N/A"

    lines = [
        f"# Phase 08 (Method 2) — Validation-Only Threshold Tuning (`{summary['experiment_id']}`)",
        "",
        f"- **Generated (UTC):** `{summary['timestamp_utc']}`",
        f"- **Source Model / Experiment:** `{summary['source_experiment_id']}` (`{summary['model_id']}`, `{summary['architecture']}`)",
        f"- **Split:** Clean `{summary['split']}` (`{summary['total_images']}` images, `{summary['total_gt_boxes']}` GT boxes; frozen Test split NOT accessed)",
        f"- **Sweep Grid:** `conf` in `[{summary['sweep_range']['min']:.2f}, {summary['sweep_range']['max']:.2f}]`, step `{summary['sweep_range']['step']:.2f}` (`eval_iou = {summary['eval_iou_threshold']:.2f}`)",
        f"- **Primary Objective:** `{summary['objective']}` (threshold-independent `mAP50 = {map50_str}`, `mAP50-95 = {map95_str}`)",
        "",
        "## 1. Operating Point Comparison (Clean Validation)",
        "",
        "| Variant | Thresholds (`fire` / `smoke`) | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `{summary['source_experiment_id']}` Default (`conf={default_op['threshold']:.2f}`) | `{default_op['threshold']:.2f}` / `{default_op['threshold']:.2f}` | "
        f"{default_op['tp']} | {default_op['fp']} | {default_op['fn']} | "
        f"{default_op['precision']:.4f} | {default_op['recall']:.4f} | {default_op['f1']:.4f} | {map50_str} | {map95_str} |",
    ]
    if best_g is not None:
        lines.append(
            f"| `E04_global` (Best Global) | `{best_g['threshold']:.2f}` / `{best_g['threshold']:.2f}` | "
            f"{best_g['tp']} | {best_g['fp']} | {best_g['fn']} | "
            f"{best_g['precision']:.4f} | {best_g['recall']:.4f} | **{best_g['f1']:.4f}** | {map50_str} | {map95_str} |"
        )
    if best_pc is not None:
        tf = best_pc["thresholds_by_class"].get("fire", 0.25)
        ts = best_pc["thresholds_by_class"].get("smoke", 0.25)
        lines.append(
            f"| `E04_per_class` (Best Per-Class) | `{tf:.2f}` / `{ts:.2f}` | "
            f"{best_pc['tp']} | {best_pc['fp']} | {best_pc['fn']} | "
            f"{best_pc['precision']:.4f} | {best_pc['recall']:.4f} | **{best_pc['f1']:.4f}** | {map50_str} | {map95_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. Selected Frozen Operating Point",
            "",
            f"- **Selected Mode:** `{selected['mode']}`",
            f"- **Selected Thresholds:** `{selected['thresholds_by_class']}`",
            f"- **Measured Validation Gain vs Default (`conf={default_op['threshold']:.2f}`):** "
            f"`F1: {default_op['f1']:.4f} -> {selected['f1']:.4f}` (`{selected['f1'] - default_op['f1']:+.4f}`), "
            f"`FP: {default_op['fp']} -> {selected['fp']}` (`{selected['fp'] - default_op['fp']:+d}`), "
            f"`P: {default_op['precision']:.4f} -> {selected['precision']:.4f}`, "
            f"`R: {default_op['recall']:.4f} -> {selected['recall']:.4f}`.",
            "",
            "## 3. Constrained Deployment Operating Points (Reference)",
            "",
            "| Constraint | Mode | Thresholds | TP | FP | FN | P | R | F1 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for label, key in [
        (f"Max Recall @ P >= {summary['min_precision_constraint']:.2f}", "per_class_max_recall_at_min_precision"),
        (f"Min FP @ R >= {summary['min_recall_constraint']:.2f}", "per_class_min_false_alarms_at_min_recall"),
        (f"Max Recall @ P >= {summary['min_precision_constraint']:.2f}", "global_max_recall_at_min_precision"),
        (f"Min FP @ R >= {summary['min_recall_constraint']:.2f}", "global_min_false_alarms_at_min_recall"),
    ]:
        row = summary["constrained"].get(key)
        mode_tag = "per_class" if key.startswith("per_class") else "global"
        if row is None:
            lines.append(f"| {label} | `{mode_tag}` | *Infeasible* | — | — | — | — | — | — |")
        else:
            lines.append(
                f"| {label} | `{mode_tag}` | `{row['thresholds_by_class']}` | "
                f"{row['tp']} | {row['fp']} | {row['fn']} | "
                f"{row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def tune_thresholds(
    config: AppConfig,
    *,
    experiment_dir: Path,
    split: str = "val",
    output_dir_override: Path | None = None,
    experiment_id: str = "E04",
) -> dict[str, Any]:
    """Run Validation-only confidence threshold tuning from saved raw predictions."""
    if split != "val":
        raise ValueError(
            f"Refusing to tune confidence thresholds on split='{split}'. "
            "Threshold tuning is strictly restricted to split='val' to protect the frozen Test set."
        )

    raw_pred_path = experiment_dir / "raw_predictions.json"
    metrics_path = experiment_dir / "metrics.json"
    if not raw_pred_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(
            f"Expected raw_predictions.json and metrics.json under {experiment_dir}"
        )

    metrics_payload = read_json(metrics_path)
    raw_payload = read_json(raw_pred_path)
    src_exp_id = str(metrics_payload["experiment_id"])
    model_id = str(metrics_payload["model"]["id"])
    arch = str(metrics_payload["model"]["architecture"])
    macro = metrics_payload.get("metrics", {}).get("macro", {})

    eval_cfg = config.evaluation.get("evaluation", {})
    tune_cfg = config.evaluation.get("threshold_tuning", {})
    default_conf = float(eval_cfg.get("conf_threshold", 0.25))
    eval_iou = float(eval_cfg.get("eval_iou_threshold", 0.50))

    min_t = float(tune_cfg.get("min_threshold", 0.10))
    max_t = float(tune_cfg.get("max_threshold", 0.90))
    step = float(tune_cfg.get("step", 0.05))
    objective = str(tune_cfg.get("objective", "max_f1"))
    min_p = float(tune_cfg.get("min_precision_constraint", 0.80))
    min_r = float(tune_cfg.get("min_recall_constraint", 0.80))

    thresholds = build_threshold_grid(min_t, max_t, step)
    out_dir = (
        output_dir_override.resolve()
        if output_dir_override is not None
        else config.results_dir / "optimized" / f"{experiment_id}_{src_exp_id}_{model_id}_{split}"
    )
    ensure_dir(out_dir)

    canonical = config.canonical_classes
    image_paths, gts, _ = load_yolo_split_ground_truth(
        processed_root=config.processed_dataset_root,
        split=split,
        canonical_classes=canonical,
    )
    preds = [
        Detection(
            image_id=str(row["image_id"]),
            class_id=int(row["canonical_class_id"]),
            confidence=float(row["confidence"]),
            bbox_xyxy=(float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
        )
        for row in raw_payload.get("predictions", [])
    ]

    sweep = sweep_thresholds_in_memory(
        predictions=preds,
        ground_truths=gts,
        canonical_classes=canonical,
        thresholds=thresholds,
        eval_iou_threshold=eval_iou,
        objective=objective,
        min_precision_constraint=min_p,
        min_recall_constraint=min_r,
    )

    # Exact default operating point row
    default_rows = [r for r in sweep["global_rows"] if abs(r["threshold"] - default_conf) < 1e-6]
    if default_rows:
        default_op = default_rows[0]
    else:
        default_sweep = sweep_thresholds_in_memory(
            predictions=preds,
            ground_truths=gts,
            canonical_classes=canonical,
            thresholds=[default_conf],
            eval_iou_threshold=eval_iou,
            objective=objective,
        )
        default_op = default_sweep["global_rows"][0]

    best_g = sweep["best_global"]
    best_pc = sweep["best_per_class"]
    # Prefer per-class only if it strictly improves F1 over global; otherwise prefer simpler global
    if best_pc is not None and (best_g is None or float(best_pc["f1"]) > float(best_g["f1"]) + 1e-6):
        selected_op = {"mode": "per_class", **best_pc}
    elif best_g is not None:
        selected_op = {"mode": "global", **best_g}
    else:
        selected_op = {"mode": "default", **default_op}

    # Save CSVs
    global_csv_rows = [
        {k: v for k, v in r.items() if k != "thresholds_by_class"} for r in sweep["global_rows"]
    ]
    write_csv(
        out_dir / "global_sweep.csv",
        global_csv_rows,
        fieldnames=list(global_csv_rows[0].keys()),
    )
    write_csv(
        out_dir / "per_class_sweep.csv",
        sweep["per_class_rows"],
        fieldnames=list(sweep["per_class_rows"][0].keys()),
    )

    _plot_threshold_curves(
        sweep=sweep,
        default_conf=default_conf,
        output_path=out_dir / "threshold_curves.png",
        title=f"{experiment_id} — {src_exp_id} ({arch}) Validation Threshold Tuning",
    )

    summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "source_experiment_id": src_exp_id,
        "source_experiment_dir": str(experiment_dir),
        "model_id": model_id,
        "architecture": arch,
        "split": split,
        "config_hash": config.config_hash(),
        "total_images": len(image_paths),
        "total_gt_boxes": len(gts),
        "eval_iou_threshold": eval_iou,
        "objective": objective,
        "min_precision_constraint": min_p,
        "min_recall_constraint": min_r,
        "sweep_range": {"min": min_t, "max": max_t, "step": step, "count": len(thresholds)},
        "mAP50": macro.get("mAP50"),
        "mAP50_95": macro.get("mAP50_95"),
        "default_operating_point": default_op,
        "best_global": best_g,
        "best_per_class": best_pc,
        "best_single_class": sweep["best_single_class"],
        "selected_operating_point": selected_op,
        "constrained": sweep["constrained"],
    }

    write_json(out_dir / "threshold_tuning_summary.json", summary)
    write_text(out_dir / "threshold_tuning_report.md", _render_tuning_markdown(summary))
    write_json(config.results_dir / "optimized" / "latest_threshold_tuning.json", summary)
    return summary
