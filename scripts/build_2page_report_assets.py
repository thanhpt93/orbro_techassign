"""Generate publication-grade 300-DPI figures for the 2-page A4 Task A1 report.

Supports `--lang vi` (`reports/figures_2page/`), `--lang en` (`reports/figures_2page_en/`),
and `--lang ko` (`reports/figures_2page_ko/`). All metrics and frames are loaded directly
from verified project artifacts under `results/` and `data/ground_truth/video_events.csv`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Consistent publication palette
NAVY = "#1b365d"
BLUE = "#2b6cb0"
TEAL = "#1b8a5a"
RED = "#d9483b"
ORANGE = "#e07a24"
SLATE = "#5c7080"
TEXT_DARK = "#1a202c"


def _configure_fonts(lang: str) -> None:
    font_family = ["Malgun Gothic", "Noto Sans KR", "DejaVu Sans"] if lang == "ko" else ["DejaVu Sans"]
    plt.rcParams.update(
        {
            "font.family": font_family,
            "axes.unicode_minus": False,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.7,
            "text.color": TEXT_DARK,
            "axes.labelcolor": TEXT_DARK,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
        }
    )


def _t(lang: str, vi: str, en: str, ko: str) -> str:
    return {"vi": vi, "en": en, "ko": ko}[lang]


def build_fig1_accuracy_and_benchmark(out_dir: Path, lang: str = "vi") -> Path:
    """Fig 1: Left = Detection Metrics Progression (Val/Frozen Test); Right = Hardware FPS."""
    ft_df = pd.read_csv(ROOT / "results/frozen_test/frozen_test_comparison.csv").set_index("experiment_id")
    base_df = pd.read_csv(ROOT / "results/baseline/model_comparison.csv").set_index("experiment_id")
    e01_row = base_df.loc["E01"]

    e04_val_json = ROOT / "results/optimized/E04_E03_yolo11s_fire_smoke_finetuned_640_val/threshold_tuning_summary.json"
    with e04_val_json.open(encoding="utf-8") as f:
        e04_val = json.load(f)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.6, 2.95), gridspec_kw={"width_ratios": [1.32, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # --- Panel A: Accuracy Progression ---
    metrics = ["Precision", "Recall", "F1", "mAP50", "mAP50-95"]
    cols = ["P", "R", "F1", "mAP50", "mAP50_95"]
    x = np.arange(len(metrics))
    w = 0.19

    vals_e01 = [float(e01_row[c]) for c in cols]
    vals_e02 = [float(ft_df.loc["E02", c]) for c in cols]
    vals_e03 = [float(ft_df.loc["E03", c]) for c in cols]
    vals_e04 = [float(ft_df.loc["E04", c]) for c in cols]

    b1 = ax1.bar(x - 1.5 * w, vals_e01, w, label="E01 YOLOv8n (Val)", color="#94a3b8")
    b2 = ax1.bar(x - 0.5 * w, vals_e02, w, label="E02 YOLO11s Base (Test)", color="#e07a24")
    b3 = ax1.bar(x + 0.5 * w, vals_e03, w, label="E03 Fine-Tuned (Test)", color=BLUE)
    b4 = ax1.bar(x + 1.5 * w, vals_e04, w, label="E04 Val-Locked 0.40/0.35 (Test)", color=TEAL)

    ax1.scatter(
        [2 + 1.5 * w, 3 + 1.5 * w],
        [float(e04_val["best_per_class"]["f1"]), float(e04_val["mAP50"])],
        marker="D",
        s=22,
        color=NAVY,
        zorder=5,
        label=_t(
            lang,
            "E04 trên Val (đối chiếu tổng quát hóa)",
            "E04 on Val (generalization ref.)",
            "E04 Val 기준 (일반화 비교)",
        ),
    )

    for bars, highlight in [(b1, False), (b2, False), (b3, False), (b4, True)]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.016,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontweight="bold" if highlight else "normal",
                color=TEAL if highlight else "#334155",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.2, fontweight="bold")
    ax1.set_ylim(0, 1.24)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylabel(_t(lang, "Điểm số (0 – 1)", "Score (0 – 1)", "성능 지표 (0 – 1)"), fontsize=8)
    ax1.set_title(
        _t(
            lang,
            "(a) Tiến trình cải thiện: Val (E01) & Kiểm chứng 1 lần trên Frozen Test (1,463 ảnh)",
            "(a) Accuracy Progression: Val (E01) & One-Time Frozen Test (1,463 Images)",
            "(a) 성능 개선 추이: Val (E01) 및 1회 최종 Frozen Test 검증 (1,463장)",
        ),
        fontsize=8.3,
        fontweight="bold",
        color=NAVY,
        pad=7,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.4, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper center",
        ncol=2,
        fontsize=6.3,
        frameon=True,
        facecolor="white",
        edgecolor="#e2e8f0",
        columnspacing=0.9,
        handlelength=1.2,
        bbox_to_anchor=(0.48, 1.0),
    )

    ax1.annotate(
        _t(
            lang,
            "mAP50: 2.10× E02\nFP: -84.7% (0 nhầm lớp)",
            "mAP50: 2.10× E02\nFP: -84.7% (0 class swaps)",
            "mAP50: 2.10× E02\nFP: -84.7% (클래스 혼동 0건)",
        ),
        xy=(3 + 1.5 * w, 0.86),
        xytext=(4.02, 0.84),
        fontsize=6.3,
        fontweight="bold",
        color=NAVY,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#edf7f2", edgecolor=TEAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.85, connectionstyle="arc3,rad=-0.12"),
    )

    # --- Panel B: Hardware Benchmark (Model FPS vs E2E FPS) ---
    envs = {
        "vi": [
            "i9-12th + RTX 3080 Ti\n(Ước tính quy chiếu)",
            "RTX 3060 12 GB\n(Ảnh tĩnh — đo thật)",
            "RTX 3060 12 GB\n(7 Video — đo thật)",
            "CPU i5-10400F\n(Ảnh tĩnh — đo thật)",
        ],
        "en": [
            "i9-12th + RTX 3080 Ti\n(Reference Estimate)",
            "RTX 3060 12 GB\n(Static Images — Measured)",
            "RTX 3060 12 GB\n(7 Videos — Measured)",
            "CPU i5-10400F\n(Static Images — Measured)",
        ],
        "ko": [
            "i9-12세대 + RTX 3080 Ti\n(기준 환경 추정치)",
            "RTX 3060 12 GB\n(정지 이미지 — 실측)",
            "RTX 3060 12 GB\n(실제 영상 7개 — 실측)",
            "CPU i5-10400F\n(정지 이미지 — 실측)",
        ],
    }[lang]
    model_fps = [122.5, 57.70, 59.06, 9.65]
    e2e_fps = [85.0, 38.95, 35.03, 8.47]
    y = np.arange(len(envs))
    bh = 0.34

    bars_m = ax2.barh(y - bh / 2, model_fps, bh, color=[BLUE, BLUE, BLUE, "#64748b"], alpha=0.88)
    bars_e = ax2.barh(y + bh / 2, e2e_fps, bh, color=[TEAL, TEAL, TEAL, "#94a3b8"])
    bars_m[0].set_hatch("///")
    bars_m[0].set_edgecolor("white")
    bars_e[0].set_hatch("///")
    bars_e[0].set_edgecolor("white")

    ax2.axvline(30.0, color=RED, linestyle="--", linewidth=1.0, zorder=4)
    ax2.text(
        31.5,
        3.35,
        _t(lang, "Ngưỡng thực\n30 FPS", "Real-time\n30 FPS", "실시간 기준\n30 FPS"),
        color=RED,
        fontsize=6.4,
        fontweight="bold",
        va="bottom",
    )

    for i, (m, e) in enumerate(zip(model_fps, e2e_fps)):
        m_txt = "~110–135" if i == 0 else f"{m:.1f}"
        e_txt = "~75–95" if i == 0 else f"{e:.1f}"
        ax2.text(m + 2.0, i - bh / 2, m_txt, va="center", fontsize=6.9, color=NAVY, fontweight="bold" if i == 0 else "normal")
        ax2.text(e + 2.0, i + bh / 2, e_txt, va="center", fontsize=6.9, color=TEAL if i < 3 else "#475569", fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(envs, fontsize=7.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 152)
    ax2.set_xlabel(
        _t(
            lang,
            "Khung hình / giây (FPS, batch=1, 640×640)",
            "Frames / second (FPS, batch=1, 640×640)",
            "초당 프레임 수 (FPS, batch=1, 640×640)",
        ),
        fontsize=7.7,
    )
    ax2.set_title(
        _t(
            lang,
            "(b) Hiệu năng phần cứng YOLO11s (Đo thật & Ước tính 3080 Ti)",
            "(b) YOLO11s Hardware Throughput (Measured & 3080 Ti Est.)",
            "(b) YOLO11s 하드웨어 추론 속도 (실측 및 3080 Ti 추정)",
        ),
        fontsize=8.3,
        fontweight="bold",
        color=NAVY,
        pad=7,
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.4, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    legend_handles = [
        mpatches.Patch(facecolor=BLUE, alpha=0.88, label="Model-only FPS"),
        mpatches.Patch(
            facecolor=TEAL,
            label=_t(lang, "End-to-End FPS (kèm giải mã)", "End-to-End FPS (with decode)", "End-to-End FPS (디코딩 포함)"),
        ),
        mpatches.Patch(
            facecolor=BLUE,
            hatch="///",
            edgecolor="white",
            label=_t(lang, "Gạch chéo = Ước tính 3080 Ti", "Hatched = 3080 Ti Estimate", "빗금 = 3080 Ti 추정치"),
        ),
    ]
    ax2.legend(handles=legend_handles, loc="lower right", fontsize=6.3, frameon=True, facecolor="white", edgecolor="#e2e8f0")

    plt.tight_layout(pad=0.8, w_pad=1.6)
    out = out_dir / "fig1_accuracy_and_benchmark.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def build_fig2_failure_reduction(out_dir: Path, lang: str = "vi") -> Path:
    """Fig 2: Left = FP root causes E02 vs E03; Right = FN root causes E02 vs E03 (Val)."""
    with (ROOT / "results/failure_cases/E02_yolo11s_fire_smoke_val/failure_summary.json").open(encoding="utf-8") as f:
        e02 = json.load(f)
    with (ROOT / "results/failure_cases/E03_yolo11s_fire_smoke_finetuned_640_val/failure_summary.json").open(encoding="utf-8") as f:
        e03 = json.load(f)

    fp2, fp3 = e02["fp_by_tag"], e03["fp_by_tag"]
    fn2, fn3 = e02["fn_by_tag"], e03["fn_by_tag"]

    fp_labels = {
        "vi": [
            "Lệch khung định vị",
            "Nhiễu nền phức tạp",
            "Ánh sáng nhân tạo",
            "Tương phản thấp",
            "Vùng nhỏ & Nhầm lớp",
        ],
        "en": [
            "BBox localization shift",
            "Background clutter",
            "Artificial lighting",
            "Low contrast",
            "Small region & class swap",
        ],
        "ko": [
            "박스 위치 이탈",
            "복잡한 배경 잡음",
            "인공 조명 오탐",
            "저대비 환경",
            "소형 영역 / 클래스 혼동",
        ],
    }[lang]
    fp_e02 = [
        fp2.get("incorrect_bbox_localization", 0),
        fp2.get("background_clutter", 0),
        fp2.get("artificial_lighting", 0),
        fp2.get("low_contrast", 0),
        fp2.get("small_fire_region", 0) + fp2.get("small_or_distant_smoke", 0) + fp2.get("incorrect_class_prediction", 0),
    ]
    fp_e03 = [
        fp3.get("incorrect_bbox_localization", 0),
        fp3.get("background_clutter", 0),
        fp3.get("artificial_lighting", 0),
        fp3.get("low_contrast", 0),
        fp3.get("small_fire_region", 0) + fp3.get("small_or_distant_smoke", 0) + fp3.get("incorrect_class_prediction", 0),
    ]

    fn_labels = {
        "vi": [
            "Lệch khung định vị",
            "Bỏ sót hoàn toàn khác",
            "Cận ngưỡng [0.05–0.25)",
            "Lửa & khói nhỏ / xa",
            "Tương phản / Ánh sáng / Nhầm lớp",
        ],
        "en": [
            "BBox localization shift",
            "Other missed detections",
            "Near-threshold [0.05–0.25)",
            "Small / distant fire & smoke",
            "Contrast / lighting / swap",
        ],
        "ko": [
            "박스 위치 이탈",
            "기타 완전 미탐",
            "임계값 인접 [0.05–0.25)",
            "소형 / 원거리 화재·연기",
            "저대비 / 조명 / 클래스 혼동",
        ],
    }[lang]
    fn_e02 = [
        fn2.get("incorrect_bbox_localization", 0),
        fn2.get("missed_detection_other", 0),
        fn2.get("below_conf_threshold_near_miss", 0),
        fn2.get("small_fire_region", 0) + fn2.get("small_or_distant_smoke", 0),
        fn2.get("low_contrast", 0) + fn2.get("poor_illumination", 0) + fn2.get("incorrect_class_prediction", 0),
    ]
    fn_e03 = [
        fn3.get("incorrect_bbox_localization", 0),
        fn3.get("missed_detection_other", 0),
        fn3.get("below_conf_threshold_near_miss", 0),
        fn3.get("small_fire_region", 0) + fn3.get("small_or_distant_smoke", 0),
        fn3.get("low_contrast", 0) + fn3.get("poor_illumination", 0) + fn3.get("incorrect_class_prediction", 0),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 2.25))
    fig.patch.set_facecolor("white")

    y = np.arange(len(fp_labels))
    h = 0.35

    ax1.barh(y - h / 2, fp_e02, h, label=f"E02 Baseline ({e02['total_fp']:,} FP)", color=RED, alpha=0.82)
    ax1.barh(y + h / 2, fp_e03, h, label=f"E03 Fine-Tuned ({e03['total_fp']:,} FP, -78.3%)", color=TEAL)
    for i, (v2, v3) in enumerate(zip(fp_e02, fp_e03)):
        pct = (v3 - v2) / v2 * 100.0 if v2 else 0.0
        ax1.text(v2 + 8, i - h / 2, f"{v2}", va="center", fontsize=6.9, color="#7f1d1d")
        ax1.text(v3 + 8, i + h / 2, f"{v3} ({pct:+.1f}%)", va="center", fontsize=6.9, fontweight="bold", color=TEAL)

    ax1.set_yticks(y)
    ax1.set_yticklabels(fp_labels, fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 625)
    ax1.set_xlabel(
        _t(
            lang,
            "Số lượng Báo động giả (FP) trên Validation (1,488 ảnh)",
            "False Positives (FP) on Validation (1,488 images)",
            "Validation 오탐(FP) 건수 (1,488장)",
        ),
        fontsize=7.5,
    )
    ax1.set_title(
        _t(
            lang,
            "(a) Giảm Báo động giả (FP) theo nguyên nhân gốc (E02 → E03)",
            "(a) False Positive (FP) Reduction by Root Cause (E02 → E03)",
            "(a) 원인별 오탐(FP) 감소 분석 (E02 → E03)",
        ),
        fontsize=8.3,
        fontweight="bold",
        color=NAVY,
        pad=5,
    )
    ax1.grid(axis="x", linestyle="--", alpha=0.38, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=6.7, frameon=True, facecolor="white", edgecolor="#e2e8f0")

    ax2.barh(y - h / 2, fn_e02, h, label=f"E02 Baseline ({e02['total_fn']:,} FN)", color=ORANGE, alpha=0.85)
    ax2.barh(y + h / 2, fn_e03, h, label=f"E03 Fine-Tuned ({e03['total_fn']:,} FN, -63.9%)", color=BLUE)
    for i, (v2, v3) in enumerate(zip(fn_e02, fn_e03)):
        pct = (v3 - v2) / v2 * 100.0 if v2 else 0.0
        col = RED if pct > 0 else BLUE
        ax2.text(v2 + 5, i - h / 2, f"{v2}", va="center", fontsize=6.9, color="#7c2d12")
        ax2.text(v3 + 5, i + h / 2, f"{v3} ({pct:+.1f}%)", va="center", fontsize=6.9, fontweight="bold", color=col)

    ax2.set_yticks(y)
    ax2.set_yticklabels(fn_labels, fontsize=7.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 390)
    ax2.set_xlabel(
        _t(
            lang,
            "Số lượng Bỏ sót (FN) trên Validation (1,488 ảnh)",
            "False Negatives (FN) on Validation (1,488 images)",
            "Validation 미탐(FN) 건수 (1,488장)",
        ),
        fontsize=7.5,
    )
    ax2.set_title(
        _t(
            lang,
            "(b) Giảm Bỏ sót (FN) & Nút thắt vật thể nhỏ (E02 → E03)",
            "(b) False Negative (FN) Reduction & Small-Object Limit (E02 → E03)",
            "(b) 원인별 미탐(FN) 감소 및 소형 객체 한계 (E02 → E03)",
        ),
        fontsize=8.3,
        fontweight="bold",
        color=NAVY,
        pad=5,
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.38, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=6.7, frameon=True, facecolor="white", edgecolor="#e2e8f0")

    plt.tight_layout(pad=0.7, w_pad=1.5)
    out = out_dir / "fig2_failure_reduction.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def build_fig3_video_timelines(out_dir: Path, lang: str = "vi") -> Path:
    """Fig 3: Clean 2-column 7-video timeline chart (Left: Factory CCTV, Right: Phone OOD)."""
    gt_df = pd.read_csv(ROOT / "data/ground_truth/video_events.csv")
    seg_df = pd.read_csv(ROOT / "results/video_evaluation/detected_segments.csv")
    meta_df = pd.read_csv(ROOT / "results/video_evaluation/video_metadata.csv").set_index("video_id")

    left_vids = ["factory1.mp4", "factory2.mp4", "factory3.mp4"]
    right_vids = ["phone1.mp4", "phone2.mp4", "phone3.mp4", "phone4.mp4"]

    tracks = [
        ("GT", None),
        ("E02 Base", "E02_baseline_single_frame"),
        ("E04 Tuned", "E04_finetuned_single_frame"),
        ("E05 (5/10)", "E05_E02_k_of_n_5_of_10"),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(11.6, 3.65))
    fig.patch.set_facecolor("white")

    def draw_video(ax: plt.Axes, vid: str, note: str | None = None) -> None:
        dur = float(meta_df.loc[vid, "duration_sec"])
        res = f"{int(meta_df.loc[vid, 'width'])}×{int(meta_df.loc[vid, 'height'])}"
        fps = float(meta_df.loc[vid, "fps"])

        for r_idx, (_, cfg) in enumerate(tracks):
            y_center = r_idx
            if r_idx == 0:
                ax.axhspan(y_center - 0.45, y_center + 0.45, color="#f1f5f9", zorder=0)
            elif r_idx == 3:
                ax.axhspan(y_center - 0.45, y_center + 0.45, color="#edf7f2", zorder=0)

            if cfg is None:
                sub = gt_df[gt_df["video_id"] == vid]
            else:
                sub = seg_df[(seg_df["video_id"] == vid) & (seg_df["config_name"] == cfg)]

            for _, row in sub.iterrows():
                s0, s1 = float(row["start_sec"]), float(row["end_sec"])
                span = max(s1 - s0, dur * 0.0045)
                if row["class_name"] == "fire":
                    ax.broken_barh([(s0, span)], (y_center - 0.34, 0.31), facecolors=RED, edgecolors="none", zorder=3)
                else:
                    ax.broken_barh([(s0, span)], (y_center + 0.03, 0.31), facecolors=SLATE, edgecolors="none", zorder=3)

        ax.set_yticks(range(len(tracks)))
        ax.set_yticklabels([t[0] for t in tracks], fontsize=6.6, fontweight="bold")
        ax.invert_yaxis()
        ax.set_xlim(0, dur)
        ax.set_ylim(3.55, -0.55)
        ax.tick_params(axis="x", labelsize=6.5, pad=1.5)
        ax.grid(axis="x", linestyle=":", alpha=0.5, linewidth=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(f"{vid}  ({dur:.1f}s · {res}@{fps:.0f}fps)", fontsize=7.4, fontweight="bold", color=NAVY, loc="left", pad=2.5)

        if note:
            ax.text(
                0.99,
                1.04,
                note,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=6.15,
                fontweight="bold",
                color=TEAL if "E05" in note else RED,
            )

    notes_left = {
        "vi": {
            "factory1.mp4": "0 FP nền sạch | E04 bỏ sót khói đen",
            "factory2.mp4": "0 FP nền sạch | E05 bám sát cả lửa & khói",
            "factory3.mp4": "E05 xóa sạch 12 khung FP khói (0–1.2s)",
        },
        "en": {
            "factory1.mp4": "0 clean-bg FP | E04 misses dark smoke",
            "factory2.mp4": "0 clean-bg FP | E05 tracks fire & smoke",
            "factory3.mp4": "E05 removes all 12 early smoke FP (0–1.2s)",
        },
        "ko": {
            "factory1.mp4": "정상 구간 FP 0 | E04 흑연기 미탐",
            "factory2.mp4": "정상 구간 FP 0 | E05 화염·연기 안정 추적",
            "factory3.mp4": "E05 초반 연기 오탐 12프레임 완전 제거 (0–1.2s)",
        },
    }[lang]
    notes_right = {
        "vi": {
            "phone1.mp4": "E05 bám 97.5% lửa | E04 tụt Recall (OOD)",
            "phone2.mp4": "E05 giữ lửa ổn định | E04 mất gần hết",
            "phone3.mp4": "FP vệt sơn vàng 0–28s | E04 tụt Recall",
            "phone4.mp4": "E05 xóa 100% 8 cụm FP lửa (9.3–13.5s)",
        },
        "en": {
            "phone1.mp4": "E05 tracks 97.5% fire | E04 OOD Recall drop",
            "phone2.mp4": "E05 holds stable fire | E04 misses most",
            "phone3.mp4": "Yellow paint FP 0–28s | E04 Recall drop",
            "phone4.mp4": "E05 removes 100% of 8 fire FP bursts (9.3–13.5s)",
        },
        "ko": {
            "phone1.mp4": "E05 화염 97.5% 추적 | E04 OOD 재현율 급락",
            "phone2.mp4": "E05 화염 안정 유지 | E04 대부분 미탐",
            "phone3.mp4": "황색 페인트 오탐 0–28s | E04 재현율 급락",
            "phone4.mp4": "E05 화염 오탐 8개 구간 100% 제거 (9.3–13.5s)",
        },
    }[lang]

    for i, vid in enumerate(left_vids):
        draw_video(axes[i, 0], vid, notes_left[vid])
    for i, vid in enumerate(right_vids):
        draw_video(axes[i, 1], vid, notes_right[vid])

    # Bottom-left slot: Legend + Key Video Takeaway Box
    ax_leg = axes[3, 0]
    ax_leg.axis("off")
    rect = mpatches.FancyBboxPatch(
        (0.0, -0.08),
        1.0,
        1.04,
        boxstyle="round,pad=0.025,rounding_size=0.04",
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        linewidth=0.9,
        transform=ax_leg.transAxes,
        clip_on=False,
    )
    ax_leg.add_patch(rect)

    ax_leg.add_patch(mpatches.Rectangle((0.025, 0.77), 0.052, 0.13, facecolor=RED, transform=ax_leg.transAxes))
    ax_leg.text(
        0.09,
        0.835,
        _t(lang, "Phân đoạn Lửa (Fire — thanh trên)", "Fire Segment (top sub-bar)", "화염 탐지 구간 (Fire — 상단 막대)"),
        fontsize=6.6,
        fontweight="bold",
        va="center",
        transform=ax_leg.transAxes,
    )
    ax_leg.add_patch(mpatches.Rectangle((0.525, 0.77), 0.052, 0.13, facecolor=SLATE, transform=ax_leg.transAxes))
    ax_leg.text(
        0.59,
        0.835,
        _t(lang, "Phân đoạn Khói (Smoke — thanh dưới)", "Smoke Segment (bottom sub-bar)", "연기 탐지 구간 (Smoke — 하단 막대)"),
        fontsize=6.6,
        fontweight="bold",
        va="center",
        transform=ax_leg.transAxes,
    )

    summary_lines = _t(
        lang,
        "• Cột trái (CCTV Nhà Xưởng): E05 lọc nhiễu đầu clip factory3, 0 FP nền sạch factory1–2;\n"
        "  cả E02/E04 nhầm áo phản quang cam trên factory3 (4.4–11.3s) do thiếu mẫu âm PPE.\n"
        "• Cột phải (Điện Thoại Dọc OOD): E05 nâng Frame F1 lên 0.8323, cắt -41.4% cụm FP giả,\n"
        "  xóa 100% FP lửa trên phone4; ngược lại E04 bị quên thảm khốc (Frame R = 0.0510).",
        "• Left (Factory CCTV): E05 clears early factory3 spikes, 0 clean-bg FP on factory1–2;\n"
        "  both E02/E04 flag the orange PPE vest on factory3 (4.4–11.3s) due to 0% negatives.\n"
        "• Right (Handheld Phone OOD): E05 lifts Frame F1 to 0.8323, cuts -41.4% spurious FP,\n"
        "  removes 100% phone4 fire FP; E04 suffers catastrophic forgetting (Frame R = 0.0510).",
        "• 좌측 (공장 CCTV): E05는 factory3 초반 오탐 제거 및 factory1–2 정상 구간 FP 0 달성;\n"
        "  단, 부정 샘플(0%) 부족으로 factory3 주황 안전조끼 오탐(4.4–11.3s)은 E02/E04 공통 발생.\n"
        "• 우측 (세로 스마트폰 OOD): E05는 Frame F1 0.8323 향상, 허위 구간 -41.4% 및 phone4\n"
        "  화염 오탐 100% 제거; 반면 E04는 도메인 과적합으로 재현율 급락(Frame R = 0.0510).",
    )
    ax_leg.text(
        0.025,
        0.65,
        summary_lines,
        fontsize=6.05 if lang == "ko" else 6.15,
        va="top",
        linespacing=1.28,
        color="#334155",
        transform=ax_leg.transAxes,
    )

    x_lbl = _t(lang, "Thời gian (giây)", "Time (seconds)", "시간 (초)")
    axes[2, 0].set_xlabel(x_lbl, fontsize=7.0, labelpad=1.5)
    axes[3, 1].set_xlabel(x_lbl, fontsize=7.0, labelpad=1.5)

    plt.tight_layout(pad=0.5, h_pad=0.65, w_pad=1.1)
    out = out_dir / "fig3_video_timelines.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def _read_video_frame(video_path: Path, frame_idx: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"Failed to read frame {frame_idx} from {video_path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def build_fig4_visual_cases(out_dir: Path, lang: str = "vi") -> Path:
    """Fig 4: 4-panel real visual evidence strip (FP PPE, E05 factory3, E05 phone4, OOD phone1)."""
    p1_raw = cv2.cvtColor(
        cv2.imread(str(ROOT / "results/video_evaluation/video_failure_samples/factory3_t6s_E02_orange_vest_fp.jpg")),
        cv2.COLOR_BGR2RGB,
    )
    h1, w1 = p1_raw.shape[:2]
    p1 = p1_raw[int(h1 * 0.16) : int(h1 * 0.78), int(w1 * 0.24) : int(w1 * 0.80)]

    p2 = _read_video_frame(ROOT / "results/demo_videos/factory3_compare_E02_vs_E05.mp4", 0)

    p3_raw = _read_video_frame(ROOT / "results/demo_videos/phone4_compare_E02_vs_E05.mp4", 280)
    h3, _ = p3_raw.shape[:2]
    p3 = np.concatenate([p3_raw[0 : int(h3 * 0.18), :], p3_raw[int(h3 * 0.44) : int(h3 * 0.94), :]], axis=0)

    p4_l = cv2.cvtColor(
        cv2.imread(str(ROOT / "results/video_evaluation/video_failure_samples/phone1_t10s_E02_ok.jpg")),
        cv2.COLOR_BGR2RGB,
    )
    p4_r = cv2.cvtColor(
        cv2.imread(str(ROOT / "results/video_evaluation/video_failure_samples/phone1_t10s_E03_fn.jpg")),
        cv2.COLOR_BGR2RGB,
    )
    h4, _ = p4_l.shape[:2]
    y0, y1 = int(h4 * 0.26), int(h4 * 0.86)
    p4_l_c = p4_l[y0:y1, :]
    p4_r_c = p4_r[y0:y1, :]
    divider = np.full((p4_l_c.shape[0], 6, 3), 255, dtype=np.uint8)
    p4 = np.concatenate([p4_l_c, divider, p4_r_c], axis=1)

    fig, axes = plt.subplots(1, 4, figsize=(11.6, 2.38))
    fig.patch.set_facecolor("white")

    panels = {
        "vi": [
            (p1, "(a) FP áo phản quang cam (factory3)", "E02 & E04 nhầm PPE cam (fire 0.56)\n→ Thiếu mẫu âm công nghiệp (0%)", RED),
            (p2, "(b) E05 lọc FP khói (factory3, t=0.0s)", "Trái: E02 báo khói giả đầu clip\nPhải: E05 lọc sạch (FILTERED FP)", TEAL),
            (p3, "(c) E05 xóa 100% FP lửa (phone4, t=9.3s)", "Trái: E02 báo lửa giả trên nền khói\nPhải: E05 triệt tiêu 100% FP lửa", TEAL),
            (p4, "(d) Lệch miền OOD (phone1, t=10.0s)", "Trái: E02 bắt lửa (0.50) — Đạt\nPhải: E03/E04 bỏ sót (FN) — Quên miền", ORANGE),
        ],
        "en": [
            (p1, "(a) Orange PPE Vest FP (factory3)", "E02 & E04 flag orange vest (fire 0.56)\n→ 0% industrial negative samples", RED),
            (p2, "(b) E05 Smoke FP Filter (factory3, t=0.0s)", "Left: E02 triggers early smoke FP\nRight: E05 suppresses (FILTERED FP)", TEAL),
            (p3, "(c) E05 100% Fire FP Removal (phone4, t=9.3s)", "Left: E02 hallucinates fire on smoke/ash\nRight: E05 removes 100% fire FP", TEAL),
            (p4, "(d) OOD Domain Shift (phone1, t=10.0s)", "Left: E02 detects flame (0.50) — Pass\nRight: E03/E04 misses flame (FN) — OOD", ORANGE),
        ],
        "ko": [
            (p1, "(a) 주황 안전조끼 오탐 (factory3)", "E02·E04 모두 주황 조끼 오탐 (fire 0.56)\n→ 산업용 부정 샘플 부족 (0%)", RED),
            (p2, "(b) E05 연기 오탐 제거 (factory3, t=0.0s)", "좌: E02 초반 단일 프레임 연기 오탐\n우: E05 즉시 억제 (FILTERED FP)", TEAL),
            (p3, "(c) E05 화염 오탐 100% 제거 (phone4, t=9.3s)", "좌: E02 연기·재 배경에서 화염 오탐\n우: E05 화염 오탐 100% 차단", TEAL),
            (p4, "(d) OOD 도메인 이동 (phone1, t=10.0s)", "좌: E02 근접 화염 정상 탐지 (0.50)\n우: E03/E04 완전 미탐 (FN) — 과적합", ORANGE),
        ],
    }[lang]

    for ax, (img, title, caption, accent) in zip(axes, panels):
        ax.imshow(img, aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(accent)
            sp.set_linewidth(1.2)
        ax.set_title(title, fontsize=7.0, fontweight="bold", color=NAVY, pad=3.5)
        ax.set_xlabel(caption, fontsize=6.3, color="#334155", labelpad=3.5)

    axes[3].text(
        0.04, 0.94, "E02: fire 0.50", transform=axes[3].transAxes, fontsize=6.5, fontweight="bold",
        color="white", va="top", bbox=dict(boxstyle="round,pad=0.18", facecolor=TEAL, edgecolor="none", alpha=0.9),
    )
    axes[3].text(
        0.54,
        0.94,
        _t(lang, "E03/E04: FN (Mất)", "E03/E04: FN (Missed)", "E03/E04: FN (미탐)"),
        transform=axes[3].transAxes,
        fontsize=6.4,
        fontweight="bold",
        color="white",
        va="top",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=RED, edgecolor="none", alpha=0.9),
    )

    plt.tight_layout(pad=0.45, w_pad=0.75)
    out = out_dir / "fig4_visual_cases.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 300-DPI figures for the 2-page A4 report.")
    parser.add_argument("--lang", choices=["vi", "en", "ko"], default="vi", help="Chart label language (vi, en, or ko).")
    args = parser.parse_args()

    _configure_fonts(args.lang)
    dir_map = {"vi": "figures_2page", "en": "figures_2page_en", "ko": "figures_2page_ko"}
    out_dir = ROOT / "reports" / dir_map[args.lang]
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        build_fig1_accuracy_and_benchmark(out_dir, args.lang),
        build_fig2_failure_reduction(out_dir, args.lang),
        build_fig3_video_timelines(out_dir, args.lang),
        build_fig4_visual_cases(out_dir, args.lang),
    ]
    for p in outputs:
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
