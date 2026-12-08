# Phase 07 — Failure Case Analysis (`E02` YOLO11s, Clean `val`)

- **Generated (UTC):** `2026-12-08T06:46:44.883265+00:00`
- **Evaluated Set:** `681` images, `724` GT boxes (`conf >= 0.25`, `eval_iou = 0.5`).
- **Exact Failure Totals:** **`FP = 524`** (`50` distinct images exported), **`FN = 291`** (`50` distinct images exported).

## 1. False Positive Breakdown by Cause

| Failure Tag | Count | Share (%) |
|---|---:|---:|
| `incorrect_bbox_localization` | 255 | 48.7% |
| `background_clutter` | 135 | 25.8% |
| `artificial_lighting` | 64 | 12.2% |
| `low_contrast` | 46 | 8.8% |
| `small_fire_region` | 21 | 4.0% |
| `small_or_distant_smoke` | 2 | 0.4% |
| `incorrect_class_prediction` | 1 | 0.2% |

**FP Confidence Distribution:**

| Confidence Range | FP Count | Share (%) |
|---|---:|---:|
| `0.25_to_0.40` | 252 | 48.1% |
| `0.40_to_0.60` | 162 | 30.9% |
| `0.60_to_0.80` | 101 | 19.3% |
| `0.80_to_1.00` | 9 | 1.7% |

## 2. False Negative Breakdown by Cause

| Failure Tag | Count | Share (%) |
|---|---:|---:|
| `incorrect_bbox_localization` | 144 | 49.5% |
| `missed_detection_other` | 70 | 24.1% |
| `below_conf_threshold_near_miss` | 60 | 20.6% |
| `low_contrast` | 7 | 2.4% |
| `small_fire_region` | 4 | 1.4% |
| `small_or_distant_smoke` | 3 | 1.0% |
| `poor_illumination` | 2 | 0.7% |
| `incorrect_class_prediction` | 1 | 0.3% |

## 3. Error Concentration by Camera Site

| Site | Val Images | FP | FN | FP / Image | FN / Image |
|---|---:|---:|---:|---:|---:|
| `FWW` | 149 | 131 | 76 | 0.88 | 0.51 |
| `GAH` | 121 | 106 | 58 | 0.88 | 0.48 |
| `ENB` | 114 | 64 | 40 | 0.56 | 0.35 |
| `ERBF` | 72 | 71 | 32 | 0.99 | 0.44 |
| `MS` | 39 | 69 | 31 | 1.77 | 0.79 |
| `VTSP` | 78 | 44 | 22 | 0.56 | 0.28 |
| `RE` | 63 | 31 | 15 | 0.49 | 0.24 |
| `OLMF` | 45 | 8 | 17 | 0.18 | 0.38 |
