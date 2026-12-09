# Phase 07 — Failure Case Analysis (`E03` YOLO11s, Clean `val`)

- **Generated (UTC):** `2026-12-09T13:18:44.687563+00:00`
- **Evaluated Set:** `1488` images, `1551` GT boxes (`conf >= 0.25`, `eval_iou = 0.5`).
- **Exact Failure Totals:** **`FP = 246`** (`50` distinct images exported), **`FN = 246`** (`50` distinct images exported).

## 1. False Positive Breakdown by Cause

| Failure Tag | Count | Share (%) |
|---|---:|---:|
| `incorrect_bbox_localization` | 202 | 82.1% |
| `background_clutter` | 31 | 12.6% |
| `artificial_lighting` | 6 | 2.4% |
| `small_fire_region` | 3 | 1.2% |
| `small_or_distant_smoke` | 2 | 0.8% |
| `low_contrast` | 2 | 0.8% |

**FP Confidence Distribution:**

| Confidence Range | FP Count | Share (%) |
|---|---:|---:|
| `0.25_to_0.40` | 71 | 28.9% |
| `0.40_to_0.60` | 69 | 28.0% |
| `0.60_to_0.80` | 69 | 28.0% |
| `0.80_to_1.00` | 37 | 15.0% |

## 2. False Negative Breakdown by Cause

| Failure Tag | Count | Share (%) |
|---|---:|---:|
| `incorrect_bbox_localization` | 103 | 41.9% |
| `below_conf_threshold_near_miss` | 44 | 17.9% |
| `small_fire_region` | 36 | 14.6% |
| `small_or_distant_smoke` | 30 | 12.2% |
| `missed_detection_other` | 28 | 11.4% |
| `low_contrast` | 4 | 1.6% |
| `poor_illumination` | 1 | 0.4% |

## 3. Error Concentration by Camera Site

| Site | Val Images | FP | FN | FP / Image | FN / Image |
|---|---:|---:|---:|---:|---:|
| `FWW` | 230 | 62 | 69 | 0.27 | 0.30 |
| `GAH` | 253 | 36 | 44 | 0.14 | 0.17 |
| `OTHER` | 121 | 19 | 60 | 0.16 | 0.50 |
| `MS` | 105 | 29 | 16 | 0.28 | 0.15 |
| `VTSP` | 147 | 23 | 22 | 0.16 | 0.15 |
| `OLMF` | 141 | 22 | 8 | 0.16 | 0.06 |
| `ERBF` | 138 | 18 | 10 | 0.13 | 0.07 |
| `RE` | 128 | 16 | 12 | 0.12 | 0.09 |
| `ENB` | 225 | 21 | 5 | 0.09 | 0.02 |
