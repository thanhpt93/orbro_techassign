# Phase 07 — Failure Case Analysis (`E03` YOLO11s, Clean `val`)

- **Generated (UTC):** `2026-12-08T16:11:13.809582+00:00`
- **Evaluated Set:** `681` images, `724` GT boxes (`conf >= 0.25`, `eval_iou = 0.5`).
- **Exact Failure Totals:** **`FP = 136`** (`50` distinct images exported), **`FN = 106`** (`50` distinct images exported).

## 1. False Positive Breakdown by Cause

| Failure Tag | Count | Share (%) |
|---|---:|---:|
| `incorrect_bbox_localization` | 107 | 78.7% |
| `background_clutter` | 23 | 16.9% |
| `artificial_lighting` | 2 | 1.5% |
| `low_contrast` | 2 | 1.5% |
| `small_or_distant_smoke` | 1 | 0.7% |
| `small_fire_region` | 1 | 0.7% |

**FP Confidence Distribution:**

| Confidence Range | FP Count | Share (%) |
|---|---:|---:|
| `0.25_to_0.40` | 45 | 33.1% |
| `0.40_to_0.60` | 34 | 25.0% |
| `0.60_to_0.80` | 41 | 30.1% |
| `0.80_to_1.00` | 16 | 11.8% |

## 2. False Negative Breakdown by Cause

| Failure Tag | Count | Share (%) |
|---|---:|---:|
| `incorrect_bbox_localization` | 53 | 50.0% |
| `below_conf_threshold_near_miss` | 18 | 17.0% |
| `small_fire_region` | 17 | 16.0% |
| `missed_detection_other` | 15 | 14.2% |
| `poor_illumination` | 1 | 0.9% |
| `low_contrast` | 1 | 0.9% |
| `small_or_distant_smoke` | 1 | 0.9% |

## 3. Error Concentration by Camera Site

| Site | Val Images | FP | FN | FP / Image | FN / Image |
|---|---:|---:|---:|---:|---:|
| `FWW` | 149 | 34 | 41 | 0.23 | 0.28 |
| `GAH` | 121 | 30 | 27 | 0.25 | 0.22 |
| `MS` | 39 | 17 | 10 | 0.44 | 0.26 |
| `OLMF` | 45 | 15 | 6 | 0.33 | 0.13 |
| `VTSP` | 78 | 13 | 8 | 0.17 | 0.10 |
| `ERBF` | 72 | 9 | 7 | 0.12 | 0.10 |
| `RE` | 63 | 10 | 6 | 0.16 | 0.10 |
| `ENB` | 114 | 8 | 1 | 0.07 | 0.01 |
