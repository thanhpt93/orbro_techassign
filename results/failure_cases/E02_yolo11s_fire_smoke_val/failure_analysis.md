# Phase 07 — Failure Case Analysis (`E02` YOLO11s, Clean `val`)

- **Generated (UTC):** `2026-12-09T13:18:12.649966+00:00`
- **Evaluated Set:** `1488` images, `1551` GT boxes (`conf >= 0.25`, `eval_iou = 0.5`).
- **Exact Failure Totals:** **`FP = 1133`** (`50` distinct images exported), **`FN = 682`** (`50` distinct images exported).

## 1. False Positive Breakdown by Cause

| Failure Tag | Count | Share (%) |
|---|---:|---:|
| `incorrect_bbox_localization` | 533 | 47.0% |
| `background_clutter` | 253 | 22.3% |
| `artificial_lighting` | 171 | 15.1% |
| `low_contrast` | 115 | 10.2% |
| `small_fire_region` | 43 | 3.8% |
| `incorrect_class_prediction` | 15 | 1.3% |
| `small_or_distant_smoke` | 3 | 0.3% |

**FP Confidence Distribution:**

| Confidence Range | FP Count | Share (%) |
|---|---:|---:|
| `0.25_to_0.40` | 524 | 46.2% |
| `0.40_to_0.60` | 359 | 31.7% |
| `0.60_to_0.80` | 226 | 19.9% |
| `0.80_to_1.00` | 24 | 2.1% |

## 2. False Negative Breakdown by Cause

| Failure Tag | Count | Share (%) |
|---|---:|---:|
| `incorrect_bbox_localization` | 323 | 47.4% |
| `missed_detection_other` | 159 | 23.3% |
| `below_conf_threshold_near_miss` | 120 | 17.6% |
| `small_or_distant_smoke` | 37 | 5.4% |
| `small_fire_region` | 18 | 2.6% |
| `low_contrast` | 13 | 1.9% |
| `incorrect_class_prediction` | 10 | 1.5% |
| `poor_illumination` | 2 | 0.3% |

## 3. Error Concentration by Camera Site

| Site | Val Images | FP | FN | FP / Image | FN / Image |
|---|---:|---:|---:|---:|---:|
| `FWW` | 230 | 262 | 128 | 1.14 | 0.56 |
| `GAH` | 253 | 211 | 129 | 0.83 | 0.51 |
| `ERBF` | 138 | 178 | 67 | 1.29 | 0.49 |
| `ENB` | 225 | 134 | 98 | 0.60 | 0.44 |
| `MS` | 105 | 109 | 68 | 1.04 | 0.65 |
| `VTSP` | 147 | 103 | 56 | 0.70 | 0.38 |
| `RE` | 128 | 65 | 38 | 0.51 | 0.30 |
| `OTHER` | 121 | 48 | 54 | 0.40 | 0.45 |
| `OLMF` | 141 | 23 | 44 | 0.16 | 0.31 |
