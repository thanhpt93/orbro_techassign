# Phase 08 (Method 2) — Validation-Only Threshold Tuning (`E02_thr`)

- **Generated (UTC):** `2026-12-09T13:17:30.636203+00:00`
- **Source Model / Experiment:** `E02` (`yolo11s_fire_smoke`, `YOLO11s`)
- **Split:** Clean `val` (`1488` images, `1551` GT boxes; frozen Test split NOT accessed)
- **Sweep Grid:** `conf` in `[0.10, 0.90]`, step `0.05` (`eval_iou = 0.50`)
- **Primary Objective:** `max_f1` (threshold-independent `mAP50 = 0.4319`, `mAP50-95 = 0.1965`)

## 1. Operating Point Comparison (Clean Validation)

| Variant | Thresholds (`fire` / `smoke`) | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02` Default (`conf=0.25`) | `0.25` / `0.25` | 869 | 1133 | 682 | 0.4341 | 0.5603 | 0.4892 | 0.4319 | 0.1965 |
| `E04_global` (Best Global) | `0.30` / `0.30` | 815 | 901 | 736 | 0.4749 | 0.5255 | **0.4989** | 0.4319 | 0.1965 |
| `E04_per_class` (Best Per-Class) | `0.30` / `0.30` | 815 | 901 | 736 | 0.4749 | 0.5255 | **0.4989** | 0.4319 | 0.1965 |

## 2. Selected Frozen Operating Point

- **Selected Mode:** `global`
- **Selected Thresholds:** `{'fire': 0.3, 'smoke': 0.3}`
- **Measured Validation Gain vs Default (`conf=0.25`):** `F1: 0.4892 -> 0.4989` (`+0.0098`), `FP: 1133 -> 901` (`-232`), `P: 0.4341 -> 0.4749`, `R: 0.5603 -> 0.5255`.

## 3. Constrained Deployment Operating Points (Reference)

| Constraint | Mode | Thresholds | TP | FP | FN | P | R | F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Max Recall @ P >= 0.80 | `per_class` | `{'fire': 0.8, 'smoke': 0.75}` | 187 | 43 | 1364 | 0.8130 | 0.1206 | 0.2100 |
| Min FP @ R >= 0.80 | `per_class` | *Infeasible* | — | — | — | — | — | — |
| Max Recall @ P >= 0.80 | `global` | `{'fire': 0.8, 'smoke': 0.8}` | 131 | 24 | 1420 | 0.8452 | 0.0845 | 0.1536 |
| Min FP @ R >= 0.80 | `global` | *Infeasible* | — | — | — | — | — | — |
