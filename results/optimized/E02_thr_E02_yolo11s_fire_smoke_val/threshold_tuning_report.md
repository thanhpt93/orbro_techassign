# Phase 08 (Method 2) — Validation-Only Threshold Tuning (`E02_thr`)

- **Generated (UTC):** `2026-12-08T16:10:53.084821+00:00`
- **Source Model / Experiment:** `E02` (`yolo11s_fire_smoke`, `YOLO11s`)
- **Split:** Clean `val` (`681` images, `724` GT boxes; frozen Test split NOT accessed)
- **Sweep Grid:** `conf` in `[0.10, 0.90]`, step `0.05` (`eval_iou = 0.50`)
- **Primary Objective:** `max_f1` (threshold-independent `mAP50 = 0.4476`, `mAP50-95 = 0.2253`)

## 1. Operating Point Comparison (Clean Validation)

| Variant | Thresholds (`fire` / `smoke`) | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02` Default (`conf=0.25`) | `0.25` / `0.25` | 433 | 525 | 291 | 0.4520 | 0.5981 | 0.5149 | 0.4476 | 0.2253 |
| `E04_global` (Best Global) | `0.30` / `0.30` | 402 | 408 | 322 | 0.4963 | 0.5552 | **0.5241** | 0.4476 | 0.2253 |
| `E04_per_class` (Best Per-Class) | `0.30` / `0.30` | 402 | 408 | 322 | 0.4963 | 0.5552 | **0.5241** | 0.4476 | 0.2253 |

## 2. Selected Frozen Operating Point

- **Selected Mode:** `global`
- **Selected Thresholds:** `{'fire': 0.3, 'smoke': 0.3}`
- **Measured Validation Gain vs Default (`conf=0.25`):** `F1: 0.5149 -> 0.5241` (`+0.0093`), `FP: 525 -> 408` (`-117`), `P: 0.4520 -> 0.4963`, `R: 0.5981 -> 0.5552`.

## 3. Constrained Deployment Operating Points (Reference)

| Constraint | Mode | Thresholds | TP | FP | FN | P | R | F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Max Recall @ P >= 0.80 | `per_class` | `{'fire': 0.75, 'smoke': 0.7}` | 153 | 37 | 571 | 0.8053 | 0.2113 | 0.3348 |
| Min FP @ R >= 0.80 | `per_class` | *Infeasible* | — | — | — | — | — | — |
| Max Recall @ P >= 0.80 | `global` | `{'fire': 0.75, 'smoke': 0.75}` | 127 | 23 | 597 | 0.8467 | 0.1754 | 0.2906 |
| Min FP @ R >= 0.80 | `global` | *Infeasible* | — | — | — | — | — | — |
