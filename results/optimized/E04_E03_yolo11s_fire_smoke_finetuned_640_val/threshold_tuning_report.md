# Phase 08 (Method 2) — Validation-Only Threshold Tuning (`E04`)

- **Generated (UTC):** `2026-12-08T16:10:43.104916+00:00`
- **Source Model / Experiment:** `E03` (`yolo11s_fire_smoke_finetuned_640`, `YOLO11s`)
- **Split:** Clean `val` (`681` images, `724` GT boxes; frozen Test split NOT accessed)
- **Sweep Grid:** `conf` in `[0.10, 0.90]`, step `0.05` (`eval_iou = 0.50`)
- **Primary Objective:** `max_f1` (threshold-independent `mAP50 = 0.8366`, `mAP50-95 = 0.5752`)

## 1. Operating Point Comparison (Clean Validation)

| Variant | Thresholds (`fire` / `smoke`) | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E03` Default (`conf=0.25`) | `0.25` / `0.25` | 618 | 136 | 106 | 0.8196 | 0.8536 | 0.8363 | 0.8366 | 0.5752 |
| `E04_global` (Best Global) | `0.40` / `0.40` | 598 | 91 | 126 | 0.8679 | 0.8260 | **0.8464** | 0.8366 | 0.5752 |
| `E04_per_class` (Best Per-Class) | `0.40` / `0.35` | 603 | 95 | 121 | 0.8639 | 0.8329 | **0.8481** | 0.8366 | 0.5752 |

## 2. Selected Frozen Operating Point

- **Selected Mode:** `per_class`
- **Selected Thresholds:** `{'fire': 0.4, 'smoke': 0.35}`
- **Measured Validation Gain vs Default (`conf=0.25`):** `F1: 0.8363 -> 0.8481` (`+0.0118`), `FP: 136 -> 95` (`-41`), `P: 0.8196 -> 0.8639`, `R: 0.8536 -> 0.8329`.

## 3. Constrained Deployment Operating Points (Reference)

| Constraint | Mode | Thresholds | TP | FP | FN | P | R | F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Max Recall @ P >= 0.80 | `per_class` | `{'fire': 0.25, 'smoke': 0.2}` | 624 | 152 | 100 | 0.8041 | 0.8619 | 0.8320 |
| Min FP @ R >= 0.80 | `per_class` | `{'fire': 0.4, 'smoke': 0.55}` | 583 | 73 | 141 | 0.8887 | 0.8052 | 0.8449 |
| Max Recall @ P >= 0.80 | `global` | `{'fire': 0.25, 'smoke': 0.25}` | 618 | 136 | 106 | 0.8196 | 0.8536 | 0.8363 |
| Min FP @ R >= 0.80 | `global` | `{'fire': 0.45, 'smoke': 0.45}` | 587 | 86 | 137 | 0.8722 | 0.8108 | 0.8404 |
