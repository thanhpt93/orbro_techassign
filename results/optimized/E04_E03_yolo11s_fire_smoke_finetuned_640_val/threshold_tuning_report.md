# Phase 08 (Method 2) — Validation-Only Threshold Tuning (`E04`)

- **Generated (UTC):** `2026-12-09T13:17:11.888580+00:00`
- **Source Model / Experiment:** `E03` (`yolo11s_fire_smoke_finetuned_640`, `YOLO11s`)
- **Split:** Clean `val` (`1488` images, `1551` GT boxes; frozen Test split NOT accessed)
- **Sweep Grid:** `conf` in `[0.10, 0.90]`, step `0.05` (`eval_iou = 0.50`)
- **Primary Objective:** `max_f1` (threshold-independent `mAP50 = 0.8565`, `mAP50-95 = 0.5717`)

## 1. Operating Point Comparison (Clean Validation)

| Variant | Thresholds (`fire` / `smoke`) | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E03` Default (`conf=0.25`) | `0.25` / `0.25` | 1305 | 246 | 246 | 0.8414 | 0.8414 | 0.8414 | 0.8565 | 0.5717 |
| `E04_global` (Best Global) | `0.40` / `0.40` | 1268 | 175 | 283 | 0.8787 | 0.8175 | **0.8470** | 0.8565 | 0.5717 |
| `E04_per_class` (Best Per-Class) | `0.40` / `0.35` | 1276 | 180 | 275 | 0.8764 | 0.8227 | **0.8487** | 0.8565 | 0.5717 |

## 2. Selected Frozen Operating Point

- **Selected Mode:** `per_class`
- **Selected Thresholds:** `{'fire': 0.4, 'smoke': 0.35}`
- **Measured Validation Gain vs Default (`conf=0.25`):** `F1: 0.8414 -> 0.8487` (`+0.0073`), `FP: 246 -> 180` (`-66`), `P: 0.8414 -> 0.8764`, `R: 0.8414 -> 0.8227`.

## 3. Constrained Deployment Operating Points (Reference)

| Constraint | Mode | Thresholds | TP | FP | FN | P | R | F1 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Max Recall @ P >= 0.80 | `per_class` | `{'fire': 0.15, 'smoke': 0.2}` | 1327 | 318 | 224 | 0.8067 | 0.8556 | 0.8304 |
| Min FP @ R >= 0.80 | `per_class` | `{'fire': 0.4, 'smoke': 0.55}` | 1242 | 145 | 309 | 0.8955 | 0.8008 | 0.8455 |
| Max Recall @ P >= 0.80 | `global` | `{'fire': 0.2, 'smoke': 0.2}` | 1321 | 279 | 230 | 0.8256 | 0.8517 | 0.8385 |
| Min FP @ R >= 0.80 | `global` | `{'fire': 0.45, 'smoke': 0.45}` | 1249 | 162 | 302 | 0.8852 | 0.8053 | 0.8433 |
