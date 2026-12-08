# Phase 04 & 05 — Pretrained Model Selection (Validation Only)

- **Generated (UTC):** `2026-12-08T14:22:48.198356+00:00`
- **Selection Split:** Clean Validation (`data/processed/fire_smoke/val`, strictly scene-disjoint `681` images; frozen Test split NOT accessed).
- **Evaluation Protocol:** `640x640`, `batch=1`, `conf=0.25`, `eval_iou=0.50`, `nms_iou=0.70`, `seed=42`, class-aware one-to-one matching, COCO 101-point ranked AP. Only verified 2-class (`fire` + `smoke`) checkpoints are included.

## 1. Verified 2-Class Candidate Checkpoint Provenance

| Model ID | Architecture | Checkpoint | Revision (short) | Size (MB) | Params | Raw Names -> Canonical | License |
|---|---|---|---|---:|---:|---|---|
| `yolov8n_fire_smoke` | YOLOv8n | `best.pt` | `13017fe8af` | 5.941 | 3011238 | `{'0': 'smoke', '1': 'fire'}` -> `{'0': 1, '1': 0}` | agpl-3.0 |
| `yolo11s_fire_smoke` | YOLO11s | `firedetect-11s.pt` | `090608b499` | 18.332 | 9428566 | `{'0': 'Fire', '1': 'Smoke'}` -> `{'0': 0, '1': 1}` | Not specified in model card |

## 2. Validation Comparison Summary (E01 vs E02)

| Exp | Model | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | 418 | 467 | 306 | 0.4723 | 0.5773 | 0.5196 | 0.4143 | **0.2141** |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | 433 | 525 | 291 | 0.4520 | 0.5981 | 0.5149 | 0.4476 | **0.2253** |

## 3. Selected Baseline Model

- **Selected Model:** `yolo11s_fire_smoke` (`YOLO11s`, experiment `E02`)
- **Selection Criterion:** Full 2-class (`fire` + `smoke`) compatibility enforced; ranked by highest Validation `mAP50-95` (tie-breakers: `mAP50`, `F1`, `R`).
- **Measured Validation Metrics:** `TP = 433`, `FP = 525`, `FN = 291`, `P = 0.4520`, `R = 0.5981`, `F1 = 0.5149`, `mAP50 = 0.4476`, `mAP50-95 = 0.2253`.
