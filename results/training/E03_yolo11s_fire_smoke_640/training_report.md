# Phase 08 — Fine-Tuning Report (`E03` YOLO11s)

- **Generated (UTC):** `2026-12-08T16:06:30.509721+00:00`
- **Mode:** `full_training` (resumed: `True`)
- **Base Checkpoint:** `yolo11s_fire_smoke` (`firedetect-11s.pt`)
- **Finetuned Checkpoint:** `C:\project\orbro_techassign\models\finetuned\E03_yolo11s_fire_smoke_finetuned_640_best.pt` (SHA-256: `0c2c689ecce34f4c...`)
- **Device:** `cuda:0` (`NVIDIA GeForce RTX 3060`)
- **Duration:** `3966.8 s` (`66.11 min`) over `30` epochs (requested `30`)
- **Hyperparameters:** `imgsz=640`, `batch=16` (requested `16`), `patience=10`, `optimizer=auto`, `amp=True`, `seed=42`, `workers=2`

## 1. Hardware Telemetry During Training

| Metric | Measured Value |
|---|---:|
| PyTorch Peak VRAM Allocated / Reserved (MB) | 3828.5 / 4360.0 |
| NVML VRAM Max (MB) | 5679.22 |
| GPU Util Mean / Max (%) | 85.27 / 100.0 |
| GPU Temp Max (°C) | 69.0 |
| GPU Power Max (W) | 138.73 |
| CPU Util Mean (%) | 36.18 |
| Process RSS Max (MB) | 3716.11 |

## 2. Clean Validation Evaluation (Exact Phase 05 Protocol, `conf=0.25`, `eval_iou=0.50`)

| Exp | Model | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02` | `yolo11s_fire_smoke` (YOLO11s, zero-shot) | 433 | 525 | 291 | 0.4520 | 0.5981 | 0.5149 | 0.4476 | 0.2253 |
| `E03` | `yolo11s_fire_smoke_finetuned_640` (YOLO11s, fine-tuned) | **618** | **136** | **106** | **0.8196** | **0.8536** | **0.8363** | **0.8366** | **0.5752** |

### Per-Class Clean Validation Metrics (`E03`)

| Class | GT | TP | FP | FN | P | R | F1 | AP50 | AP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fire` | 213 | 155 | 52 | 58 | 0.7488 | 0.7277 | 0.7381 | 0.7594 | 0.5032 |
| `smoke` | 511 | 463 | 84 | 48 | 0.8464 | 0.9061 | 0.8752 | 0.9139 | 0.6473 |
