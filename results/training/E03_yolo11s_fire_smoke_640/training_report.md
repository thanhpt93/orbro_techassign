# Phase 08 — Fine-Tuning Report (`E03` YOLO11s)

- **Generated (UTC):** `2026-12-09T13:16:52.281899+00:00`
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
| `E02` | `yolo11s_fire_smoke` (YOLO11s, zero-shot) | 869 | 1133 | 682 | 0.4341 | 0.5603 | 0.4892 | 0.4319 | 0.1965 |
| `E03` | `yolo11s_fire_smoke_finetuned_640` (YOLO11s, fine-tuned) | **1305** | **246** | **246** | **0.8414** | **0.8414** | **0.8414** | **0.8565** | **0.5717** |

### Per-Class Clean Validation Metrics (`E03`)

| Class | GT | TP | FP | FN | P | R | F1 | AP50 | AP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fire` | 642 | 510 | 116 | 132 | 0.8147 | 0.7944 | 0.8044 | 0.8225 | 0.5227 |
| `smoke` | 909 | 795 | 130 | 114 | 0.8595 | 0.8746 | 0.8670 | 0.8905 | 0.6207 |
