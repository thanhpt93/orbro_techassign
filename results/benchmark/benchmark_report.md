# Phase 06 — Hardware Performance Benchmark

- **Captured (UTC):** `2026-12-08T06:46:08.488263+00:00`
- **Protocol:** `batch_size = 1`, `imgsz = 640`, `conf = 0.25`, `nms_iou = 0.70`, `exclude_visualization = True`, CUDA synchronized per iteration.
- **Scopes:** `Model-Only` measures in-memory `np.ndarray` preprocess + network forward + NMS; `End-to-End` adds real 1080p JPEG disk decode (`cv2.imread`) without visualization drawing.

## 1. Latency & Throughput Summary

| Exp | Model | Device | Warmup | Repeats x Frames | Model Mean (ms) | Model p50 (ms) | Model p95 (ms) | Model p99 (ms) | Model FPS | E2E Mean (ms) | E2E FPS | Decode (ms) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | `cuda:0` | 50 | 3x100 | 9.60 | 9.12 | 13.40 | 19.60 | **104.13** | 17.55 | 56.98 | 7.72 |
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | `cpu` | 10 | 3x30 | 30.60 | 30.12 | 35.08 | 36.63 | **32.68** | 40.82 | 24.50 | 8.57 |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | `cuda:0` | 50 | 3x100 | 16.17 | 16.11 | 18.31 | 19.50 | **61.83** | 24.38 | 41.03 | 7.68 |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | `cpu` | 10 | 3x30 | 72.76 | 70.33 | 92.25 | 105.40 | **13.74** | 82.96 | 12.05 | 8.56 |

## 2. Resource & NVML Telemetry

| Exp | Device | PyTorch Peak Alloc / Reserved (MB) | NVML VRAM Max (MB) | GPU Util Mean / Max (%) | GPU Temp Max (°C) | GPU Power Max (W) | CPU Util Mean (%) | Process RSS Max (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `E01` (YOLOv8n) | `cuda:0` | 29.57 / 40.0 | 1154.89 | 53.65 / 63.0 | 54.0 | 63.27 | 33.12 | 1834.29 |
| `E01` (YOLOv8n) | `cpu` | N/A | N/A | N/A | N/A | N/A | 74.46 | 1475.55 |
| `E02` (YOLO11s) | `cuda:0` | 105.09 / 130.0 | 1251.27 | 82.0 / 83.0 | 60.0 | 79.22 | 19.77 | 1872.89 |
| `E02` (YOLO11s) | `cpu` | N/A | N/A | N/A | N/A | N/A | 79.45 | 1589.83 |
