# Phase 06 — Hardware Performance Benchmark

- **Captured (UTC):** `2026-12-08T14:24:06.389090+00:00`
- **Protocol:** `batch_size = 1`, `imgsz = 640`, `conf = 0.25`, `nms_iou = 0.70`, `exclude_visualization = True`, CUDA synchronized per iteration.
- **Scopes:** `Model-Only` measures in-memory `np.ndarray` preprocess + network forward + NMS; `End-to-End` adds real 1080p JPEG disk decode (`cv2.imread`) without visualization drawing.

## 1. Latency & Throughput Summary

| Exp | Model | Device | Warmup | Repeats x Frames | Model Mean (ms) | Model p50 (ms) | Model p95 (ms) | Model p99 (ms) | Model FPS | E2E Mean (ms) | E2E FPS | Decode (ms) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | `cuda:0` | 50 | 3x100 | 14.48 | 13.59 | 19.95 | 23.98 | **69.08** | 23.51 | 42.53 | 7.87 |
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | `cpu` | 10 | 3x30 | 43.47 | 43.30 | 45.74 | 48.76 | **23.00** | 54.16 | 18.46 | 9.34 |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | `cuda:0` | 50 | 3x100 | 17.33 | 16.72 | 21.23 | 24.88 | **57.70** | 25.67 | 38.95 | 7.79 |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | `cpu` | 10 | 3x30 | 103.58 | 103.52 | 107.84 | 109.51 | **9.65** | 118.12 | 8.47 | 9.38 |

## 2. Resource & NVML Telemetry

| Exp | Device | PyTorch Peak Alloc / Reserved (MB) | NVML VRAM Max (MB) | GPU Util Mean / Max (%) | GPU Temp Max (°C) | GPU Power Max (W) | CPU Util Mean (%) | Process RSS Max (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `E01` (YOLOv8n) | `cuda:0` | 29.57 / 40.0 | 1392.05 | 28.95 / 35.0 | 55.0 | 50.96 | 24.35 | 1976.16 |
| `E01` (YOLOv8n) | `cpu` | N/A | N/A | N/A | N/A | N/A | 70.39 | 1491.73 |
| `E02` (YOLO11s) | `cuda:0` | 105.09 / 130.0 | 1492.05 | 36.68 / 40.0 | 56.0 | 59.5 | 19.41 | 1867.36 |
| `E02` (YOLO11s) | `cpu` | N/A | N/A | N/A | N/A | N/A | 73.6 | 1592.91 |
