# Task A1 Technical Report — Fire & Smoke Detection in Video

**Project:** `ORBRO-Fire-Smoke-Detection-A1`  
**Assessment Task:** ORBRO Vina AI Engineer Technical Assessment (Task A1)  
**Report Status:** **Fully Completed (Phases 01–09 & Final One-Time Frozen Test Verification)** on `NVIDIA GeForce RTX 3060 (12 GB)`: leakage-free clean Validation split (`1,488` images), independent one-time verification on **Frozen Test (`1,463` images)**, and evaluation on **7 real-world videos (`Video_AI/a1_fire`, `9,239` frames)** with causal temporal smoothing (`E05`).  
**Last Updated:** `2026-12-09` (The `1,463`-image Frozen Test split was unlocked exactly once at the end with thresholds locked from Validation; zero test-set tuning was performed.)

---

## 1. Objective

Measure, analyze, and improve the performance of a fire and smoke detection system for real-world surveillance video under strict reproducibility guarantees, zero data leakage, and measured local hardware constraints. Practical core objectives include early detection of small-scale fires/flames, false-alarm suppression across continuous video streams, and transparent Before/After quantitative trade-off reporting grounded exclusively in real execution outputs.

---

## 2. Dataset Overview & Access

### 2.1 Dataset Introduction

This is a **self-collected and manually annotated fire and smoke surveillance dataset** built for **personal research and development**, specifically designed to benchmark, diagnose failure modes, and improve fire and smoke detection models on real-world surveillance video. The published Google Drive package contains **`11,979` verified and labeled JPEG frames** (**`9,028` Train**, **`1,488` Val**, and **`1,463` Test**) with **`12,411` bounding boxes** captured across diverse indoor and outdoor camera scenes, annotated in standard 2-class YOLO format (`0: fire`, `1: smoke`).

### 2.2 Dataset Download Link & Processed Directory Structure

- **Google Drive Download Link (Pre-split `train` / `val` / `test`):** [Google Drive — Processed `fire_smoke` Dataset](https://drive.google.com/drive/u/0/folders/15QZNhozZ9G7zw8_CYWXShTeyDvOMzE3z) (`https://drive.google.com/drive/u/0/folders/15QZNhozZ9G7zw8_CYWXShTeyDvOMzE3z`)

```text
fire_smoke/
├── data.yaml          # YOLO configuration (nc: 2 -> 0: fire, 1: smoke)
├── train/             # 9,028 images + 9,028 labels (~3.27 GiB / 3.52 GB, 75.37%)
│   ├── images/
│   └── labels/
├── val/               # 1,488 images + 1,488 labels (~0.48 GiB / 0.52 GB, 12.42%)
│   ├── images/
│   └── labels/
└── test/              # 1,463 images + 1,463 labels (~0.54 GiB / 0.58 GB, 12.21%)
    ├── images/
    └── labels/
```

- **Total Processed Size:** `11,979` verified image–label pairs (`~4.30 GiB` / `4.61 GB`).

### 2.3 Dataset Characteristics & Leakage Prevention

- **Class Distribution & Label Density:** The `12,411` boxes are well balanced between `fire` (`6,270` — `50.52%`) and `smoke` (`6,141` — `49.48%`), averaging `1.03` boxes/image (`max = 7`). Distribution across the 3 clean splits: `train` (`4,846` fire / `4,503` smoke), `val` (`642` / `909`), `test` (`782` / `729`).
- **Resolution & Scale Asymmetry:** Predominantly Full HD `1920×1080` (`87.1%` — `10,462` images), with the remainder at `2688×1520` (`6.7%`) and `1280×720` (`6.1%`). There is strong scale asymmetry between the two classes: **`fire` is compact** (median `1.32%` of frame area; `41.2%` of `fire` boxes cover `< 1%` of the frame, including `281` micro-boxes `< 32×32 px`), whereas **`smoke` is expansive** (median `40.0%` of frame area, `p95 = 92.7%`).
- **Negative Samples & Data Cleaning:** The dataset contains **`0%` negative samples** (`0` clean background frames without fire/smoke) and `0` corrupted images; `28` raw images missing label files were excluded (`12,007 -> 11,979` valid pairs).
- **Frame-Sequence Leakage Prevention:** Because images originate from CCTV video sequences, auditing the raw split uncovered `5,390` near-duplicate pairs (`dHash <= 3`) crossing the original `Train` and `Val` splits. All samples were atomically clustered by video/camera group + `SHA-256` + `dHash <= 3` into `3,735` independent clusters (`2,815` Train / `465` Val / `455` Test), confirming **`0` leakage** across all split pairs and locking the Frozen Test split (`1,463` images).

---

## 3. Model Selection

Candidate pretrained fire/smoke detection models were automatically inspected via Hugging Face Hub (`scripts/download_models.py`), strictly filtered to retain only **verified 2-class object detection checkpoints (`fire` + `smoke`)**, normalized to the project's canonical class mapping `{0: fire, 1: smoke}`, and independently evaluated on the **balanced clean Validation split (`1,488` images, `1,551` GT boxes)** via `scripts/run_baseline.py --split val` on `NVIDIA GeForce RTX 3060 (12 GB)`. **The Frozen Test split (`1,463` images) was NOT accessed.** Full provenance metadata and comparison outputs are saved in `results/baseline/model_metadata.json`, `results/baseline/model_comparison.csv`, and `results/baseline/model_selection.md`.

### 3.1 Two Selected Candidate Models

We selected **2 pretrained 2-class (`fire` + `smoke`) object detection models** representing two lightweight YOLO generations (**YOLOv8** and **YOLO11**) for a fair comparison on the Validation split:

| Exp | Model ID | Architecture | Hugging Face Repo | Checkpoint | Revision (short) | Size (MB) | Params | Raw Labels -> Canonical | License |
|---|---|---|---|---|---|---:|---:|---|---|
| `E01` | `yolov8n_fire_smoke` | YOLOv8n | `rabahdev/fire-smoke-yolov8n` | `best.pt` | `13017fe8af` | 5.941 | 3,011,238 | `{0: smoke, 1: fire}` -> `{0: 1, 1: 0}` | `agpl-3.0` |
| `E02` | `yolo11s_fire_smoke` | YOLO11s | `leeyunjai/yolo11-firedetect` | `firedetect-11s.pt` | `090608b499` | 18.332 | 9,428,566 | `{0: Fire, 1: Smoke}` -> `{0: 0, 1: 1}` | Not stated in model card |

### 3.2 Accuracy & Latency Comparison on Clean Validation (`1,488` Images, `1,551` GT Boxes, `RTX 3060 cuda:0`, `640x640`, `batch=1`, `conf=0.25`, `eval_iou=0.50`, `nms_iou=0.70`)

| Exp | Model | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 | Model (ms / FPS) | E2E (ms / FPS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | 686 | **971** | 865 | 0.4140 | 0.4423 | 0.4277 | 0.3181 | 0.1580 | **14.48 ms / 69.08** | **23.51 ms / 42.53** |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | **869** | 1,133 | **682** | **0.4341** | **0.5603** | **0.4892** | **0.4319** | **0.1965** | 17.33 ms / 57.70 | 25.67 ms / 38.95 |

### 3.3 Selected Baseline Model

- **Selected Baseline Model:** **`yolo11s_fire_smoke` (`YOLO11s`, `E02`, `leeyunjai/yolo11-firedetect/firedetect-11s.pt`)**.
- **Selection Rationale (Validation-only):**
  1. **Dominance across every primary accuracy metric:** On the expanded `1,488`-image Validation split, `E02` outperformed `E01` on **every** threshold-independent and operating-point metric (`mAP50 = 0.4319` vs `0.3181`, `mAP50-95 = 0.1965` vs `0.1580`, `F1 = 0.4892` vs `0.4277`, `P = 0.4341` vs `0.4140`, `R = 0.5603` vs `0.4423`), driven primarily by much stronger zero-shot generalization on `fire` (`fire AP50 = 0.4158` vs `0.1463`).
  2. **Lightweight deployment footprint & substantial hardware headroom:** With `9.43M` parameters (`18.33 MB`), `YOLO11s` consumes only `130.0 MB` of PyTorch reserved VRAM (`1.06%` of the `RTX 3060`'s `12 GB` VRAM) and sustains `57.70 FPS` model-only (`38.95 FPS` end-to-end) at an average GPU utilization of `36.68%` (`59.5 W`).

---

## 4. Evaluation Methodology

| Category | Configuration & Core Protocol |
|---|---|
| **Object-Level (Images)** | `640x640`, `batch=1`, `conf=0.25` (default), `eval_iou=0.50`, `nms_iou=0.70`, `seed=42`; raw predictions stored at `conf=0.001` to compute standard 101-point COCO `mAP50` and `mAP50-95` (1-to-1 per-class GT matching). All 8 metrics reported: **`TP`, `FP`, `FN`, `P`, `R`, `F1`, `mAP50`, `mAP50-95`**. |
| **Hardware Benchmark** | `640x640`, `batch=1`, `conf=0.25`, visualization disabled; synchronized with `torch.cuda.synchronize()`, warmup excluded (`50` GPU / `10` CPU), measured over `3` runs (`3×100` GPU, `3×30` CPU). Separates `Model-Only` and `End-to-End` (including 1080p JPEG decode); logs VRAM/GPU/CPU via `pynvml` & `psutil`. |
| **Dataset Governance** | Model selection, failure analysis, fine-tuning (`E03`), and threshold tuning (`E04`, `0.10–0.90`, step `0.05`) use **Train/Val only**. The **Frozen Test (`1,463` images)** stays strictly locked and is unlocked exactly once via `--confirm-frozen-test`. |
| **Event-Level (Video)** | Evaluated on 7 real-world videos (`Video_AI/a1_fire`, `9,239` frames) against visually verified segment GT (`data/ground_truth/video_events.csv`, `11` events); applies **strictly causal** temporal smoothing (`consecutive_3`, `2-of-3`, `3-of-5`, `5-of-10`, lower hysteresis `0.20`, `5.0s` cooldown, per-video state reset) and reports `Frame P/R/F1`, `Spurious FP`, `Onset Delay`, and `Video FPS/VRAM` separately. |

---

## 5. Hardware & Software Environment

Measured directly via `scripts/check_environment.py` (`results/environment/environment.json`, captured at `2026-12-08T13:37:35Z`):

| Component | Measured Value (Verified RTX 3060 Workstation) |
|---|---|
| Operating System | Windows 11 (`Windows-11-10.0.26100-SP0`, AMD64) |
| CPU | Intel(R) Core(TM) i5-10400F CPU @ 2.90GHz (6 physical cores / 12 threads) |
| System RAM | `15.93 GB` (`17,100,914,688` bytes) |
| GPU | `NVIDIA GeForce RTX 3060` (**`12.0 GB` / `12,288 MiB` VRAM**, WDDM) |
| NVIDIA Driver / CUDA Driver | `610.88` / `13.3` (NVML backend: `pynvml`) |
| Python Environment | `Python 3.14.5` (`.venv`), `PyTorch 2.14.1+cu126`, `Torchvision 0.29.1+cu126`, `CUDA Runtime 12.6`, `cuDNN 91002` (`cuda_available = True`) |
| CV Libraries & Tooling | `Ultralytics 8.4.117`, `huggingface-hub 2.6.0`, `OpenCV 5.0.0`, `NumPy 2.5.4`, `Pandas 3.1.2`, `Matplotlib 3.11.2`, `Seaborn 0.13.2`, `Pillow 13.0.0`, `psutil 7.2.2`, `nvidia-ml-py 13.615.71`, `pytest 9.2.0` |

---

## 6. Baseline Results (`E02` — Selected `YOLO11s`)

### 6.1 Baseline Accuracy on Clean Validation (`1,488` Images, `1,551` GT Boxes, `conf = 0.25`)

| Scope (`GT`) | TP | FP | FN | P | R | F1 | AP50 / mAP50 | AP50-95 / mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall (`1,551`)** | **869** | **1,133** | **682** | **0.4341** | **0.5603** | **0.4892** | **0.4319** | **0.1965** |
| — `fire` (`642`) | 354 | 458 | 288 | 0.4360 | 0.5514 | 0.4869 | 0.4158 | 0.1751 |
| — `smoke` (`909`) | 515 | 675 | 394 | 0.4328 | 0.5666 | 0.4907 | 0.4480 | 0.2179 |

**Key Diagnostic Findings:**
1. **Substantial domain gap with local CCTV cameras:** Zero-shot `E02` reaches only `mAP50 = 0.4319` and `mAP50-95 = 0.1965` (especially `fire AP50-95 = 0.1751`), indicating major headroom for domain fine-tuning on the `9,028`-image Train split (`E03`).
2. **High false alarms and missed detections at default threshold (`conf = 0.25`):** Total `FP = 1,133` (`P = 0.4341`) and `FN = 682` (`R = 0.5603`, `F1 = 0.4892`), directly motivating structured failure analysis (Section 7), domain fine-tuning `E03`, and per-class threshold tuning `E04` (Sections 8–9).

### 6.2 Hardware Performance Benchmark (`E02` — `RTX 3060 12 GB` vs `i5-10400F CPU`)

> **Measurement Source:** `scripts/run_benchmark.py` (`2026-12-08T14:24:06Z`, `batch=1`, `640x640`, `exclude_visualization=True`), stored in `results/benchmark/`.

#### Latency & Throughput

| Device | Warmup | Runs x Frames | Model Mean (ms) | Model p50 (ms) | Model p95 (ms) | Model p99 (ms) | Model FPS | E2E Mean (ms) | E2E FPS | Image Decode (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cuda:0` (`RTX 3060`) | 50 | 3x100 | 17.33 | 16.72 | 21.23 | 24.88 | **57.70** | 25.67 | **38.95** | 7.79 |
| `cpu` (`i5-10400F`) | 10 | 3x30 | 103.58 | 103.52 | 107.84 | 109.51 | **9.65** | 118.12 | **8.47** | 9.38 |

#### Resource Utilization & NVML Telemetry

| Device | PyTorch Peak Alloc / Reserved (MB) | NVML VRAM Max (MB) | GPU Util Mean / Max (%) | GPU Temp Max (°C) | GPU Power Max (W) | CPU Util Mean (%) | Process RSS Max (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cuda:0` (`RTX 3060`) | 105.09 / 130.0 | 1,492.05 | 36.68 / 40.0 | 56.0 | 59.50 | 19.41 | 1,867.36 |
| `cpu` (`i5-10400F`) | N/A | N/A | N/A | N/A | N/A | 73.60 | 1,592.91 |

**Key Deployment Observations:**
1. **Real-time throughput with wide resource margin:** On `RTX 3060`, `E02` reaches **`57.70 FPS`** model-only (`p95 = 21.23 ms`) and **`38.95 FPS`** end-to-end — comfortably above the 25–30 FPS CCTV target — while consuming just `130.0 MB` of PyTorch reserved VRAM (`1.06%` of `12 GB`) at peak `56.0°C` / `59.50 W`.
2. **`5.98×` GPU speedup & CPU dispatch bottleneck:** GPU inference is `5.98×` faster than CPU (`57.70` vs `9.65 FPS`); CPU-only execution cannot meet real-time requirements (`8.47 FPS` E2E). Average GPU utilization of only `36.68%` (`40.0%` peak) confirms `batch = 1` is partially bound by CPU dispatch, leaving `~60%+` GPU compute and `>10.5 GB` VRAM available for batched multi-stream inference or higher input resolution (`960px`).
3. **Image decode share:** 1080p JPEG disk read and decode consumes `7.79 ms/frame` (**`30.3%`** of GPU E2E latency), indicating that hardware RTSP/NVDEC decoding should be used when scaling to multiple camera streams.

#### Analytical Reference Projection on Standard Target Hardware (`Intel Core i9 12th-Gen + RTX 3080 Ti`)

*(Analytical projection based on published hardware specs and bottlenecks measured on `RTX 3060`, **not a direct measurement**):*
- **Hardware Basis:** `RTX 3080 Ti` (`10,240` CUDA cores, `34.1` TFLOPS FP32, `912 GB/s` memory bandwidth) offers roughly **`~2.5×–2.7×`** the compute/bandwidth of `RTX 3060` (`3,584` cores, `12.7` TFLOPS, `360 GB/s`); a `12th-Gen i9` CPU (e.g., `i9-12900K`) provides roughly **`~1.5×–1.7×`** single-core throughput over `i5-10400F`.
- **Expected for `YOLO11s` (`640×640`, `batch=1`, PyTorch FP32):** Because `batch=1` on `RTX 3060` utilizes only `36.68%` of GPU (partially bound by CPU dispatch and image decode), scaling is sub-linear rather than `2.7×`, projecting to **`~90–125 FPS` model-only (`~8–11 ms/frame`)** and **`~60–75 FPS` E2E (`~13–17 ms/frame`, with JPEG decode dropping to `~4.5–5.5 ms`)**.
- **Multi-Stream Batched Mode (`batch >= 8`, TensorRT FP16 + NVDEC):** Once CPU bottlenecks are removed, `RTX 3080 Ti` can capture near its full **`~2.2×–2.6×`** aggregate throughput advantage over `RTX 3060` for concurrent 1080p CCTV streams.

- **Baseline on Frozen Test (`1,463` images):** *Locked during baseline phase; evaluated once in Section 9.5 after optimization & Phase 09.*

---

## 7. Baseline Failure Analysis (`E02` — `YOLO11s`, Clean Val `1,488` Images)

> **Analysis Source:** Executed on Validation predictions of baseline `E02` (`1,488` images, `1,551` GT boxes, `conf >= 0.25`, `eval_iou = 0.50`, saved in `results/failure_cases/E02_yolo11s_fire_smoke_val/`).

Total error counts match Section 6.1 exactly: **`FP = 1,133`** (`675` `smoke`, `458` `fire`) and **`FN = 682`** (`394` `smoke`, `288` `fire`), with `50` FP crops, `50` FN crops, and summary grids exported (`fp_top_grid.png`, `fn_top_grid.png`, `failure_breakdown.png`).

### 7.1 Quantitative FP/FN Root-Cause Breakdown & Confidence Distribution (`E02`)

| False Positive Cause (`n = 1,133`) | Count | Share | False Negative Cause (`n = 682`) | Count | Share |
|---|---:|---:|---|---:|---:|
| `incorrect_bbox_localization` (box shift) | **533** | **47.0%** | `incorrect_bbox_localization` (box shift) | **323** | **47.4%** |
| `background_clutter` (complex background) | 253 | 22.3% | `missed_detection_other` (other misses) | 159 | 23.3% |
| `artificial_lighting` (artificial lights) | 171 | 15.1% | `below_conf_threshold_near_miss` (sub-threshold) | **120** | **17.6%** |
| `low_contrast` (low contrast) | 115 | 10.2% | `small_or_distant_smoke` (small/distant smoke) | 37 | 5.4% |
| `small_fire_region` (small fire region) | 43 | 3.8% | `small_fire_region` (small fire region) | 18 | 2.6% |
| `incorrect_class_prediction` (class swap) | 15 | 1.3% | `low_contrast` (low contrast) | 13 | 1.9% |
| `small_or_distant_smoke` (small/distant smoke) | 3 | 0.3% | `incorrect_class_prediction` (class swap) | 10 | 1.5% |
| — | — | — | `poor_illumination` (poor lighting) | 2 | 0.3% |

**Per-Class & Confidence Error Profile of `E02`:**
- **FP Confidence Distribution (`n = 1,133`):** `0.25–0.40` accounts for **`524` (`46.2%`)**, `0.40–0.60`: `359` (`31.7%`), `0.60–0.80`: `226` (`19.9%`), `0.80–1.00`: `24` (`2.1%`) → nearly half of all FPs cluster just above the default `0.25` threshold.
- **`fire`-Specific Errors (`458` FP / `288` FN):** Beyond localization shift (`220` FP / `146` FN), FPs concentrate heavily in **`artificial_lighting` (`171` FP — `37.3%` of all `fire` FPs)** caused by lamps/glare; `57` FNs (`19.8%`) are near-misses below `0.25`.
- **`smoke`-Specific Errors (`675` FP / `394` FN):** Beyond localization shift (`313` FP / `177` FN), FPs concentrate in **`background_clutter` (`229`)** and **`low_contrast` (`115`)**; FNs concentrate in frame-filling diffuse smoke (`107` `missed_detection_other`), `63` sub-`0.25` near-misses, and `37` `small_or_distant_smoke` cases (with dark CCTV `OTHER` scenes accounting for `27/37`).
- **Cross-class confusion** is minor (`15` FP and `10` FN); by contrast, **bounding-box localization shift drives nearly half of both FP (`47.0%`) and FN (`47.4%`)**.

### 7.2 Root Causes from Direct Visual Inspection (`fp_top_grid.png` & `fn_top_grid.png`)

Inspecting the Top-12 highest-confidence FPs and Top-12 hardest FNs of `E02` revealed 4 root causes:

1. **Annotation extent / box-style mismatch (`~47%` of both FP & FN — 7/12 top FPs):** Confirmed on `6265_FL_GAH_00001` (`fire c=0.89`, `IoU=0.47`), `5971_SM_OLMF_00121` (`c=0.87`), `5322_SM_ENB_00121` (`c=0.86`), `4805_SM_RE_00121` (`c=0.85`), `4615_SM_RE_00241` (`c=0.85`), `3029_SM_VTSP_00121` (`c=0.84`), and `0462_SM_VTSP_00121` (`c=0.83`). Zero-shot `E02` tightly encloses the dense flame/smoke core, whereas dataset GT covers the broader diffuse smoke plume or entire fire footprint (`0.10 <= IoU < 0.50`), causing **a single event to generate both 1 FP and 1 FN simultaneously**.
2. **Unlabeled co-occurring smoke on `_FL_` fire clips (4/12 top FPs):** Confirmed on `4916_FL_VTSP_00241` (`smoke c=0.87`), `3096_FL_VTSP_00001` (`c=0.86`), `3961_FL_VTSP_00241` (`c=0.86`), and `2690_FL_VTSP_00001` (`c=0.86`). Thick dark/gray smoke plumes visibly rise above burning vehicles, yet frames only carry `fire` annotations, penalizing `E02`'s valid `smoke` detections as `background_clutter` FPs.
3. **Static background artifacts & artificial lighting:** Tripod shadows cast onto room walls in `5393_SM_ENB_00001/00121/00241` repeatedly trigger `smoke` FPs (`c = 0.81–0.85`), while bright lamps/glare (`0214_SM_ENB_00001/00121` and night scenes) generate `171` `fire` FPs (`artificial_lighting`).
4. **Full-frame diffuse smoke & small smoke in dark rooms:** All 12/12 top FNs (`0214`–`0217_SM_ENB`, `area = 99.3%–100%`) are uniform hazy smoke blankets covering the entire camera field without distinct edges; additionally, `E02` misses `27` small white smoke plumes in dark indoor rooms (`Inf1_smoke_white_dark_*`).

### 7.3 Improvement Priorities Derived from `E02` Failure Analysis

1. **Priority 1 — Domain Fine-Tuning (`E03`):** Fine-tune `YOLO11s` on the `9,028`-image Train split to directly resolve the #1 bottleneck (`~47%` localization mismatch), suppress `artificial_lighting` FPs, and adapt to local CCTV visual characteristics.
2. **Priority 2 — Validation-Only Per-Class Threshold Tuning (`E04`):** Because `46.2%` of FPs fall in `0.25–0.40` and `fire` vs `smoke` exhibit distinct error profiles, sweep separate per-class thresholds on Validation to trim residual FPs without sharply degrading Recall.
3. **Priority 3 — Causal Temporal Smoothing on Video (`E05`):** Add multi-frame confirmation (`2-of-3`, `3-of-5`, hysteresis, cooldown) in Phase 09 to eliminate transient single-frame false alarm spikes on continuous video streams.

---

## 8. Improvement Methods (`E03`, `E04` & `E05` — Executed on `RTX 3060 12 GB`)

To directly address the root causes identified in Section 7.3 without touching the Frozen Test split (`1,463` images), three complementary improvements were selected and implemented on baseline **`E02` (`YOLO11s`)** rather than data-heavy or deployment-complex alternatives (such as Synthetic Data, two-stage Cascades, or Distillation):

| Method | Resource Cost & Latency Overhead | Implementation Time | Expected & Achieved Impact | Selection Rationale |
|---|---|---|---|---|
| **`E03` — Domain Fine-Tuning** | **Low–Medium:** Local GPU (`4.36 GB` VRAM), `$0` new labeling cost; **`0 ms`** added runtime latency | **~75 min** (`74.69 min` for `30` epochs on RTX 3060) | **Very High on CCTV domain (Val `1,488` images):** `mAP50` `0.4319 -> 0.8565`, `F1` `0.4892 -> 0.8414`, `-78.3%` FP & `-63.9%` FN | Highest-leverage gain on the available `9,028`-image Train split while preserving lightweight `YOLO11s` |
| **`E04` — Per-Class Threshold Tuning** | **Very Low (~0):** No retraining; scalar post-processing filter (**`0 ms`** runtime overhead) | **< 1 min** (`289` `fire × smoke` threshold pairs swept on Val) | **Moderate–Strong (Val `1,488` images):** Cuts extra `-26.8%` FP (`246 -> 180`, `-84.1%` total vs `E02`), raises `F1` to `0.8487`, flexible operating profiles | Direct zero-cost complement after `E03` |
| **`E05` — Causal Temporal Smoothing** | **Very Low (~0):** Sliding-window counter + hysteresis + cooldown on CPU (**`~0 ms`** inference overhead, `0` lookahead) | **< 1 min** evaluated across `9,239` frames (`7` real-world videos) | **Strong for Video Streams (Section 9.6):** Raises `Frame F1` `0.8173 -> 0.8323`, `Any-Hazard F1` `0.8588 -> 0.8708`, cuts `-41.4%` to `-72.4%` spurious FP segments, removes `100%` fire FPs on `phone4` | Suppresses single-frame jitter and alert fragmentation on real videos without altering weights |

### 8.1 Method 1 — Domain Fine-Tuning (`E03`: `YOLO11s`, `640px`, `30` Epochs)

Initialized from pretrained `E02` weights (`firedetect-11s.pt`, `9,428,566` parameters, all `499/499` tensors loaded) and fine-tuned on all **`9,028` clean Train images (`9,349` boxes)** via `src/fire_smoke/train.py` & `scripts/run_training.py`:

| Item | Configuration / Measured Results (`RTX 3060 12 GB`) |
|---|---|
| **Training Config** | `imgsz=640`, `epochs=30`, `batch=16` (`0` OOM), `patience=10`, `amp=True`, `seed=42`, `workers=2` |
| **Optimizer & Schedule** | `AdamW` (`lr=0.001667`, `momentum=0.9`, `weight_decay=0.0005`), cosine decay, `close_mosaic=10` (Epochs 21–30) |
| **Runtime & Convergence** | Completed `30/30` epochs in **`74.69 min`** (`~2.45 min/epoch`); `val/box_loss` (`1.206 -> 1.035`) and `val/cls_loss` (`1.036 -> 0.684`) decreased smoothly with no overfitting (`training_curves.png`) |
| **GPU / RAM Usage** | PyTorch peak VRAM `3,828.5 MB` alloc / `4,360.0 MB` reserved (`35.5%` of `12 GB`); NVML peak `5,679.2 MB`; GPU mean `85.3%` (`67.3°C`, `127.1 W`); CPU mean `36.2%`; peak RAM RSS `3,716.1 MB` |
| **Output Checkpoint** | `models/finetuned/E03_yolo11s_fire_smoke_finetuned_640_best.pt` (`18.27 MB`, `9,428,566` params, classes `{0: 'fire', 1: 'smoke'}`, `SHA-256: 0c2c689e...aab1bf`) |

### 8.2 Method 2 — Validation-Only Per-Class Threshold Tuning (`E04`)

- **Procedure (`src/fire_smoke/threshold_tuning.py`, `scripts/run_optimization.py`):** Swept confidence thresholds from `0.10` to `0.90` in steps of `0.05` (`17` global operating points and `17 × 17 = 289` per-class `fire × smoke` pairs) on all **`1,488` clean Validation images** (`1,551` GT boxes, `eval_iou = 0.50`).
- **Ablation (`E02_thr`):** Threshold tuning directly on baseline `E02` improved `F1` by only **`+0.0097`** (`0.4892 -> 0.4989` at `conf = 0.30`). This confirms **domain fine-tuning (`E03`) is the primary performance driver**, while per-class threshold tuning (`E04`) refines the Precision/Recall trade-off at `0 ms` latency cost.
- **Operating Profiles Derived on `E03` (`E04`, `results/optimized/E04_E03_yolo11s_fire_smoke_finetuned_640_val/`):**

| Operating Profile | Thresholds (`fire` / `smoke`) | TP | FP | FN | P | R | F1 | Application Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`E04` — Balanced (`Max F1`, Primary Lock)** | **`0.40` / `0.35`** | 1,276 | **180** | 275 | 0.8764 | 0.8227 | **0.8487** | Cuts extra `-26.8%` FP over `E03` (`246 -> 180`), beating best global threshold `0.40` (`F1 = 0.8470`) |
| *Early Warning (`Max Recall @ P >= 0.80`)* | `0.15` / `0.20` | **1,327** | 318 | **224** | 0.8067 | **0.8556** | 0.8304 | Prioritizes minimizing missed early fire/smoke detections |
| *Low-Alarm CCTV (`Min FP @ R >= 0.80`)* | `0.40` / `0.55` | 1,242 | **145** | 309 | **0.8955** | 0.8008 | 0.8455 | Cuts **`-87.2%`** FP vs `E02` while maintaining `R >= 0.80` |

---

## 9. Before / After Comparison & Real-World Verification

> **Measurement Standard:** Sections `9.1–9.4` report results on the **leakage-free clean Validation split (`1,488` images, `1,551` GT boxes)** used for model selection and threshold locking; Section `9.5` reports the **one-time independent verification on Frozen Test (`1,463` images, `1,511` GT boxes)** with Val-locked thresholds; Section `9.6` reports **out-of-domain verification on 7 real-world videos (`Video_AI/a1_fire`)**. All runs use consistent settings (`640x640`, `batch=1`, `eval_iou=0.50`, `nms_iou=0.70`, `RTX 3060 cuda:0`).

### 9.1 Overall Progression from Baseline `E02` (`E02` -> `E03` -> `E04`)

| Exp | Method / Operating Point | Thresholds (`fire`/`smoke`) | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02` | `YOLO11s` Baseline *(Section 6)* | `0.25` / `0.25` | 869 | 1,133 | 682 | 0.4341 | 0.5603 | 0.4892 | 0.4319 | 0.1965 |
| `E03` | `YOLO11s` Fine-Tuned (`30` ep, `640px`) | `0.25` / `0.25` | **1,305** | 246 | **246** | 0.8414 | **0.8414** | 0.8414 | **0.8565** | **0.5717** |
| `E04` *(Best)* | `E03` + Per-Class Thresholds | `0.40` / `0.35` | 1,276 | **180** | 275 | **0.8764** | 0.8227 | **0.8487** | **0.8565** | **0.5717** |

**Summary of Core Gains (`E02` Baseline -> `E03` Fine-Tuned -> `E04` Threshold-Tuned):**
- **Detection & Localization Accuracy:** `mAP50` increased by **`+0.4246`** (`0.4319 -> 0.8565`, `+98.3%`, `1.98×`) and `mAP50-95` increased by **`+0.3752`** (`0.1965 -> 0.5717`, **`2.91×`**), confirming comprehensive localization improvement.
- **Precision–Recall Balance (`F1`):** Rose **`+0.3522`** from fine-tuning (`0.4892 -> 0.8414`) and gained an additional **`+0.0073`** from per-class threshold tuning to **`0.8487`** (total **`+0.3595`**).
- **False Alarm Reduction (`FP`):** Dropped **`-78.3%`** in `E03` (`1,133 -> 246`) and **`-84.1%`** overall in `E04` (`1,133 -> 180`), lifting Precision from `0.4341` to **`0.8764`** (`+0.4423`).
- **Missed Detection Reduction (`FN`):** Dropped **`-63.9%`** in `E03` (`682 -> 246`, Recall `0.5603 -> 0.8414`) and **`-59.7%`** at the balanced `E04` operating point (`682 -> 275`, Recall `0.8227`).

### 9.2 Per-Class & Object-Scale Breakdown (`E02` vs `E03` vs `E04`)

| Class (`GT`) | Variant (Threshold) | TP | FP | FN | P | R | F1 | AP50 | AP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fire` (`642`) | `E02` Baseline (`0.25`) | 354 | 458 | 288 | 0.4360 | 0.5514 | 0.4869 | 0.4158 | 0.1751 |
| `fire` (`642`) | `E03` Fine-Tuned (`0.25`) | **510** | 116 | **132** | 0.8147 | **0.7944** | 0.8044 | **0.8225** | **0.5227** |
| `fire` (`642`) | `E04` Per-Class (`0.40`) | 489 | **83** | 153 | **0.8549** | 0.7617 | **0.8056** | **0.8225** | **0.5227** |
| `smoke` (`909`) | `E02` Baseline (`0.25`) | 515 | 675 | 394 | 0.4328 | 0.5666 | 0.4907 | 0.4480 | 0.2179 |
| `smoke` (`909`) | `E03` Fine-Tuned (`0.25`) | **795** | 130 | **114** | 0.8595 | **0.8746** | 0.8670 | **0.8905** | **0.6207** |
| `smoke` (`909`) | `E04` Per-Class (`0.35`) | 787 | **97** | 122 | **0.8903** | 0.8658 | **0.8779** | **0.8905** | **0.6207** |

- **Complete elimination of cross-class swaps:** `fire <-> smoke` confusions dropped from `10` (`E02`: `10` fire boxes misclassified as smoke) to **`0`** in both `E03` and `E04`.
- **Consistent gains across all object scales (`E02 -> E03`, `conf = 0.25`):**

| Size Bucket (`GT`) | `E02` mAP50 | `E03` mAP50 | Delta mAP50 | `E02` F1 | `E03` F1 |
|---|---:|---:|---:|---:|---:|
| `area_ratio.small` (`292`) | 0.2202 | **0.4979** | `+0.2777` | 0.4259 | **0.6441** |
| `area_ratio.medium` (`227`) | 0.2517 | **0.6218** | `+0.3701` | 0.3478 | **0.7305** |
| `area_ratio.large` (`1,032`) | 0.4435 | **0.8943** | `+0.4508` | 0.5074 | **0.8794** |
| `pixel_area.medium` (`97`, `32²–96² px²`) | 0.0718 | **0.3710** | `+0.2992` *(5.2×)* | 0.1801 | **0.3781** |

### 9.3 Root-Cause Error Reduction After Fine-Tuning (`E02 -> E03`, `conf = 0.25`)

Re-running the exact Section 7 failure-analysis pipeline on `E03` (`results/failure_cases/E03_yolo11s_fire_smoke_finetuned_640_val/`) confirms steep reductions across every major `E02` bottleneck:

| Failure Cause | `E02` Baseline | `E03` Fine-Tuned | Change (Delta) |
|---|---:|---:|---:|
| **Total False Positives (`FP`)** | **1,133** | **246** | **-78.3%** |
| — `incorrect_bbox_localization` (box shift) | 533 | **202** | **-62.1%** |
| — `background_clutter` (complex background) | 253 | **31** | **-87.7%** |
| — `artificial_lighting` (artificial lights) | 171 | **6** | **-96.5%** |
| — `low_contrast` (low contrast) | 115 | **2** | **-98.3%** |
| — `small_fire_region` (small fire region) | 43 | **3** | **-93.0%** |
| — `incorrect_class_prediction` (class swap) | 15 | **0** | **-100.0%** |
| — `small_or_distant_smoke` (small/distant smoke) | 3 | **2** | **-33.3%** |
| **Total False Negatives (`FN`)** | **682** | **246** | **-63.9%** |
| — `incorrect_bbox_localization` (box shift) | 323 | **103** | **-68.1%** |
| — `missed_detection_other` (other misses) | 159 | **28** | **-82.4%** |
| — `below_conf_threshold_near_miss` (sub-threshold) | 120 | **44** | **-63.3%** |
| — `small_or_distant_smoke` (small/distant smoke) | 37 | **30** | **-18.9%** |
| — `small_fire_region` (small fire region) | 18 | 36 | `+100.0%` *(remaining bottleneck)* |
| — `low_contrast` (low contrast) | 13 | **4** | **-69.2%** |
| — `incorrect_class_prediction` (class swap) | 10 | **0** | **-100.0%** |
| — `poor_illumination` (poor lighting) | 2 | **1** | **-50.0%** |

> **Key Takeaway:** Dominant `E02` error categories fell sharply: `low_contrast` FP (`-98.3%`), `artificial_lighting` FP (`-96.5%`), `background_clutter` FP (`-87.7%`), `missed_detection_other` FN (`-82.4%`), and `incorrect_bbox_localization` (`-62.1%` FP / `-68.1%` FN). The most notable residual gap after fine-tuning is small-scale fire/smoke (`36` `small_fire_region` FNs as the model became more conservative on tiny bright spots — trading off against cutting `43 -> 3` FPs — alongside `30` `small_or_distant_smoke` FNs).

### 9.4 Deployment Cost Preservation

`E03` retains the exact `YOLO11s` architecture (`9,428,566` parameters, `18.27 MB`), preserving the inference speed and memory footprint measured in Section 6.2 (`57.70 FPS` model-only / `38.95 FPS` E2E / `130.0 MB` PyTorch reserved VRAM on `RTX 3060`). Per-class threshold filtering (`E04`) and temporal smoothing (`E05`) perform only scalar post-processing operations over frame history, adding **`~0 ms`** runtime overhead.

### 9.5 Final One-Time Verification on Frozen Test (`1,463` Images, `1,511` GT Boxes)

After locking all weights (`E03`) and per-class thresholds (`E04`: `fire=0.40, smoke=0.35`) strictly on Validation, the **Frozen Test split (`1,463` images, `782` fire / `729` smoke, `test_manifest_hash: 09ed5983...`)** was unlocked **exactly once** via `scripts/run_frozen_test.py --confirm-frozen-test` (`results/frozen_test/`):

| Exp | Method / Operating Point | Thresholds (`fire`/`smoke`) | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 | `fire` F1 / AP50 | `smoke` F1 / AP50 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02` | `YOLO11s` Baseline | `0.25` / `0.25` | 773 | 1,077 | 738 | 0.4178 | 0.5116 | 0.4600 | 0.4036 | 0.1818 | `0.4844` / `0.4362` | `0.4361` / `0.3709` |
| `E03` | `YOLO11s` Fine-Tuned (`30` ep, `640px`) | `0.25` / `0.25` | **1,244** | 236 | **267** | 0.8405 | **0.8233** | 0.8318 | **0.8489** | **0.5871** | `0.7981` / `0.7897` | `0.8658` / `0.9081` |
| **`E04` *(Locked)*** | `E03` + Val-Locked Thresholds *(zero Test tuning)* | `0.40` / `0.35` | 1,218 | **165** | 293 | **0.8807** | 0.8061 | **0.8417** | **0.8489** | **0.5871** | **`0.8017`** / `0.7897` | **`0.8821`** / `0.9081` |

- **Strong in-domain CCTV generalization (Val -> Frozen Test):** `E03` drifted by just **`-0.0076`** in `mAP50` (`0.8565 -> 0.8489`) and even improved by **`+0.0154`** in `mAP50-95` (`0.5717 -> 0.5871`), achieving **`2.10×`** `mAP50` and **`3.23×`** `mAP50-95` over `E02` (`0.4036` / `0.1818`). The Val-locked `E04` pair (`0.40/0.35`) transferred cleanly to Test: lifting `F1` from `0.8318 -> 0.8417` (`-0.0070` vs Val `0.8487`), cutting an extra **`-30.1%`** FP over `E03` (`236 -> 165`, **`-84.7%`** total vs `E02`), and maintaining **`0`** `fire <-> smoke` class swaps (down from `5` in `E02`).
- **Empirical confirmation of the micro-object resolution limit (`< 32² px²`, `51` boxes present only in Frozen Test):** On `pixel_area.small` (`51` boxes `< 32×32 px`), all three models (`E02`, `E03`, `E04`) yielded **`0/51` TP** at operating thresholds (`E03 mAP50 = 0.0362`), whereas `pixel_area.medium` (`136` boxes, `32²–96² px²`) jumped from `0.1642 -> 0.4668` `mAP50` (**`2.8×`**) and `0.1626 -> 0.5310` `F1` (**`3.3×`**), and `pixel_area.large` (`1,324` boxes) reached `mAP50 = 0.8938` (`E04 F1 = 0.8719`). Resizing `1920×1080` frames down to `640×640` compresses boxes `< 32 px` below `10.7 px`, falling under the P3 feature-map sensitivity limit (stride 8) — empirically confirming that `imgsz = 960` or tiled inference (`SAHI`) is required for micro-scale early sparks.

### 9.6 Real-World 7-Video Evaluation, Segment Detection & Temporal Smoothing (`E05`)

All `7` task-provided evaluation videos in `Video_AI/a1_fire/` (`3` factory CCTV H.264 `1920×1080` @ `24 fps` clips and `4` vertical handheld phone HEVC `1080×1920` @ `30 fps` clips, totaling `9,239` frames / `314.24 s`) were evaluated directly on `RTX 3060 (12 GB)` (`640×640`, `batch=1`, `nms_iou=0.70`) via `scripts/run_video_evaluation.py`. Ground-truth event intervals (`11` fire/smoke events) were visually verified using periodic contact sheets (`results/video_evaluation/contact_sheets*`) and locked in `data/ground_truth/video_events.csv`.

- **Measured Video-Stream Inference Performance (`9,239` frames, `RTX 3060 12 GB`):**
  - `E02` (`YOLO11s` Baseline): **`59.06 FPS`** model-only (`16.93 ms/frame`), **`35.03 FPS`** E2E decode+inference (`28.55 ms/frame`), PyTorch Peak VRAM `106.87 / 162.0 MB`, NVML Max `1,194.97 MB`, GPU Util `37.2%` mean (`46.0%` peak), `57.0°C`, `52.31 W`, CPU `21.22%`, RAM `1,604.51 MB`.
  - `E03` (`YOLO11s` Fine-Tuned): **`60.79 FPS`** model-only (`16.45 ms/frame`), **`36.39 FPS`** E2E (`27.48 ms/frame`), PyTorch Peak VRAM `129.94 / 182.0 MB`, NVML Max `1,482.54 MB`, GPU Util `37.22%` mean (`49.0%` peak), `60.0°C`, `35.44 W`, CPU `20.97%`, RAM `1,643.23 MB`.
  - Both models exceed real-time `24–30 FPS` throughput even on CPU-decoded `1080×1920` HEVC video streams.

- **Causal Temporal Smoothing Comparison (`E05`, `0` lookahead, lower hysteresis `0.20`, `5.0s` cooldown):**

| Configuration (`fire / smoke` thr) | Frame P | Frame R | Frame F1 | Neg FP Frames (`FPR`) | Spurious FP Segs | Total Segs | Onset Delay | Any-Hazard F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02_baseline_single_frame` (`0.25/0.25`) | 0.8844 | 0.7596 | 0.8173 | 875 (`9.06%`) | 145 | 676 | 4.67s | 0.8588 |
| `E05_E02_consecutive_3` | **0.8984** | 0.6982 | 0.7857 | **696 (`7.20%`)** | **40 (`-72.4%`)** | **264 (`-60.9%`)** | 5.43s | 0.8228 |
| `E05_E02_k_of_n_2_of_3` | 0.8908 | 0.7603 | 0.8204 | 822 (`8.51%`) | 71 | 388 | 5.36s | 0.8604 |
| `E05_E02_k_of_n_3_of_5` | 0.8928 | 0.7630 | 0.8228 | 808 (`8.36%`) | 77 | 407 | 5.36s | 0.8617 |
| **`E05_E02_k_of_n_5_of_10` *(Selected)*** | 0.8976 | **0.7759** | **0.8323** | 780 (`8.07%`) | 85 (`-41.4%`) | 466 | 5.43s | **0.8708** |
| `E04_finetuned_single_frame` (`0.40/0.35`) | 0.7166 | 0.0510 | 0.0953 | 178 (`1.84%`) | 7 | 105 | 1.08s | 0.1054 |

- **Per-Video Fire & Smoke Segment Detection (`GT` vs `E05_E02_k_of_n_5_of_10` & `E04` Comparison):**

| Video (Specs) | GT Segments (`video_events.csv`) | `E05` Detected Segments *(total active duration)* | `E04` Comparison & Observed Real-World Errors |
|---|---|---|---|
| `factory1.mp4` (`1080p, 24fps, 8.04s`) | `smoke 2.25–8.04s`, `fire 2.75–8.04s` | `fire 4.29–8.04s` (`3.75s`), `smoke 5.50–8.04s` (`2.54s`) | `0` FPs during clean `0–2.25s`; `E04` detects `fire 4.25–8.04s`, misses dark smoke (`0s`). |
| `factory2.mp4` (`1080p, 24fps, 8.04s`) | `smoke 2.25–8.04s`, `fire 4.25–8.04s` | `smoke 2.96–8.04s` (`5.08s`), `fire 4.42–8.04s` (`3.62s`) | `0` FPs during clean `0–2.25s`; `E04` detects `fire 4.33–8.04s`, `smoke 3.25–4.46s` (`0.83s`). |
| `factory3.mp4` (`1080p, 24fps, 15.04s`) | `smoke 11.00–15.04s`, `fire 11.25–15.04s` | `fire 4.54–15.04s` (`10.50s`), `smoke 11.96–15.04s` (`3.08s`) | **`E05` eliminates all early `0–1.2s` smoke FPs of `E02`**; both `E02` & `E04` misdetect an orange reflective vest (`4.38–11.25s`) as `fire`. |
| `phone1.mp4` (`1080×1920, 30fps, 52.28s`) | `fire 0.00–52.27s` | `fire 0.13–52.27s` (`50.97s` = `97.5%`), `smoke 0.13–3.43s` (`3.20s`) | `E05` tracks nearly the full event; `E04` fires for only `1.23s` due to vertical/outdoor domain shift. |
| `phone2.mp4` (`1080×1920, 30fps, 92.65s`) | `fire 0.00–92.65s`, `smoke 0.00–16.00s` | `fire 0.20–91.98s` (`82.93s`), `smoke 3.17–92.25s` (`2.63s`) | `E05` remains stable on intense flames; `E04` fires for only `0.43s`. |
| `phone3.mp4` (`1080×1920, 30fps, 109.59s`) | `fire 28.00–109.58s` | `fire 0.97–109.58s` (`83.89s`), `smoke 30.91–85.08s` (`1.40s`) | `E02/E05` FPs in `0–28s` come from yellow painted markings on concrete; `E04` fires for only `0.76s`. |
| `phone4.mp4` (`1080×1920, 30fps, 28.61s`) | `smoke 0.00–28.61s` (**no fire**) | **`fire None`**, `smoke 0.17–26.60s` (`6.10s`) | **`E05` eliminates 100% of `E02`'s `8` fire FP bursts (`9.34–13.54s`)**; `E04` yields `0` fire FPs and detects `3.06s` white smoke. |

- **Three Core Engineering Findings from Real-World Video Testing:**
  1. **Causal temporal smoothing `E05` markedly improves stability at `0 ms` overhead:** `E05_E02_k_of_n_5_of_10` simultaneously raises `Frame P` (`0.8844 -> 0.8976`), `Frame R` (`0.7596 -> 0.7759`), `Frame F1` (`0.8173 -> 0.8323`), and `Any-Hazard F1` (`0.8588 -> 0.8708`), cuts spurious FP segments by **`-41.4%`** (`145 -> 85`), and removes **100%** of fire FPs on `phone4.mp4` and early smoke FPs on `factory3.mp4`. Under stricter alarm-suppression policies, `E05_E02_consecutive_3` cuts spurious FP segments by **`-72.4%`** (`145 -> 40`) and total alert fragmentation by **`-60.9%`** (`676 -> 264`).
  2. **OOD Domain Shift / Catastrophic Forgetting of `E03/E04` on vertical handheld phone clips (`phone1–3`):** Although `E03/E04` generalizes strongly within the CCTV domain (Section 9.5: `Frozen Test mAP50 = 0.8489`, `F1 = 0.8417`) and cleanly detects factory fires (`factory1–2`, `0` fire FPs on `factory1–2, phone4`), full-network 30-epoch fine-tuning exclusively on fixed landscape CCTV frames caused sharp Recall collapse on close-up vertical sunlit outdoor phone clips (`phone1–3`, pulling overall 7-video `Frame R` down to `5.10%`). Likewise, missing dark-smoke annotations on `_FL_` training clips (found in Section 7.2) directly caused `E03/E04` to suppress dark smoke when fire is present (`factory1, factory3`), even though it still detected standalone white smoke in `phone4`.
  3. **Industrial Hard-Negative Traps:** Both `E02` (`conf ~ 0.56`) and `E03/E04` (`conf ~ 0.80`) misclassified an orange reflective safety vest in `factory3.mp4` (`4.38–11.25s`) as `fire`, while `E02` misclassified yellow concrete floor paint in `phone3.mp4` (`0–28s`) as `fire` — directly proving the need to include PPE/industrial background hard negatives in the next training cycle.
- **Visual & Demo Evidence:** 7-video timeline chart (`results/video_evaluation/video_timeline_comparison.png`), complete segment table (`results/video_evaluation/detected_segments.csv`), and 4 side-by-side `E02` vs `E05` comparison demo videos (`results/demo_videos/{factory1,factory2,factory3,phone4}_compare_E02_vs_E05.mp4`).

---

## 10. Limitations & Future Roadmap

Consolidated from all experiments (Validation, Frozen Test, and 7 Real-World Videos on `RTX 3060 12 GB`):
1. **OOD Domain Shift under Single-Domain Fine-Tuning:** Cross-checking Sections 9.5 and 9.6 shows `E03/E04` achieved `mAP50 = 0.8489` on in-domain CCTV Frozen Test yet suffered severe Recall loss on close-up vertical outdoor phone clips (`phone1–3`). Priority fix: multi-domain mixed fine-tuning (mixing D-Fire/close-up outdoor samples with CCTV data at a `30/70` ratio), partial backbone freezing, or lower learning rate (`lr0 <= 0.001`) to prevent catastrophic forgetting.
2. **Lack of Industrial Hard Negatives (`0%` negative samples in training):** The absence of clean background frames leaves both `E02` and `E03/E04` vulnerable to false alarms on orange reflective PPE vests (`factory3.mp4`) and yellow ground paint (`phone3.mp4`). Add `10–20%` hard-negative background frames (orange/yellow PPE, factory lamps, welding arcs, floor reflections) before 24/7 deployment.
3. **`640×640` Input Resolution Limit for Micro-Fires (`< 32² px²`):** Frozen Test verification (Section 9.5) confirmed `E02`, `E03`, and `E04` all scored `0/51` TP on boxes `< 32×32 px` (compressed below `10.7 px` at `640px` input), even though medium boxes (`32²–96² px²`) improved `2.8×` in `mAP50`. Higher-resolution fine-tuning (`imgsz = 960`) or tiled inference (`SAHI`) is the most direct remedy for incipient micro-flames.
4. **Inconsistent Co-Occurring Smoke Annotations on Fire Clips:** Unlabeled dark smoke on `_FL_` training clips (Section 7.2) directly suppressed `E03/E04` dark-smoke detection in `factory1` and `factory3`. Audit and backfill `smoke` labels on frames containing both fire and smoke.
5. **Pretrained Weight Licensing & Multi-Stream Production Optimization:** Base weights `leeyunjai/yolo11-firedetect` do not state an explicit license and inherit Ultralytics AGPL-3.0 (commercial deployment requires retraining from commercially licensed architectures/weights); additionally, export to **TensorRT FP16** paired with **NVDEC hardware decode** (since CPU decode currently accounts for `~30–40%` of E2E latency on Full HD/HEVC streams).

---

## Appendix A — Reproduction Commands, Artifacts & Verification

- **Empirical dHash Threshold Calibration (`results/dataset_analysis/duplicate_images.csv`):** Same-camera precision among cross-split raw Train/Val pairs: `Hamming=0`: `607/609 (99.7%)`, `1`: `1,294/1,303 (99.3%)`, `2`: `1,619/1,632 (99.2%)`, `3`: `1,822/1,846 (98.7%)`, `4`: `1,783/1,838 (97.0%)`, `5`: `1,743/1,824 (95.6%)`, `6`: `1,666/1,792 (93.0%)`. Threshold locked at `<= 3` in `configs/data.yaml`.
- **Phases 02–03 Artifacts:** `results/dataset_analysis/*` (8 reports + 7 PNG charts), `data/manifests/*` (`manifest_hash: ca08a9ee...`, `test_manifest_hash: 09ed5983...`; 100% bit-for-bit match across `train`/`val`/`test`), and `data/processed/fire_smoke/data.yaml`.
- **Phases 04–05 Artifacts (`results/baseline/` — Synced on `1,488` Val images):** `model_metadata.json`, `model_comparison.csv`, `model_selection.md`, `baseline_summary.json`, plus `E01_yolov8n_fire_smoke_val/` and `E02_yolo11s_fire_smoke_val/`.
- **Phase 06 Artifacts (`results/benchmark/` — Verified on `RTX 3060 12 GB`):** `benchmark_results.json`, `benchmark_summary.csv`, `benchmark_report.md`, and `latency_comparison.png`.
- **Phase 07 Artifacts (`results/failure_cases/E02_yolo11s_fire_smoke_val/` — Synced on `1,488` Val images):** `fp_cases.csv` (`1,133` rows), `fn_cases.csv` (`682` rows), `failure_summary.json`, `failure_analysis.md`, `fp_images/` (`50` images), `fn_images/` (`50` images), `fp_top_grid.png`, `fn_top_grid.png`, and `failure_breakdown.png`.
- **Phase 08 Artifacts (Synced on `1,488` Val images, `RTX 3060 12 GB`):**
  - Fine-tuned checkpoint: `models/finetuned/E03_yolo11s_fire_smoke_finetuned_640_best.pt` (`SHA-256: 0c2c689ecce34f4c9baf5a3c5561523f882e47e71f76d6fc1acdca0de0aab1bf`).
  - Training & Val evaluation (`results/training/E03_yolo11s_fire_smoke_640/`): `training_summary.json`, `training_report.md`, `training_curves.png`, `dataset_resolved.yaml`, `config_snapshot.json`, `ultralytics_run/results.csv`, `eval_val/{metrics.json,raw_predictions.csv,raw_predictions.json}`, and `results/training/latest_training_summary.json`.
  - Threshold tuning (`results/optimized/E04_E03_yolo11s_fire_smoke_finetuned_640_val/` & ablation `E02_thr_E02_yolo11s_fire_smoke_val/`): `threshold_tuning_summary.json`, `threshold_tuning_report.md`, `global_sweep.csv`, `per_class_sweep.csv`, `threshold_curves.png`, and `results/optimized/latest_threshold_tuning.json`.
  - Post-training failure analysis (`results/failure_cases/E03_yolo11s_fire_smoke_finetuned_640_val/`): `fp_cases.csv` (`246` rows), `fn_cases.csv` (`246` rows), `failure_summary.json`, `failure_analysis.md`, `fp_images/` (`50` images), `fn_images/` (`50` images), `fp_top_grid.png`, `fn_top_grid.png`, and `failure_breakdown.png`.
- **Frozen Test Verification Artifacts (`results/frozen_test/` — Unlocked once on `1,463` Test images, `RTX 3060 12 GB`):** `frozen_test_comparison.csv`, `frozen_test_summary.json`, `frozen_test_report.md`, plus `E02_yolo11s_fire_smoke_test/`, `E03_yolo11s_fire_smoke_finetuned_640_test/`, and `E04_per_class_threshold_test/`.
- **Phase 09 Artifacts (7-Video Evaluation `Video_AI/a1_fire` & Temporal Smoothing `E05`, `RTX 3060 12 GB`):**
  - Visually verified event GT: `data/ground_truth/video_events.csv` (`11` events across `7` videos).
  - Evaluation outputs (`results/video_evaluation/`): `video_metadata.csv`, `video_hardware_benchmark.csv`, `temporal_comparison.csv`, `detected_segments.csv`, `video_evaluation_summary.json`, `video_evaluation_report.md`, `video_timeline_comparison.png`, `frame_predictions/{E02,E03}_frame_predictions.json`, `video_failure_samples/`.
  - Side-by-side demo videos (`results/demo_videos/`): `factory1_compare_E02_vs_E05.mp4`, `factory2_compare_E02_vs_E05.mp4`, `factory3_compare_E02_vs_E05.mp4`, `phone4_compare_E02_vs_E05.mp4`.
- **Exact Reproduction Commands Run on `RTX 3060 (12 GB)` (`.venv`, Python `3.14.5`):**
  ```powershell
  # Phase 01 — Environment check (RTX 3060 12 GB + CUDA 12.6)
  .\.venv\Scripts\python.exe scripts/check_environment.py

  # Phase 03 — Leakage-free balanced split (Option A + --balance-val-test: 9,028 Train / 1,488 Val / 1,463 Test)
  .\.venv\Scripts\python.exe scripts/prepare_dataset.py --apply-split --dataset-root "C:\project\orbro_techassign\data\raw\fire&smoke" --copy-mode hardlink --group-overrides data/manifests/manual_group_overrides.csv --resolve-val-leakage reallocate_to_train --exclude-missing-labels --balance-val-test --skip-plots

  # Phase 04 — Verify & download pretrained 2-class models
  .\.venv\Scripts\python.exe scripts/download_models.py

  # Phase 05 — Baseline evaluation & model selection on Validation (1,488 Val images)
  .\.venv\Scripts\python.exe scripts/run_baseline.py --split val

  # Phase 06 — Hardware benchmark (RTX 3060 GPU vs i5-10400F CPU + NVML + psutil)
  .\.venv\Scripts\python.exe scripts/run_benchmark.py

  # Phase 07 — Baseline failure analysis on Validation (E02 YOLO11s, 1,488 Val images)
  .\.venv\Scripts\python.exe scripts/run_failure_analysis.py --split val

  # Phase 08 (Method 1) — Fine-tune E03 (YOLO11s, imgsz=640, epochs=30, batch=16) & sync Val (--eval-only)
  .\.venv\Scripts\python.exe scripts/run_training.py --confirm-training --imgsz 640 --epochs 30 --batch 16
  .\.venv\Scripts\python.exe scripts/run_training.py --eval-only

  # Phase 08 (Method 2) — Per-class threshold tuning E04 (and ablation E02_thr, 1,488 Val images)
  .\.venv\Scripts\python.exe scripts/run_optimization.py
  .\.venv\Scripts\python.exe scripts/run_optimization.py --experiment-dir results/baseline/E02_yolo11s_fire_smoke_val --experiment-id E02_thr

  # Phase 08 (Diagnostics) — Post-fine-tuning failure analysis (E03, 1,488 Val images)
  .\.venv\Scripts\python.exe scripts/run_failure_analysis.py --experiment-dir results/training/E03_yolo11s_fire_smoke_640/eval_val --split val

  # Final one-time verification on Frozen Test (1,463 Test images — E02, E03, Val-locked E04)
  .\.venv\Scripts\python.exe scripts/run_frozen_test.py --confirm-frozen-test

  # Phase 09 — Real-world 7-video evaluation, segment detection, temporal smoothing E05 & demo videos
  .\.venv\Scripts\python.exe scripts/run_video_evaluation.py --videos-dir Video_AI/a1_fire --ground-truth data/ground_truth/video_events.csv
  ```
- **Automated Test Verification:** `.\.venv\Scripts\python.exe -m pytest -v` — **`37 passed in 53.09s`** across 11 test modules (`tests/test_benchmark_and_failure.py`, `tests/test_config.py`, `tests/test_dataset_audit.py`, `tests/test_dataset_split.py`, `tests/test_environment.py`, `tests/test_inference_integration.py`, `tests/test_metrics.py`, `tests/test_model_registry.py`, `tests/test_training_and_tuning.py`, `tests/test_video_and_temporal.py`, and `tests/test_yolo_utils.py`).
