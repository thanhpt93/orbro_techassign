# Task A1 Technical Report — Fire and Smoke Detection in Video

**Project:** `ORBRO-Fire-Smoke-Detection-A1`  
**Assessment:** ORBRO Vina AI Engineer Technical Assessment (Task A1)  
**Report Status:** Phases 01–08 (Environment, Dataset Audit, Leakage-Safe Split, Pretrained 2-Class Model Selection, Hardware Performance Benchmark, Validation Failure Case Analysis, Domain Fine-Tuning `E03`, and Validation-Only Threshold Calibration `E04`) **Completed & Verified on `NVIDIA GeForce RTX 3060 (12 GB)`**; Phases 09–11 (Video Temporal Smoothing `E05` & Final Frozen Test Evaluation) **Pending / Not measured**.  
**Last Updated:** `2026-12-08` (Frozen Test split `2,270` images remains strictly untouched).

---

## 1. Objective

Measure, analyze, and improve the performance of a real-world video surveillance fire and smoke detection pipeline under strict reproducibility, zero data leakage, and measured local hardware constraints. Key practical goals include detecting early small-scale fire/spark events, controlling false alarms in continuous video streams, and documenting quantitative Before/After trade-offs from actual executions only.

---

## 2. Dataset Analysis & Leakage-Safe Preparation

The read-only raw dataset (`data/raw/fire&smoke`, source: Google Drive `fire&smoke`, assembled non-destructively via NTFS hardlinks from the 3 downloaded Google Drive archive folders under `data/raw/` without modifying any original files) was audited via `scripts/prepare_dataset.py`. Full raw audit tables and 7 diagnostic figures are stored in `results/dataset_analysis/`.

### 2.1 Raw Dataset Audit Findings (`12,007` Images)

- **Split & Integrity:** Raw `Train` contains `10,784` images and `10,756` YOLO label files (`28` missing labels, `0` orphan labels, `0` corrupted images, `0` YOLO format/coordinate errors). Raw `Val` contains `1,223` images and `1,223` labels (`0` errors). All images are JPEG at `1920x1080` (`10,462`), `2688x1520` (`810`), or `1280x720` (`735`).
- **Canonical Classes (Verified):** Confirmed against local `label_map.txt` (`nc: 2`) and visual sample inspection (`results/dataset_analysis/figures/annotated_samples.png`): `0 = fire` (`6,270` boxes, `50.52%`) and `1 = smoke` (`6,141` boxes, `49.48%`); total `12,411` boxes (mean `1.034`, median `1.0`, max `7` boxes/image).
- **Zero Negative Samples:** Both raw Train and raw Val contain **`0` verified empty-label negative/background images**, representing a major false-alarm risk for 24/7 video surveillance.
- **Extreme Scale Disparity & Domain Shift:**
  - Median `fire` box occupies `1.32%` of frame area (min `0.0036%`, max `100%`), whereas median `smoke` box occupies `40.01%` (min `0.136%`, max `100%`).
  - Under COCO pixel-area buckets (`small < 32² px²`, `medium 32²–96² px²`, `large >= 96² px²`), **all `281` small boxes are `fire` boxes located exclusively in raw Train (`0` in raw Val)**.
  - All `1,004` custom indoor/parking-garage CCTV frames (`Inf0_*`, `Inf1_*`, `Inf_*`, `flame_infiniq_*`, `frame_*`) occur only in raw Train; raw Val contains only structured 4-digit clip IDs (`XXXX_CL_SITE_FFFFF.jpg`) across 8 site codes (`GAH`, `ENB`, `FWW`, `OLMF`, `VTSP`, `ERBF`, `MS`, `RE`).
- **Duplicates, Ambiguous Groups & Confirmed Train/Val Temporal Leakage:**
  - Exact SHA-256 duplicates: `6` pairs total (`0` across Train/Val), all from 4 byte-identical frames inside Train (`Inf0_smoke_color_{10,20,30,40}.jpg`).
  - Ambiguous filenames: `116` generic `frame_*.jpg` images in Train were flagged by the audit and visually verified to belong to a single indoor motorcycle parking garage CCTV sequence (`20-03-2025 Thu 11:42:xx`).
  - Verified clip IDs (`3,734` groups) do not overlap between raw Train and Val (`0` shared clip IDs). **However**, perceptual hashing (`dHash`, empirically calibrated to Hamming `<= 3` with `98.7%–99.7%` same-site precision) uncovered **`5,390` cross-split near-duplicate pairs** affecting **`461 / 1,223` (`37.7%`) of raw Val images**. Visual inspection confirmed true temporal/scene leakage from contiguous clips cut from the same stationary camera and fire event (e.g., `0152_FL_FWW_00001.jpg` at `04-08-2023 00:55:40` in Val vs `0153_FL_FWW_00001.jpg` at `00:56:19` in Train, 39 seconds later; `0014_FL_GAH` in Val vs `0015_FL_GAH` in Train in `ROOM 101_1`).

### 2.2 Leakage-Safe Splitting & Frozen Dataset (Phase 03 — Option A)

To eliminate Train/Val leakage without modifying raw data, Option A was applied with fixed seed `42` and NTFS `hardlink` materialization into `data/processed/fire_smoke/`:
1. **Atomic Val Leakage Removal (`542` images reallocated):** Starting from the `461` directly leaking Val images (`dHash <= 3`), transitive closure over verified video groups (`group_id`), exact SHA-256, and Val near-duplicates moved `542` leaking Val images into the Train pool, leaving **`681` strictly scene-disjoint Val images**.
2. **Manual Group Override (`116` images):** Recorded in `data/manifests/manual_group_overrides.csv`, assigning all `116` `frame_*.jpg` images to verified group `manual_parking_garage_20250320`.
3. **Missing Labels Excluded (`28` images):** All `28` `Inf0_flame_22m_*` frames lacking `.txt` files were explicitly excluded rather than silently treated as verified negatives.
4. **Stratified Group-Aware 80/20 Train/Test Split:** The remaining `11,298` labeled Train-pool images were clustered atomically (Union-Find over `group_id`, SHA-256, and `dHash <= 3`) and split via symmetric lockstep stratification into Train (`79.91%`) and frozen Test (`20.09%`).

| Processed Split | Images | Labels | Share of Train Pool | Unique Groups | Total Boxes | Fire (0) | Smoke (1) | Negatives |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 9,028 | 9,028 | 79.91% | 2,815 | 9,349 | 4,846 (51.83%) | 4,503 (48.17%) | 0 |
| `val` *(clean)* | 681 | 681 | — | 230 | 724 | 213 (29.42%) | 511 (70.58%) | 0 |
| `test` *(frozen)* | 2,270 | 2,270 | 20.09% | 690 | 2,338 | 1,211 (51.80%) | 1,127 (48.20%) | 0 |
| **Total** | **11,979** | **11,979** | — | **3,735** | **12,411** | **6,270** | **6,141** | **0** |

- **Independent Post-Split Leakage Verification:** `0` shared verified groups, `0` shared SHA-256 hashes, and `0` `dHash <= 3` pairs across all three split pairs (`train ∩ val`, `train ∩ test`, `val ∩ test`); `verified = true`.
- **Reproducibility Hashes (`data/raw/fire&smoke` layout):** `manifest_hash = 28923d8a9ad65f2a553c740e8b6621c77f52b458e0074183551dbf5f7d5922d9`; `test_set_frozen = true`; `test_manifest_hash = d23e80f4b53020e4ad20bb0798923d6740a8d12be8b6efa9c080cc43493d55f7` (identical image/group/box assignments across all 3 splits; hash differs from the prior nested `Train/Train/` layout solely due to normalized relative raw paths).
- **Negative-Sample Strategy:** Baselines (`E01`, `E02`) and primary domain fine-tuning (`E03`) are measured on the verified labeled dataset first without altering class cardinality (`nc: 2`); targeted hard-negative frames (empty 0-byte `.txt` files) remain an optional future extension if real surveillance false-alarm footage is added.

---

## 3. Model Selection

Candidate pretrained fire/smoke detectors were audited programmatically via Hugging Face Hub (`scripts/download_models.py`), strictly filtered to **verified 2-class (`fire` + `smoke`) detection checkpoints**, normalized to canonical classes `{0: fire, 1: smoke}`, and evaluated exclusively on the **clean Validation split (`681` images, `724` GT boxes)** via `scripts/run_baseline.py --split val` on `NVIDIA GeForce RTX 3060 (12 GB)`. The **frozen Test split (`2,270` images) was NOT accessed**. Full provenance and comparison artifacts are saved in `results/baseline/model_metadata.json`, `results/baseline/model_comparison.csv`, and `results/baseline/model_selection.md`.

### 3.1 Pre-Evaluation Screening & Verified 2-Class Candidates (Phase 04)

**Pre-Evaluation Screening (Excluded Incompatible Repositories):**
- Programmatic weight and model-card inspection of `TianchenGuan/FireSmockDetect-models` (`rev 72fa71650c`) confirmed that **all three checkpoints (`expB_y11s_deployed.pt`, `v5bA_y11m_best.pt`, `v6A_y11n/v6A_y11n_best.pt`) are single-class (`{0: smoke}`) wildfire detectors** lacking a `fire` class.
- An exhaustive Hugging Face Hub search for alternative public `YOLO11n` fire+smoke detection checkpoints found no compatible standard 2-class `YOLO11n` detector (e.g., `touati-kamel/fire_detection_model_yolov11n` uses a non-standard 5-class schema `{0: fire-smoke, 1: fog, 2: sol, 3: fire, 4: factory-smoke}` with `0` downloads and no model card; `sreeharivp23/fire-segmentation-yolo11n` is a segmentation model).
- Accordingly, all incompatible checkpoints were **excluded prior to evaluation**, and `leeyunjai/yolo11-firedetect` (`firedetect-11s.pt`, verified 2-class `YOLO11s`) was adopted as Candidate 2 (`E02`) so that Model Selection strictly compares verified 2-class **YOLOv8 vs YOLO11** detectors.

| Exp | Model ID | Architecture | Hugging Face Repo | Checkpoint | Revision (short) | Size (MB) | Params | Raw Names -> Canonical | License |
|---|---|---|---|---|---|---:|---:|---|---|
| `E01` | `yolov8n_fire_smoke` | YOLOv8n | `rabahdev/fire-smoke-yolov8n` | `best.pt` | `13017fe8af` | 5.941 | 3,011,238 | `{0: smoke, 1: fire}` -> `{0: 1, 1: 0}` | `agpl-3.0` |
| `E02` | `yolo11s_fire_smoke` | YOLO11s | `leeyunjai/yolo11-firedetect` | `firedetect-11s.pt` | `090608b499` | 18.332 | 9,428,566 | `{0: Fire, 1: Smoke}` -> `{0: 0, 1: 1}` | Not specified in model card |

*Class-Mapping Normalization Note:* `E01` (`rabahdev/fire-smoke-yolov8n`, D-Fire fine-tune at `640x640`) stores inverted class IDs `{0: 'smoke', 1: 'fire'}` relative to project canonical `{0: 'fire', 1: 'smoke'}`; automated normalization (`raw_to_canonical_id = {0: 1, 1: 0}`) prevented a class-swap evaluation bug.

### 3.2 Validation Comparison (`681` Clean Images, `RTX 3060 cuda:0`, `640x640`, `batch=1`, `conf=0.25`, `eval_iou=0.50`, `nms_iou=0.70`)

| Exp | Model | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | 418 | 467 | 306 | 0.4723 | 0.5773 | 0.5196 | 0.4143 | 0.2141 |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | **433** | 525 | **291** | 0.4520 | **0.5981** | 0.5149 | **0.4476** | **0.2253** |

*Cross-Architecture Numerical Parity Note:* Re-evaluation on `RTX 3060` (Ampere `sm_86`) matches the prior `GTX 1650` (Turing `sm_75`) checkpoint within `±0.0004` mAP and `+1` boundary `smoke` detection crossing `conf = 0.25` on `E02` (`FP = 525` vs `524`; `TP = 433` and `FN = 291` identical).

### 3.3 Selected Baseline Model & Trade-Off Analysis

- **Selected Baseline Model:** **`yolo11s_fire_smoke` (`YOLO11s`, `E02`, `leeyunjai/yolo11-firedetect/firedetect-11s.pt`)**.
- **Selection Justification (Validation Only):**
  1. **Higher Detection & Localization Accuracy:** Leads both threshold-independent metrics (`mAP50-95 = 0.2253` vs `0.2141`, `mAP50 = 0.4476` vs `0.4143`) while achieving higher Recall (`R = 0.5981` vs `0.5773`, fewer missed detections `FN = 291` vs `306`, more true detections `TP = 433` vs `418`).
  2. **Lightweight Deployment Footprint & Headroom:** At `9.43M` parameters (`18.33 MB`), `YOLO11s` consumes only `130.0 MB` PyTorch reserved VRAM (`1.06%` of the `RTX 3060`'s `12 GB` VRAM) and sustains `57.70 FPS` model-only (`38.95 FPS` end-to-end) at `36.68%` mean GPU utilization (`59.5 W`).
- **Transparent Trade-Offs & Caveats:**
  - `E01` (`YOLOv8n`, `3.01M` params, `5.94 MB`) has slightly higher Precision (`P = 0.4723` vs `0.4520`, fewer `FP = 467` vs `525`) and `F1 = 0.5196` vs `0.5149` at default `conf = 0.25`, along with explicit D-Fire provenance, `agpl-3.0` licensing, and higher CPU throughput (`23.00 FPS` vs `9.65 FPS` on `i5-10400F`).
  - `E02`'s Hugging Face model card omits explicit license and dataset provenance (inherits Ultralytics YOLO11 `AGPL-3.0`); its moderate zero-shot Validation accuracy (`mAP50 = 0.4476`, `mAP50-95 = 0.2253`) indicates no memorization of this local CCTV Validation set.

---

## 4. Evaluation Methodology

Configured in `configs/evaluation.yaml`, `configs/training.yaml`, and `configs/temporal.yaml`:
- **Object-Level Protocol (Executed for Phases 05 & 08 Validation):** Input `640x640`, `batch_size = 1`, `conf_threshold = 0.25` (default operating point), `eval_iou_threshold = 0.50`, `nms_iou_threshold = 0.70`, `seed = 42`; raw predictions saved at `conf = 0.001` for exact COCO 101-point ranked `mAP50` and `mAP50-95`; class-aware one-to-one Ground Truth matching. Reported evaluation metrics: **`TP`, `FP`, `FN`, `P`, `R`, `F1`, `mAP50`, `mAP50-95`**. Strict 2-class compatibility (`fire` + `smoke`) is enforced in `src/fire_smoke/evaluate.py`.
- **Hardware Benchmark Protocol (Executed for Phase 06 on `RTX 3060`):** `batch_size = 1`, `imgsz = 640`, `conf = 0.25`, `nms_iou = 0.70`, `exclude_visualization = True`, explicit `torch.cuda.synchronize()` before and after each GPU iteration, warmup iterations discarded (`50` GPU / `10` CPU), `3` timed repeats (`3x100 = 300` frames on `cuda:0`, `3x30 = 90` frames on `cpu`), separating `Model-Only` (in-memory array preprocess + forward + NMS) from `End-to-End` (including 1080p JPEG disk decode via `cv2.imread`). Resource telemetry polled concurrently via `pynvml` and `psutil`.
- **Split Governance:** Candidate selection, failure analysis, fine-tuning (`E03`), and confidence threshold tuning (`E04`, `0.10–0.90`, step `0.05`) use Train/Validation only. The frozen Test split (`2,270` images) is blocked in `scripts/run_baseline.py` and `src/fire_smoke/threshold_tuning.py` unless explicitly unlocked via `--confirm-frozen-test` after all optimization settings are finalized.
- **Event-Level Video Protocol (Pending Phase 09):** Strictly causal temporal smoothing (`single_frame`, `consecutive`, `2-of-3`, `3-of-5`, `5-of-10`, hysteresis, cooldown) evaluated separately from object-level metrics on local surveillance videos.

---

## 5. Hardware and Software Environment

Measured via `scripts/check_environment.py` (`results/environment/environment.json`, captured `2026-12-08T13:37:35Z`):

| Component | Measured Value (Verified RTX 3060 Workstation) |
|---|---|
| Operating System | Windows 11 (`Windows-11-10.0.26100-SP0`, AMD64) |
| CPU | Intel(R) Core(TM) i5-10400F CPU @ 2.90GHz (6 physical / 12 logical cores) |
| System RAM | `15.93 GB` (`17,100,914,688` bytes) |
| GPU | `NVIDIA GeForce RTX 3060` (**`12.0 GB` / `12,288 MiB` VRAM**, WDDM) |
| NVIDIA Driver / CUDA Driver | `610.88` / `13.3` (NVML backend: `pynvml`) |
| Python Runtime | `Python 3.14.5` (`.venv`), `PyTorch 2.14.1+cu126`, `Torchvision 0.29.1+cu126`, `CUDA Runtime 12.6`, `cuDNN 91002` (`cuda_available = True`) |
| CV & Tooling Libraries | `Ultralytics 8.4.117`, `huggingface-hub 2.6.0`, `OpenCV 5.0.0`, `NumPy 2.5.4`, `Pandas 3.1.2`, `Matplotlib 3.11.2`, `Seaborn 0.13.2`, `Pillow 13.0.0`, `psutil 7.2.2`, `nvidia-ml-py 13.615.71`, `pytest 9.2.0` |

---

## 6. Baseline Results

### 6.1 Validation Baseline Summary (Zero-Shot Pretrained 2-Class Models, Clean Val `681` Images)

Complete metrics (`TP`, `FP`, `FN`, `P`, `R`, `F1`, `mAP50`, `mAP50-95`) for `E01` (`YOLOv8n`) and selected `E02` (`YOLO11s`) are tabulated in Section 3.2. Key diagnostic takeaways:
1. **Substantial Domain Gap to Local CCTV:** Selected `E02` (`YOLO11s`) achieves `mAP50 = 0.4476` and `mAP50-95 = 0.2253` zero-shot on clean scene-disjoint Validation, confirming strong headroom for domain-specific fine-tuning on our `9,028`-image Train split (`E03`).
2. **High False Positives & Missed Detections at Default Threshold (`conf = 0.25`):** `E02` produces `FP = 525` (`P = 0.4520`) and misses `FN = 291` ground-truth boxes (`R = 0.5981`, `F1 = 0.5149`), directly motivating Phase 07 failure analysis, Phase 08 fine-tuning (`E03`), threshold tuning (`E04`), and Phase 09 temporal smoothing (`E05`).

### 6.2 Hardware Performance Benchmark (Phase 06 — Verified on `RTX 3060 12 GB` & `i5-10400F`)

> **Verification Status:** Measured on `NVIDIA GeForce RTX 3060 (12 GB)` and `Intel Core i5-10400F` via `scripts/run_benchmark.py` (`2026-12-08T14:24:06Z`) and saved in `results/benchmark/` (`benchmark_results.json`, `benchmark_summary.csv`, `benchmark_report.md`, `latency_comparison.png`).

#### Latency & Throughput (`batch_size = 1`, `640x640`, `exclude_visualization = True`)

| Exp | Model | Device | Warmup | Repeats x Frames | Model Mean (ms) | Model p50 (ms) | Model p95 (ms) | Model p99 (ms) | Model FPS | E2E Mean (ms) | E2E FPS | Decode (ms) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | `cuda:0` | 50 | 3x100 | 14.48 | 13.59 | 19.95 | 23.98 | **69.08** | 23.51 | 42.53 | 7.87 |
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | `cpu` | 10 | 3x30 | 43.47 | 43.30 | 45.74 | 48.76 | **23.00** | 54.16 | 18.46 | 9.34 |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | `cuda:0` | 50 | 3x100 | 17.33 | 16.72 | 21.23 | 24.88 | **57.70** | 25.67 | 38.95 | 7.79 |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | `cpu` | 10 | 3x30 | 103.58 | 103.52 | 107.84 | 109.51 | **9.65** | 118.12 | 8.47 | 9.38 |

#### Resource & NVML Telemetry

| Exp | Device | PyTorch Peak Alloc / Reserved (MB) | NVML VRAM Max (MB) | GPU Util Mean / Max (%) | GPU Temp Max (°C) | GPU Power Max (W) | CPU Util Mean (%) | Process RSS Max (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `E01` (YOLOv8n) | `cuda:0` | 29.57 / 40.0 | 1392.05 | 28.95 / 35.0 | 55.0 | 50.96 | 24.35 | 1976.16 |
| `E01` (YOLOv8n) | `cpu` | N/A | N/A | N/A | N/A | N/A | 70.39 | 1491.73 |
| `E02` (YOLO11s) | `cuda:0` | 105.09 / 130.0 | 1492.05 | 36.68 / 40.0 | 56.0 | 59.50 | 19.41 | 1867.36 |
| `E02` (YOLO11s) | `cpu` | N/A | N/A | N/A | N/A | N/A | 73.60 | 1592.91 |

**Key Deployment Insights (`RTX 3060 12 GB` + `i5-10400F`):**
1. **Real-Time Margin & Massive Training/Multi-Stream Headroom:** Selected `E02` (`YOLO11s`) achieves **`57.70 FPS`** model-only (`p95 = 21.23 ms`, `repeat_fps_std = 0.95`) and **`38.95 FPS`** end-to-end — comfortably above 25–30 FPS CCTV requirements — while consuming only `130.0 MB` PyTorch reserved VRAM (`1.06%` of `12 GB`; `1,492.05 MB` total NVML device VRAM including WDDM/CUDA context) at `56.0°C` / `59.50 W` peak.
2. **GPU vs CPU Speedup & Host-CPU Dispatch Bottleneck at `batch = 1`:** GPU acceleration provides a **`5.98×`** model-only speedup for `YOLO11s` (`57.70` vs `9.65 FPS`) and **`3.00×`** for `YOLOv8n` (`69.08` vs `23.00 FPS`). Notably, `RTX 3060` utilization stays low (`36.68%` mean / `40.0%` max for `E02`; `28.95%` / `35.0%` for `E01`), showing that single-frame (`batch = 1`) Python/Ultralytics inference is host-CPU dispatch bound on `i5-10400F` — leaving `~60%+` GPU compute and `>10.5 GB` VRAM headroom for batched multi-stream inference, Phase 08 fine-tuning, and higher-resolution (`960px`) experiments. On CPU-only `i5-10400F` hardware, neither `YOLO11s` (`9.65 FPS` model-only, `8.47 FPS` E2E) nor `YOLOv8n` (`23.00 FPS` model-only, `18.46 FPS` E2E) sustains 25 FPS end-to-end.
3. **Decode Bottleneck Share:** Reading and decoding 1080p JPEG frames takes `~7.8 ms/frame` on GPU runs (`30.3%` of E2E latency for `E02` and `33.5%` for `E01`), confirming that hardware-accelerated RTSP/NVDEC decoding is critical when scaling to multi-camera deployments.
4. **Hardware-Migration Note (vs Prior `GTX 1650 4 GB` + `i5-12400F` Checkpoint):** Migrating to `RTX 3060 (12 GB)` + `i5-10400F` triples available VRAM (`12 GB` vs `4 GB`) and cuts `E02` GPU load by more than half (`36.7%` vs `82.0%` utilization; `59.5 W` vs `79.2 W`), while `batch = 1` wall-clock latency reflects the lower single-thread IPC of `i5-10400F` vs `i5-12400F` (`9.65` vs `13.74` CPU FPS for `E02`).

- **Frozen Test Split Baseline (`2,270` images):** *Not measured yet (frozen until all optimization & optional Phase 09 video decisions are finalized).*

---

## 7. Failure Case Analysis (Phase 07 — Clean Validation, `E02` YOLO11s, Verified on `RTX 3060`)

> **Verification Status:** Re-executed and verified on `results/baseline/E02_yolo11s_fire_smoke_val` (`681` clean Validation images, `724` GT boxes, `conf >= 0.25`, `eval_iou = 0.50`, `2026-12-08T14:24:45Z`) and saved in `results/failure_cases/E02_yolo11s_fire_smoke_val/`.

Exact failure counts match Phase 05 (`RTX 3060`): **`FP = 525`** (`340` smoke, `185` fire; `50` distinct images exported) and **`FN = 291`** (`179` smoke, `112` fire; `50` distinct images exported). Artifacts: `fp_cases.csv`, `fn_cases.csv`, `failure_summary.json`, `failure_analysis.md`, `fp_images/` (`50` overlays), `fn_images/` (`50` overlays), `fp_top_grid.png`, `fn_top_grid.png`, and `failure_breakdown.png`.

### 7.1 Quantitative FP/FN Taxonomy & Confidence Distribution

| False Positive Cause (`n = 525`) | Count | Share (%) | False Negative Cause (`n = 291`) | Count | Share (%) |
|---|---:|---:|---|---:|---:|
| `incorrect_bbox_localization` | **255** | **48.6%** | `incorrect_bbox_localization` | **144** | **49.5%** |
| `background_clutter` | 136 | 25.9% | `missed_detection_other` | 70 | 24.1% |
| `artificial_lighting` | 64 | 12.2% | `below_conf_threshold_near_miss` | **60** | **20.6%** |
| `low_contrast` | 46 | 8.8% | `low_contrast` | 7 | 2.4% |
| `small_fire_region` | 21 | 4.0% | `small_fire_region` | 4 | 1.4% |
| `small_or_distant_smoke` | 2 | 0.4% | `small_or_distant_smoke` | 3 | 1.0% |
| `incorrect_class_prediction` | 1 | 0.2% | `poor_illumination` | 2 | 0.7% |
| — | — | — | `incorrect_class_prediction` | 1 | 0.3% |

**FP Confidence Distribution (`n = 525`):**
- `0.25 – 0.40`: **`252` (`48.0%`)** — nearly half of all False Positives sit just above the default `0.25` threshold.
- `0.40 – 0.60`: `163` (`31.0%`)
- `0.60 – 0.80`: `101` (`19.2%`)
- `0.80 – 1.00`: `9` (`1.7%`)

Cross-class confusion (`fire` vs `smoke`) is negligible (`1` FP and `1` FN total). Conversely, **bounding-box localization mismatch accounts for nearly half of both FPs (`48.6%`) and FNs (`49.5%`)**, and `20.6%` of FNs (`60` boxes) are near-misses already localized at `IoU >= 0.50` with raw confidence in `[0.05, 0.25)`.

### 7.2 Error Concentration by Camera Site

| Site | Val Images | FP | FN | FP / Image | FN / Image |
|---|---:|---:|---:|---:|---:|
| `MS` | 39 | 69 | 31 | **1.77** | **0.79** |
| `ERBF` | 72 | 71 | 32 | 0.99 | 0.44 |
| `FWW` | 149 | 132 | 76 | 0.89 | 0.51 |
| `GAH` | 121 | 106 | 58 | 0.88 | 0.48 |
| `ENB` | 114 | 64 | 40 | 0.56 | 0.35 |
| `VTSP` | 78 | 44 | 22 | 0.56 | 0.28 |
| `RE` | 63 | 31 | 15 | 0.49 | 0.24 |
| `OLMF` | 45 | 8 | 17 | 0.18 | 0.38 |

### 7.3 Visual Root-Cause Inspection (`fp_top_grid.png` & `fn_top_grid.png`)

Direct visual inspection of the exported high-confidence FP grid (`fp_top_grid.png`) and missed-GT FN grid (`fn_top_grid.png`) uncovered four concrete root causes behind the automated taxonomy counts:

1. **Annotation Extent / Style Mismatch (`~49%` of both FPs and FNs):** Verified across `5971_SM_OLMF_00121`, `3029_SM_VTSP_00121`, `4106_SM_GAH_00121`, `3043_SM_VTSP_00121`, `3320_SM_ERBF_00001/00121`, `0487_SM_FWW_00001`, `4817_SM_RE_00241`, `5722_SM_ERBF_00001`, `4623_SM_RE_00241`, `0005_SM_GAH_00241`, `3700_FL_GAH_00001`, and `0547_FL_FWW_00121`. Zero-shot `E02` tightly bounds dense smoke cores or individual flame regions, whereas dataset ground truth frequently uses a single expansive box covering diffuse room haze or an entire building facade (`56%–90%` of frame area) or merges flames across adjacent windows. The resulting partial overlap (`0.10 <= IoU < 0.50`) simultaneously triggers **1 FP and 1 FN** on the same event.
2. **Unlabeled Co-Occurring Smoke on Fire-Labeled (`_FL_`) Clips (`missing_or_ambiguous_annotation`):** Visually verified in `3096_FL_VTSP_00001`, `3096_FL_VTSP_00241`, and `3789_FL_GAH_00001`. Prominent dark/grey smoke plumes rise directly above burning vehicles/structures, and `E02` accurately predicts `smoke` (`conf = 0.79–0.86`), but because these `_FL_` frames annotate only `fire`, valid smoke detections are penalized as high-confidence `background_clutter` FPs.
3. **Persistent Static Background Hard-Negatives (Indoor Shadows / Wall Patterns):** Visually verified in `5393_SM_ENB_00001`, `5393_SM_ENB_00121`, and `5393_SM_ENB_00241`. Blurred dark shadows projected onto a light studio wall repeatedly trigger high-confidence `smoke` FPs (`conf = 0.81–0.85`) across consecutive frames while the true smoke sits in the bottom-left corner.
4. **Full-Frame Diffuse Haze & Very Dark Indoor Smoke Misses:** Visually verified in `0217_SM_ENB_00001/00121/00241` (`area = 100%` uniform haze across the entire camera view lacking a distinct plume contour) and `0275_SM_FWW_00001` (`area = 84%` dark night/indoor scene with minimal contrast).

### 7.4 Evidence-Driven Phase 08–09 Optimization Plan

1. **Priority 1 — Domain Fine-Tuning (`E03`, Completed in Section 8.1):** Fine-tune `YOLO11s` on the leakage-free `9,028`-image Train split with AMP on the `RTX 3060 (12 GB)` to directly eliminate the #1 error mode (`~49%` localization FP/FN mismatch) and adapt to local CCTV sites (`MS`, `ERBF`, `FWW`, `GAH`, `ENB`).
2. **Priority 2 — Validation-Only Confidence Threshold Calibration (`E04`, Completed in Section 8.2):** Sweep `conf` (`0.10–0.90`, step `0.05`, global and per-class) strictly on clean Validation to suppress residual low-confidence FPs and calibrate per-class operating points.
3. **Priority 3 — Causal Temporal Smoothing (`E05`, Pending Phase 09):** Apply strictly causal multi-frame confirmation (`2-of-3`, `3-of-5`, hysteresis, cooldown) on local surveillance videos to suppress transient single-frame false spikes.

---

## 8. Improvement Methods (Phase 08 — Executed & Verified on `RTX 3060 12 GB`)

Directly addressing the Phase 07 root causes without touching the frozen Test split (`2,270` images), two complementary optimization methods were implemented (`src/fire_smoke/train.py`, `src/fire_smoke/threshold_tuning.py`, `scripts/run_training.py`, `scripts/run_optimization.py`) and executed on `NVIDIA GeForce RTX 3060 (12 GB)`.

### 8.1 Method 1 — Controlled Domain Fine-Tuning (`E03`: `YOLO11s`, `640px`, `30` Epochs, `batch=16`)

- **Base Weights & Architecture:** Initialized from Validation-selected `E02` (`models/pretrained/yolo11s_fire_smoke/firedetect-11s.pt`, `YOLO11s`, `9,428,566` params, transferring all `499/499` pretrained tensors).
- **Training Data & Leakage Guard:** Trained strictly on the leakage-free processed `train` split (`9,028` images, `9,349` boxes) and monitored per-epoch on the clean scene-disjoint `val` split (`681` images, `724` boxes) via a deterministically generated absolute-path `dataset_resolved.yaml`. Frozen `test` (`2,270` images) was never accessed.
- **Hyperparameters & Stability Safeguards (`configs/training.yaml`):**
  - `imgsz = 640`, `epochs = 30`, `batch = 16` (with controlled OOM fallback schedule `[16, 8, 4, 2, 1]` and `--resume` recovery), `patience = 10`, `optimizer = auto` (resolved to `AdamW(lr=0.001667, momentum=0.9, weight_decay=0.0005)` with cosine decay and `close_mosaic = 10` for Epochs 21–30), `amp = True`, `deterministic = True`, `workers = 2`, `seed = 42`.
- **Execution & Hardware Telemetry (`results/training/E03_yolo11s_fire_smoke_640/`):**
  - Completed all **`30 / 30` epochs** with `effective_batch_size = 16` (`0` OOM events; resumed cleanly from `last.pt` after Epoch 3 to bypass a 600s foreground shell timeout).
  - **Wall-Clock Duration:** `514.4 s` (`8.57 min`, Epochs 1–3) + `3,966.8 s` (`66.11 min`, resumed Epochs 4–30) = **`4,481.2 s` (`74.69 min`)** total (`~2.45 min/epoch`).
  - **Measured RTX 3060 Telemetry (7,730 samples across resumed run):** PyTorch peak VRAM `3,828.5 MB` allocated / `4,360.0 MB` reserved (`35.5%` of `12 GB`); NVML VRAM peak `5,679.22 MB`; GPU utilization `85.27%` mean / `100.0%` max; GPU temp `67.3°C` mean / `69.0°C` max; GPU power `127.1 W` mean / `138.73 W` max; CPU `36.18%` mean; RSS peak `3,716.11 MB`.
  - **Convergence (`training_curves.png`):** Both `val/box_loss` (`1.206 -> 1.035`) and `val/cls_loss` (`1.036 -> 0.684`) decreased steadily across all 30 epochs without overfitting; Ultralytics Val `mAP50` rose from `0.7277` (Epoch 1) -> `0.8051` (Epoch 8) -> `0.8385` (Epoch 20) -> **`0.8473` (Epoch 30)**, and `mAP50-95` rose from `0.4477` -> **`0.5802` (Epoch 30)**.
  - **Saved Fine-Tuned Artifact:** `models/finetuned/E03_yolo11s_fire_smoke_finetuned_640_best.pt` (`18.266 MB`, `9,428,566` params, `SHA-256 = 0c2c689ecce34f4c9baf5a3c5561523f882e47e71f76d6fc1acdca0de0aab1bf`, native canonical class mapping `{0: 'fire', 1: 'smoke'}`).

### 8.2 Method 2 — Validation-Only Confidence Threshold Calibration (`E04`)

- **Protocol (`src/fire_smoke/threshold_tuning.py`, `scripts/run_optimization.py`):** Swept confidence thresholds strictly on clean Validation (`681` images) from `0.10` to `0.90` in `0.05` increments (`17` global points and `17 × 17 = 289` per-class `fire × smoke` pairs) directly over saved `raw_predictions.json` (`conf = 0.001`) using identical Phase 05 greedy one-to-one matching (`eval_iou = 0.50`).
- **Threshold-Only Ablation (`E02_thr`):** Also executed on zero-shot `E02` predictions (`results/optimized/E02_thr_E02_yolo11s_fire_smoke_val/`) to isolate threshold-tuning gain from domain fine-tuning gain. On zero-shot `E02`, threshold tuning alone raised `F1` by only `+0.0092` (`0.5149 -> 0.5241` at `conf = 0.30`), proving that **domain fine-tuning (`E03`) is the primary driver of improvement** while threshold calibration (`E04`) is a zero-latency precision/recall refinement layer.
- **Selected Frozen Operating Point (`E04`, `results/optimized/E04_E03_yolo11s_fire_smoke_finetuned_640_val/`):**
  - **Primary Objective (`max_f1`):** **`per_class` thresholds `{fire: 0.40, smoke: 0.35}`** (`F1 = 0.8481`, outperforming both default `0.25` at `F1 = 0.8363` and best global `0.40` at `F1 = 0.8464`), cutting residual False Positives by a further **`-30.1%`** (`136 -> 95`) while keeping Recall at `0.8329` and pushing Precision to `0.8639`.
  - **Constrained Reference Operating Points (for deployment profiles):**
    - *High-Sensitivity / Early-Warning (`Max Recall @ P >= 0.80`):* `{fire: 0.25, smoke: 0.20}` -> `TP = 624, FP = 152, FN = 100, P = 0.8041, R = 0.8619, F1 = 0.8320`.
    - *Low-False-Alarm CCTV (`Min FP @ R >= 0.80`):* `{fire: 0.40, smoke: 0.55}` -> `TP = 583, FP = 73, FN = 141, P = 0.8887, R = 0.8052, F1 = 0.8449` (`-86.1%` FP vs `E02`).

---

## 9. Before/After Results (Clean Validation — `681` Images, `724` GT Boxes)

> **Governance Note:** All numbers below are measured strictly on the **leakage-free clean Validation split (`681` images, `724` GT boxes)** using the exact Phase 05 evaluation protocol (`640x640`, `batch=1`, `eval_iou=0.50`, `nms_iou=0.70`, `RTX 3060 cuda:0`). The **frozen Test split (`2,270` images) remains untouched**.

### 9.1 Overall 8-Metric Progression (`E01` -> `E02` -> `E02_thr` -> `E03` -> `E04`)

| Exp | Method / Operating Point | Thresholds (`fire`/`smoke`) | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E01` | `YOLOv8n` Zero-Shot Baseline | `0.25` / `0.25` | 418 | 467 | 306 | 0.4723 | 0.5773 | 0.5196 | 0.4143 | 0.2141 |
| `E02` | `YOLO11s` Zero-Shot Baseline *(Selected)* | `0.25` / `0.25` | 433 | 525 | 291 | 0.4520 | 0.5981 | 0.5149 | 0.4476 | 0.2253 |
| `E02_thr` | `E02` + Threshold Tuning Only *(Ablation)* | `0.30` / `0.30` | 402 | 408 | 322 | 0.4963 | 0.5552 | 0.5241 | 0.4476 | 0.2253 |
| `E03` | `YOLO11s` Fine-Tuned (`30` ep, `640px`) | `0.25` / `0.25` | **618** | 136 | **106** | 0.8196 | **0.8536** | 0.8363 | **0.8366** | **0.5752** |
| `E04_global` | `E03` + Global Threshold Tuning | `0.40` / `0.40` | 598 | **91** | 126 | **0.8679** | 0.8260 | 0.8464 | **0.8366** | **0.5752** |
| `E04` *(Best)* | `E03` + Per-Class Threshold Tuning | `0.40` / `0.35` | 603 | 95 | 121 | 0.8639 | 0.8329 | **0.8481** | **0.8366** | **0.5752** |

**Headline Verified Gains (`E02` Baseline -> `E03` Fine-Tuned -> `E04` Calibrated):**
- **Detection Accuracy (`mAP50` & `mAP50-95`):** `mAP50` surged **`+0.3890`** (`0.4476 -> 0.8366`, `+86.9%` relative) and `mAP50-95` surged **`+0.3499`** (`0.2253 -> 0.5752`, **`2.55×`**), proving dramatic bounding-box localization alignment.
- **Operating-Point Balance (`F1`):** Jumped **`+0.3214`** from fine-tuning (`0.5149 -> 0.8363`) and a further **`+0.0118`** from per-class threshold calibration to **`0.8481`** (**`+0.3332`** total over `E02`).
- **False Positive Reduction:** Dropped **`-74.1%`** via `E03` (`525 -> 136`) and **`-81.9%`** total via `E04` (`525 -> 95`), raising Precision from `0.4520` -> `0.8639` (`+0.4119`).
- **Missed Detection Reduction (`FN`):** Dropped **`-63.6%`** via `E03` (`291 -> 106`, Recall `0.5981 -> 0.8536`) and **`-58.4%`** at the balanced `E04` operating point (`291 -> 121`, Recall `0.8329`).

### 9.2 Per-Class & Object-Scale Breakdown (`E02` vs `E03` vs `E04`)

| Class (`GT`) | Variant (Threshold) | TP | FP | FN | P | R | F1 | AP50 | AP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fire` (`213`) | `E02` Baseline (`0.25`) | 101 | 185 | 112 | 0.3531 | 0.4742 | 0.4048 | 0.3511 | 0.1848 |
| `fire` (`213`) | `E03` Fine-Tuned (`0.25`) | **155** | 52 | **58** | 0.7488 | **0.7277** | 0.7381 | **0.7594** | **0.5032** |
| `fire` (`213`) | `E04` Per-Class (`0.40`) | 146 | **34** | 67 | **0.8111** | 0.6854 | **0.7430** | **0.7594** | **0.5032** |
| `smoke` (`511`) | `E02` Baseline (`0.25`) | 332 | 340 | 179 | 0.4940 | 0.6497 | 0.5613 | 0.5440 | 0.2659 |
| `smoke` (`511`) | `E03` Fine-Tuned (`0.25`) | **463** | 84 | **48** | 0.8464 | **0.9061** | 0.8752 | **0.9139** | **0.6473** |
| `smoke` (`511`) | `E04` Per-Class (`0.35`) | 457 | **61** | 54 | **0.8822** | 0.8943 | **0.8882** | **0.9139** | **0.6473** |

- **Zero Cross-Class Confusion:** `fire <-> smoke` confusion dropped to **`0`** (`0` fire predicted as smoke, `0` smoke predicted as fire) in `E03` / `E04`.
- **Object-Scale Gains (`E02 -> E03` at `conf = 0.25`):**
  - `area_ratio.small` (`63` GT): `mAP50` **`0.2685 -> 0.5800`** (`+0.3115`), `P` `0.2679 -> 0.5510`, `F1` `0.3429 -> 0.4821`.
  - `area_ratio.medium` (`89` GT): `mAP50` **`0.1971 -> 0.6111`** (`+0.4140`), `F1` `0.2500 -> 0.6857`.
  - `area_ratio.large` (`572` GT): `mAP50` **`0.5023 -> 0.9122`** (`+0.4099`), `F1` `0.5656 -> 0.8749`.
  - `pixel_area.medium` (`31` GT, `32²–96² px²`): `mAP50` **`0.0465 -> 0.3948`** (`8.5×`), `P` `0.1633 -> 0.4000`.

### 9.3 Post-Training Failure Mode & Site-Level Error Reduction (`E02 -> E03`, `conf = 0.25`)

Re-running the Phase 07 failure analyzer on `E03` (`results/failure_cases/E03_yolo11s_fire_smoke_finetuned_640_val/`) directly validates every Phase 07 hypothesis:

| Error Category / Camera Site | `E02` Baseline | `E03` Fine-Tuned | Delta |
|---|---:|---:|---:|
| **Total False Positives (`FP`)** | 525 | **136** | **-74.1%** |
| — `incorrect_bbox_localization` (FP) | 255 | **107** | **-58.0%** |
| — `background_clutter` (FP) | 136 | **23** | **-83.1%** |
| — `artificial_lighting` (FP) | 64 | **2** | **-96.9%** |
| — `low_contrast` (FP) | 46 | **2** | **-95.7%** |
| **Total False Negatives (`FN`)** | 291 | **106** | **-63.6%** |
| — `incorrect_bbox_localization` (FN) | 144 | **53** | **-63.2%** |
| — `missed_detection_other` (FN) | 70 | **15** | **-78.6%** |
| — `below_conf_threshold_near_miss` (FN) | 60 | **18** | **-70.0%** |
| — `small_fire_region` (FN) | 4 | 17 | *(remaining bottleneck)* |
| Site `ENB` (`114` imgs — wall shadows & haze) | 64 FP / 40 FN | **8 FP / 1 FN** | **-87.5% FP / -97.5% FN** |
| Site `ERBF` (`72` imgs) | 71 FP / 32 FN | **9 FP / 7 FN** | **-87.3% FP / -78.1% FN** |
| Site `MS` (`39` imgs — worst site in Phase 07) | 69 FP / 31 FN | **17 FP / 10 FN** | **-75.4% FP / -67.7% FN** |
| Site `FWW` (`149` imgs) | 132 FP / 76 FN | **34 FP / 41 FN** | **-74.2% FP / -46.1% FN** |
| Site `GAH` (`121` imgs) | 106 FP / 58 FN | **30 FP / 27 FN** | **-71.7% FP / -53.4% FN** |

### 9.4 Deployment Footprint Parity

`E03` preserves the exact `YOLO11s` architecture (`9,428,566` parameters, `18.27 MB`, identical `57.70 FPS` model-only / `38.95 FPS` E2E / `130.0 MB` PyTorch reserved VRAM inference footprint measured in Phase 06), and `E04` per-class thresholding adds **`0 ms`** runtime overhead (scalar comparison during post-processing).

---

## 10. Limitations and Future Work

Observed from completed Phases 01–08 on `RTX 3060 (12 GB)` (to be finalized after Phases 09–11):
1. **Small-Scale Fire Recall Remains the Top Remaining Bottleneck:** While `smoke` reaches `AP50 = 0.9139` and `R = 0.9061`, `fire` trails at `AP50 = 0.7594`, `R = 0.7277` (`0.6854` at `E04` `conf=0.40`), with `17` remaining `small_fire_region` FNs and `pixel_area.medium` Recall at `0.2581`. Higher-resolution fine-tuning (`imgsz = 960`) or SAHI/tiled inference is the highest-leverage next step for small early sparks.
2. **Absence of Negative Samples (`0%`):** Current labeled data lacks negative/hard-negative backgrounds, limiting ability to measure false alarms per hour from still-image splits alone; video evaluation (Phase 09) and targeted hard-negatives remain essential for 24/7 CCTV certification.
3. **Validation Domain Skew After Leakage Removal & Frozen Test Generalization:** Clean Validation (`681` images) retains `29.4%` fire / `70.6%` smoke boxes and contains `0` COCO-small (`< 32² px²`) fire objects or parking-garage scenes; small-object generalization must therefore be verified once on the frozen Test set (`2,270` images, containing both structured sites and `Inf*` small-fire sequences) during final evaluation.
4. **Pretrained Candidate Provenance & Licensing Gaps:** `E03` was fine-tuned from `leeyunjai/yolo11-firedetect` (which omits an explicit license/dataset card and inherits Ultralytics AGPL-3.0). Commercial deployment would require training from a verified license-compliant base weight.
5. **Annotation Inconsistency on Co-Occurring Fire/Smoke Frames:** As documented in Phase 07, multiple `_FL_` clips (`3096_FL_VTSP`, `3789_FL_GAH`) contain unlabeled smoke plumes above active fires, imposing a dataset-side precision ceiling on residual `background_clutter` FPs (`23` remaining in `E03`).
6. **CPU Real-Time & JPEG Decode Bottlenecks (Verified in Phase 06):** On `i5-10400F` CPU-only hardware, `YOLO11s` runs at `9.65 FPS` (`8.47 FPS` E2E), and 1080p JPEG decode consumes `~7.8 ms/frame` (`30.3%` of GPU E2E latency); multi-camera production deployments should pair batched TensorRT/FP16 inference with hardware NVDEC video decoding.

---

## Appendix A — Reproducibility Commands, Artifacts & Verification

- **Empirical dHash Calibration (`results/dataset_analysis/duplicate_images.csv`):** Same-site match rate across raw Train/Val cross-split pairs: `Hamming=0`: `607/609 (99.7%)`, `1`: `1,294/1,303 (99.3%)`, `2`: `1,619/1,632 (99.2%)`, `3`: `1,822/1,846 (98.7%)`, `4`: `1,783/1,838 (97.0%)`, `5`: `1,743/1,824 (95.6%)`, `6`: `1,666/1,792 (93.0%)`. Threshold pinned to `<= 3` in `configs/data.yaml`.
- **Phase 02–03 Artifacts:** `results/dataset_analysis/*` (8 reports + 7 PNG figures), `data/manifests/*`, and `data/processed/fire_smoke/data.yaml`.
- **Phase 04–05 Artifacts (`results/baseline/`):** `model_metadata.json`, `model_comparison.csv`, `model_selection.md`, `baseline_summary.json`, and per-experiment directories `E01_yolov8n_fire_smoke_val/` and `E02_yolo11s_fire_smoke_val/`.
- **Phase 06 Artifacts (`results/benchmark/` — Verified on `RTX 3060 12 GB`):** `benchmark_results.json`, `benchmark_summary.csv`, `benchmark_report.md`, and `latency_comparison.png`.
- **Phase 07 Artifacts (`results/failure_cases/E02_yolo11s_fire_smoke_val/`):** `fp_cases.csv` (`525` rows), `fn_cases.csv` (`291` rows), `failure_summary.json`, `failure_analysis.md`, `fp_images/` (`50` images), `fn_images/` (`50` images), `fp_top_grid.png`, `fn_top_grid.png`, and `failure_breakdown.png`.
- **Phase 08 Artifacts (Verified on `RTX 3060 12 GB`):**
  - Fine-tuned checkpoint: `models/finetuned/E03_yolo11s_fire_smoke_finetuned_640_best.pt` (`SHA-256: 0c2c689ecce34f4c9baf5a3c5561523f882e47e71f76d6fc1acdca0de0aab1bf`).
  - Training run & Val eval (`results/training/E03_yolo11s_fire_smoke_640/`): `training_summary.json`, `training_report.md`, `training_curves.png`, `dataset_resolved.yaml`, `config_snapshot.json`, `ultralytics_run/results.csv`, `eval_val/{metrics.json,raw_predictions.csv,raw_predictions.json}`, and `results/training/latest_training_summary.json`.
  - Threshold calibration (`results/optimized/E04_E03_yolo11s_fire_smoke_finetuned_640_val/` & ablation `E02_thr_E02_yolo11s_fire_smoke_val/`): `threshold_tuning_summary.json`, `threshold_tuning_report.md`, `global_sweep.csv`, `per_class_sweep.csv`, `threshold_curves.png`, and `results/optimized/latest_threshold_tuning_summary.json`.
  - Post-training failure analysis (`results/failure_cases/E03_yolo11s_fire_smoke_finetuned_640_val/`): `fp_cases.csv` (`136` rows), `fn_cases.csv` (`106` rows), `failure_summary.json`, `failure_analysis.md`, `fp_images/` (`50` images), `fn_images/` (`50` images), `fp_top_grid.png`, `fn_top_grid.png`, and `failure_breakdown.png`.
- **Exact Reproducible Commands Executed on `RTX 3060 (12 GB)` (`.venv`, Python `3.14.5`):**
  ```powershell
  # Phase 01 — Environment Validation (RTX 3060 12 GB + CUDA 12.6 stack)
  .\.venv\Scripts\python.exe scripts/check_environment.py

  # Phase 03 — Leakage-Safe Split (Option A, hardlink from read-only data/raw/fire&smoke)
  .\.venv\Scripts\python.exe scripts/prepare_dataset.py --apply-split --dataset-root "C:\project\orbro_techassign\data\raw\fire&smoke" --copy-mode hardlink --group-overrides data/manifests/manual_group_overrides.csv --resolve-val-leakage reallocate_to_train --exclude-missing-labels --skip-plots

  # Phase 04 — Verify & Download Pretrained 2-Class Candidates
  .\.venv\Scripts\python.exe scripts/download_models.py

  # Phase 05 — Validation-Only Baseline Comparison & Model Selection
  .\.venv\Scripts\python.exe scripts/run_baseline.py --split val

  # Phase 06 — Hardware Performance Benchmark (RTX 3060 GPU vs i5-10400F CPU + NVML + psutil)
  .\.venv\Scripts\python.exe scripts/run_benchmark.py

  # Phase 07 — Validation Failure Case Analysis (Selected E02 YOLO11s)
  .\.venv\Scripts\python.exe scripts/run_failure_analysis.py --split val

  # Phase 08 (Method 1) — Domain Fine-Tuning E03 (YOLO11s, imgsz=640, epochs=30, batch=16; supports --resume)
  .\.venv\Scripts\python.exe scripts/run_training.py --confirm-training --imgsz 640 --epochs 30 --batch 16

  # Phase 08 (Method 2) — Validation-Only Threshold Tuning E04 (and E02_thr ablation)
  .\.venv\Scripts\python.exe scripts/run_optimization.py
  .\.venv\Scripts\python.exe scripts/run_optimization.py --experiment-dir results/baseline/E02_yolo11s_fire_smoke_val --experiment-id E02_thr

  # Phase 08 Diagnostic — Post-Training Validation Failure Analysis (E03)
  .\.venv\Scripts\python.exe scripts/run_failure_analysis.py --experiment-dir results/training/E03_yolo11s_fire_smoke_640/eval_val --split val
  ```
- **Automated Test Verification:** `.\.venv\Scripts\python.exe -m pytest -v` — **`32 passed in 23.29s`** across `tests/test_benchmark_and_failure.py`, `tests/test_config.py`, `tests/test_dataset_audit.py`, `tests/test_dataset_split.py`, `tests/test_environment.py`, `tests/test_inference_integration.py`, `tests/test_metrics.py`, `tests/test_model_registry.py`, `tests/test_training_and_tuning.py`, and `tests/test_yolo_utils.py`.
