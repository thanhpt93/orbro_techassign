# Task A1 Technical Report — Fire and Smoke Detection in Video

**Project:** `ORBRO-Fire-Smoke-Detection-A1`  
**Assessment:** ORBRO Vina AI Engineer Technical Assessment (Task A1)  
**Report Status:** Phases 01–05 (Environment, Dataset Audit, Leakage-Safe Split, Pretrained 2-Class Model Selection) **Completed & Verified**; Phases 06–07 (Hardware Performance Benchmark & Validation Failure Case Analysis) **Initial Checkpoint Recorded on `GTX 1650 (4 GB)` — Temporarily Pending GPU Upgrade for Re-Evaluation**; Phases 08–11 **Pending / Not measured**.  
**Last Saved Checkpoint:** `2026-12-08` (Frozen Test split `2,270` images remains strictly untouched).

---

## 1. Objective

Measure, analyze, and improve the performance of a real-world video surveillance fire and smoke detection pipeline under strict reproducibility, zero data leakage, and measured local hardware constraints. Key practical goals include detecting early small-scale fire/spark events, controlling false alarms in continuous video streams, and documenting quantitative Before/After trade-offs from actual executions only.

---

## 2. Dataset Analysis & Leakage-Safe Preparation

The read-only raw dataset (`C:/Users/admin/Documents`, source: Google Drive `fire&smoke`) was audited via `scripts/prepare_dataset.py` without modifying any original files. Full raw audit tables and 7 diagnostic figures are stored in `results/dataset_analysis/`.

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

- **Independent Post-Split Leakage Verification:** `0` shared verified groups, `0` shared SHA-256 hashes, and `0` `dHash <= 3` pairs across all three split pairs (`train ∩ val`, `train ∩ test`, `val ∩ test`).
- **Reproducibility Hashes:** `manifest_hash = 95bf31288cd04f0f1de9576f18c15a346bc83aa7b72ca13db93340c4a8279ecc`; `test_set_frozen = true`; `test_manifest_hash = 81364d9f45834f7cc4863ba8a7c648419f0d2b8de2901422db6151b7bd1cad92`.
- **Negative-Sample Strategy:** Baselines (`E01`, `E02`) are measured on the clean dataset first; targeted hard-negative samples (represented via empty 0-byte `.txt` files, preserving `nc: 2` without adding a `background` class) are deferred to Phase 08 after Phase 07 False Positive analysis.

---

## 3. Model Selection

Candidate pretrained fire/smoke detectors were audited programmatically via Hugging Face Hub (`scripts/download_models.py`), strictly filtered to **verified 2-class (`fire` + `smoke`) detection checkpoints**, normalized to canonical classes `{0: fire, 1: smoke}`, and evaluated exclusively on the **clean Validation split (`681` images, `724` GT boxes)** via `scripts/run_baseline.py --split val`. The **frozen Test split (`2,270` images) was NOT accessed**. Full provenance and comparison artifacts are saved in `results/baseline/model_metadata.json`, `results/baseline/model_comparison.csv`, and `results/baseline/model_selection.md`.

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

### 3.2 Validation Comparison (`681` Clean Images, `cuda:0`, `640x640`, `batch=1`, `conf=0.25`, `eval_iou=0.50`, `nms_iou=0.70`)

| Exp | Model | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | 418 | 467 | 306 | 0.4723 | 0.5773 | 0.5196 | 0.4139 | 0.2141 |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | **433** | 524 | **291** | 0.4525 | **0.5981** | 0.5152 | **0.4475** | **0.2254** |

### 3.3 Selected Baseline Model & Trade-Off Analysis

- **Selected Baseline Model:** **`yolo11s_fire_smoke` (`YOLO11s`, `E02`, `leeyunjai/yolo11-firedetect/firedetect-11s.pt`)**.
- **Selection Justification (Validation Only):**
  1. **Higher Detection & Localization Accuracy:** Leads both threshold-independent metrics (`mAP50-95 = 0.2254` vs `0.2141`, `mAP50 = 0.4475` vs `0.4139`) while achieving higher Recall (`R = 0.5981` vs `0.5773`, fewer missed detections `FN = 291` vs `306`, more true detections `TP = 433` vs `418`).
  2. **Edge-Compatible Footprint:** At `9.43M` parameters (`18.33 MB`), `YOLO11s` runs comfortably within the `4 GB` VRAM limit of the local `GTX 1650` and sustains `61.83 FPS` model-only (`41.03 FPS` end-to-end) in the initial Phase 06 hardware benchmark.
- **Transparent Trade-Offs & Caveats:**
  - `E01` (`YOLOv8n`, `3.01M` params, `5.94 MB`) has slightly higher Precision (`P = 0.4723` vs `0.4525`, fewer `FP = 467` vs `524`) and `F1 = 0.5196` vs `0.5152` at default `conf = 0.25`, along with explicit D-Fire provenance, `agpl-3.0` licensing, and higher CPU throughput (`32.68 FPS` vs `13.74 FPS`).
  - `E02`'s Hugging Face model card omits explicit license and dataset provenance (inherits Ultralytics YOLO11 `AGPL-3.0`); its moderate zero-shot Validation accuracy (`mAP50 = 0.4475`, `mAP50-95 = 0.2254`) indicates no memorization of this local CCTV Validation set.

---

## 4. Evaluation Methodology

Configured in `configs/evaluation.yaml` and `configs/temporal.yaml`:
- **Object-Level Protocol (Executed for Phase 05 Validation):** Input `640x640`, `batch_size = 1`, `conf_threshold = 0.25`, `eval_iou_threshold = 0.50`, `nms_iou_threshold = 0.70`, `seed = 42`; raw predictions saved at `conf = 0.001` for exact COCO 101-point ranked `mAP50` and `mAP50-95`; class-aware one-to-one Ground Truth matching. Reported evaluation metrics: **`TP`, `FP`, `FN`, `P`, `R`, `F1`, `mAP50`, `mAP50-95`**. Strict 2-class compatibility (`fire` + `smoke`) is enforced in `src/fire_smoke/evaluate.py`.
- **Hardware Benchmark Protocol (Executed for Phase 06 Checkpoint):** `batch_size = 1`, `imgsz = 640`, `conf = 0.25`, `nms_iou = 0.70`, `exclude_visualization = True`, explicit `torch.cuda.synchronize()` before and after each GPU iteration, warmup iterations discarded (`50` GPU / `10` CPU), `3` timed repeats (`3x100 = 300` frames on `cuda:0`, `3x30 = 90` frames on `cpu`), separating `Model-Only` (in-memory array preprocess + forward + NMS) from `End-to-End` (including 1080p JPEG disk decode via `cv2.imread`). Resource telemetry polled concurrently via `pynvml` and `psutil`.
- **Split Governance:** Candidate selection, failure analysis, fine-tuning, and confidence threshold tuning (`0.10–0.90`, step `0.05`) use Validation only. The frozen Test split (`2,270` images) is blocked in `scripts/run_baseline.py` unless explicitly unlocked via `--confirm-frozen-test` after optimization settings are finalized.
- **Event-Level Video Protocol (Pending Phase 09):** Strictly causal temporal smoothing (`single_frame`, `consecutive`, `2-of-3`, `3-of-5`, `5-of-10`, hysteresis, cooldown) evaluated separately from object-level metrics on local surveillance videos (`C:/Users/admin/Documents/Video_test`, 14 MP4 files detected).

---

## 5. Hardware and Software Environment

Measured via `scripts/check_environment.py` (`results/environment/environment.json`, refreshed `2026-12-08T04:41:14Z`; *to be re-captured after planned GPU upgrade*):

| Component | Measured Value (Pre-Upgrade Checkpoint) |
|---|---|
| Operating System | Windows 11 Pro (`Windows-11-10.0.26300-SP0`, AMD64) |
| CPU | 12th Gen Intel(R) Core(TM) i5-12400F (6 physical / 12 logical cores) |
| System RAM | `23.84 GB` (`25,600,196,608` bytes) |
| GPU | `NVIDIA GeForce GTX 1650` (**`4.0 GB` / `4,096 MiB` VRAM**, WDDM) |
| NVIDIA Driver / CUDA Driver | `610.88` / `13.3` (NVML backend: `pynvml`) |
| Python Runtime | `Python 3.13.18` (`.venv_gpu`), `PyTorch 2.14.1+cu126`, `Torchvision 0.29.1+cu126`, `CUDA Runtime 12.6`, `cuDNN 91002` (`cuda_available = True`) |
| CV & Tooling Libraries | `Ultralytics 8.4.117`, `huggingface-hub 2.6.0`, `OpenCV 5.0.0`, `NumPy 2.5.4`, `Pandas 3.1.2`, `Matplotlib 3.11.2`, `Seaborn 0.13.2`, `psutil 7.2.2`, `nvidia-ml-py 13.615.71`, `pytest 9.2.0` |

---

## 6. Baseline Results

### 6.1 Validation Baseline Summary (Zero-Shot Pretrained 2-Class Models, Clean Val `681` Images)

Complete metrics (`TP`, `FP`, `FN`, `P`, `R`, `F1`, `mAP50`, `mAP50-95`) for `E01` (`YOLOv8n`) and selected `E02` (`YOLO11s`) are tabulated in Section 3.2. Key diagnostic takeaways:
1. **Substantial Domain Gap to Local CCTV:** Selected `E02` (`YOLO11s`) achieves `mAP50 = 0.4475` and `mAP50-95 = 0.2254` zero-shot on clean scene-disjoint Validation, confirming strong headroom for domain-specific fine-tuning on our `9,028`-image Train split (`E03`).
2. **High False Positives & Missed Detections at Default Threshold (`conf = 0.25`):** `E02` produces `FP = 524` (`P = 0.4525`) and misses `FN = 291` ground-truth boxes (`R = 0.5981`, `F1 = 0.5152`), directly motivating Phase 07 failure analysis, Phase 08 fine-tuning (`E03`), threshold tuning (`E04`), and temporal smoothing (`E05`).

### 6.2 Hardware Performance Benchmark (Phase 06 — Pre-Upgrade `GTX 1650` Checkpoint; Pending Re-Run on New GPU)

> **Status Note:** Measured on the initial `NVIDIA GeForce GTX 1650 (4 GB)` via `scripts/run_benchmark.py` (`2026-12-08T06:46:08Z`) and saved in `results/benchmark/` (`benchmark_results.json`, `benchmark_summary.csv`, `benchmark_report.md`, `latency_comparison.png`). **Temporarily paused here — will be re-executed after GPU hardware upgrade.**

#### Latency & Throughput (`batch_size = 1`, `640x640`, `exclude_visualization = True`)

| Exp | Model | Device | Warmup | Repeats x Frames | Model Mean (ms) | Model p50 (ms) | Model p95 (ms) | Model p99 (ms) | Model FPS | E2E Mean (ms) | E2E FPS | Decode (ms) |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | `cuda:0` | 50 | 3x100 | 9.60 | 9.12 | 13.40 | 19.60 | **104.13** | 17.55 | 56.98 | 7.72 |
| `E01` | `yolov8n_fire_smoke` (YOLOv8n) | `cpu` | 10 | 3x30 | 30.60 | 30.12 | 35.08 | 36.63 | **32.68** | 40.82 | 24.50 | 8.57 |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | `cuda:0` | 50 | 3x100 | 16.17 | 16.11 | 18.31 | 19.50 | **61.83** | 24.38 | 41.03 | 7.68 |
| `E02` | `yolo11s_fire_smoke` (YOLO11s) | `cpu` | 10 | 3x30 | 72.76 | 70.33 | 92.25 | 105.40 | **13.74** | 82.96 | 12.05 | 8.56 |

#### Resource & NVML Telemetry

| Exp | Device | PyTorch Peak Alloc / Reserved (MB) | NVML VRAM Max (MB) | GPU Util Mean / Max (%) | GPU Temp Max (°C) | GPU Power Max (W) | CPU Util Mean (%) | Process RSS Max (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `E01` (YOLOv8n) | `cuda:0` | 29.57 / 40.0 | 1154.89 | 53.65 / 63.0 | 54.0 | 63.27 | 33.12 | 1834.29 |
| `E01` (YOLOv8n) | `cpu` | N/A | N/A | N/A | N/A | N/A | 74.46 | 1475.55 |
| `E02` (YOLO11s) | `cuda:0` | 105.09 / 130.0 | 1251.27 | 82.0 / 83.0 | 60.0 | 79.22 | 19.77 | 1872.89 |
| `E02` (YOLO11s) | `cpu` | N/A | N/A | N/A | N/A | N/A | 79.45 | 1589.83 |

**Key Deployment Insights (Pre-Upgrade `GTX 1650` Checkpoint):**
1. **Real-Time Margin on Entry-Level GPU (`GTX 1650 4 GB`):** Selected `E02` (`YOLO11s`) achieves **`61.83 FPS`** model-only (`p95 = 18.31 ms`) and **`41.03 FPS`** end-to-end — comfortably above 25–30 FPS CCTV requirements — while consuming only `130.0 MB` PyTorch reserved VRAM (`3.2%` of 4 GB; `1,251.27 MB` total NVML device VRAM including WDDM/CUDA context) at `60.0°C` / `79.22 W` peak.
2. **GPU vs CPU Trade-Off:** GPU acceleration provides a **`4.50×`** model-only speedup for `YOLO11s` (`61.83` vs `13.74 FPS`) and **`3.19×`** for `YOLOv8n` (`104.13` vs `32.68 FPS`). On CPU-only edge hardware, `YOLO11s` (`13.74 FPS` model-only, `12.05 FPS` E2E) falls short of 25 FPS real-time, whereas `YOLOv8n` (`32.68 FPS` model-only, `24.50 FPS` E2E) remains viable.
3. **Decode Bottleneck Share:** Reading and decoding 1080p JPEG frames takes `~7.7 ms/frame` (`31.5%` of E2E latency for `E02` and `44.0%` for `E01`), showing that hardware-accelerated RTSP/NVDEC decoding is critical when scaling to multi-camera deployments.

- **Frozen Test Split Baseline (`2,270` images):** *Not measured yet (frozen until Phase 08 optimization settings are finalized).*

---

## 7. Failure Case Analysis (Phase 07 — Clean Validation, `E02` YOLO11s; Checkpoint Pending GPU Upgrade Verification)

> **Status Note:** Initial failure analysis completed on `results/baseline/E02_yolo11s_fire_smoke_val` (`681` clean Validation images, `724` GT boxes, `conf >= 0.25`, `eval_iou = 0.50`) and saved in `results/failure_cases/E02_yolo11s_fire_smoke_val/`. **Paused before Phase 08 pending GPU hardware upgrade** (can be re-verified after the new GPU is installed).

Exact failure counts match Phase 05: **`FP = 524`** (`339` smoke, `185` fire; `50` distinct images exported) and **`FN = 291`** (`179` smoke, `112` fire; `50` distinct images exported). Artifacts: `fp_cases.csv`, `fn_cases.csv`, `failure_summary.json`, `failure_analysis.md`, `fp_top_grid.png`, `fn_top_grid.png`, `failure_breakdown.png`.

### 7.1 Quantitative FP/FN Taxonomy & Confidence Distribution

| False Positive Cause (`n = 524`) | Count | Share (%) | False Negative Cause (`n = 291`) | Count | Share (%) |
|---|---:|---:|---|---:|---:|
| `incorrect_bbox_localization` | **255** | **48.7%** | `incorrect_bbox_localization` | **144** | **49.5%** |
| `background_clutter` | 135 | 25.8% | `missed_detection_other` | 70 | 24.1% |
| `artificial_lighting` | 64 | 12.2% | `below_conf_threshold_near_miss` | **60** | **20.6%** |
| `low_contrast` | 46 | 8.8% | `low_contrast` | 7 | 2.4% |
| `small_fire_region` | 21 | 4.0% | `small_fire_region` | 4 | 1.4% |
| `small_or_distant_smoke` | 2 | 0.4% | `small_or_distant_smoke` | 3 | 1.0% |
| `incorrect_class_prediction` | 1 | 0.2% | `poor_illumination` | 2 | 0.7% |
| — | — | — | `incorrect_class_prediction` | 1 | 0.3% |

**FP Confidence Distribution (`n = 524`):**
- `0.25 – 0.40`: **`252` (`48.1%`)** — nearly half of all False Positives sit just above the default `0.25` threshold.
- `0.40 – 0.60`: `162` (`30.9%`)
- `0.60 – 0.80`: `101` (`19.3%`)
- `0.80 – 1.00`: `9` (`1.7%`)

Cross-class confusion (`fire` vs `smoke`) is negligible (`1` FP and `1` FN total). Conversely, **bounding-box localization mismatch accounts for nearly half of both FPs (`48.7%`) and FNs (`49.5%`)**, and `20.6%` of FNs (`60` boxes) are near-misses already localized at `IoU >= 0.50` with raw confidence in `[0.05, 0.25)`.

### 7.2 Error Concentration by Camera Site

| Site | Val Images | FP | FN | FP / Image | FN / Image |
|---|---:|---:|---:|---:|---:|
| `MS` | 39 | 69 | 31 | **1.77** | **0.79** |
| `ERBF` | 72 | 71 | 32 | 0.99 | 0.44 |
| `FWW` | 149 | 131 | 76 | 0.88 | 0.51 |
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

### 7.4 Evidence-Driven Phase 08–09 Optimization Plan *(To Execute After GPU Upgrade)*

1. **Priority 1 — Domain Fine-Tuning (`E03`):** Fine-tune `YOLO11s` on the leakage-free `9,028`-image Train split (with AMP and batch sizing adapted to the upgraded GPU VRAM). This directly targets the #1 error mode (`~49%` localization FP/FN mismatch) by aligning box regression to this dataset's full-plume annotation conventions, while exposing the model to indoor wall shadows (`ENB`), high-error sites (`MS`, `ERBF`, `FWW`, `GAH`), and diffuse haze.
2. **Priority 2 — Validation-Only Confidence Threshold Calibration (`E04`):** Sweep `conf` (`0.10–0.90`, step `0.05`) strictly on clean Validation to eliminate the `48.1%` low-confidence FPs (`0.25–0.40`) and balance the `20.6%` near-miss FNs (`< 0.25`).
3. **Priority 3 — Causal Temporal Smoothing (`E05`, Phase 09):** Apply strictly causal multi-frame confirmation (`2-of-3`, `3-of-5`, hysteresis, cooldown) on `Video_test` to suppress transient single-frame false spikes, recognizing that persistent static shadow FPs (`5393_SM_ENB`) must be mitigated by fine-tuning/hard-negatives rather than temporal smoothing alone.

---

## 8. Improvement Methods

*Not measured yet (Pending GPU upgrade, Phase 06–07 re-evaluation on the new GPU, followed by Phase 08 fine-tuning `E03`, Validation-only threshold tuning `E04`, and Phase 09 causal temporal smoothing `E05`).*

---

## 9. Before/After Results

*Not measured yet.*

---

## 10. Limitations and Future Work

Observed from completed Phases 01–07 checkpoint (to be updated after GPU upgrade and Phases 08–11):
1. **Absence of Negative Samples (`0%`):** Current labeled data lacks negative/hard-negative backgrounds, limiting ability to measure false alarms per hour from still-image splits alone; video evaluation (Phase 09) and targeted hard-negatives (Phase 08) are essential.
2. **Validation Domain Skew After Leakage Removal:** Clean Validation (`681` images) retains `29.4%` fire / `70.6%` smoke boxes and contains `0` COCO-small (`< 32² px²`) fire objects or parking-garage scenes; small-object generalization must therefore be carefully checked on the frozen Test set (`2,270` images, which contains both structured sites and `Inf*` small-fire sequences) during final evaluation.
3. **Pretrained Candidate Provenance & Licensing Gaps:** No compatible public 2-class `YOLO11n` checkpoint was available on Hugging Face (`TianchenGuan/FireSmockDetect-models` was smoke-only and excluded), and the verified 2-class `YOLO11s` replacement (`leeyunjai/yolo11-firedetect`) does not declare an explicit license or training dataset in its model card (inherits Ultralytics AGPL-3.0). Commercial deployment would require training from a verified license-compliant base weight.
4. **Annotation Inconsistency on Co-Occurring Fire/Smoke Frames (Verified in Phase 07):** Visual inspection of `fp_top_grid.png` confirmed that multiple `_FL_` clips (`3096_FL_VTSP`, `3789_FL_GAH`) contain prominent unlabeled smoke plumes above active fires. This penalizes valid smoke predictions as FPs and creates a dataset-imposed ceiling on zero-shot precision.
5. **CPU Real-Time & JPEG Decode Bottlenecks (Verified in Phase 06):** `YOLO11s` drops to `13.74 FPS` (`12.05 FPS` E2E) on CPU-only hardware, and 1080p JPEG disk decode consumes `~7.7 ms/frame` (`31.5%–44.0%` of E2E latency), requiring GPU/NPU acceleration or a lighter nano/INT8 model plus hardware video decoding for multi-stream edge deployment.
6. **Hardware Upgrade Pending (Pre-Upgrade `4 GB` VRAM & Disk Constraints):** Initial Phases 01–07 ran on `GTX 1650 (4 GB VRAM)` with ~`7.88 GB` free on `C:`. Execution is paused at Phases 06–07 pending GPU card replacement to enable faster fine-tuning (`E03`) and updated hardware telemetry on the target GPU.

---

## Appendix A — Reproducibility Commands, Artifacts & Verification

- **Empirical dHash Calibration (`results/dataset_analysis/duplicate_images.csv`):** Same-site match rate across raw Train/Val cross-split pairs: `Hamming=0`: `607/609 (99.7%)`, `1`: `1,294/1,303 (99.3%)`, `2`: `1,619/1,632 (99.2%)`, `3`: `1,822/1,846 (98.7%)`, `4`: `1,783/1,838 (97.0%)`, `5`: `1,743/1,824 (95.6%)`, `6`: `1,666/1,792 (93.0%)`. Threshold pinned to `<= 3` in `configs/data.yaml`.
- **Phase 02–03 Artifacts:** `results/dataset_analysis/*` (8 reports + 7 PNG figures), `data/manifests/*`, and `data/processed/fire_smoke/data.yaml`.
- **Phase 04–05 Artifacts (`results/baseline/`):** `model_metadata.json`, `model_comparison.csv`, `model_selection.md`, `baseline_summary.json`, and per-experiment directories `E01_yolov8n_fire_smoke_val/` and `E02_yolo11s_fire_smoke_val/` (each containing `metrics.json`, `raw_predictions.csv`, `raw_predictions.json`, and `config_snapshot.json`).
- **Phase 06 Artifacts (`results/benchmark/` — `GTX 1650` Checkpoint):** `benchmark_results.json`, `benchmark_summary.csv`, `benchmark_report.md`, and `latency_comparison.png`.
- **Phase 07 Artifacts (`results/failure_cases/E02_yolo11s_fire_smoke_val/` — Checkpoint):** `fp_cases.csv` (`524` rows), `fn_cases.csv` (`291` rows), `failure_summary.json`, `failure_analysis.md`, `fp_images/` (`50` images), `fn_images/` (`50` images), `fp_top_grid.png`, `fn_top_grid.png`, and `failure_breakdown.png`.
- **Exact Reproducible Commands Executed:**
  ```powershell
  # Phase 01 — Environment Validation (GPU stack)
  .\.venv_gpu\Scripts\python.exe scripts/check_environment.py

  # Phase 03 — Leakage-Safe Split (Option A)
  .\.venv\Scripts\python.exe scripts/prepare_dataset.py --apply-split --dataset-root "C:\Users\admin\Documents" --copy-mode hardlink --group-overrides data/manifests/manual_group_overrides.csv --resolve-val-leakage reallocate_to_train --exclude-missing-labels --skip-plots

  # Phase 04 — Verify & Download Pretrained 2-Class Candidates
  .\.venv_gpu\Scripts\python.exe scripts/download_models.py

  # Phase 05 — Validation-Only Baseline Comparison & Model Selection
  .\.venv_gpu\Scripts\python.exe scripts/run_baseline.py --split val

  # Phase 06 — Hardware Performance Benchmark (GPU vs CPU + NVML + psutil)
  .\.venv_gpu\Scripts\python.exe scripts/run_benchmark.py

  # Phase 07 — Validation Failure Case Analysis (Selected E02 YOLO11s)
  .\.venv_gpu\Scripts\python.exe scripts/run_failure_analysis.py --split val
  ```
- **Resume Checklist After GPU Card Upgrade:**
  ```powershell
  # 1. Refresh environment & new GPU telemetry
  .\.venv_gpu\Scripts\python.exe scripts/check_environment.py

  # 2. Re-run Phase 05–07 on the new GPU (optional for Phase 05/07 verification; required for Phase 06 benchmark)
  .\.venv_gpu\Scripts\python.exe scripts/run_baseline.py --split val
  .\.venv_gpu\Scripts\python.exe scripts/run_benchmark.py
  .\.venv_gpu\Scripts\python.exe scripts/run_failure_analysis.py --split val
  ```
- **Automated Test Verification:** `.\.venv_gpu\Scripts\python.exe -m pytest -v` — **`28 passed in 18.30s`** across `tests/test_benchmark_and_failure.py`, `tests/test_config.py`, `tests/test_dataset_audit.py`, `tests/test_dataset_split.py`, `tests/test_environment.py`, `tests/test_inference_integration.py`, `tests/test_metrics.py`, `tests/test_model_registry.py`, and `tests/test_yolo_utils.py`.
