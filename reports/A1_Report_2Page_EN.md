# Task A1 Technical Report — Improving Fire & Smoke Detection in Video

**Project:** `ORBRO-Fire-Smoke-Detection-A1` | **Task:** A1 (ORBRO Vina AI Engineer Assessment) | **Date:** `2026-12-09`  
**Measured Hardware:** Windows 11 · `Intel Core i5-10400F` (6C/12T) · `15.93 GB` RAM · `NVIDIA GeForce RTX 3060 (12 GB)` · Driver `610.88` · CUDA `12.6` · PyTorch `2.14.1+cu126` · Ultralytics `8.4.117` (`Python 3.14.5`)

> **Executive Summary:** **`0.8489` mAP50** on one-time Frozen Test (`2.10×` baseline `E02`) · **`-84.7%` FP** (`1,077 → 165`, `0` cross-class swaps) · **`38.95 / 35.03` FPS E2E** on `RTX 3060` (`130 MB` VRAM; `~75–95` FPS est. on `i9-12th + RTX 3080 Ti`) · **`-41.4%` to `-72.4%`** spurious video FP segments (`E05`, removing `100%` of fire FP bursts on `phone4`).

---

## 1. Dataset Analysis & Leakage Prevention

- **Labeled CCTV Image Dataset (`2` classes `0: fire`, `1: smoke`):** `11,979` valid image–label pairs (`12,411` boxes: `50.52%` fire / `49.48%` smoke; `28` unlabeled raw images removed; **`0%` negative samples**). Predominantly Full HD `1920×1080` (`87.1%`). Strong scale asymmetry: `fire` is compact (median `1.32%` image area; `281` boxes `< 32² px²`) whereas `smoke` is expansive (median `40.0%`, `p95 = 92.7%`).
- **Frame-Sequence Leakage Prevention:** Auditing the raw split uncovered `5,390` near-duplicate pairs (`dHash <= 3`, `98.7%–99.7%` same-camera precision) crossing Train and Val. All images were atomically grouped by video sequence + `SHA-256` + `dHash <= 3` into `3,735` independent clusters and cleanly split into **`9,028` Train (`75.4%`) / `1,488` Val (`12.4%`) / `1,463` Frozen Test (`12.2%`)** with **verified `0` leakage** ([Google Drive](https://drive.google.com/drive/u/0/folders/15QZNhozZ9G7zw8_CYWXShTeyDvOMzE3z)).
- **7 Real-World Videos (`Video_AI/a1_fire/`):** `3` factory CCTV H.264 `1920×1080@24fps` clips (`factory1–3`, `31.1s`) + `4` vertical handheld phone HEVC `1080×1920@30fps` clips (`phone1–4`, `283.1s`); **`9,239` frames (`314.24s`)** total, `11` visually verified GT hazard events (`data/ground_truth/video_events.csv`).

---

## 2. Evaluation Protocol, Model Selection & Hardware Performance

- **Standardized Protocol:** Fixed `640×640`, `batch=1`, `conf=0.25`, `eval_iou=0.50`, `nms_iou=0.70`, `seed=42`; COCO 101-point `mAP50`/`mAP50-95` from raw predictions (`conf >= 0.001`) via 1-to-1 per-class GT matching. The **Frozen Test (`1,463` images, `1,511` GT)** remained locked throughout model selection, fine-tuning, and threshold tuning, and was unlocked **exactly once** via `--confirm-frozen-test`.
- **Pretrained 2-Class Candidate Comparison on Clean Validation (`1,488` images, `1,551` GT):**

| Exp | Model (Hugging Face Source) | Params / Size | TP / FP / FN | P / R / F1 | mAP50 / mAP50-95 | Model / E2E FPS |
|---|---|---:|---:|---:|---:|---:|
| `E01` | `YOLOv8n` (`rabahdev/fire-smoke-yolov8n`) | `3.01M` / `5.94 MB` | `686 / 971 / 865` | `0.414 / 0.442 / 0.428` | `0.3181 / 0.1580` | `69.08 / 42.53` |
| **`E02`** | **`YOLO11s`** (`leeyunjai/yolo11-firedetect`) | `9.43M` / `18.33 MB` | **`869 / 1,133 / 682`** | **`0.434 / 0.560 / 0.489`** | **`0.4319 / 0.1965`** | `57.70 / 38.95` |

Selected **`E02` (`YOLO11s`)** for dominating every primary metric (`+0.1138 mAP50`, `fire AP50 = 0.4158` vs `0.1463`) while using only `130 MB` PyTorch reserved VRAM (`1.06%` of `12 GB`) and comfortably exceeding real-time `30 FPS`. *(Single-class repos such as `TianchenGuan/FireSmockDetect-models` were excluded prior to evaluation).*

![Figure 1: Detection Accuracy Progression (Val/Frozen Test) and YOLO11s Hardware Throughput](figures_2page_en/fig1_accuracy_and_benchmark.png)

- **Measured Hardware (`scripts/run_benchmark.py`, `CUDA sync + pynvml + psutil`):** `RTX 3060` static images: `17.33 ms` model (`57.70 FPS`) / `25.67 ms` E2E (`38.95 FPS`), `83.9 / 130.0 MB` VRAM, `36.7%` GPU Util, `60.0°C`, `59.5 W`, `1.44 GB` RAM; 7 videos: `35.03 FPS` E2E (`162 MB` VRAM, `37.2%` Util, `52.3 W`); CPU `i5-10400F`: `8.47 FPS` E2E (`83.9%` CPU).
- **`i9-12th + RTX 3080 Ti` Projection Basis:** `RTX 3080 Ti` provides `2.86×` CUDA cores (`10,240` vs `3,584`) and `2.53×` memory bandwidth (`912` vs `360 GB/s`); at `batch=1` (`640px`), practical speedup is `~1.9×–2.3×` (`~7.4–9.1 ms`, `~110–135 FPS` model due to kernel-launch overhead); paired with `i9-12th` cutting CPU decode latency from `~7.8 ms` to `~3.5–4.5 ms` → **`~75–95 FPS` E2E**.

---

## 3. Failure Analysis (`E02 → E03/E04`) & Improvement Strategy

![Figure 2: False Positive and False Negative Root-Cause Reduction on Validation](figures_2page_en/fig2_failure_reduction.png)

- **CCTV Error Diagnosis & Frozen Test Proof:** Localization shift (`533` FP / `323` FN) and background/lighting clutter dominated `E02`, with `50.2%` of FP falling in `[0.25, 0.40)`. On the one-time **Frozen Test (`1,463` images, `1,511` GT)**: `E02` (`773 TP / 1,077 FP / 738 FN`, `F1=0.4600`, `mAP50=0.4036`) → `E03` (`1,244 / 236 / 267`, `F1=0.8318`, `mAP50=0.8489`, `mAP50-95=0.5871`) → **`E04` Val-Locked `0.40/0.35`** (`1,218 / 165 / 293`, **`P=0.8807, R=0.8061, F1=0.8417`**, **`-84.7%` FP**, `0` class swaps). Val→Test drift is just `-0.0076 mAP50` (`0.8565 → 0.8489`). However, **micro-fires `< 32² px²`** (`51` Test boxes) still yielded **`0/51` TP** at `640px` (while medium boxes `32²–96² px²` jumped `2.8×` `mAP50`).

| Improvement Method | Cost & Runtime Overhead | Implementation Time | Expected & Achieved Impact |
|---|---|---|---|
| **`E03` — Domain Fine-Tuning** | Local GPU (`4.36 GB` VRAM), `$0` labeling, **`0 ms`** added latency | `74.69 min` (`30` ep, `batch=16`, `640px`, `AdamW`) | **Primary (CCTV):** Test `mAP50` `0.4036 → 0.8489`, `-78.3%` FP & `-63.9%` FN (Val), `-96.5%` lighting FP |
| **`E04` — Per-Class Thresholds** *(Val-only)* | **~0** (scalar post-filter, **`0 ms`** added latency) | `< 1 min` (`289` pairs swept on Val) | **Complementary:** Locked `fire=0.40 / smoke=0.35`, cuts extra `-30.1%` Test FP (`236 → 165`), Test `F1 = 0.8417` |
| **`E05` — Causal Temporal Smoothing** | **~0** (`k-of-n 5/10` + hysteresis `0.20` + `5s` cooldown) | `< 1 min` (`9,239` video frames) | **Video Stream:** Raises Frame F1 `0.8173 → 0.8323`, cuts `-41.4%` to `-72.4%` spurious FP segs, removes `100%` `phone4` fire FP |

---

## 4. Real-World 7-Video Evaluation (`Video_AI/a1_fire`) & Temporal Smoothing (`E05`)

| Configuration (`9,239` frames, `11` GT events) | Frame P | Frame R | Frame F1 | Neg FP (`FPR`) | Spurious FP Segs | Total Segs | Onset Delay | Any-Hazard F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E02_baseline_single_frame` (`0.25/0.25`) | 0.8844 | 0.7596 | 0.8173 | 875 (`9.06%`) | 145 | 676 | 4.67s | 0.8588 |
| `E05_E02_consecutive_3` *(strict)* | **0.8984** | 0.6982 | 0.7857 | **696 (`7.20%`)** | **40 (`-72.4%`)** | **264 (`-60.9%`)** | 5.43s | 0.8228 |
| **`E05_E02_k_of_n_5_of_10`** *(Selected)* | 0.8976 | **0.7759** | **0.8323** | 780 (`8.07%`) | 85 (`-41.4%`) | 466 | 5.43s | **0.8708** |
| `E04_finetuned_single_frame` (`0.40/0.35`) | 0.7166 | 0.0510 | 0.0953 | 178 (`1.84%`) | 7 | 105 | 1.08s | 0.1054 |

![Figure 3: Fire and Smoke Segment Detection Timelines Across 7 Real-World Videos](figures_2page_en/fig3_video_timelines.png)

- **Key Detected Segments (`E05` vs GT):** `factory1` (`fire 4.29–8.04s`, `smoke 5.50–8.04s`, `0` clean-bg FP), `factory2` (`smoke 2.96–8.04s`, `fire 4.42–8.04s`, `0` clean-bg FP), `factory3` (`smoke 11.96–15.04s` — removed all `12` early `0–1.2s` smoke FP frames; `fire 4.54–15.04s` includes orange PPE vest FP), `phone1–3` (`E05` tracks `97.5%` fire on `phone1`, whereas `E04` collapses to `0.4–1.2s`/clip), `phone4` (`fire = None` — eliminated `100%` of `8` fire FP bursts `9.34–13.54s`, preserved `smoke 0.17–26.60s`).

---

## 5. Visual Evidence: Failure Cases & Improvement Effects

![Figure 4: Real-Frame Visual Evidence — Orange PPE FP, E05 Temporal Filtering on factory3/phone4, and OOD Shift on phone1](figures_2page_en/fig4_visual_cases.png)

---

## 6. Key Limitations & Next-Step Improvement Roadmap

1. **OOD Domain Shift / Catastrophic Forgetting (`phone1–3`):** CCTV-only fine-tuning achieved `mAP50 = 0.8489` on Frozen Test but sharply reduced Recall on close-up vertical outdoor phone clips (`E04 Frame R = 0.0510`). → *Fix:* Multi-domain mixed fine-tuning (`30%` D-Fire/close-up + `70%` CCTV), lower `lr0 <= 0.001`, or partial backbone freezing.
2. **Zero Industrial Negative Samples (`0%`):** Triggers persistent false positives on orange reflective PPE vests (`factory3`) and yellow outdoor ground paint (`phone3`, `0–28s`). → *Fix:* Add `10–20%` clean background frames featuring orange/yellow PPE, industrial lamps, and welding sparks.
3. **Micro-Fires (`< 32² px²`, `0/51` TP at `640px`):** Distant early ignition compresses below `10.7 px`. → *Fix:* Train at `imgsz = 960` or apply tiled inference (`SAHI`) on wide-angle surveillance feeds.
4. **`_FL_` Smoke Label Consistency & Production Optimization:** Annotate dark smoke consistently on `_FL_` fire clips (preventing smoke suppression when fire is present), replace pretrained weights with clearly commercially licensed weights, and deploy **TensorRT FP16 + NVDEC hardware decode** (CPU decode currently accounts for `~30–40%` of E2E latency).

> **Accompanying Deliverables:** Full technical report (`reports/A1_Report_VI.md`), reproduction guide (`README.md`), AI usage log & retrospective (`reports/AI_Usage_Log.md`, `reports/AI_Retrospective.md`), verified references (`reports/References.md`), `4` side-by-side comparison demo videos (`results/demo_videos/*_compare_E02_vs_E05.mp4`), figure/PDF scripts (`scripts/build_2page_report_assets.py`, `scripts/render_2page_pdf.py`), and `37/37` unit tests (`pytest`).
