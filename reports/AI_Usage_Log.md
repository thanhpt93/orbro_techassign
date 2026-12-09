# AI Usage Log

This log records actual AI interactions used during development of `ORBRO-Fire-Smoke-Detection-A1`.
Do **not** invent or backfill interactions; append each real interaction as it occurs.

---

## Interaction 1 — Project Architecture & Stage 1 Foundation

- **Tool Name:** Antigravity (PyCharm JetBrains AI Agent)
- **Actual Model Name:** *(Record exact model identifier shown in your IDE session)*
- **Model Version:** *(If available)*
- **Date:** 2026-12-08
- **Purpose:** Inspect workspace and local hardware, scaffold the complete project directory structure, and implement Stage 1 modules (YAML configuration system, Phase 01 environment inspection, Phase 02 read-only dataset audit & visualizations, Phase 03 safe group-based dataset splitting, initial README, and pytest unit tests).
- **Prompt Summary:** Master specification prompt defining all 14 project phases, reproducibility constraints, non-fabrication policy, and First Execution Task (items 1–11).
- **AI Response Summary:** Detected actual local hardware (Windows 11 Pro, Intel Core i5-12400F, 24 GB RAM, NVIDIA GeForce GTX 1650 4 GB VRAM, Python 3.14.5 `.venv`), created the full directory layout, implemented `config.py`, `environment.py`, `dataset_audit.py`, `dataset_visualization.py`, `dataset_split.py`, utility modules (`hashing.py`, `io.py`, `yolo.py`), CLI entrypoints (`check_environment.py`, `prepare_dataset.py`, and stage-gated skeletons), documentation templates, and synthetic-fixture unit tests.
- **Accepted / Rejected Suggestions:** *(Candidate to review and confirm after inspecting generated code and test outputs.)*
- **Manual Verification Performed:** Executed `scripts/check_environment.py` and `pytest` against `.venv`; verified GPU detection via `nvidia-smi` and NVML; confirmed raw dataset path absence is surfaced as a blocker rather than fabricated.
- **Corrections Made:** *(Record any manual edits made after reviewing Stage 1 outputs.)*
- **Evidence / Test Results:** `results/environment/environment.json`, `results/environment/environment.md`, `pytest` (`15 passed in 6.13s`).

---

## Interaction 2 — Real Dataset Audit (12,007 Images), dHash Calibration & Split Ratio Fix

- **Tool Name:** Antigravity (PyCharm JetBrains AI Agent)
- **Actual Model Name:** *(Record exact model identifier shown in your IDE session)*
- **Model Version:** *(If available)*
- **Date:** 2026-12-08
- **Purpose:** Locate and audit the actual read-only local `fire&smoke` dataset, investigate image–label matching, class/size distribution, duplicates, negative samples, and Train/Val leakage, and propose a reproducible 80/20 group-based Train/Test split.
- **Prompt Summary:** Request to run complete dataset audit and reproducible 80/20 split proposal on actual local dataset without modifying raw files, generate all analysis artifacts, and run tests.
- **AI Response Summary:** Located dataset at `C:/Users/admin/Documents` (`10,784` Train, `1,223` Val, `label_map.txt`), parallelized single-pass image auditing, uncovered `28` missing labels (`Inf0_flame_22m_*`), `0` negative samples, `6` exact SHA-256 duplicates, `116` ambiguous `frame_*.jpg` images, domain shift (all `281` COCO-small fire boxes only in Train), and visually verified temporal/scene leakage between adjacent Train/Val clips (`0152_FL_FWW` vs `0153_FL_FWW`, 39s apart). Calibrated `dHash` threshold from `6` to `3` (`98.7%–99.7%` same-site precision) and fixed an asymmetric prefix-penalty bug in `dataset_split.py` that initially skewed Train/Test to `87.1%/12.9%`, restoring accurate `79.95%/20.05%` stratification.
- **Accepted / Rejected Suggestions:** Accepted empirical `dHash <= 3` calibration and symmetric lockstep stratification fix; retained safety gate blocking split materialization pending leakage decision.
- **Manual Verification Performed:** Visually inspected `annotated_samples.png` and side-by-side duplicate/edge-case pairs (`Hamming=0` vs `Hamming=6`, `Inf0_flame_22m_1080`, `frame_720` vs `frame_1000`); verified site-level Train/Test balance (`18.5%–21.7%` across all 8 sites) and `pytest -v`.
- **Corrections Made:** Updated `configs/data.yaml` (`near_duplicate_hamming_threshold: 3`), `configs/project.yaml` (`classes.verified: true`), `src/fire_smoke/dataset_audit.py` (threaded single-pass decode), `src/fire_smoke/dataset_split.py` (symmetric lockstep cost + site-family extraction), and added regression test in `tests/test_dataset_split.py`.
- **Evidence / Test Results:** `results/dataset_analysis/*` (8 reports + 7 PNG figures), `data/manifests/*`, `pytest -v` (`16 passed in 5.50s`).

---

## Interaction 3 — Negative-Sample Strategy & Phase 03 Option A Materialization

- **Tool Name:** Antigravity (PyCharm JetBrains AI Agent)
- **Actual Model Name:** *(Record exact model identifier shown in your IDE session)*
- **Model Version:** *(If available)*
- **Date:** 2026-12-08
- **Purpose:** Clarify YOLO negative-sample labeling conventions (empty 0-byte `.txt` vs `background` class), finalize Option A leakage-free splitting with atomic video-group closure, materialize `data/processed/fire_smoke` using NTFS hardlinks, and record verified Phase 01–03 findings in `reports/A1_Report.md`.
- **Prompt Summary:** Questions on whether to add negative samples and how to label background in YOLO, followed by confirmation of Option A (`reallocate_to_train`), baseline-first negative-sample workflow, and saving finalized dataset analysis & preparation results for reporting.
- **AI Response Summary:** Explained why YOLO uses empty `.txt` files (never a `background` class ID) and recommended running Baseline first before targeted Phase 08 hard-negatives. Caught and fixed a potential group-splitting bug in `reallocate_to_train` by implementing full transitive closure over `group_id`, SHA-256, and `dHash <= 3` (`542` Val images moved atomically, leaving `681` strictly clean Val images), added `--exclude-missing-labels` (`28` excluded), created `data/manifests/manual_group_overrides.csv` (`116` `frame_*.jpg` rows), materialized `data/processed/fire_smoke` via `hardlink` (preserving `7.25 GB` free on `C:`), verified `0` leakage across all 3 split pairs, and updated `reports/A1_Report.md` and `results/dataset_analysis/dataset_preparation_summary.md`.
- **Accepted / Rejected Suggestions:** Accepted Option A atomic reallocation, `hardlink` materialization, and baseline-first hard-negative workflow.
- **Manual Verification Performed:** Ran `pytest -v` (`17 passed in 6.94s`), executed `--apply-split` verification (`verified=True`, `test_set_frozen=True`), independently checked `train ∩ val`, `train ∩ test`, and `val ∩ test` (`0` group, `0` SHA-256, `0` `dHash <= 3` overlap), and dry-run verified `torch-2.14.1+cu126` wheel availability on Python `3.14.5`.
- **Corrections Made:** Upgraded `src/fire_smoke/dataset_split.py` (transitive closure + `exclude_missing_labels` + cross-pool duplicate clustering), `scripts/prepare_dataset.py`, and `tests/test_dataset_split.py`.
- **Evidence / Test Results:** `data/processed/fire_smoke/data.yaml`, `data/manifests/split_summary.json` (`manifest_hash: 95bf3128...`, `test_manifest_hash: 81364d9f...`), `reports/A1_Report.md`, `results/dataset_analysis/dataset_preparation_summary.md`, `pytest -v` (`17 passed in 6.94s`).

---

## Interaction 4 — Phase 04 & 05 Model Selection (GPU Setup, Strict 2-Class Screening & Clean Validation Evaluation)

- **Tool Name:** Antigravity (PyCharm JetBrains AI Agent)
- **Actual Model Name:** *(Record exact model identifier shown in your IDE session)*
- **Model Version:** *(If available)*
- **Date:** 2026-12-08
- **Purpose:** Configure a disk-efficient CUDA 12.6 GPU environment (`PyTorch 2.14.1+cu126` + `Ultralytics 8.4.117`), implement Phase 04–05 modules (`model_registry.py`, `metrics.py`, `inference.py`, `evaluate.py`, `download_models.py`, `run_baseline.py`), audit Hugging Face candidates, strictly exclude single-class/incompatible repos, evaluate verified 2-class candidates on clean Validation (`681` images), and populate Section 3 (`Model Selection`) of `reports/A1_Report.md`.
- **Prompt Summary:** Execute Section 3 (Model Selection) per `reports/A1_Report.md`, check whether any alternative 2-class `YOLO11n` checkpoint exists to replace `TianchenGuan/FireSmockDetect-models`, remove incomplete/single-class checkpoints so only verified 2-class models remain in evaluation, and streamline reported evaluation metrics to the 8 core metrics (`TP`, `FP`, `FN`, `P`, `R`, `F1`, `mAP50`, `mAP50-95`).
- **AI Response Summary:** Resolved a 2.62 GB pip download timeout & `C:` disk-space constraint by creating `.venv_gpu` (`Python 3.13.18`) inheriting existing local `torch==2.14.1+cu126` (`cuda=True`, `cuDNN 91002`) + `ultralytics==8.4.117` via `--system-site-packages` (saving ~5 GB disk space without modifying base conda envs). Programmatic audit caught inverted native classes on `rabahdev/fire-smoke-yolov8n` (`{0: smoke, 1: fire}` → `{0: 1, 1: 0}`) and confirmed that `TianchenGuan/FireSmockDetect-models` is strictly 1-class `smoke`-only across all 3 weights, while no standard 2-class public `YOLO11n` checkpoint exists on Hugging Face (`touati-kamel/fire_detection_model_yolov11n` uses a non-standard 5-class schema). Excluded all single-class/incompatible repos prior to evaluation, enforced strict 2-class compatibility in `evaluate.py`, promoted verified 2-class `leeyunjai/yolo11-firedetect/firedetect-11s.pt` (`YOLO11s`) to `E02`, and re-ran clean Validation evaluation (`E01` `YOLOv8n` vs `E02` `YOLO11s`, frozen Test untouched). Selected `E02` (`YOLO11s`, `TP=433, FP=524, FN=291, P=0.4525, R=0.5981, F1=0.5152, mAP50=0.4475, mAP50-95=0.2254`) over `E01` (`YOLOv8n`, `TP=418, FP=467, FN=306, P=0.4723, R=0.5773, F1=0.5196, mAP50=0.4139, mAP50-95=0.2141`).
- **Accepted / Rejected Suggestions:** Accepted `.venv_gpu` (`--system-site-packages`), automated class normalization, strict exclusion of single-class `TianchenGuan/FireSmockDetect-models` from evaluation, clean 2-class `E01` (`YOLOv8n`) vs `E02` (`YOLO11s`) comparison, and 8-metric reporting table.
- **Manual Verification Performed:** Verified `scripts/check_environment.py`, `scripts/download_models.py`, `scripts/run_baseline.py --split val`, frozen Test split CLI guard, single-class rejection unit test, and full `pytest -v` suite including end-to-end inference integration test.
- **Corrections Made:** Enforced `bool(m.get("compatible"))` filter in `src/fire_smoke/evaluate.py`, removed stale `E02_yolo11n_fire_smoke_val` / `E02b_yolo11s_fire_smoke_val` folders, added single-class rejection assertion in `tests/test_model_registry.py`, streamlined detection comparison tables to 8 metrics, and refreshed all baseline & report artifacts.
- **Evidence / Test Results:** `results/baseline/model_metadata.json`, `results/baseline/model_comparison.csv`, `results/baseline/model_selection.md`, `results/baseline/baseline_summary.json`, `reports/A1_Report.md`, `reports/References.md`, `pytest -v` (`25 passed`).

---

## Interaction 5 — Phase 06 Hardware Benchmark & Phase 07 Validation Failure Analysis

- **Tool Name:** Antigravity (PyCharm JetBrains AI Agent)
- **Actual Model Name:** *(Record exact model identifier shown in your IDE session)*
- **Model Version:** *(If available)*
- **Date:** 2026-12-08
- **Purpose:** Implement and execute Phase 06 GPU vs CPU hardware benchmarking (with CUDA sync, NVML VRAM/utilization/temperature/power, and psutil CPU/RSS telemetry) and Phase 07 Validation FP/FN failure case export, taxonomy classification, and visual root-cause inspection for selected baseline `E02` (`YOLO11s`), then update `reports/A1_Report.md` and unit tests.
- **Prompt Summary:** Confirmed continuation of the report pipeline after streamlining metrics to the 8 core detection metrics (`TP`, `FP`, `FN`, `P`, `R`, `F1`, `mAP50`, `mAP50-95`).
- **AI Response Summary:** Implemented `src/fire_smoke/benchmark.py`, `scripts/run_benchmark.py`, `src/fire_smoke/failure_analysis.py`, `scripts/run_failure_analysis.py`, and `tests/test_benchmark_and_failure.py`. Executed Phase 06 benchmark on `cuda:0` (`GTX 1650 4 GB`) and `cpu` (`i5-12400F`): `E02` (`YOLO11s`) reached `61.83 FPS` model-only (`p95=18.31 ms`, `41.03 FPS` E2E, `130 MB` PyTorch reserved VRAM, `60°C`, `79.22 W`) vs `13.74 FPS` on CPU (`4.50×` GPU speedup), while `E01` (`YOLOv8n`) reached `104.13 FPS` GPU (`56.98 FPS` E2E) and `32.68 FPS` CPU (`3.19×` speedup), with 1080p JPEG decode taking `~7.7 ms/frame`. Executed Phase 07 on `E02` clean Validation (`FP=524`, `FN=291`), showing `incorrect_bbox_localization` is the #1 error cause (`48.7%` of FPs, `49.5%` of FNs), `48.1%` of FPs lie in `[0.25, 0.40)`, and `20.6%` of FNs are near-misses in `[0.05, 0.25)`. Visual inspection of `fp_top_grid.png` and `fn_top_grid.png` identified four concrete root causes: tight-plume vs full-haze GT box mismatch, unlabeled co-occurring smoke on `_FL_` clips (`3096_FL_VTSP`, `3789_FL_GAH`), persistent static studio-wall shadows (`5393_SM_ENB`), and 100%-frame diffuse haze / dark indoor misses (`0217_SM_ENB`, `0275_SM_FWW`). Updated Sections 6.2, 7, 10, and Appendix A of `reports/A1_Report.md`.
- **Accepted / Rejected Suggestions:** Accepted clean GPU/CPU benchmark protocol (`exclude_visualization=True`), automated FP/FN taxonomy + direct visual inspection, and evidence-driven Phase 08 priority order (fine-tuning `E03` -> Val threshold tuning `E04` -> Phase 09 causal temporal smoothing `E05`).
- **Manual Verification Performed:** Visually inspected `results/benchmark/latency_comparison.png`, `results/failure_cases/E02_yolo11s_fire_smoke_val/fp_top_grid.png`, `fn_top_grid.png`, and `failure_breakdown.png`; verified exact FP/FN count parity (`524` / `291`) with Phase 05 metrics; executed full `pytest -v` test suite.
- **Corrections Made:** Added `tests/test_benchmark_and_failure.py` (3 new unit tests covering percentile/FPS calculation, site-code extraction, and FP/FN taxonomy tagging) and updated `reports/A1_Report.md` while strictly preserving the user's 8-metric reporting table.
- **Evidence / Test Results:** `results/benchmark/{benchmark_results.json,benchmark_summary.csv,benchmark_report.md,latency_comparison.png}`, `results/failure_cases/E02_yolo11s_fire_smoke_val/{fp_cases.csv,fn_cases.csv,failure_summary.json,failure_analysis.md,fp_top_grid.png,fn_top_grid.png,failure_breakdown.png}`, `reports/A1_Report.md`, `pytest -v` (`28 passed in 18.30s`).

---

## Interaction 6 — RTX 3060 (12 GB) Environment Setup & Phases 03–07 Re-Verification

- **Tool Name:** Antigravity (PyCharm JetBrains AI Agent)
- **Actual Model Name:** *(Record exact model identifier shown in your IDE session)*
- **Model Version:** *(If available)*
- **Date:** 2026-12-08
- **Purpose:** Set up and verify the Python + CUDA GPU environment on the upgraded `NVIDIA GeForce RTX 3060 (12 GB)` workstation (`i5-10400F`, Windows 11), assemble the downloaded 3-part `fire&smoke` archive non-destructively into `data/raw/fire&smoke`, re-execute Phases 03, 04, 05, 06, and 07 on the target hardware, and update `reports/A1_Report.md` with verified measurements.
- **Prompt Summary:** Understand the project, configure an appropriate environment, review what Phase 06 and Phase 07 require, handle the 3 downloaded Google Drive dataset folders under `data/raw/`, re-run Phases 03–07 on the RTX 3060 workstation, and update the technical report.
- **AI Response Summary:** Configured PyCharm `.venv` (`Python 3.14.5`) with all pinned `requirements.txt` packages (`torch==2.14.1+cu126`, `torchvision==0.29.1+cu126`, `ultralytics==8.4.117`, `opencv-python==5.0.0`, `nvidia-ml-py==13.615.71`, editable package `orbro-fire-smoke-detection-a1`) and verified CUDA execution on `RTX 3060 (12 GB)`. Downloaded and SHA-256 verified both 2-class pretrained models (`yolov8n_fire_smoke`, `yolo11s_fire_smoke`). Merged the 3 downloaded Google Drive archive folders under `data/raw/` into `data/raw/fire&smoke` via NTFS hardlinks (`23,986` links, `0` collisions, original folders untouched), materialized `data/processed/fire_smoke` (`9,028` train / `681` val / `2,270` test, `verified=True`, `0` leakage), re-ran Phase 05 baseline validation (`E02` `YOLO11s`: `TP=433, FP=525, FN=291, P=0.4520, R=0.5981, F1=0.5149, mAP50=0.4476, mAP50-95=0.2253`), Phase 06 hardware benchmark (`E02` `cuda:0`: `57.70 FPS` model-only, `38.95 FPS` E2E, `36.68%` mean GPU util, `130 MB` PyTorch reserved VRAM / `12 GB`, `59.5 W`; `cpu`: `9.65 FPS`, `5.98×` GPU speedup), and Phase 07 failure analysis (`FP=525`, `FN=291`, `50` FP / `50` FN overlays exported). Updated `reports/A1_Report.md` and ran the complete `pytest -v` test suite (`28 passed`).
- **Accepted / Rejected Suggestions:** Accepted non-destructive hardlink merge of the 3 Google Drive archive folders, full re-verification of Phases 03–07 on `RTX 3060 (12 GB)`, and full report update.
- **Manual Verification Performed:** Verified `pip check` (`No broken requirements found`), CUDA tensor smoke test, `scripts/check_environment.py`, `scripts/download_models.py`, `scripts/prepare_dataset.py --apply-split`, `scripts/run_baseline.py --split val`, `scripts/run_benchmark.py`, `scripts/run_failure_analysis.py --split val`, and `pytest -v` (`28 passed in 19.95s`).
- **Corrections Made:** Updated `reports/A1_Report.md` Sections 2.2, 3.2, 3.3, 5, 6.1, 6.2, 7, 8, 10, and Appendix A from the pre-upgrade `GTX 1650` checkpoint to the newly verified `RTX 3060 (12 GB)` measurements.
- **Evidence / Test Results:** `results/environment/{environment.json,environment.md}`, `data/manifests/split_summary.json`, `results/baseline/{model_metadata.json,model_comparison.csv,model_selection.md,baseline_summary.json}`, `results/benchmark/{benchmark_results.json,benchmark_summary.csv,benchmark_report.md,latency_comparison.png}`, `results/failure_cases/E02_yolo11s_fire_smoke_val/*`, `reports/A1_Report.md`, `pytest -v` (`28 passed in 19.95s`).

---

## Interaction 7 — Phase 08 Domain Fine-Tuning (`E03`), Validation Threshold Calibration (`E04`) & Before/After Report

- **Tool Name:** Antigravity (PyCharm JetBrains AI Agent)
- **Actual Model Name:** *(Record exact model identifier shown in your IDE session)*
- **Model Version:** *(If available)*
- **Date:** 2026-12-08
- **Purpose:** Implement and execute Phase 08 Method 1 (`E03` domain fine-tuning of `YOLO11s` with `imgsz=640, epochs=30, batch=16` on `RTX 3060 12 GB`) and Method 2 (`E04` Validation-only global & per-class confidence threshold calibration, plus `E02_thr` threshold-only ablation), run post-training failure analysis (`E03`), verify the full `pytest` suite, and update Sections 8, 9, 10, and Appendix A of `reports/A1_Report.md`.
- **Prompt Summary:** Explain what Phase 08 involves, then directly implement and execute Phase 08 with `imgsz=640, epochs=30, batch=16`.
- **AI Response Summary:** Updated `configs/training.yaml` (`batch=16`, `epochs=30`, `imgsz=640`, OOM fallback `[16, 8, 4, 2, 1]`), implemented `src/fire_smoke/train.py` (with absolute-path `dataset_resolved.yaml`, OOM batch fallback, `--resume` recovery, `HardwareMonitor` telemetry, training-curve plotting, and automatic Phase 05 clean Validation evaluation), `scripts/run_training.py`, `src/fire_smoke/threshold_tuning.py`, `scripts/run_optimization.py`, and 4 unit tests in `tests/test_training_and_tuning.py`. Completed all 30/30 epochs of `E03` (resumed cleanly after Epoch 3 via detached `Win32_Process` to avoid the 600s shell timeout; total `4,481.2s` / `74.69 min`, peak PyTorch VRAM `3,828.5 MB` alloc / `4,360.0 MB` reserved, max GPU temp `69.0°C`, `0` OOM). Clean Validation improved dramatically (`E02 -> E03 @0.25`): `TP: 433 -> 618`, `FP: 525 -> 136 (-74.1%)`, `FN: 291 -> 106 (-63.6%)`, `P: 0.4520 -> 0.8196`, `R: 0.5981 -> 0.8536`, `F1: 0.5149 -> 0.8363`, `mAP50: 0.4476 -> 0.8366`, `mAP50-95: 0.2253 -> 0.5752 (2.55×)`, `0` cross-class confusion. Executed `E04` Validation-only threshold calibration (`E04` per-class `{fire: 0.40, smoke: 0.35}` reached `TP=603, FP=95 (-81.9% vs E02), FN=121, P=0.8639, R=0.8329, F1=0.8481`), plus `E02_thr` ablation (`F1=0.5241`) confirming domain fine-tuning drives the primary gain. Re-ran Phase 07 failure analysis on `E03` (`artificial_lighting` FP `64->2`, `low_contrast` FP `46->2`, `background_clutter` FP `136->23`, `incorrect_bbox_localization` FP `255->107` & FN `144->53`, `ENB` site `64 FP/40 FN -> 8 FP/1 FN`). Updated `reports/A1_Report.md` and confirmed frozen Test (`2,270` images) remains untouched.
- **Accepted / Rejected Suggestions:** Accepted `imgsz=640, epochs=30, batch=16` configuration, `--resume` checkpoint recovery via detached `Win32_Process`, `E04` per-class `{fire: 0.40, smoke: 0.35}` operating point, and `E03` post-training failure analysis.
- **Manual Verification Performed:** Visually inspected `training_curves.png`, `threshold_curves.png`, and `E03` `failure_breakdown.png`; verified exact SHA-256 of `E03_yolo11s_fire_smoke_finetuned_640_best.pt`, verified metric parity across `training_summary.json`, `threshold_tuning_summary.json`, and `failure_summary.json`; ran full `pytest -v` suite (`32 passed in 23.29s`).
- **Corrections Made:** Fixed checkpoint inspection import in `src/fire_smoke/train.py` (`inspect_loaded_yolo_checkpoint`), added `--resume` support for uninterrupted 30-epoch training, and updated `reports/A1_Report.md` Sections 8, 9, 10, and Appendix A.
- **Evidence / Test Results:** `models/finetuned/E03_yolo11s_fire_smoke_finetuned_640_best.pt`, `results/training/E03_yolo11s_fire_smoke_640/*`, `results/optimized/E04_E03_yolo11s_fire_smoke_finetuned_640_val/*`, `results/optimized/E02_thr_E02_yolo11s_fire_smoke_val/*`, `results/failure_cases/E03_yolo11s_fire_smoke_finetuned_640_val/*`, `reports/A1_Report.md`, `pytest -v` (`32 passed in 23.29s`).

---

## Interaction 8 — Dataset Section Restructure & Leakage-Free Val/Test Rebalancing (`--balance-val-test`)

- **Tool Name:** Antigravity (PyCharm JetBrains AI Agent)
- **Actual Model Name:** *(Record exact model identifier shown in your IDE session)*
- **Model Version:** *(If available)*
- **Date:** 2026-12-09
- **Purpose:** Restructure Section 2 of `reports/A1_Report.md` into Dataset Introduction, Download Link / local upload-ready folders, and Dataset Description; rebalance `val` (`681`) and `test` (`2,270`) into equal sizes without modifying `train` (`9,028`) or re-training `E03`; add `--eval-only` helper to `scripts/run_training.py`.
- **Prompt Summary:** Update dataset section of `reports/A1_Report.md` (self-collected personal development intro, Google Drive download link slot & verified local `train`/`val`/`test` folders, detailed dataset description), then rebalance the `val`/`test` split while preserving `train` (`9,028`) and zero leakage.
- **AI Response Summary:** Implemented `--balance-val-test` in `src/fire_smoke/dataset_split.py` and `scripts/prepare_dataset.py` (keeping `train` bit-for-bit identical and moving `807` group-atomic images from untouched `test` into `val`), added `--eval-only` to `src/fire_smoke/train.py` and `scripts/run_training.py` for fast Val-only `E03` re-evaluation without re-training, added regression unit test in `tests/test_dataset_split.py`, materialized the balanced dataset via NTFS hardlinks (`train=9,028` [75.37%], `val=1,488` [12.42%], `test=1,463` [12.21%]), verified exact Train filename SHA-256 parity (`79de02a3...`) and `0` group/`0` SHA-256/`0` `dHash <= 3` leakage across all three split pairs, updated `reports/A1_Report.md`, and ran full `pytest -v`.
- **Accepted / Rejected Suggestions:** Accepted Train-preserving Val/Test rebalancing (`~75.4% / 12.4% / 12.2%`) over full re-split to avoid 75-minute `E03` re-training while keeping `0` leakage.
- **Manual Verification Performed:** Verified `train` sorted-filename SHA-256 before vs after (`True`), independent 3-way group/SHA-256/`dHash <= 3` overlap check (`0/0/0` across all 3 pairs), folder file counts and sizes under `data/processed/fire_smoke/`, and full `pytest -v` (`33 passed in 38.75s`).
- **Corrections Made:** Updated `src/fire_smoke/dataset_split.py`, `scripts/prepare_dataset.py`, `src/fire_smoke/train.py`, `scripts/run_training.py`, `tests/test_dataset_split.py`, `reports/A1_Report.md`, and `data/manifests/*`.
- **Evidence / Test Results:** `data/processed/fire_smoke/{train,val,test,data.yaml}`, `data/manifests/split_summary.json` (`manifest_hash: 23155146...`, `test_manifest_hash: 20208695...`), `reports/A1_Report.md`, `pytest -v` (`33 passed in 38.75s`).

---

## Interaction 9 — *(Pending Real Interaction)*

- **Tool Name:**
- **Actual Model Name:**
- **Model Version:**
- **Date:**
- **Purpose:**
- **Prompt:**
- **AI Response Summary:**
- **Accepted / Rejected Suggestions:**
- **Manual Verification Performed:**
- **Corrections Made:**
- **Evidence / Test Results:**
