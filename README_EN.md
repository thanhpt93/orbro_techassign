# ORBRO-Fire-Smoke-Detection-A1

**Assessment:** ORBRO Vina AI Engineer Technical Assessment — **Task A1: Improving Fire & Smoke Detection Performance in Video**  
**Main Report (2-Page A4):** [`A1_Report_2Page_EN.pdf`](reports/A1_Report_2Page_EN.pdf) (EN) · [`A1_Report_2Page_KO.pdf`](reports/A1_Report_2Page_KO.pdf) (KO)  
**Full Technical Report (Detailed Appendix):** [`reports/A1_Report_Full.md`](reports/A1_Report_Full.md)  
**Supporting Reports:** [`AI_Usage_Log.md`](reports/AI_Usage_Log.md) · [`AI_Retrospective.md`](reports/AI_Retrospective.md) · [`References.md`](reports/References.md)

A modular, fully reproducible Python pipeline for leakage-free dataset auditing, 2-class (`0: fire`, `1: smoke`) model selection, GPU/CPU hardware benchmarking, FP/FN failure analysis, domain fine-tuning (`E03`), per-class threshold tuning (`E04`), independent one-time verification on Frozen Test (`1,463` images), and real-world evaluation on 7 videos with causal temporal smoothing (`E05`).

> **Integrity Principle:** All reported numbers were directly measured on local data and hardware (`NVIDIA GeForce RTX 3060 12 GB`). Raw data remains strictly read-only; the **Frozen Test (`1,463` images)** stayed locked throughout development and was unlocked exactly once at the end via `--confirm-frozen-test` using thresholds locked from Validation.

---

## 1. Project Directory Structure

```text
ORBRO-Fire-Smoke-Detection-A1/
├── README.md                           # Setup, execution & reproduction guide
├── requirements.txt                    # Version-pinned dependencies
├── pyproject.toml                      # Package configuration (orbro-fire-smoke-detection-a1)
├── configs/                            # All parameters (project, data, models, training, evaluation, temporal)
├── data/
│   ├── raw/fire&smoke/                 # Original raw dataset (read-only)
│   ├── processed/fire_smoke/           # Leakage-free clean split: train (9,028) / val (1,488) / test (1,463) + data.yaml
│   ├── ground_truth/video_events.csv   # Visually verified GT for 11 fire/smoke events across 7 videos
│   └── manifests/                      # split_manifest.csv, split_summary.json, leakage_report.csv, manual_group_overrides.csv
├── Video_AI/a1_fire/                   # 7 task-provided real-world videos (factory1–3.mp4, phone1–4.mp4)
├── models/
│   ├── pretrained/                     # SHA-256 verified E01 (YOLOv8n) & E02 (YOLO11s)
│   └── finetuned/                      # E03_yolo11s_fire_smoke_finetuned_640_best.pt
├── src/fire_smoke/                     # Core package (audit, split, metrics, evaluate, benchmark, failure_analysis, train, threshold_tuning, temporal_smoothing, video_evaluation)
├── scripts/                            # Windows/PowerShell CLI per phase (all support --help)
├── tests/                              # Automated pytest suite (11 files, 37 tests passed)
├── results/
│   ├── environment/                    # Measured hardware/software environment report
│   ├── dataset_analysis/               # Dataset audit reports & plots
│   ├── baseline/                       # Validation comparison E01 vs E02
│   ├── benchmark/                      # FPS / VRAM / GPU Util / CPU / RAM benchmark & plots
│   ├── failure_cases/                  # FP/FN root-cause analysis & fp_top_grid.png / fn_top_grid.png (E02 & E03)
│   ├── training/                       # E03 training outputs (30 epochs) & training_curves.png
│   ├── optimized/                      # E04 threshold sweep (Val-only) & threshold_curves.png
│   ├── frozen_test/                    # One-time Frozen Test verification (E02 vs E03 vs E04)
│   ├── video_evaluation/               # 7-video evaluation, detected_segments.csv, temporal_comparison.csv, video_timeline_comparison.png
│   └── demo_videos/                    # 4 side-by-side comparison demo videos E02 vs E05 (*_compare_E02_vs_E05.mp4)
└── reports/
    ├── A1_Report_2Page_EN.pdf          # Main 2-page A4 report — English (submission-ready PDF)
    ├── A1_Report_2Page_KO.pdf          # Main 2-page A4 report — Korean (submission-ready PDF)
    ├── A1_Report_Full.md               # Full technical report (Detailed Appendix)
    ├── figures_2page_en/               # 4 publication figures at 300 DPI (English)
    ├── AI_Usage_Log.md                 # AI usage log (11 real interaction sessions)
    ├── AI_Retrospective.md             # AI usage retrospective
    └── References.md                   # Verified references with URLs & access dates
```

---

## 2. Verified Execution Environment

Automatically captured via `scripts/check_environment.py` (`results/environment/environment.json`):

| Component | Measured Version / Configuration |
|---|---|
| Operating System | Windows 11 (`Windows-11-10.0.26100-SP0`, AMD64) |
| CPU / RAM | `Intel(R) Core(TM) i5-10400F @ 2.90GHz` (`6` cores / `12` threads) · `15.93 GB` RAM |
| GPU / Driver / CUDA | `NVIDIA GeForce RTX 3060 (12 GB VRAM)` · Driver `610.88` · CUDA Driver `13.3` · CUDA Runtime `12.6` · cuDNN `91002` |
| Python / Deep Learning | `Python 3.14.5` (`.venv`) · `PyTorch 2.14.1+cu126` · `Torchvision 0.29.1+cu126` · `Ultralytics 8.4.117` |
| Core Libraries | `opencv-python 5.0.0`, `numpy 2.5.4`, `pandas 3.1.2`, `matplotlib 3.11.2`, `nvidia-ml-py 13.615.71`, `psutil 7.2.2`, `pytest 9.2.0` |

---

## 3. Environment Setup (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch CUDA 12.6 (for NVIDIA GPU) and pinned dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt

# 3. Install local package in editable mode
pip install -e . --no-deps

# 4. Verify hardware & confirm CUDA GPU availability
.\.venv\Scripts\python.exe scripts/check_environment.py
```

---

## 4. Dataset Download & Preparation

- **Cleaned leakage-free dataset (pre-split `train`/`val`/`test` + `data.yaml`, `11,979` images):**  
  `https://drive.google.com/drive/u/0/folders/15QZNhozZ9G7zw8_CYWXShTeyDvOMzE3z`  
  Extract into `data/processed/fire_smoke/` to run training, evaluation, and verification directly (or place raw images under `data/raw/fire&smoke/` to re-run the auditing and splitting pipeline).
- **7 real-world evaluation videos:** Place in `Video_AI/a1_fire/` (`factory1–3.mp4`, `phone1–4.mp4`).

---

## 5. Commands to Reproduce All Measured Results

Run sequentially from the repository root (global fixed seed `42` across the entire pipeline):

```powershell
# 1. Check hardware/software environment
.\.venv\Scripts\python.exe scripts/check_environment.py

# 2. Audit & create leakage-free balanced split (9,028 Train / 1,488 Val / 1,463 Test)
.\.venv\Scripts\python.exe scripts/prepare_dataset.py --apply-split --dataset-root "C:\project\orbro_techassign\data\raw\fire&smoke" --copy-mode hardlink --group-overrides data/manifests/manual_group_overrides.csv --resolve-val-leakage reallocate_to_train --exclude-missing-labels --balance-val-test --skip-plots

# 3. Download & SHA-256 verify both pretrained 2-class models (E01 YOLOv8n, E02 YOLO11s)
.\.venv\Scripts\python.exe scripts/download_models.py

# 4. Baseline evaluation & model selection on Validation (1,488 Val images)
.\.venv\Scripts\python.exe scripts/run_baseline.py --split val

# 5. Hardware inference benchmark: FPS, VRAM, GPU Util, CPU, RAM (RTX 3060 vs CPU i5-10400F)
.\.venv\Scripts\python.exe scripts/run_benchmark.py

# 6. Baseline E02 FP/FN failure analysis on Validation
.\.venv\Scripts\python.exe scripts/run_failure_analysis.py --split val

# 7. Domain fine-tuning E03 (YOLO11s, 640px, 30 epochs, batch=16) & Val evaluation
.\.venv\Scripts\python.exe scripts/run_training.py --confirm-training --imgsz 640 --epochs 30 --batch 16
.\.venv\Scripts\python.exe scripts/run_training.py --eval-only

# 8. Per-class threshold tuning E04 on Validation (fire=0.40, smoke=0.35)
.\.venv\Scripts\python.exe scripts/run_optimization.py

# 9. Post-fine-tuning FP/FN failure analysis (E03) for Before/After comparison
.\.venv\Scripts\python.exe scripts/run_failure_analysis.py --experiment-dir results/training/E03_yolo11s_fire_smoke_640/eval_val --split val

# 10. One-time final verification on Frozen Test (1,463 images, Val-locked thresholds)
.\.venv\Scripts\python.exe scripts/run_frozen_test.py --confirm-frozen-test

# 11. 7-video real-world evaluation, segment detection, causal temporal smoothing E05 & 4 demo videos
.\.venv\Scripts\python.exe scripts/run_video_evaluation.py --videos-dir Video_AI/a1_fire --ground-truth data/ground_truth/video_events.csv

# 12. Rebuild 4 figures at 300 DPI & render 2-page A4 PDF reports (English & Korean)
.\.venv\Scripts\python.exe scripts/build_2page_report_assets.py --lang en
.\.venv\Scripts\python.exe scripts/render_2page_pdf.py --lang en
.\.venv\Scripts\python.exe scripts/build_2page_report_assets.py --lang ko
.\.venv\Scripts\python.exe scripts/render_2page_pdf.py --lang ko

# 13. Run full automated unit test suite (11 files, 37 tests)
.\.venv\Scripts\pytest.exe -v
```

---

## 6. Summary of Verified Results (`RTX 3060 12 GB`)

| Evaluation Scope | Configuration / Operating Point | P | R | F1 | mAP50 | mAP50-95 | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **Validation (`1,488` images)** | `E02` Baseline (`0.25/0.25`) | 0.4341 | 0.5603 | 0.4892 | 0.4319 | 0.1965 | Selected `YOLO11s` over `E01` (`mAP50=0.3181`) |
| **Validation (`1,488` images)** | `E03` Fine-Tuned (`0.25/0.25`) | 0.8414 | 0.8414 | 0.8414 | **0.8565** | **0.5717** | `-78.3%` FP, `-63.9%` FN |
| **Validation (`1,488` images)** | **`E04` Per-Class (`0.40/0.35`)** | **0.8764** | 0.8227 | **0.8487** | **0.8565** | **0.5717** | `-84.1%` total FP (`1,133 -> 180`), `0 ms` overhead |
| **Frozen Test (`1,463` images)** | `E02` Baseline (`0.25/0.25`) | 0.4178 | 0.5116 | 0.4600 | 0.4036 | 0.1818 | Never accessed during training/tuning |
| **Frozen Test (`1,463` images)** | **`E04` Val-Locked (`0.40/0.35`)** | **0.8807** | 0.8061 | **0.8417** | **0.8489** | **0.5871** | Tight Val generalization (`-0.0076 mAP50`), `-84.7%` FP |
| **7 Videos (`9,239` frames)** | `E02` Single-Frame (`0.25/0.25`) | 0.8844 | 0.7596 | 0.8173 | — | — | `59.06 FPS` model / `35.03 FPS` E2E, `145` Spur FP |
| **7 Videos (`9,239` frames)** | **`E05` (`E02 + k_of_n_5_of_10`)** | **0.8976** | **0.7759** | **0.8323** | — | — | `Any-Hazard F1=0.8708`, `-41.4%` Spur FP (`-72.4%` with `consecutive_3`), removes `100%` `phone4.mp4` fire FPs |

- **Automated Unit Tests:** `.\.venv\Scripts\pytest.exe -v` → **`37/37 passed`** across 11 test files.
