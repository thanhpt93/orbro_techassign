# ORBRO-Fire-Smoke-Detection-A1

**Assessment:** ORBRO Vina AI Engineer Technical Assessment  
**Selected Task:** A1 – Improve the performance of fire and smoke detection in video

A modular, reproducible Python pipeline for auditing, splitting, benchmarking, evaluating, fine-tuning, and optimizing real-world fire and smoke video surveillance detectors.

> **Integrity & Reproducibility Policy:** All reported metrics must originate from real executions on the verified dataset and hardware. Raw dataset files are strictly read-only and are never modified, moved, or deleted.

---

## 1. Project Structure

```text
ORBRO-Fire-Smoke-Detection-A1/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── configs/
│   ├── project.yaml
│   ├── data.yaml
│   ├── models.yaml
│   ├── training.yaml
│   ├── evaluation.yaml
│   └── temporal.yaml
├── data/
│   ├── raw/                  # Place read-only fire&smoke dataset here (or override via --dataset-root)
│   ├── processed/            # Materialized Train/Val/Test split + data.yaml
│   ├── videos/               # Local MP4/AVI surveillance videos
│   ├── ground_truth/         # Video event Ground Truth CSV templates
│   └── manifests/            # split_manifest.csv, split_summary.json, leakage_report.csv, dataset_checksums.csv
├── models/
│   ├── pretrained/
│   ├── finetuned/
│   └── exported/
├── src/fire_smoke/           # Modular Python package (config, environment, audit, split, evaluation, ...)
├── scripts/                  # Windows-compatible CLI entrypoints (all support --help)
├── tests/                    # pytest unit test suite (synthetic fixtures only)
├── results/                  # Measured artifacts, figures, benchmarks, failure cases, demo videos
├── reports/                  # A1_Report.md, AI_Usage_Log.md, AI_Retrospective.md, References.md
└── logs/                     # Execution logs
```

---

## 2. Hardware & Software Requirements

- **OS:** Windows 11 (CPU and CUDA GPU execution supported; device provenance is recorded separately)
- **Python:** >= 3.11 (local workspace `.venv` verified on Python 3.14.5; verify PyTorch CUDA wheel support for your interpreter before installing ML dependencies)
- **GPU:** Optional NVIDIA GPU (local host detected: NVIDIA GeForce GTX 1650, 4 GB VRAM — always run `scripts/check_environment.py` to capture actual hardware rather than assuming specifications)

---

## 3. Environment Setup (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment (or use PyCharm's configured .venv)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned core dependencies (verified)
pip install -r requirements.txt

# 3. Install package in editable mode (optional; scripts also add src/ automatically)
pip install -e . --no-deps

# 4. Install deep learning stack (Phase 04+ — choose CUDA index matching your GPU & Python version)
# Example:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
# pip install ultralytics
```

---

## 4. Dataset Preparation

Download the original dataset from Google Drive:  
`https://drive.google.com/drive/folders/1ObnuboLtKU0I5c7zqMrXNqON2mX6wmQx`

Place the extracted `fire&smoke/` folder under `data/raw/fire&smoke` (default in `configs/data.yaml`), **or** supply any local path without moving files via CLI or environment variable:

```powershell
# Option A: Pass explicit path on the CLI
python scripts/prepare_dataset.py --audit-only --dataset-root "D:\path\to\fire&smoke"

# Option B: Set environment variable for the session
$env:FIRE_SMOKE_DATASET_ROOT = "D:\path\to\fire&smoke"
python scripts/prepare_dataset.py --audit-only
```

Expected read-only raw folder layouts supported automatically:
- `fire&smoke/Train/Train/{images,labels}` and `fire&smoke/Val/Val/{images,labels}`
- `fire&smoke/Train/{images,labels}` and `fire&smoke/Val/{images,labels}`

---

## 5. Command-Line Interface

All scripts support `--help`.

### Phase 01 – Environment Validation
```powershell
python scripts/check_environment.py
```
Outputs: `results/environment/environment.json`, `results/environment/environment.md`.

### Phase 02 – Read-Only Dataset Audit
```powershell
python scripts/prepare_dataset.py --audit-only --dataset-root "D:\path\to\fire&smoke"
```
Outputs: `results/dataset_analysis/{dataset_summary.json, dataset_summary.csv, class_distribution.csv, bbox_statistics.csv, dataset_issues.csv, duplicate_images.csv, group_manifest.csv, dataset_analysis.md, figures/*.png}`.

### Phase 03 – Safe Group-Based Dataset Splitting
```powershell
# Step 1: Dry-run split planning and leakage check (writes manifests/leakage report, does not copy images)
python scripts/prepare_dataset.py --dry-run --dataset-root "D:\path\to\fire&smoke"

# Step 2: Review data/manifests/leakage_report.csv and results/dataset_analysis/group_manifest.csv
# If ambiguous groups exist, supply a manually reviewed override CSV (--group-overrides)
# or explicitly acknowledge with --allow-ambiguous-groups.
# If Train/Val leakage exists, inspect leakage_report.csv and optionally pass
# --resolve-val-leakage reallocate_to_train (raw dataset is never modified).

# Step 3: Materialize and verify processed Train/Val/Test dataset
python scripts/prepare_dataset.py --apply-split --dataset-root "D:\path\to\fire&smoke"
```

### Phase 04–12 Commands (Scheduled in Stages 2–4)
```powershell
python scripts/download_models.py --help
python scripts/run_baseline.py --help
python scripts/run_training.py --help
python scripts/run_optimization.py --help
python scripts/run_video_evaluation.py --help
python scripts/run_benchmark.py --help
python scripts/generate_report.py --help
python scripts/run_all.py --stage validation
python scripts/run_all.py --stage final-test --confirm-frozen-test
```

### Running Unit Tests
```powershell
pytest
```

---

## 6. Reproducibility Checklist

- Fixed random seed (`42`) configured in `configs/project.yaml`, `configs/data.yaml`, `configs/training.yaml`, and `configs/evaluation.yaml`.
- Frozen dataset manifests and SHA-256 checksums written to `data/manifests/`.
- Configuration snapshots hashed via SHA-256 (`AppConfig.config_hash()`).
- Hardware and software environment recorded in `results/environment/environment.json`.
- Independent Test split is strictly frozen prior to model optimization and gated behind `--confirm-frozen-test`.

---

## 7. Current Status & Known Blockers

- **Completed (Stage 1):** Project architecture, YAML configuration system, Phase 01 environment inspection, Phase 02 dataset audit + visualizations, Phase 03 safe group-based splitting + verification, unit test suite.
- **Pending Prerequisites for Stage 2:**
  1. Local path to the downloaded `fire&smoke` dataset (not yet present in `data/raw/fire&smoke`).
  2. Installation and CUDA verification of PyTorch + Ultralytics in the active Python environment (note: local GPU is GTX 1650 with 4 GB VRAM, which constrains batch size and optional 960px experiments; Python 3.14 vs Python 3.11 CUDA PyTorch wheel availability should be verified before Stage 2).
- **Troubleshooting:**
  - If `prepare_dataset.py --apply-split` exits with code `2`, inspect `data/manifests/leakage_report.csv` and `results/dataset_analysis/group_manifest.csv` — the safety gate intentionally blocks silent splitting when unresolved leakage or ambiguous generic filenames (`frame_*.jpg`) are found.
  - If `check_environment.py` reports GPU fields as `Unavailable`, ensure NVIDIA drivers are installed and `nvidia-ml-py` is available; unavailable measurements are never reported as `0`.
