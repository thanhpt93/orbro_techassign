# Dataset Audit & Preparation Summary (Phases 02–03 Finalized)

**Captured:** `2026-12-08`  
**Raw Dataset Root (Read-Only):** `C:/Users/admin/Documents` (original files verified untouched)  
**Processed Dataset Root:** `data/processed/fire_smoke` (`materialization_mode = hardlink`)  
**Status:** `applied` | `verified = True` | `test_set_frozen = True`

---

## 1. Raw Dataset Audit Summary (Phase 02)

- **Class Mapping Verified:** `label_map.txt` (`nc: 2`, `0: Fire`, `1: Smoke`) + visual inspection of `figures/annotated_samples.png`.
- **Total Files:** `12,007` JPEG images (`10,784` Train, `1,223` Val) and `11,979` YOLO `.txt` labels (`10,756` Train, `1,223` Val).
- **Data Integrity:** `0` corrupted images, `0` orphan labels, `0` YOLO format/coordinate errors, `28` missing label files (all in Train sequence `Inf0_flame_22m_{420,1080..1340}.jpg`).
- **Negative Samples:** `0` verified empty-label negative images in raw Train or Val.
- **Resolutions:** `1920x1080` (`10,462`), `2688x1520` (`810`), `1280x720` (`735`).
- **Bounding Boxes:** `12,411` total (`6,270` fire [50.52%], `6,141` smoke [49.48%]; mean `1.034`, median `1.0`, max `7` boxes/image).
- **Scale Distribution (COCO pixel-area `<32²`, `32²–96²`, `>=96²` px²):**
  - Fire: `281` small, `776` medium, `5,213` large (median area ratio `1.32%`, min `0.0036%`, max `100%`).
  - Smoke: `0` small, `63` medium, `6,078` large (median area ratio `40.01%`, min `0.136%`, max `100%`).
  - **Domain Shift:** All `1,004` custom/parking-garage CCTV frames (`Inf*`, `flame_infiniq_*`, `frame_*`) and all `281` small fire boxes reside exclusively in raw Train (`0` in raw Val).

---

## 2. Duplicate, Grouping & Leakage Calibration

- **Exact SHA-256 Duplicates:** `6` pairs total (`0` cross-split Train/Val) — all from 4 identical frozen frames `Inf0_smoke_color_{10,20,30,40}.jpg` inside Train.
- **Ambiguous Filenames (`116` images):** All `frame_*.jpg` in Train; visually confirmed to come from one motorcycle parking garage CCTV sequence (`20-03-2025 Thu 11:42:xx`). Resolved explicitly via `data/manifests/manual_group_overrides.csv` (`group_id = manual_parking_garage_20250320`).
- **Empirical Perceptual Hash (`dHash`) Calibration (Raw Train vs Val):**

| dHash Hamming Distance | Cross-Split Pairs | Same-Site Pairs | Same-Site Precision | Diff-Site Pairs |
|---:|---:|---:|---:|---:|
| 0 | 609 | 607 | **99.7%** | 2 |
| 1 | 1,303 | 1,294 | **99.3%** | 9 |
| 2 | 1,632 | 1,619 | **99.2%** | 13 |
| **3 (selected threshold)** | **1,846** | **1,822** | **98.7%** | **24** |
| 4 | 1,838 | 1,783 | 97.0% | 55 |
| 5 | 1,824 | 1,743 | 95.6% | 81 |
| 6 | 1,792 | 1,666 | 93.0% | 126 |

- **Confirmed Real Leakage:** Even though raw clip IDs (`3,734` groups) did not overlap between Train and Val, `5,390` cross-split pairs at `dHash <= 3` affected `461 / 1,223 (37.7%)` Val images. Visual inspection verified adjacent clips from the same stationary camera and fire event were split across Train and Val (e.g., `0152_FL_FWW_00001.jpg` at `00:55:40` in Val vs `0153_FL_FWW_00001.jpg` at `00:56:19` in Train; `0014_FL_GAH` in Val vs `0015_FL_GAH` in Train).

---

## 3. Final Split Decision & Verification (Phase 03 — Option A)

1. **Leakage Resolution (`--resolve-val-leakage reallocate_to_train`):** Transitive closure over verified `group_id`, exact SHA-256, and `dHash <= 3` moved `542` leaking Val images (`461` direct + `81` group/cluster mates) into the Train pool in `data/processed/`, leaving `681` strictly leak-free Val images.
2. **Missing-Label Policy (`--exclude-missing-labels`):** Excluded `28` `Inf0_flame_22m_*` unlabeled images so 100% of processed images have verified `.txt` labels.
3. **Negative-Sample Policy:** Run Baselines (E01–E02) on the current clean split first; defer targeted hard-negatives (0-byte empty `.txt` labels, keeping `nc: 2`) to Phase 08 after Phase 07 FP failure analysis.
4. **Disk Efficiency (`--copy-mode hardlink`):** Preserved `7.25 GB` free space on `C:` without touching raw files.

| Split | Images | Labels | Unique Groups | Total Boxes | Fire Boxes | Smoke Boxes | Negatives |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 9,028 | 9,028 | 2,815 | 9,349 | 4,846 (51.83%) | 4,503 (48.17%) | 0 |
| `val` | 681 | 681 | 230 | 724 | 213 (29.42%) | 511 (70.58%) | 0 |
| `test` *(frozen)* | 2,270 | 2,270 | 690 | 2,338 | 1,211 (51.80%) | 1,127 (48.20%) | 0 |
| **Total** | **11,979** | **11,979** | **3,735** | **12,411** | **6,270** | **6,141** | **0** |

### Independent Cross-Split Leakage Verification
- `train ∩ val`: `groups = 0`, `sha256 = 0`, `dHash <= 3 pairs = 0`
- `train ∩ test`: `groups = 0`, `sha256 = 0`, `dHash <= 3 pairs = 0`
- `val ∩ test`: `groups = 0`, `sha256 = 0`, `dHash <= 3 pairs = 0`

### Reproducibility Fingerprints
- **Manifest Hash:** `95bf31288cd04f0f1de9576f18c15a346bc83aa7b72ca13db93340c4a8279ecc`
- **Frozen Test Manifest Hash:** `81364d9f45834f7cc4863ba8a7c648419f0d2b8de2901422db6151b7bd1cad92`
- **Exact Command:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/prepare_dataset.py --apply-split --dataset-root "C:\Users\admin\Documents" --copy-mode hardlink --group-overrides data/manifests/manual_group_overrides.csv --resolve-val-leakage reallocate_to_train --exclude-missing-labels --skip-plots
  ```
