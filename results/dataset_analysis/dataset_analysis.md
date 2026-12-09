# Dataset Audit & Quality Validation Report

- **Generated (UTC):** `2026-12-09T13:09:10.175899+00:00`
- **Raw Dataset Root:** `C:\project\orbro_techassign\data\raw\fire&smoke`
- **Canonical Classes:** `{0: 'fire', 1: 'smoke'}`

## 1. Split Overview

| Split | Images | Labels | Matched | Missing Labels | Orphan Labels | Corrupted | Empty Labels (Negatives) | Label Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 10784 | 10756 | 10756 | 28 | 0 | 0 | 0 | 0 |
| val | 1223 | 1223 | 1223 | 0 | 0 | 0 | 0 | 0 |
| **Total** | **12007** | **11979** | **11979** | **28** | **0** | **0** | **0** | **0** |

## 2. Class Distribution

| Split | Class ID | Class Name | Boxes | Box Share (%) | Images With Class | Image Share (%) |
|---|---:|---|---:|---:|---:|---:|
| train | 0 | fire | 5640 | 50.64% | 5390 | 49.98% |
| train | 1 | smoke | 5498 | 49.36% | 5366 | 49.76% |
| val | 0 | fire | 630 | 49.49% | 598 | 48.90% |
| val | 1 | smoke | 643 | 50.51% | 625 | 51.10% |
| all | 0 | fire | 6270 | 50.52% | 5988 | 49.87% |
| all | 1 | smoke | 6141 | 49.48% | 5991 | 49.90% |

## 3. Bounding Box Size Definitions & Statistics

- **Pixel-area buckets (COCO-inspired):** Small `< 1024 px^2 (32x32)`, Medium `1024 to < 9216 px^2 (32x32 to 96x96)`, Large `>= 9216 px^2 (96x96+)`.
- **Area-ratio buckets (`w * h`):** Small `< 1.00% of frame area`, Medium `1.00% to < 5.00% of frame area`, Large `>= 5.00% of frame area`.

| Split | Class | Boxes | Area Ratio Median | Area Ratio Min / Max | Small (px) | Medium (px) | Large (px) |
|---|---|---:|---:|---|---:|---:|---:|
| train | all | 11138 | 0.08735 | 0.00004 / 1.00000 | 281 | 764 | 10093 |
| val | all | 1273 | 0.09565 | 0.00137 / 1.00000 | 0 | 75 | 1198 |
| all | all | 12411 | 0.08901 | 0.00004 / 1.00000 | 281 | 839 | 11291 |
| all | fire | 6270 | 0.01318 | 0.00004 / 1.00000 | 281 | 776 | 5213 |
| all | smoke | 6141 | 0.40007 | 0.00136 / 1.00000 | 0 | 63 | 6078 |

## 4. Duplicate, Grouping & Leakage Findings

- **Exact SHA-256 Duplicate Pairs:** `6` (Cross-split Train/Val leakage: `0`)
- **Near-Duplicate Pairs (dHash Hamming <= 3):** `69306` (Cross-split Train/Val leakage: `5390`)
- **Verified Video/Event Groups:** `3734` (Shared across Train/Val: `0`)
- **Singleton Images:** `0`
- **Ambiguous Group Images (Manual Review Required):** `116`
- **Overall Train/Val Leakage Detected:** `YES`

## 5. Detected Issues Summary

| Issue Type | Count |
|---|---:|
| `ambiguous_video_group` | 116 |
| `missing_annotation` | 28 |
| `near_duplicate_cross_split_leakage` | 1 |
