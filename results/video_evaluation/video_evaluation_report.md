# Phase 09 — Video Evaluation & Causal Temporal Smoothing Report

- **Videos evaluated:** `7` videos (`9239` frames, `314.24s` total)
- **Device:** `cuda:0` | **Model-Only FPS (E02 / E03):** `59.06 / 60.79` | **E2E Video FPS (E02 / E03):** `35.03 / 36.39`
- **Best E05 Config (Cross-Domain Video):** `E05_E02_k_of_n_5_of_10` (hysteresis deactivation `0.2`, cooldown `5.0s`)

## Temporal Method Comparison (Class-Aware Frame & Event Metrics)

| Config | Frame P | Frame R | Frame F1 | Neg FP Frames | Ev TP/SpurFP/FN | Segs | Onset Delay (s) | Any-Hazard F1 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `E02_baseline_single_frame` | 0.8844 | 0.7596 | **0.8173** | 875 (9.06%) | 11/145/0 | 676 | 4.67 | 0.8588 |
| `E05_E02_consecutive_3` | 0.8984 | 0.6982 | **0.7857** | 696 (7.2%) | 11/40/0 | 264 | 5.43 | 0.8228 |
| `E05_E02_k_of_n_2_of_3` | 0.8908 | 0.7603 | **0.8204** | 822 (8.51%) | 11/71/0 | 388 | 5.36 | 0.8604 |
| `E05_E02_k_of_n_3_of_5` | 0.8928 | 0.7630 | **0.8228** | 808 (8.36%) | 11/77/0 | 407 | 5.36 | 0.8617 |
| `E05_E02_k_of_n_5_of_10` | 0.8976 | 0.7759 | **0.8323** | 780 (8.07%) | 11/85/0 | 466 | 5.43 | 0.8708 |
| `E04_finetuned_single_frame` | 0.7166 | 0.0510 | **0.0953** | 178 (1.84%) | 6/7/5 | 105 | 1.08 | 0.1054 |
| `E05_E04_consecutive_3` | 0.6995 | 0.0444 | **0.0834** | 168 (1.74%) | 5/2/6 | 12 | 0.79 | 0.0923 |
| `E05_E04_k_of_n_2_of_3` | 0.7112 | 0.0483 | **0.0905** | 173 (1.79%) | 7/3/4 | 23 | 10.50 | 0.1000 |
| `E05_E04_k_of_n_3_of_5` | 0.7114 | 0.0475 | **0.0891** | 170 (1.76%) | 5/3/6 | 23 | 0.79 | 0.0982 |
| `E05_E04_k_of_n_5_of_10` | 0.6950 | 0.0426 | **0.0804** | 165 (1.71%) | 5/3/6 | 18 | 0.85 | 0.0887 |
