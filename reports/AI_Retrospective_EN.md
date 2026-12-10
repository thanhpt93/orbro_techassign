# AI Usage Retrospective

Throughout **Task A1 (Fire and Smoke Detection in Video)**, I used **Antigravity Agent** (JetBrains IDE) end-to-end, from dataset auditing to real-world video evaluation. Hands-on implementation showed that AI is only truly effective when paired with rigorous manual verification and critical engineering judgment.

## 1. Areas Where AI Provided Strong Acceleration

AI substantially accelerated well-structured engineering tasks: modular codebase architecture (`src/fire_smoke/`), YAML configuration management, data-leakage auditing (`SHA-256` + `dHash`), standard 101-point COCO `mAP50`/`mAP50-95` computation, hardware GPU/CPU benchmarking via `pynvml`/`psutil`, implementing the causal temporal smoother (`CausalTemporalSmoother`) alongside `37` automated unit tests, and generating comparison charts and side-by-side demo videos.

## 2. Items Requiring Direct Manual Verification

Every conclusion about real data and model behavior was cross-checked visually and against raw measurement artifacts. I personally verified the actual hardware environment (`RTX 3060 12 GB`, `i5-10400F`, `Python 3.14.5`), inspected the failure grids (`fp_top_grid.png`/`fn_top_grid.png`), reviewed frames across all `7` videos in `Video_AI/a1_fire/` to manually author the ground-truth event timestamps (`video_events.csv`), and confirmed `0` leakage across `train`/`val`/`test`. Direct visual inspection uncovered missing smoke labels on `_FL_` fire clips, false positives on orange reflective PPE vests (`factory3.mp4`), and yellow ground paint misdetections (`phone3.mp4`).

## 3. Cases Where AI Made Mistakes or Fell Short

- **Skewed split ratio & overly loose deduplication threshold:** The initial splitting algorithm had an asymmetric penalty bug that skewed the split to `87.1%/12.9%`, while `dHash <= 6` falsely merged unrelated scenes; empirical calibration to `dHash <= 3` and a balancing fix were required.
- **Wrong JSON key during Frozen Test (`E04`):** The initial evaluation script read `detections` instead of `predictions` in `raw_predictions.json`, causing the first `E04` pass to report `0` TP; the bug was immediately caught from logs and fixed.
- **Overly optimistic outlook before out-of-domain testing:** `E03/E04` delivered huge gains on the CCTV dataset (`mAP50 = 0.8565`), yet evaluating on the `7` real-world videos exposed severe Recall degradation on vertical outdoor handheld phone clips (`phone1–3`), pointing directly to practical next steps (multi-domain fine-tuning + PPE hard negatives).

**Conclusion:** AI excels at implementation speed, but engineers must directly verify raw data, measured execution outputs, and out-of-domain generalization behavior.
