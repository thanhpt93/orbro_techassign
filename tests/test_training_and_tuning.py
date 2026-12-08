"""Unit tests for Phase 08 training utilities (OOM recovery, CLI gate) and threshold tuning."""

from __future__ import annotations

from pathlib import Path

import pytest

from fire_smoke.metrics import Detection, GroundTruthBox
from fire_smoke.threshold_tuning import build_threshold_grid, sweep_thresholds_in_memory
from fire_smoke.train import build_batch_schedule, execute_with_oom_recovery, is_oom_error


def test_build_batch_schedule_and_oom_recovery():
    sched = build_batch_schedule(16, [16, 8, 4, 2, 1], oom_recovery_enabled=True)
    assert sched == [16, 8, 4, 2, 1]

    cleaned = []

    def fake_train(batch_size: int) -> str:
        if batch_size >= 16:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return f"ok_b{batch_size}"

    eff_batch, attempts, result = execute_with_oom_recovery(
        batch_schedule=sched,
        train_fn=fake_train,
        cleanup_fn=lambda: cleaned.append(True),
    )
    assert eff_batch == 8
    assert result == "ok_b8"
    assert len(attempts) == 2
    assert attempts[0]["status"] == "cuda_oom"
    assert attempts[1]["status"] == "succeeded"
    assert len(cleaned) == 1
    assert is_oom_error(RuntimeError("CUBLAS_STATUS_ALLOC_FAILED")) is True
    assert is_oom_error(ValueError("bad config")) is False


def test_run_training_cli_requires_confirmation():
    from scripts.run_training import main as train_cli_main

    code = train_cli_main([])
    assert code == 2


def test_threshold_sweep_global_and_per_class():
    grid = build_threshold_grid(0.10, 0.90, 0.05)
    assert grid[0] == 0.10
    assert grid[-1] == 0.90
    assert len(grid) == 17

    canonical = {0: "fire", 1: "smoke"}
    gts = [
        GroundTruthBox("img1.jpg", 0, (10, 10, 50, 50), 100, 100),
        GroundTruthBox("img1.jpg", 1, (55, 55, 95, 95), 100, 100),
    ]
    # Fire TP has low conf (0.20), Smoke TP has high conf (0.85), Smoke has a mid-conf FP (0.50)
    preds = [
        Detection("img1.jpg", 0, 0.20, (10, 10, 50, 50)),  # TP fire at conf <= 0.20
        Detection("img1.jpg", 1, 0.85, (55, 55, 95, 95)),  # TP smoke
        Detection("img1.jpg", 1, 0.50, (0, 0, 15, 15)),    # FP smoke unless smoke_thr > 0.50
    ]

    res = sweep_thresholds_in_memory(
        predictions=preds,
        ground_truths=gts,
        canonical_classes=canonical,
        thresholds=grid,
        eval_iou_threshold=0.50,
        objective="max_f1",
    )
    # Global threshold cannot keep fire TP (0.20) AND remove smoke FP (0.50) simultaneously
    assert res["best_global"]["f1"] < 1.0
    # Per-class threshold (fire <= 0.20, smoke >= 0.55) achieves perfect TP=2, FP=0, FN=0, F1=1.0
    best_pc = res["best_per_class"]
    assert best_pc["tp"] == 2
    assert best_pc["fp"] == 0
    assert best_pc["fn"] == 0
    assert best_pc["f1"] == 1.0
    assert best_pc["fire_threshold"] <= 0.20
    assert best_pc["smoke_threshold"] >= 0.55


def test_threshold_tuning_rejects_test_split(tmp_path: Path):
    from fire_smoke.config import load_config
    from fire_smoke.threshold_tuning import tune_thresholds

    cfg = load_config(project_root=Path(__file__).resolve().parents[1])
    with pytest.raises(ValueError, match="strictly restricted to split='val'"):
        tune_thresholds(cfg, experiment_dir=tmp_path, split="test")
