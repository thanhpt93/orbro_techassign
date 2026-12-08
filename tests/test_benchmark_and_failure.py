"""Unit tests for Phase 06 hardware benchmark stats and Phase 07 failure taxonomy tagging."""

from __future__ import annotations

import pytest

from fire_smoke.benchmark import compute_latency_stats
from fire_smoke.failure_analysis import (
    classify_fn_reason,
    classify_fp_reason,
    extract_site_code,
)


def test_compute_latency_stats_percentiles_and_fps() -> None:
    lat = [10.0, 20.0, 30.0, 40.0, 50.0]
    stats = compute_latency_stats(lat)
    assert stats["count"] == 5
    assert stats["mean_ms"] == pytest.approx(30.0)
    assert stats["p50_ms"] == pytest.approx(30.0)
    assert stats["min_ms"] == pytest.approx(10.0)
    assert stats["fps"] == pytest.approx(1000.0 / 30.0, rel=1e-3)


def test_extract_site_code_handles_structured_and_custom_names() -> None:
    assert extract_site_code("0152_FL_FWW_00001.jpg") == "FWW"
    assert extract_site_code("5136_SM_ENB_00121.jpg") == "ENB"
    assert extract_site_code("frame_720.jpg") == "OTHER"


def test_classify_fp_and_fn_taxonomy() -> None:
    assert (
        classify_fp_reason(
            class_name="fire",
            area_ratio=0.02,
            best_same_class_iou=0.0,
            best_other_class_iou=0.65,
            is_duplicate_on_matched_gt=False,
            v_mean=120.0,
            v_std=40.0,
            bright_frac=0.0,
        )
        == "incorrect_class_prediction"
    )
    assert (
        classify_fp_reason(
            class_name="fire",
            area_ratio=0.02,
            best_same_class_iou=0.35,
            best_other_class_iou=0.0,
            is_duplicate_on_matched_gt=False,
            v_mean=120.0,
            v_std=40.0,
            bright_frac=0.0,
        )
        == "incorrect_bbox_localization"
    )
    assert (
        classify_fp_reason(
            class_name="fire",
            area_ratio=0.02,
            best_same_class_iou=0.0,
            best_other_class_iou=0.0,
            is_duplicate_on_matched_gt=False,
            v_mean=210.0,
            v_std=30.0,
            bright_frac=0.30,
        )
        == "artificial_lighting"
    )
    assert (
        classify_fn_reason(
            class_name="fire",
            area_ratio=0.004,
            max_raw_conf_at_iou50=0.18,
            best_pred_iou_at_conf25=0.0,
            best_other_class_iou_at_conf25=0.0,
            v_mean=100.0,
            v_std=35.0,
        )
        == "below_conf_threshold_near_miss"
    )
    assert (
        classify_fn_reason(
            class_name="fire",
            area_ratio=0.004,
            max_raw_conf_at_iou50=0.0,
            best_pred_iou_at_conf25=0.0,
            best_other_class_iou_at_conf25=0.0,
            v_mean=100.0,
            v_std=35.0,
        )
        == "small_fire_region"
    )
