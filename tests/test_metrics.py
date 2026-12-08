"""Unit tests for Phase 05 IoU, one-to-one matching, Precision/Recall/F1, AP50, mAP50-95, and confusion matrix."""

from __future__ import annotations

import pytest

from fire_smoke.metrics import (
    Detection,
    GroundTruthBox,
    compute_ap_coco101,
    compute_confusion_matrix,
    compute_iou,
    evaluate_detections,
    match_class_detections_one_to_one,
)


def test_compute_iou_exact_partial_and_disjoint() -> None:
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)
    # 5x10 overlap = 50; union = 100 + 100 - 50 = 150 -> 1/3
    assert compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1.0 / 3.0)


def test_one_to_one_matching_prevents_double_counting_gt() -> None:
    gts = [GroundTruthBox("img1.jpg", 0, (10, 10, 50, 50), 200, 200)]
    preds = [
        Detection("img1.jpg", 0, 0.90, (10, 10, 50, 50)),  # TP (matches GT 0)
        Detection("img1.jpg", 0, 0.80, (11, 11, 51, 51)),  # FP (duplicate on already-matched GT)
        Detection("img1.jpg", 0, 0.50, (120, 120, 150, 150)),  # FP (background)
    ]
    tp, fp, matches = match_class_detections_one_to_one(preds, gts, iou_threshold=0.50)
    assert list(tp) == [1.0, 0.0, 0.0]
    assert list(fp) == [0.0, 1.0, 1.0]
    assert len(matches) == 1
    assert compute_ap_coco101(tp, fp, num_gts=1) == pytest.approx(1.0)


def test_ranked_ap_reflects_ranking_order() -> None:
    gts = [GroundTruthBox("img1.jpg", 0, (10, 10, 50, 50), 200, 200)]
    # False positive ranked ABOVE true positive -> precision at recall=1.0 is 0.5
    preds = [
        Detection("img1.jpg", 0, 0.95, (120, 120, 150, 150)),  # FP
        Detection("img1.jpg", 0, 0.60, (10, 10, 50, 50)),      # TP
    ]
    tp, fp, _ = match_class_detections_one_to_one(preds, gts, iou_threshold=0.50)
    assert list(tp) == [0.0, 1.0]
    assert list(fp) == [1.0, 0.0]
    assert compute_ap_coco101(tp, fp, num_gts=1) == pytest.approx(0.5)


def test_evaluate_detections_multiclass_confusion_and_sizes() -> None:
    canonical = {0: "fire", 1: "smoke"}
    dims = {"img1.jpg": (1000, 1000), "img2.jpg": (1000, 1000)}
    gts = [
        # Small fire box (20x20 = 400 px^2 < 1024; ratio 0.0004 < 0.01)
        GroundTruthBox("img1.jpg", 0, (10, 10, 30, 30), 1000, 1000),
        # Large smoke box (400x400 = 160,000 px^2 >= 9216; ratio 0.16 >= 0.05)
        GroundTruthBox("img1.jpg", 1, (200, 200, 600, 600), 1000, 1000),
        # Fire box in img2 misclassified as smoke
        GroundTruthBox("img2.jpg", 0, (100, 100, 200, 200), 1000, 1000),
    ]
    preds = [
        Detection("img1.jpg", 0, 0.90, (10, 10, 30, 30)),      # TP fire (small)
        Detection("img1.jpg", 1, 0.85, (200, 200, 600, 600)),  # TP smoke (large)
        Detection("img2.jpg", 1, 0.70, (100, 100, 200, 200)),  # FP smoke / class confusion on fire GT
        Detection("img2.jpg", 0, 0.10, (100, 100, 200, 200)),  # Below conf=0.25, still counts in ranked AP!
    ]

    res = evaluate_detections(
        predictions=preds,
        ground_truths=gts,
        image_dimensions=dims,
        canonical_classes=canonical,
        conf_threshold=0.25,
        eval_iou_threshold=0.50,
    )

    # At conf=0.25: fire TP=1, FP=0, FN=1; smoke TP=1, FP=1, FN=0 -> micro TP=2, FP=1, FN=1
    assert res["micro"]["tp"] == 2
    assert res["micro"]["fp"] == 1
    assert res["micro"]["fn"] == 1
    assert res["micro"]["precision"] == pytest.approx(2.0 / 3.0, rel=1e-4)
    assert res["micro"]["recall"] == pytest.approx(2.0 / 3.0, rel=1e-4)

    # Ranked AP50 for fire includes the conf=0.10 detection (both fire GTs matched cleanly -> AP50=1.0)
    assert res["per_class"]["fire"]["ap50"] == pytest.approx(1.0)
    assert res["per_class"]["smoke"]["ap50"] == pytest.approx(1.0)

    # Confusion matrix: GT fire predicted as smoke = 1 (row 0, col 1)
    cm = compute_confusion_matrix(preds, gts, canonical, conf_threshold=0.25, eval_iou_threshold=0.50)
    assert cm["labels"] == ["fire", "smoke", "background"]
    assert cm["matrix"][0][0] == 1  # fire -> fire
    assert cm["matrix"][0][1] == 1  # fire -> smoke (class confusion)
    assert cm["matrix"][1][1] == 1  # smoke -> smoke

    # Size breakdown
    assert res["by_object_size"]["pixel_area"]["small"]["gt_count"] == 1
    assert res["by_object_size"]["pixel_area"]["small"]["tp"] == 1
    assert res["by_object_size"]["pixel_area"]["large"]["gt_count"] == 2
