"""Phase 05: Reproducible object detection metrics with class-aware one-to-one matching.

Clearly separates NMS IoU (inference-time) from Ground Truth matching IoU (evaluation-time).
Computes AP50 and mAP50-95 from full ranked predictions using COCO 101-point interpolation,
never from a single confidence threshold operating point.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from fire_smoke.utils.yolo import classify_object_size_pixel, classify_object_size_ratio


@dataclass(frozen=True)
class Detection:
    """A predicted bounding box in pixel [x1, y1, x2, y2] coordinates."""

    image_id: str
    class_id: int
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]


@dataclass(frozen=True)
class GroundTruthBox:
    """A Ground Truth bounding box in pixel [x1, y1, x2, y2] coordinates."""

    image_id: str
    class_id: int
    bbox_xyxy: tuple[float, float, float, float]
    img_width: int
    img_height: int

    @property
    def pixel_area(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)

    @property
    def area_ratio(self) -> float:
        denom = float(max(1, self.img_width * self.img_height))
        return self.pixel_area / denom


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two [N, 4] and [M, 4] xyxy arrays."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=np.float64)

    a = boxes_a.astype(np.float64)
    b = boxes_b.astype(np.float64)

    inter_x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    inter_y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    inter_x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    inter_y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter_area

    return np.where(union > 0.0, inter_area / union, 0.0)


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute scalar IoU between two xyxy bounding boxes."""
    mat = compute_iou_matrix(
        np.asarray([box_a], dtype=np.float64),
        np.asarray([box_b], dtype=np.float64),
    )
    return float(mat[0, 0])


def match_class_detections_one_to_one(
    preds: list[Detection],
    gts: list[GroundTruthBox],
    iou_threshold: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, float]]]:
    """Perform class-aware, greedy one-to-one matching sorted by descending confidence.

    Expects ``preds`` and ``gts`` for a single class (possibly spanning multiple images).
    Returns:
      - ``tp_flags``: float array of length ``len(preds)`` (in sorted order) with 1.0 for TP
      - ``fp_flags``: float array of length ``len(preds)`` (in sorted order) with 1.0 for FP
      - ``matches``: list of ``(sorted_pred_idx, gt_idx, iou)``
    """
    n_preds = len(preds)
    if n_preds == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), []

    # Deterministic tie-breaking by image_id and bbox when confidence values are identical
    order = sorted(
        range(n_preds),
        key=lambda i: (-preds[i].confidence, preds[i].image_id, preds[i].bbox_xyxy),
    )
    sorted_preds = [preds[i] for i in order]

    gts_by_img: dict[str, list[int]] = defaultdict(list)
    for gt_idx, gt in enumerate(gts):
        gts_by_img[gt.image_id].append(gt_idx)

    gt_boxes_by_img: dict[str, np.ndarray] = {
        img_id: np.asarray([gts[i].bbox_xyxy for i in idxs], dtype=np.float64)
        for img_id, idxs in gts_by_img.items()
    }
    gt_matched = np.zeros(len(gts), dtype=bool)

    tp_flags = np.zeros(n_preds, dtype=np.float64)
    fp_flags = np.zeros(n_preds, dtype=np.float64)
    matches: list[tuple[int, int, float]] = []

    for sorted_idx, pred in enumerate(sorted_preds):
        img_gt_indices = gts_by_img.get(pred.image_id)
        if not img_gt_indices:
            fp_flags[sorted_idx] = 1.0
            continue

        pred_arr = np.asarray([pred.bbox_xyxy], dtype=np.float64)
        ious = compute_iou_matrix(pred_arr, gt_boxes_by_img[pred.image_id])[0]

        best_local = -1
        best_iou = iou_threshold - 1e-12
        for local_j, gt_global_idx in enumerate(img_gt_indices):
            if gt_matched[gt_global_idx]:
                continue
            iou_val = float(ious[local_j])
            if iou_val >= iou_threshold and iou_val > best_iou:
                best_iou = iou_val
                best_local = local_j

        if best_local >= 0:
            matched_gt_idx = img_gt_indices[best_local]
            gt_matched[matched_gt_idx] = True
            tp_flags[sorted_idx] = 1.0
            matches.append((sorted_idx, matched_gt_idx, best_iou))
        else:
            fp_flags[sorted_idx] = 1.0

    return tp_flags, fp_flags, matches


def compute_ap_coco101(tp_flags: np.ndarray, fp_flags: np.ndarray, num_gts: int) -> float | None:
    """Compute Average Precision using COCO 101-point recall interpolation over ranked predictions.

    Returns ``None`` when ``num_gts == 0`` (undefined AP, never fabricated as 0.0).
    """
    if num_gts <= 0:
        return None
    if tp_flags.size == 0:
        return 0.0

    cum_tp = np.cumsum(tp_flags)
    cum_fp = np.cumsum(fp_flags)
    recalls = cum_tp / float(num_gts)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # Monotonically decreasing precision envelope
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    recall_thresholds = np.linspace(0.0, 1.0, 101)
    interpolated = np.zeros_like(recall_thresholds)
    for idx, r_thr in enumerate(recall_thresholds):
        valid = np.where(mrec >= r_thr)[0]
        interpolated[idx] = float(mpre[valid[0]]) if valid.size > 0 else 0.0

    return float(np.mean(interpolated))


def compute_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute Precision, Recall, and F1-score cleanly."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def compute_confusion_matrix(
    predictions: list[Detection],
    ground_truths: list[GroundTruthBox],
    canonical_classes: dict[int, str],
    conf_threshold: float = 0.25,
    eval_iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute object detection confusion matrix at a specific confidence operating point.

    Rows represent actual Ground Truth (``[*classes, 'background']``).
    Columns represent predicted labels (``[*classes, 'background']``).
    Spatial matching prioritizes same-class matches at IoU >= eval_iou_threshold first,
    then cross-class matches at IoU >= eval_iou_threshold (class confusions).
    Unmatched predictions increment ``(background, pred_class)``; unmatched GTs increment
    ``(gt_class, background)``.
    """
    class_ids = sorted(canonical_classes.keys())
    id_to_idx = {cid: i for i, cid in enumerate(class_ids)}
    bg_idx = len(class_ids)
    labels = [canonical_classes[cid] for cid in class_ids] + ["background"]
    matrix = np.zeros((len(labels), len(labels)), dtype=int)

    preds_by_img: dict[str, list[Detection]] = defaultdict(list)
    for p in predictions:
        if p.confidence >= conf_threshold and p.class_id in id_to_idx:
            preds_by_img[p.image_id].append(p)

    gts_by_img: dict[str, list[GroundTruthBox]] = defaultdict(list)
    for g in ground_truths:
        if g.class_id in id_to_idx:
            gts_by_img[g.image_id].append(g)

    all_imgs = sorted(set(preds_by_img.keys()) | set(gts_by_img.keys()))
    for img_id in all_imgs:
        img_preds = sorted(
            preds_by_img.get(img_id, []),
            key=lambda d: (-d.confidence, d.bbox_xyxy),
        )
        img_gts = gts_by_img.get(img_id, [])

        if not img_gts:
            for p in img_preds:
                matrix[bg_idx, id_to_idx[p.class_id]] += 1
            continue
        if not img_preds:
            for g in img_gts:
                matrix[id_to_idx[g.class_id], bg_idx] += 1
            continue

        pred_boxes = np.asarray([p.bbox_xyxy for p in img_preds], dtype=np.float64)
        gt_boxes = np.asarray([g.bbox_xyxy for g in img_gts], dtype=np.float64)
        ious = compute_iou_matrix(pred_boxes, gt_boxes)

        matched_preds = np.zeros(len(img_preds), dtype=bool)
        matched_gts = np.zeros(len(img_gts), dtype=bool)

        # Pass 1: same-class one-to-one matches (highest confidence first)
        for pi, pred in enumerate(img_preds):
            best_gi = -1
            best_iou = eval_iou_threshold - 1e-12
            for gi, gt in enumerate(img_gts):
                if matched_gts[gi] or gt.class_id != pred.class_id:
                    continue
                if ious[pi, gi] >= eval_iou_threshold and ious[pi, gi] > best_iou:
                    best_iou = float(ious[pi, gi])
                    best_gi = gi
            if best_gi >= 0:
                matched_preds[pi] = True
                matched_gts[best_gi] = True
                matrix[id_to_idx[img_gts[best_gi].class_id], id_to_idx[pred.class_id]] += 1

        # Pass 2: cross-class localization matches (class confusion)
        for pi, pred in enumerate(img_preds):
            if matched_preds[pi]:
                continue
            best_gi = -1
            best_iou = eval_iou_threshold - 1e-12
            for gi, gt in enumerate(img_gts):
                if matched_gts[gi]:
                    continue
                if ious[pi, gi] >= eval_iou_threshold and ious[pi, gi] > best_iou:
                    best_iou = float(ious[pi, gi])
                    best_gi = gi
            if best_gi >= 0:
                matched_preds[pi] = True
                matched_gts[best_gi] = True
                matrix[id_to_idx[img_gts[best_gi].class_id], id_to_idx[pred.class_id]] += 1

        # Unmatched predictions -> background FP; unmatched GTs -> background FN
        for pi, pred in enumerate(img_preds):
            if not matched_preds[pi]:
                matrix[bg_idx, id_to_idx[pred.class_id]] += 1
        for gi, gt in enumerate(img_gts):
            if not matched_gts[gi]:
                matrix[id_to_idx[gt.class_id], bg_idx] += 1

    return {
        "labels": labels,
        "rows_meaning": "ground_truth",
        "cols_meaning": "predicted",
        "matrix": matrix.tolist(),
    }


def _evaluate_by_object_size(
    predictions: list[Detection],
    ground_truths: list[GroundTruthBox],
    image_dimensions: dict[str, tuple[int, int]],
    canonical_classes: dict[int, str],
    conf_threshold: float,
    eval_iou_threshold: float,
    mode: str,
    small_max: float,
    medium_max: float,
) -> dict[str, dict[str, Any]]:
    """Evaluate TP, FP, FN, Precision, Recall, F1, and AP50 per object size bucket."""
    buckets = ("small", "medium", "large")
    classifier = classify_object_size_pixel if mode == "pixel_area" else classify_object_size_ratio

    def _box_bucket(bbox_xyxy: tuple[float, float, float, float], img_id: str) -> str:
        x1, y1, x2, y2 = bbox_xyxy
        px_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if mode == "pixel_area":
            return classifier(px_area, small_max, medium_max)
        w, h = image_dimensions.get(img_id, (1, 1))
        ratio = px_area / float(max(1, w * h))
        return classifier(ratio, small_max, medium_max)

    out: dict[str, dict[str, Any]] = {}
    for bucket in buckets:
        b_gts = [g for g in ground_truths if _box_bucket(g.bbox_xyxy, g.image_id) == bucket]
        # Include predictions matching bucket size for operating-point & bucket AP
        b_preds_all = [p for p in predictions if _box_bucket(p.bbox_xyxy, p.image_id) == bucket]
        b_preds_op = [p for p in b_preds_all if p.confidence >= conf_threshold]

        total_tp = 0
        total_fp = 0
        total_fn = 0
        ap50_vals: list[float] = []

        for cid in sorted(canonical_classes.keys()):
            c_gts = [g for g in b_gts if g.class_id == cid]
            c_preds_op = [p for p in b_preds_op if p.class_id == cid]
            c_preds_all = [p for p in b_preds_all if p.class_id == cid]

            tp_op, fp_op, _ = match_class_detections_one_to_one(
                c_preds_op, c_gts, iou_threshold=eval_iou_threshold
            )
            tp_c = int(tp_op.sum())
            fp_c = int(fp_op.sum())
            fn_c = len(c_gts) - tp_c
            total_tp += tp_c
            total_fp += fp_c
            total_fn += fn_c

            tp_r, fp_r, _ = match_class_detections_one_to_one(
                c_preds_all, c_gts, iou_threshold=eval_iou_threshold
            )
            ap_val = compute_ap_coco101(tp_r, fp_r, len(c_gts))
            if ap_val is not None:
                ap50_vals.append(ap_val)

        prf = compute_prf(total_tp, total_fp, total_fn)
        out[bucket] = {
            "gt_count": len(b_gts),
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "precision": prf["precision"] if len(b_gts) > 0 or total_fp > 0 else None,
            "recall": prf["recall"] if len(b_gts) > 0 else None,
            "f1": prf["f1"] if len(b_gts) > 0 else None,
            "mAP50": round(float(np.mean(ap50_vals)), 6) if ap50_vals else None,
        }

    return out


def evaluate_detections(
    predictions: list[Detection],
    ground_truths: list[GroundTruthBox],
    image_dimensions: dict[str, tuple[int, int]],
    canonical_classes: dict[int, str],
    conf_threshold: float = 0.25,
    eval_iou_threshold: float = 0.50,
    map_iou_thresholds: Sequence[float] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95),
    pixel_small_max: float = 1024.0,
    pixel_medium_max: float = 9216.0,
    ratio_small_max: float = 0.01,
    ratio_medium_max: float = 0.05,
) -> dict[str, Any]:
    """Run complete Phase 05 object detection evaluation.

    - Operating-point metrics (TP, FP, FN, Precision, Recall, F1, Confusion Matrix) are computed
      at ``conf_threshold`` and ``eval_iou_threshold`` using class-aware one-to-one matching.
    - AP50 and mAP50-95 are computed from ALL ranked ``predictions`` using COCO 101-point interpolation.
    """
    class_ids = sorted(canonical_classes.keys())
    per_class: dict[str, dict[str, Any]] = {}

    micro_tp = 0
    micro_fp = 0
    micro_fn = 0

    macro_p: list[float] = []
    macro_r: list[float] = []
    macro_f1: list[float] = []
    ap50_list: list[float] = []
    ap50_95_list: list[float] = []

    for cid in class_ids:
        cname = canonical_classes[cid]
        c_gts = [g for g in ground_truths if g.class_id == cid]
        c_preds_all = [p for p in predictions if p.class_id == cid]
        c_preds_op = [p for p in c_preds_all if p.confidence >= conf_threshold]

        tp_op, fp_op, _ = match_class_detections_one_to_one(
            c_preds_op, c_gts, iou_threshold=eval_iou_threshold
        )
        tp_cnt = int(tp_op.sum())
        fp_cnt = int(fp_op.sum())
        fn_cnt = len(c_gts) - tp_cnt
        prf = compute_prf(tp_cnt, fp_cnt, fn_cnt)

        micro_tp += tp_cnt
        micro_fp += fp_cnt
        micro_fn += fn_cnt

        if len(c_gts) > 0:
            macro_p.append(prf["precision"])
            macro_r.append(prf["recall"])
            macro_f1.append(prf["f1"])

        # Ranked AP across all configured IoU thresholds (COCO 0.50:0.05:0.95)
        ap_by_iou: dict[str, float | None] = {}
        valid_aps: list[float] = []
        for thr in map_iou_thresholds:
            tp_r, fp_r, _ = match_class_detections_one_to_one(
                c_preds_all, c_gts, iou_threshold=float(thr)
            )
            ap_v = compute_ap_coco101(tp_r, fp_r, len(c_gts))
            ap_by_iou[f"{thr:.2f}"] = round(ap_v, 6) if ap_v is not None else None
            if ap_v is not None:
                valid_aps.append(ap_v)

        ap50 = ap_by_iou.get("0.50")
        if ap50 is None:
            tp_50, fp_50, _ = match_class_detections_one_to_one(
                c_preds_all, c_gts, iou_threshold=0.50
            )
            ap50_raw = compute_ap_coco101(tp_50, fp_50, len(c_gts))
            ap50 = round(ap50_raw, 6) if ap50_raw is not None else None

        ap50_95 = round(float(np.mean(valid_aps)), 6) if valid_aps else None
        if ap50 is not None:
            ap50_list.append(ap50)
        if ap50_95 is not None:
            ap50_95_list.append(ap50_95)

        per_class[cname] = {
            "class_id": cid,
            "gt_count": len(c_gts),
            "pred_count_at_conf": len(c_preds_op),
            "raw_pred_count": len(c_preds_all),
            "tp": tp_cnt,
            "fp": fp_cnt,
            "fn": fn_cnt,
            "precision": prf["precision"],
            "recall": prf["recall"],
            "f1": prf["f1"],
            "ap50": ap50,
            "ap50_95": ap50_95,
            "ap_by_iou": ap_by_iou,
        }

    micro_prf = compute_prf(micro_tp, micro_fp, micro_fn)
    confusion = compute_confusion_matrix(
        predictions=predictions,
        ground_truths=ground_truths,
        canonical_classes=canonical_classes,
        conf_threshold=conf_threshold,
        eval_iou_threshold=eval_iou_threshold,
    )
    by_size_pixel = _evaluate_by_object_size(
        predictions=predictions,
        ground_truths=ground_truths,
        image_dimensions=image_dimensions,
        canonical_classes=canonical_classes,
        conf_threshold=conf_threshold,
        eval_iou_threshold=eval_iou_threshold,
        mode="pixel_area",
        small_max=pixel_small_max,
        medium_max=pixel_medium_max,
    )
    by_size_ratio = _evaluate_by_object_size(
        predictions=predictions,
        ground_truths=ground_truths,
        image_dimensions=image_dimensions,
        canonical_classes=canonical_classes,
        conf_threshold=conf_threshold,
        eval_iou_threshold=eval_iou_threshold,
        mode="area_ratio",
        small_max=ratio_small_max,
        medium_max=ratio_medium_max,
    )

    return {
        "protocol": {
            "conf_threshold": conf_threshold,
            "eval_iou_threshold": eval_iou_threshold,
            "map_iou_thresholds": [float(t) for t in map_iou_thresholds],
            "ap_interpolation": "COCO-101-point over full ranked predictions",
            "matching": "class-aware greedy one-to-one (descending confidence)",
        },
        "counts": {
            "total_images": len(image_dimensions),
            "total_ground_truths": len(ground_truths),
            "total_raw_predictions": len(predictions),
            "total_predictions_at_conf": sum(
                1 for p in predictions if p.confidence >= conf_threshold
            ),
        },
        "micro": {
            "tp": micro_tp,
            "fp": micro_fp,
            "fn": micro_fn,
            **micro_prf,
        },
        "macro": {
            "precision": round(float(np.mean(macro_p)), 6) if macro_p else None,
            "recall": round(float(np.mean(macro_r)), 6) if macro_r else None,
            "f1": round(float(np.mean(macro_f1)), 6) if macro_f1 else None,
            "mAP50": round(float(np.mean(ap50_list)), 6) if ap50_list else None,
            "mAP50_95": round(float(np.mean(ap50_95_list)), 6) if ap50_95_list else None,
        },
        "per_class": per_class,
        "confusion_matrix": confusion,
        "by_object_size": {
            "pixel_area": by_size_pixel,
            "area_ratio": by_size_ratio,
        },
    }
