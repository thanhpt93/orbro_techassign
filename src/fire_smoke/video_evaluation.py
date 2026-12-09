"""Phase 09: Video metadata audit, GPU inference benchmarking, causal temporal smoothing,
segment extraction, event/timeline evaluation, and side-by-side demo rendering.
"""

from __future__ import annotations

import csv
import datetime as dt
import importlib
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from fire_smoke.benchmark import HardwareMonitor
from fire_smoke.config import AppConfig
from fire_smoke.inference import resolve_device, seed_everything
from fire_smoke.temporal_smoothing import TemporalSegment, apply_temporal_smoothing, extract_segments_from_mask
from fire_smoke.utils.io import ensure_dir, write_csv, write_json, write_text

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass(frozen=True)
class GroundTruthEvent:
    """Manually verified video event Ground Truth interval."""

    video_id: str
    event_id: str
    class_name: str
    start_sec: float
    end_sec: float


def load_video_ground_truth(gt_csv_path: Path | None) -> list[GroundTruthEvent]:
    """Load event-level Ground Truth intervals from CSV."""
    if gt_csv_path is None or not gt_csv_path.is_file():
        return []
    events: list[GroundTruthEvent] = []
    with gt_csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            vid = str(row.get("video_id", "")).strip()
            if not vid:
                continue
            events.append(
                GroundTruthEvent(
                    video_id=vid,
                    event_id=str(row.get("event_id", "")).strip(),
                    class_name=str(row.get("class_name", "")).strip().lower(),
                    start_sec=float(row["start_sec"]),
                    end_sec=float(row["end_sec"]),
                )
            )
    return events


def discover_videos(videos_dir: Path) -> list[Path]:
    """Discover local surveillance videos deterministically (sorted by filename)."""
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"Videos directory not found: {videos_dir}")
    vids = sorted(
        p for p in videos_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not vids:
        raise FileNotFoundError(f"No supported video files ({sorted(VIDEO_EXTENSIONS)}) in {videos_dir}")
    return vids


def inspect_video_metadata(video_path: Path) -> dict[str, Any]:
    """Extract verified container and stream metadata from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
    finally:
        cap.release()

    duration_sec = (frame_count / fps) if fps > 0 else 0.0
    return {
        "video_id": video_path.name,
        "path": str(video_path),
        "width": width,
        "height": height,
        "orientation": "portrait" if height > width else "landscape",
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "duration_sec": round(duration_sec, 3),
        "codec": codec or "unknown",
        "file_size_mb": round(video_path.stat().st_size / (1024.0 * 1024.0), 3),
    }


def run_model_on_videos(
    *,
    checkpoint_path: Path,
    model_tag: str,
    raw_to_canonical_id: dict[int, int],
    canonical_classes: dict[int, str],
    video_paths: list[Path],
    cache_path: Path,
    imgsz: int = 640,
    nms_iou_threshold: float = 0.70,
    raw_conf_threshold: float = 0.10,
    device: str = "auto",
    seed: int = 42,
    use_cache: bool = False,
) -> dict[str, Any]:
    """Run frame-by-frame YOLO inference across videos with synchronized timing & NVML telemetry."""
    if use_cache and cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    seed_everything(seed)
    resolved_device = resolve_device(device)
    torch = importlib.import_module("torch")
    ultralytics = importlib.import_module("ultralytics")
    use_cuda = resolved_device.startswith("cuda") and torch.cuda.is_available()

    model = ultralytics.YOLO(str(checkpoint_path))
    norm_map = {int(k): int(v) for k, v in raw_to_canonical_id.items()}
    class_names = [canonical_classes[k] for k in sorted(canonical_classes)]

    # Warmup (excluded from measured video timing)
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(10 if use_cuda else 2):
        _ = model.predict(
            source=dummy,
            imgsz=imgsz,
            conf=raw_conf_threshold,
            iou=nms_iou_threshold,
            device=resolved_device,
            verbose=False,
        )
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    monitor = HardwareMonitor(poll_interval_sec=0.1, enable_gpu=use_cuda)
    monitor.start()

    videos_out: dict[str, Any] = {}
    total_frames = 0
    total_model_sec = 0.0
    total_e2e_sec = 0.0

    for vp in video_paths:
        meta = inspect_video_metadata(vp)
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video for inference: {vp}")
        fps = float(meta["fps"]) if meta["fps"] > 0 else 25.0

        timestamps: list[float] = []
        max_confs: dict[str, list[float]] = {cname: [] for cname in class_names}
        frame_boxes: list[list[list[float]]] = []  # [[cls_id, conf, x1, y1, x2, y2], ...]

        v_model_sec = 0.0
        v_e2e_start = time.perf_counter()
        frame_idx = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                if use_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                results = model.predict(
                    source=frame,
                    imgsz=imgsz,
                    conf=raw_conf_threshold,
                    iou=nms_iou_threshold,
                    device=resolved_device,
                    verbose=False,
                )
                if use_cuda:
                    torch.cuda.synchronize()
                v_model_sec += time.perf_counter() - t0

                res = results[0]
                per_cls_max = {cname: 0.0 for cname in class_names}
                boxes_compact: list[list[float]] = []

                if res.boxes is not None and len(res.boxes) > 0:
                    xyxy_arr = res.boxes.xyxy.detach().cpu().numpy()
                    conf_arr = res.boxes.conf.detach().cpu().numpy()
                    cls_arr = res.boxes.cls.detach().cpu().numpy().astype(int)
                    for xyxy, cval, rcid in zip(xyxy_arr, conf_arr, cls_arr):
                        rcid_i = int(rcid)
                        if rcid_i not in norm_map:
                            continue
                        ccid = norm_map[rcid_i]
                        cname = canonical_classes[ccid]
                        cf = float(cval)
                        if cf > per_cls_max[cname]:
                            per_cls_max[cname] = cf
                        boxes_compact.append(
                            [
                                ccid,
                                round(cf, 4),
                                round(float(xyxy[0]), 1),
                                round(float(xyxy[1]), 1),
                                round(float(xyxy[2]), 1),
                                round(float(xyxy[3]), 1),
                            ]
                        )

                timestamps.append(round(frame_idx / fps, 4))
                for cname in class_names:
                    max_confs[cname].append(round(per_cls_max[cname], 4))
                frame_boxes.append(boxes_compact)
                frame_idx += 1
        finally:
            cap.release()

        v_e2e_sec = time.perf_counter() - v_e2e_start
        total_frames += frame_idx
        total_model_sec += v_model_sec
        total_e2e_sec += v_e2e_sec

        videos_out[vp.name] = {
            "metadata": {**meta, "decoded_frames": frame_idx, "duration_sec": round(frame_idx / fps, 3)},
            "timing": {
                "decoded_frames": frame_idx,
                "model_seconds": round(v_model_sec, 4),
                "e2e_seconds": round(v_e2e_sec, 4),
                "model_ms_per_frame": round((v_model_sec / max(1, frame_idx)) * 1000.0, 3),
                "e2e_ms_per_frame": round((v_e2e_sec / max(1, frame_idx)) * 1000.0, 3),
                "model_fps": round(frame_idx / v_model_sec, 2) if v_model_sec > 0 else 0.0,
                "e2e_fps": round(frame_idx / v_e2e_sec, 2) if v_e2e_sec > 0 else 0.0,
            },
            "timestamps_sec": timestamps,
            "max_conf_by_class": max_confs,
            "boxes": frame_boxes,
        }

    telemetry = monitor.stop()
    if use_cuda:
        telemetry["torch_peak_vram_allocated_mb"] = round(
            float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2
        )
        telemetry["torch_peak_vram_reserved_mb"] = round(
            float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0), 2
        )
    else:
        telemetry["torch_peak_vram_allocated_mb"] = None
        telemetry["torch_peak_vram_reserved_mb"] = None

    payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_tag": model_tag,
        "checkpoint_path": str(checkpoint_path),
        "device": resolved_device,
        "imgsz": imgsz,
        "nms_iou_threshold": nms_iou_threshold,
        "raw_conf_threshold": raw_conf_threshold,
        "seed": seed,
        "aggregate_timing": {
            "total_videos": len(video_paths),
            "total_frames": total_frames,
            "total_model_seconds": round(total_model_sec, 4),
            "total_e2e_seconds": round(total_e2e_sec, 4),
            "model_ms_per_frame": round((total_model_sec / max(1, total_frames)) * 1000.0, 3),
            "e2e_ms_per_frame": round((total_e2e_sec / max(1, total_frames)) * 1000.0, 3),
            "model_fps": round(total_frames / total_model_sec, 2) if total_model_sec > 0 else 0.0,
            "e2e_fps": round(total_frames / total_e2e_sec, 2) if total_e2e_sec > 0 else 0.0,
        },
        "hardware_telemetry": telemetry,
        "videos": videos_out,
    }
    ensure_dir(cache_path.parent)
    write_json(cache_path, payload)
    return payload


def _interval_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def match_events_one_to_one(
    *,
    predicted_segments: list[TemporalSegment],
    gt_events: list[GroundTruthEvent],
    min_overlap_seconds: float = 0.1,
    min_temporal_iou: float = 0.0,
) -> dict[str, Any]:
    """One-to-one event matching per class within a single video."""
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    onset_delays_non_zero: list[float] = []
    all_onset_delays: list[float] = []

    # Candidate pairs (sorted by descending overlap, then earliest prediction start)
    pairs: list[tuple[float, float, int, int]] = []
    for p_idx, pred in enumerate(predicted_segments):
        for g_idx, gt in enumerate(gt_events):
            if pred.class_name != gt.class_name:
                continue
            ov = _interval_overlap(pred.start_sec, pred.end_sec, gt.start_sec, gt.end_sec)
            union = max(pred.end_sec, gt.end_sec) - min(pred.start_sec, gt.start_sec)
            tiou = (ov / union) if union > 0 else 0.0
            if ov >= min_overlap_seconds and tiou >= min_temporal_iou:
                pairs.append((ov, -pred.start_sec, p_idx, g_idx))

    pairs.sort(reverse=True)
    for _ov, _neg_s, p_idx, g_idx in pairs:
        if p_idx in matched_pred or g_idx in matched_gt:
            continue
        matched_pred.add(p_idx)
        matched_gt.add(g_idx)
        delay = max(0.0, predicted_segments[p_idx].start_sec - gt_events[g_idx].start_sec)
        all_onset_delays.append(delay)
        if gt_events[g_idx].start_sec > 0.0:
            onset_delays_non_zero.append(delay)

    # Also distinguish spurious FP segments (zero overlap with ANY GT of same class) vs
    # fragmentation duplicates (additional segments overlapping an already-matched GT).
    spurious_fp = 0
    fragment_fp = 0
    for p_idx, pred in enumerate(predicted_segments):
        if p_idx in matched_pred:
            continue
        overlaps_any_gt = any(
            pred.class_name == gt.class_name
            and _interval_overlap(pred.start_sec, pred.end_sec, gt.start_sec, gt.end_sec) > 0.0
            for gt in gt_events
        )
        if overlaps_any_gt:
            fragment_fp += 1
        else:
            spurious_fp += 1

    return {
        "tp": len(matched_gt),
        "fp": len(predicted_segments) - len(matched_pred),
        "spurious_fp": spurious_fp,
        "fragment_fp": fragment_fp,
        "fn": len(gt_events) - len(matched_gt),
        "onset_delays_non_zero": onset_delays_non_zero,
        "all_onset_delays": all_onset_delays,
    }


def _safe_prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


def evaluate_temporal_configuration(
    *,
    inference_payload: dict[str, Any],
    gt_events: list[GroundTruthEvent],
    config_name: str,
    model_label: str,
    thresholds_by_class: dict[str, float],
    method_config: dict[str, Any],
    deactivation_threshold: float,
    cooldown_seconds: float,
    min_overlap_seconds: float = 0.1,
    min_temporal_iou: float = 0.0,
) -> dict[str, Any]:
    """Evaluate one model + threshold + causal temporal smoothing setup across all videos."""
    gt_by_video: dict[str, list[GroundTruthEvent]] = {}
    for ev in gt_events:
        gt_by_video.setdefault(ev.video_id, []).append(ev)

    total_ev_tp = total_ev_fp = total_ev_spurious_fp = total_ev_frag_fp = total_ev_fn = 0
    total_fr_tp = total_fr_fp = total_fr_fn = total_fr_tn = 0
    total_neg_window_fp_frames = 0
    total_neg_window_frames = 0
    total_alert_triggers = 0
    onset_delays: list[float] = []

    # Combined hazard (fire OR smoke) frame & event metrics
    any_fr_tp = any_fr_fp = any_fr_fn = any_fr_tn = 0
    any_ev_tp = any_ev_fp = any_ev_fn = 0
    any_onset_delays: list[float] = []

    per_class_frame_counts = {
        "fire": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
        "smoke": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
    }

    per_video_results: dict[str, Any] = {}
    segment_rows: list[dict[str, Any]] = []

    for vid_id, vdata in sorted(inference_payload["videos"].items()):
        ts = [float(t) for t in vdata["timestamps_sec"]]
        fps = float(vdata["metadata"]["fps"]) or 25.0
        frame_dur = 1.0 / fps
        v_gt = gt_by_video.get(vid_id, [])

        vid_segments: list[TemporalSegment] = []
        vid_masks: dict[str, list[bool]] = {}
        vid_confs: dict[str, list[float]] = {}

        for cname in ("fire", "smoke"):
            confs = [float(c) for c in vdata["max_conf_by_class"].get(cname, [0.0] * len(ts))]
            act_thr = float(thresholds_by_class[cname])
            deact_thr = min(float(deactivation_threshold), act_thr)

            res = apply_temporal_smoothing(
                frame_confidences=confs,
                timestamps_sec=ts,
                class_name=cname,
                method_config=method_config,
                activation_threshold=act_thr,
                deactivation_threshold=deact_thr,
                cooldown_seconds=cooldown_seconds,
                frame_duration_sec=frame_dur,
                merge_gap_sec=0.0,
            )
            vid_masks[cname] = res["active_mask"]
            vid_confs[cname] = confs
            vid_segments.extend(res["segments"])
            total_alert_triggers += int(res["alert_trigger_count"])

            for seg in res["segments"]:
                segment_rows.append(
                    {
                        "config_name": config_name,
                        "model_label": model_label,
                        "method_name": str(method_config.get("name", "single_frame")),
                        "video_id": vid_id,
                        **seg.to_dict(),
                    }
                )

            # Frame-level comparison for this class
            gt_cls = [g for g in v_gt if g.class_name == cname]
            for f_idx, t_sec in enumerate(ts):
                gt_on = any(g.start_sec <= t_sec <= g.end_sec for g in gt_cls)
                pred_on = vid_masks[cname][f_idx]
                if gt_on and pred_on:
                    total_fr_tp += 1
                    per_class_frame_counts[cname]["tp"] += 1
                elif (not gt_on) and pred_on:
                    total_fr_fp += 1
                    per_class_frame_counts[cname]["fp"] += 1
                    total_neg_window_fp_frames += 1
                elif gt_on and (not pred_on):
                    total_fr_fn += 1
                    per_class_frame_counts[cname]["fn"] += 1
                else:
                    total_fr_tn += 1
                    per_class_frame_counts[cname]["tn"] += 1
                if not gt_on:
                    total_neg_window_frames += 1

        # Per-class event matching
        ev_match = match_events_one_to_one(
            predicted_segments=vid_segments,
            gt_events=v_gt,
            min_overlap_seconds=min_overlap_seconds,
            min_temporal_iou=min_temporal_iou,
        )
        total_ev_tp += ev_match["tp"]
        total_ev_fp += ev_match["fp"]
        total_ev_spurious_fp += ev_match["spurious_fp"]
        total_ev_frag_fp += ev_match["fragment_fp"]
        total_ev_fn += ev_match["fn"]
        onset_delays.extend(ev_match["onset_delays_non_zero"])

        # Combined hazard (fire OR smoke) segment & timeline evaluation
        any_mask = [vid_masks["fire"][i] or vid_masks["smoke"][i] for i in range(len(ts))]
        any_conf = [max(vid_confs["fire"][i], vid_confs["smoke"][i]) for i in range(len(ts))]
        any_segments = extract_segments_from_mask(
            active_mask=any_mask,
            confidences=any_conf,
            timestamps_sec=ts,
            class_name="fire_or_smoke",
            frame_duration_sec=frame_dur,
            merge_gap_sec=0.0,
        )
        # Union GT intervals for any hazard in this video
        any_gt_events: list[GroundTruthEvent] = []
        if v_gt:
            gt_s = min(g.start_sec for g in v_gt)
            gt_e = max(g.end_sec for g in v_gt)
            any_gt_events.append(
                GroundTruthEvent(vid_id, f"{vid_id}_hazard", "fire_or_smoke", gt_s, gt_e)
            )

        for f_idx, t_sec in enumerate(ts):
            gt_any = any(g.start_sec <= t_sec <= g.end_sec for g in any_gt_events)
            pr_any = any_mask[f_idx]
            if gt_any and pr_any:
                any_fr_tp += 1
            elif (not gt_any) and pr_any:
                any_fr_fp += 1
            elif gt_any and (not pr_any):
                any_fr_fn += 1
            else:
                any_fr_tn += 1

        any_ev_match = match_events_one_to_one(
            predicted_segments=any_segments,
            gt_events=any_gt_events,
            min_overlap_seconds=min_overlap_seconds,
            min_temporal_iou=min_temporal_iou,
        )
        any_ev_tp += any_ev_match["tp"]
        any_ev_fp += any_ev_match["fp"]
        any_ev_fn += any_ev_match["fn"]
        any_onset_delays.extend(any_ev_match["onset_delays_non_zero"])

        per_video_results[vid_id] = {
            "duration_sec": vdata["metadata"]["duration_sec"],
            "fire_segments": [s.to_dict() for s in vid_segments if s.class_name == "fire"],
            "smoke_segments": [s.to_dict() for s in vid_segments if s.class_name == "smoke"],
            "hazard_segments": [s.to_dict() for s in any_segments],
            "active_masks": vid_masks,
            "event_match": {
                "tp": ev_match["tp"],
                "fp": ev_match["fp"],
                "spurious_fp": ev_match["spurious_fp"],
                "fragment_fp": ev_match["fragment_fp"],
                "fn": ev_match["fn"],
            },
        }

    ev_p, ev_r, ev_f1 = _safe_prf(total_ev_tp, total_ev_fp, total_ev_fn)
    # Also compute spurious-only precision (counting only true false-alarm segments, ignoring intra-event fragmentation)
    sp_p, sp_r, sp_f1 = _safe_prf(total_ev_tp, total_ev_spurious_fp, total_ev_fn)
    fr_p, fr_r, fr_f1 = _safe_prf(total_fr_tp, total_fr_fp, total_fr_fn)
    any_fr_p, any_fr_r, any_fr_f1 = _safe_prf(any_fr_tp, any_fr_fp, any_fr_fn)
    any_ev_p, any_ev_r, any_ev_f1 = _safe_prf(any_ev_tp, any_ev_fp, any_ev_fn)

    per_class_summary: dict[str, Any] = {}
    for cname in ("fire", "smoke"):
        c = per_class_frame_counts[cname]
        cp, cr, cf1 = _safe_prf(c["tp"], c["fp"], c["fn"])
        per_class_summary[cname] = {**c, "precision": cp, "recall": cr, "f1": cf1}

    return {
        "config_name": config_name,
        "model_label": model_label,
        "method_name": str(method_config.get("name", "single_frame")),
        "thresholds_by_class": thresholds_by_class,
        "deactivation_threshold": deactivation_threshold,
        "cooldown_seconds": cooldown_seconds,
        "frame_level": {
            "tp": total_fr_tp,
            "fp": total_fr_fp,
            "fn": total_fr_fn,
            "tn": total_fr_tn,
            "precision": fr_p,
            "recall": fr_r,
            "f1": fr_f1,
            "negative_window_fp_frames": total_neg_window_fp_frames,
            "negative_window_total_frames": total_neg_window_frames,
            "negative_window_fpr_pct": round(
                (total_neg_window_fp_frames / max(1, total_neg_window_frames)) * 100.0, 2
            ),
            "per_class": per_class_summary,
        },
        "event_level": {
            "gt_events": len(gt_events),
            "predicted_segments": len(segment_rows),
            "tp": total_ev_tp,
            "fp": total_ev_fp,
            "spurious_fp": total_ev_spurious_fp,
            "fragment_fp": total_ev_frag_fp,
            "fn": total_ev_fn,
            "precision": ev_p,
            "recall": ev_r,
            "f1": ev_f1,
            "spurious_only_precision": sp_p,
            "spurious_only_f1": sp_f1,
            "alert_triggers_with_cooldown": total_alert_triggers,
            "mean_onset_delay_sec": round(statistics.mean(onset_delays), 3) if onset_delays else 0.0,
        },
        "any_hazard_level": {
            "frame_tp": any_fr_tp,
            "frame_fp": any_fr_fp,
            "frame_fn": any_fr_fn,
            "frame_precision": any_fr_p,
            "frame_recall": any_fr_r,
            "frame_f1": any_fr_f1,
            "event_tp": any_ev_tp,
            "event_fp": any_ev_fp,
            "event_fn": any_ev_fn,
            "event_precision": any_ev_p,
            "event_recall": any_ev_r,
            "event_f1": any_ev_f1,
            "mean_onset_delay_sec": round(statistics.mean(any_onset_delays), 3) if any_onset_delays else 0.0,
        },
        "per_video": per_video_results,
        "segment_rows": segment_rows,
    }


def plot_video_timelines(
    *,
    gt_events: list[GroundTruthEvent],
    e02_eval: dict[str, Any],
    e04_eval: dict[str, Any],
    e05_eval: dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot clean timeline comparison (GT vs E02 vs E04 vs E05) across all videos."""
    videos = sorted(e02_eval["per_video"].keys())
    fig, axes = plt.subplots(len(videos), 1, figsize=(13, 2.15 * len(videos)), constrained_layout=True)
    if len(videos) == 1:
        axes = [axes]

    gt_by_vid: dict[str, list[GroundTruthEvent]] = {}
    for g in gt_events:
        gt_by_vid.setdefault(g.video_id, []).append(g)

    rows_spec = [
        ("GT", None, 3.0),
        ("E02 Base", e02_eval, 2.0),
        ("E04 Tuned", e04_eval, 1.0),
        (f"E05 ({e05_eval['method_name']})", e05_eval, 0.0),
    ]
    colors = {"fire": "#E53935", "smoke": "#546E7A"}

    for ax, vid_id in zip(axes, videos):
        dur = float(e02_eval["per_video"][vid_id]["duration_sec"])
        ax.set_xlim(0.0, max(1.0, dur))
        ax.set_ylim(-0.55, 3.65)
        ax.set_yticks([r[2] for r in rows_spec])
        ax.set_yticklabels([r[0] for r in rows_spec], fontsize=9, fontweight="bold")
        ax.set_title(f"{vid_id} ({dur:.1f}s)", loc="left", fontsize=10, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)

        # Draw GT
        for g in gt_by_vid.get(vid_id, []):
            y_off = 0.14 if g.class_name == "fire" else -0.18
            ax.barh(
                3.0 + y_off,
                max(0.08, g.end_sec - g.start_sec),
                left=g.start_sec,
                height=0.26,
                color=colors[g.class_name],
                alpha=0.88,
                edgecolor="black",
                linewidth=0.5,
            )

        # Draw predicted models
        for _label, ev_dict, y_base in rows_spec[1:]:
            assert ev_dict is not None
            pv = ev_dict["per_video"][vid_id]
            for cname, key, y_off in (("fire", "fire_segments", 0.14), ("smoke", "smoke_segments", -0.18)):
                for seg in pv[key]:
                    w = max(0.08, float(seg["end_sec"]) - float(seg["start_sec"]))
                    ax.barh(
                        y_base + y_off,
                        w,
                        left=float(seg["start_sec"]),
                        height=0.26,
                        color=colors[cname],
                        alpha=0.85,
                    )

    axes[-1].set_xlabel("Time (seconds)", fontsize=10, fontweight="bold")
    legend_handles = [
        mpatches.Patch(color=colors["fire"], label="Fire segment (top sub-bar)"),
        mpatches.Patch(color=colors["smoke"], label="Smoke segment (bottom sub-bar)"),
    ]
    fig.legend(handles=legend_handles, loc="upper right", ncol=2, frameon=True)
    fig.suptitle(
        "Video Fire & Smoke Segment Detection: Ground Truth vs E02 (Baseline) vs E04 (Fine-Tuned) vs E05 (+ Temporal)",
        fontsize=12,
        fontweight="bold",
    )
    ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def render_side_by_side_demo(
    *,
    video_path: Path,
    e02_video_data: dict[str, Any],
    e05_video_data: dict[str, Any],
    e02_masks: dict[str, list[bool]],
    e05_masks: dict[str, list[bool]],
    e02_thresholds: dict[str, float],
    e05_thresholds: dict[str, float],
    e05_method_name: str,
    output_path: Path,
    e05_deactivation_threshold: float = 0.20,
    target_panel_width: int = 640,
) -> Path:
    """Render a side-by-side MP4 demo comparing E02 Baseline (left) vs E05 Final (right).

    Bounding boxes on the right (E05) panel are strictly gated by the causal temporal
    smoother's active state: suppressed single-frame spikes are hidden and flagged with
    a `FILTERED` badge, while hysteresis-bridged detections (`deact <= conf < act`)
    remain visible and marked `[HYST]`.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for demo rendering: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = float(target_panel_width) / float(orig_w)
    pw = int(target_panel_width)
    ph = int(round(orig_h * scale))
    # Cap height for portrait phone videos so side-by-side stays crisp & compact
    if ph > 720:
        scale = 720.0 / float(orig_h)
        ph = 720
        pw = int(round(orig_w * scale))

    header_h = 44
    footer_h = 34
    out_w = pw * 2 + 4
    out_h = ph + header_h + footer_h

    ensure_dir(output_path.parent)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (out_w, out_h))

    cls_colors = {0: (0, 60, 255), 1: (220, 150, 40)}  # BGR: fire=red-orange, smoke=steel-blue
    cls_names = {0: "fire", 1: "smoke"}
    font_scale = 0.48 if pw >= 520 else 0.38

    def _draw_panel(
        frame_resized: np.ndarray,
        boxes: list[list[float]],
        thresholds: dict[str, float],
        fire_on: bool,
        smoke_on: bool,
        title: str,
        t_sec: float,
        footer_text: str,
        *,
        gate_by_mask: bool = False,
        deact_threshold: float = 0.20,
        suppressed_classes: list[str] | None = None,
        bridged_classes: list[str] | None = None,
    ) -> np.ndarray:
        panel = np.zeros((ph + header_h + footer_h, pw, 3), dtype=np.uint8)
        panel[header_h : header_h + ph, :] = frame_resized

        active_by_cls = {"fire": fire_on, "smoke": smoke_on}
        for b in boxes:
            cid, conf, x1, y1, x2, y2 = int(b[0]), float(b[1]), b[2], b[3], b[4], b[5]
            cname = cls_names.get(cid, str(cid))
            act_thr = thresholds[cname]
            if gate_by_mask:
                if not active_by_cls.get(cname, False):
                    continue
                eff_thr = min(act_thr, deact_threshold)
                if conf < eff_thr:
                    continue
                is_hyst = conf < act_thr
            else:
                if conf < act_thr:
                    continue
                is_hyst = False

            p1 = (int(round(x1 * scale)), int(round(y1 * scale)) + header_h)
            p2 = (int(round(x2 * scale)), int(round(y2 * scale)) + header_h)
            col = cls_colors.get(cid, (0, 255, 0))
            cv2.rectangle(panel, p1, p2, col, 2)
            lbl = f"{cname} {conf:.2f}" + (" [HYST]" if is_hyst else "")
            cv2.putText(
                panel,
                lbl,
                (p1[0], max(header_h + 16, p1[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                col,
                2,
            )

        # In-frame badge when E05 actively filters a false spike or bridges a dip
        badge_y = header_h + 24
        if suppressed_classes:
            badge_txt = "FILTERED FP: " + "+".join(c.upper() for c in suppressed_classes)
            (tw, th), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
            cv2.rectangle(panel, (8, badge_y - th - 6), (18 + tw, badge_y + 6), (30, 130, 30), -1)
            cv2.putText(panel, badge_txt, (13, badge_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)
            badge_y += 30
        if bridged_classes:
            badge_txt = "BRIDGED (HYST): " + "+".join(c.upper() for c in bridged_classes)
            (tw, th), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
            cv2.rectangle(panel, (8, badge_y - th - 6), (18 + tw, badge_y + 6), (160, 110, 20), -1)
            cv2.putText(panel, badge_txt, (13, badge_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)

        # Header status banner
        status_parts = []
        if fire_on:
            status_parts.append("FIRE")
        if smoke_on:
            status_parts.append("SMOKE")
        status_txt = "ALERT: " + "+".join(status_parts) if status_parts else "CLEAR"
        banner_col = (25, 25, 190) if fire_on else ((140, 95, 25) if smoke_on else (45, 95, 45))
        cv2.rectangle(panel, (0, 0), (pw, header_h), banner_col, -1)
        cv2.putText(
            panel,
            f"{title} | t={t_sec:.2f}s | {status_txt}",
            (10, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
        )

        # Footer cumulative telemetry bar
        fy = header_h + ph
        cv2.rectangle(panel, (0, fy), (pw, fy + footer_h), (28, 28, 28), -1)
        cv2.putText(
            panel,
            footer_text,
            (10, fy + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.92,
            (230, 230, 230),
            1,
        )
        return panel

    e02_boxes = e02_video_data["boxes"]
    e05_boxes = e05_video_data["boxes"]
    e02_fire_cnt = 0
    e02_smoke_cnt = 0
    e02_switches = 0
    e05_fire_cnt = 0
    e05_smoke_cnt = 0
    e05_switches = 0
    e05_filtered_cnt = 0
    e05_bridged_cnt = 0
    prev_e02_state = (False, False)
    prev_e05_state = (False, False)

    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or idx >= len(e02_boxes) or idx >= len(e05_boxes):
                break
            resized = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA)
            t_sec = idx / fps

            e02_f, e02_s = bool(e02_masks["fire"][idx]), bool(e02_masks["smoke"][idx])
            e05_f, e05_s = bool(e05_masks["fire"][idx]), bool(e05_masks["smoke"][idx])

            e02_fire_cnt += int(e02_f)
            e02_smoke_cnt += int(e02_s)
            if (e02_f, e02_s) != prev_e02_state:
                e02_switches += 1
                prev_e02_state = (e02_f, e02_s)

            e05_fire_cnt += int(e05_f)
            e05_smoke_cnt += int(e05_s)
            if (e05_f, e05_s) != prev_e05_state:
                e05_switches += 1
                prev_e05_state = (e05_f, e05_s)

            suppressed_now: list[str] = []
            bridged_now: list[str] = []
            if e02_f and not e05_f:
                suppressed_now.append("fire")
                e05_filtered_cnt += 1
            elif e05_f and not e02_f:
                bridged_now.append("fire")
                e05_bridged_cnt += 1
            if e02_s and not e05_s:
                suppressed_now.append("smoke")
                e05_filtered_cnt += 1
            elif e05_s and not e02_s:
                bridged_now.append("smoke")
                e05_bridged_cnt += 1

            left = _draw_panel(
                resized,
                e02_boxes[idx],
                e02_thresholds,
                e02_f,
                e02_s,
                "E02 Baseline",
                t_sec,
                f"Fire:{e02_fire_cnt}f  Smoke:{e02_smoke_cnt}f  StateFlips:{e02_switches}",
                gate_by_mask=False,
            )
            right = _draw_panel(
                resized,
                e05_boxes[idx],
                e05_thresholds,
                e05_f,
                e05_s,
                f"E05 ({e05_method_name})",
                t_sec,
                f"Fire:{e05_fire_cnt}f  Smoke:{e05_smoke_cnt}f  Flips:{e05_switches}  Filtered:{e05_filtered_cnt}  Bridged:{e05_bridged_cnt}",
                gate_by_mask=True,
                deact_threshold=e05_deactivation_threshold,
                suppressed_classes=suppressed_now,
                bridged_classes=bridged_now,
            )
            canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
            canvas[:, :pw] = left
            canvas[:, pw + 4 :] = right
            writer.write(canvas)
            idx += 1
    finally:
        cap.release()
        writer.release()

    return output_path


def evaluate_videos(
    cfg: AppConfig,
    *,
    videos_dir: Path | str | None = None,
    ground_truth_csv: Path | str | None = None,
    output_dir: Path | str | None = None,
    demo_dir: Path | str | None = None,
    device: str = "auto",
    render_demos: bool = True,
    demo_video_names: list[str] | None = None,
    use_cache: bool = False,
) -> dict[str, Any]:
    """Run complete Phase 09 video evaluation comparing E02 Baseline, E04 Tuned, and E05 Temporal."""
    resolved_videos_dir = (
        Path(videos_dir).resolve()
        if videos_dir is not None
        else cfg.resolve_path("Video_AI/a1_fire")
    )
    resolved_gt_path = (
        Path(ground_truth_csv).resolve()
        if ground_truth_csv is not None
        else cfg.resolve_path("data/ground_truth/video_events.csv")
    )
    out_dir = (
        Path(output_dir).resolve()
        if output_dir is not None
        else cfg.resolve_path("results/video_evaluation")
    )
    resolved_demo_dir = (
        Path(demo_dir).resolve()
        if demo_dir is not None
        else cfg.resolve_path(
            cfg.temporal.get("event_evaluation", {}).get("output_dir", "results/demo_videos")
        )
    )
    ensure_dir(out_dir)

    video_paths = discover_videos(resolved_videos_dir)
    gt_events = load_video_ground_truth(resolved_gt_path)

    # Resolve E02 (selected pretrained baseline) and E03/E04 (finetuned checkpoint)
    e02_ckpt = cfg.resolve_path("models/pretrained/yolo11s_fire_smoke/firedetect-11s.pt")
    e03_ckpt = cfg.resolve_path("models/finetuned/E03_yolo11s_fire_smoke_finetuned_640_best.pt")
    if not e02_ckpt.is_file():
        raise FileNotFoundError(f"E02 baseline checkpoint not found: {e02_ckpt}")
    if not e03_ckpt.is_file():
        raise FileNotFoundError(f"E03 finetuned checkpoint not found: {e03_ckpt}")

    eval_cfg = cfg.evaluation.get("evaluation", {})
    imgsz = int(eval_cfg.get("imgsz", 640))
    nms_iou = float(eval_cfg.get("nms_iou_threshold", 0.70))
    seed = cfg.seed
    canonical = cfg.canonical_classes
    identity_map = {0: 0, 1: 1}  # Verified for both E02 (Fire/Smoke) and E03 (fire/smoke)

    # Load tuned per-class thresholds from E04 summary if available
    e04_thresholds = {"fire": 0.40, "smoke": 0.35}
    e04_summary_path = cfg.resolve_path("results/optimized/latest_threshold_tuning.json")
    if e04_summary_path.is_file():
        try:
            e04_json = json.loads(e04_summary_path.read_text(encoding="utf-8"))
            if e04_json.get("experiment_id") == "E04":
                sel_thr = e04_json.get("selected_operating_point", {}).get("thresholds_by_class")
                if isinstance(sel_thr, dict) and "fire" in sel_thr and "smoke" in sel_thr:
                    e04_thresholds = {"fire": float(sel_thr["fire"]), "smoke": float(sel_thr["smoke"])}
        except Exception:
            pass

    e02_thresholds = {"fire": 0.25, "smoke": 0.25}

    # 1. Run real video inference for E02 and E03/E04 with hardware monitoring
    cache_dir = ensure_dir(out_dir / "frame_predictions")
    e02_inf = run_model_on_videos(
        checkpoint_path=e02_ckpt,
        model_tag="E02_yolo11s_baseline",
        raw_to_canonical_id=identity_map,
        canonical_classes=canonical,
        video_paths=video_paths,
        cache_path=cache_dir / "E02_frame_predictions.json",
        imgsz=imgsz,
        nms_iou_threshold=nms_iou,
        raw_conf_threshold=0.10,
        device=device,
        seed=seed,
        use_cache=use_cache,
    )
    e03_inf = run_model_on_videos(
        checkpoint_path=e03_ckpt,
        model_tag="E03_yolo11s_finetuned",
        raw_to_canonical_id=identity_map,
        canonical_classes=canonical,
        video_paths=video_paths,
        cache_path=cache_dir / "E03_frame_predictions.json",
        imgsz=imgsz,
        nms_iou_threshold=nms_iou,
        raw_conf_threshold=0.10,
        device=device,
        seed=seed,
        use_cache=use_cache,
    )

    # Save video metadata CSV
    meta_rows = [e03_inf["videos"][vp.name]["metadata"] for vp in video_paths]
    write_csv(
        out_dir / "video_metadata.csv",
        meta_rows,
        fieldnames=[
            "video_id",
            "width",
            "height",
            "orientation",
            "fps",
            "decoded_frames",
            "duration_sec",
            "codec",
            "file_size_mb",
        ],
    )

    # Save hardware benchmark CSV for real video runs
    hw_rows = []
    for tag, inf in (("E02_baseline", e02_inf), ("E03_finetuned", e03_inf)):
        agg = inf["aggregate_timing"]
        tel = inf["hardware_telemetry"]
        hw_rows.append(
            {
                "model_tag": tag,
                "device": inf["device"],
                "total_videos": agg["total_videos"],
                "total_frames": agg["total_frames"],
                "model_ms_per_frame": agg["model_ms_per_frame"],
                "model_fps": agg["model_fps"],
                "e2e_ms_per_frame": agg["e2e_ms_per_frame"],
                "e2e_fps": agg["e2e_fps"],
                "torch_peak_vram_alloc_mb": tel.get("torch_peak_vram_allocated_mb"),
                "torch_peak_vram_reserved_mb": tel.get("torch_peak_vram_reserved_mb"),
                "nvml_vram_max_mb": tel.get("nvml_vram_used_mb_max"),
                "gpu_util_mean_pct": tel.get("gpu_util_percent_mean"),
                "gpu_util_max_pct": tel.get("gpu_util_percent_max"),
                "gpu_temp_max_c": tel.get("gpu_temp_c_max"),
                "gpu_power_max_w": tel.get("gpu_power_w_max"),
                "cpu_util_mean_pct": tel.get("cpu_percent_mean"),
                "process_rss_max_mb": tel.get("process_rss_mb_max"),
            }
        )
    write_csv(
        out_dir / "video_hardware_benchmark.csv",
        hw_rows,
        fieldnames=list(hw_rows[0].keys()) if hw_rows else [],
    )

    # 2. Evaluate E02, E04, and all causal temporal smoothing methods (E05)
    tcfg = cfg.temporal.get("temporal", {})
    ecfg = cfg.temporal.get("event_evaluation", {})
    deact_thr = float(tcfg.get("deactivation_threshold", 0.20))
    cooldown_sec = float(tcfg.get("cooldown_seconds", 5.0))
    min_ov = float(ecfg.get("min_overlap_seconds", 0.1))
    min_tiou = float(ecfg.get("min_temporal_iou", 0.0))
    methods = tcfg.get(
        "methods",
        [
            {"name": "single_frame", "type": "single_frame"},
            {"name": "consecutive_3", "type": "consecutive", "min_consecutive_frames": 3},
            {"name": "k_of_n_2_of_3", "type": "k_of_n", "k": 2, "n": 3},
            {"name": "k_of_n_3_of_5", "type": "k_of_n", "k": 3, "n": 5},
            {"name": "k_of_n_5_of_10", "type": "k_of_n", "k": 5, "n": 10},
        ],
    )

    evaluations: list[dict[str, Any]] = []
    e02_eval: dict[str, Any] | None = None
    e02_temporal_candidates: list[dict[str, Any]] = []
    for mcfg in methods:
        mname = str(mcfg.get("name", mcfg.get("type", "single_frame")))
        is_single = mcfg.get("type") == "single_frame"
        cname = "E02_baseline_single_frame" if is_single else f"E05_E02_{mname}"
        mlabel = (
            "E02 Baseline (YOLO11s @ 0.25/0.25)"
            if is_single
            else f"E05 (E02 + {mname})"
        )
        ev = evaluate_temporal_configuration(
            inference_payload=e02_inf,
            gt_events=gt_events,
            config_name=cname,
            model_label=mlabel,
            thresholds_by_class=e02_thresholds,
            method_config=mcfg,
            deactivation_threshold=deact_thr,
            cooldown_seconds=cooldown_sec,
            min_overlap_seconds=min_ov,
            min_temporal_iou=min_tiou,
        )
        evaluations.append(ev)
        if is_single:
            e02_eval = ev
        else:
            e02_temporal_candidates.append(ev)

    # E04 (single_frame) + causal temporal methods on E04 (diagnostic for in-domain vs OOD shift)
    e04_eval: dict[str, Any] | None = None
    e04_temporal_candidates: list[dict[str, Any]] = []
    for mcfg in methods:
        mname = str(mcfg.get("name", mcfg.get("type", "single_frame")))
        is_single = mcfg.get("type") == "single_frame"
        cname = "E04_finetuned_single_frame" if is_single else f"E05_E04_{mname}"
        mlabel = (
            f"E04 Fine-Tuned ({e04_thresholds['fire']:.2f}/{e04_thresholds['smoke']:.2f})"
            if is_single
            else f"E05 (E04 + {mname})"
        )
        ev = evaluate_temporal_configuration(
            inference_payload=e03_inf,
            gt_events=gt_events,
            config_name=cname,
            model_label=mlabel,
            thresholds_by_class=e04_thresholds,
            method_config=mcfg,
            deactivation_threshold=deact_thr,
            cooldown_seconds=cooldown_sec,
            min_overlap_seconds=min_ov,
            min_temporal_iou=min_tiou,
        )
        evaluations.append(ev)
        if is_single:
            e04_eval = ev
        else:
            e04_temporal_candidates.append(ev)

    assert e02_eval is not None and e04_eval is not None
    # Select best E05 temporal config overall across all temporal candidates by measured Frame F1
    all_temporal_candidates = e02_temporal_candidates + e04_temporal_candidates
    best_e05 = max(
        all_temporal_candidates,
        key=lambda x: (
            x["frame_level"]["f1"],
            -x["event_level"]["spurious_fp"],
            -x["event_level"]["predicted_segments"],
            -x["event_level"]["mean_onset_delay_sec"],
        ),
    )
    best_e05_uses_e02 = best_e05["config_name"].startswith("E05_E02_")

    # Write temporal_comparison.csv
    comp_rows = []
    for ev in evaluations:
        fl = ev["frame_level"]
        el = ev["event_level"]
        ah = ev["any_hazard_level"]
        comp_rows.append(
            {
                "config_name": ev["config_name"],
                "model_label": ev["model_label"],
                "method_name": ev["method_name"],
                "fire_thr": ev["thresholds_by_class"]["fire"],
                "smoke_thr": ev["thresholds_by_class"]["smoke"],
                "frame_tp": fl["tp"],
                "frame_fp": fl["fp"],
                "frame_fn": fl["fn"],
                "frame_precision": fl["precision"],
                "frame_recall": fl["recall"],
                "frame_f1": fl["f1"],
                "neg_window_fp_frames": fl["negative_window_fp_frames"],
                "neg_window_fpr_pct": fl["negative_window_fpr_pct"],
                "fire_frame_f1": fl["per_class"]["fire"]["f1"],
                "smoke_frame_f1": fl["per_class"]["smoke"]["f1"],
                "event_tp": el["tp"],
                "event_fp": el["fp"],
                "event_spurious_fp": el["spurious_fp"],
                "event_fragment_fp": el["fragment_fp"],
                "event_fn": el["fn"],
                "event_precision": el["precision"],
                "event_recall": el["recall"],
                "event_f1": el["f1"],
                "predicted_segments": el["predicted_segments"],
                "alert_triggers_cooldown": el["alert_triggers_with_cooldown"],
                "mean_onset_delay_sec": el["mean_onset_delay_sec"],
                "any_hazard_frame_p": ah["frame_precision"],
                "any_hazard_frame_r": ah["frame_recall"],
                "any_hazard_frame_f1": ah["frame_f1"],
                "any_hazard_onset_delay_sec": ah["mean_onset_delay_sec"],
            }
        )
    write_csv(
        out_dir / "temporal_comparison.csv",
        comp_rows,
        fieldnames=list(comp_rows[0].keys()) if comp_rows else [],
    )

    # Write all detected segments CSV (for E02, E04, and best E05)
    all_seg_rows: list[dict[str, Any]] = []
    for ev in (e02_eval, e04_eval, best_e05):
        all_seg_rows.extend(ev["segment_rows"])
    write_csv(
        out_dir / "detected_segments.csv",
        all_seg_rows,
        fieldnames=list(all_seg_rows[0].keys())
        if all_seg_rows
        else [
            "config_name",
            "model_label",
            "method_name",
            "video_id",
            "class_name",
            "start_frame",
            "end_frame",
            "start_sec",
            "end_sec",
            "duration_sec",
            "active_frames",
            "peak_confidence",
        ],
    )

    # 3. Timeline visualization
    timeline_fig = plot_video_timelines(
        gt_events=gt_events,
        e02_eval=e02_eval,
        e04_eval=e04_eval,
        e05_eval=best_e05,
        output_path=out_dir / "video_timeline_comparison.png",
    )

    # 4. Side-by-side comparison demo videos (E02 Baseline vs Best E05)
    rendered_demos: list[str] = []
    if render_demos:
        target_names = set(
            demo_video_names
            if demo_video_names is not None
            else ["factory1.mp4", "factory2.mp4", "factory3.mp4", "phone4.mp4"]
        )
        e05_inf_src = e02_inf if best_e05_uses_e02 else e03_inf
        e05_thr_src = e02_thresholds if best_e05_uses_e02 else e04_thresholds
        for vp in video_paths:
            if vp.name not in target_names:
                continue
            out_mp4 = resolved_demo_dir / f"{vp.stem}_compare_E02_vs_E05.mp4"
            render_side_by_side_demo(
                video_path=vp,
                e02_video_data=e02_inf["videos"][vp.name],
                e05_video_data=e05_inf_src["videos"][vp.name],
                e02_masks=e02_eval["per_video"][vp.name]["active_masks"],
                e05_masks=best_e05["per_video"][vp.name]["active_masks"],
                e02_thresholds=e02_thresholds,
                e05_thresholds=e05_thr_src,
                e05_method_name=best_e05["method_name"],
                e05_deactivation_threshold=deact_thr,
                output_path=out_mp4,
            )
            rendered_demos.append(str(out_mp4))

    # Strip verbose per-frame masks before writing compact summary JSON
    def _compact_eval(ev: dict[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in ev.items()
            if k not in {"per_video", "segment_rows"}
        } | {
            "per_video": {
                vid: {pk: pv for pk, pv in vdict.items() if pk != "active_masks"}
                for vid, vdict in ev["per_video"].items()
            }
        }

    summary = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "videos_dir": str(resolved_videos_dir),
        "ground_truth_csv": str(resolved_gt_path) if resolved_gt_path.is_file() else None,
        "config_hash": cfg.config_hash(),
        "selected_e05_config": best_e05["config_name"],
        "selected_e05_method": best_e05["method_name"],
        "video_metadata": meta_rows,
        "hardware_benchmark": hw_rows,
        "comparison_table": comp_rows,
        "key_evaluations": {
            "E02_baseline": _compact_eval(e02_eval),
            "E04_finetuned_single_frame": _compact_eval(e04_eval),
            "E05_best_temporal": _compact_eval(best_e05),
        },
        "timeline_figure": str(timeline_fig),
        "rendered_demo_videos": rendered_demos,
    }
    write_json(out_dir / "video_evaluation_summary.json", summary)

    # Write concise markdown summary report
    md_lines = [
        "# Phase 09 — Video Evaluation & Causal Temporal Smoothing Report",
        "",
        f"- **Videos evaluated:** `{len(video_paths)}` videos (`{e03_inf['aggregate_timing']['total_frames']}` frames, `{sum(r['duration_sec'] for r in meta_rows):.2f}s` total)",
        f"- **Device:** `{e03_inf['device']}` | **Model-Only FPS (E02 / E03):** `{e02_inf['aggregate_timing']['model_fps']} / {e03_inf['aggregate_timing']['model_fps']}` | **E2E Video FPS (E02 / E03):** `{e02_inf['aggregate_timing']['e2e_fps']} / {e03_inf['aggregate_timing']['e2e_fps']}`",
        f"- **Best E05 Config (Cross-Domain Video):** `{best_e05['config_name']}` (hysteresis deactivation `{deact_thr}`, cooldown `{cooldown_sec}s`)",
        "",
        "## Temporal Method Comparison (Class-Aware Frame & Event Metrics)",
        "",
        "| Config | Frame P | Frame R | Frame F1 | Neg FP Frames | Ev TP/SpurFP/FN | Segs | Onset Delay (s) | Any-Hazard F1 |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in comp_rows:
        md_lines.append(
            f"| `{r['config_name']}` | {r['frame_precision']:.4f} | {r['frame_recall']:.4f} | "
            f"**{r['frame_f1']:.4f}** | {r['neg_window_fp_frames']} ({r['neg_window_fpr_pct']}%) | "
            f"{r['event_tp']}/{r['event_spurious_fp']}/{r['event_fn']} | {r['predicted_segments']} | "
            f"{r['mean_onset_delay_sec']:.2f} | {r['any_hazard_frame_f1']:.4f} |"
        )
    write_text(out_dir / "video_evaluation_report.md", "\n".join(md_lines) + "\n")

    return summary
