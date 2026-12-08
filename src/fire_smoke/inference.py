"""Phase 05: Reproducible Ultralytics YOLO inference pipeline with canonical class normalization."""

from __future__ import annotations

import datetime as dt
import importlib
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from fire_smoke.metrics import Detection
from fire_smoke.utils.io import ensure_dir, write_csv, write_json


def seed_everything(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        torch = importlib.import_module("torch")
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def resolve_device(requested_device: str = "auto") -> str:
    """Resolve requested execution device ('auto', 'cuda', 'cuda:0', 'cpu')."""
    req = str(requested_device).strip().lower()
    if req == "cpu":
        return "cpu"
    try:
        torch = importlib.import_module("torch")
        if torch.cuda.is_available():
            return "cuda:0" if req in ("auto", "cuda") else requested_device
    except Exception:
        pass
    return "cpu"


def run_image_directory_inference(
    *,
    checkpoint_path: Path,
    image_paths: list[Path],
    raw_to_canonical_id: dict[int, int],
    canonical_classes: dict[int, str],
    output_dir: Path,
    imgsz: int = 640,
    batch_size: int = 1,
    nms_iou_threshold: float = 0.70,
    raw_conf_threshold: float = 0.001,
    max_det: int = 300,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Run reproducible inference on a list of images and save raw normalized predictions.

    Uses ``raw_conf_threshold=0.001`` by default so downstream evaluation can compute
    exact ranked AP50 and mAP50-95 as well as any confidence threshold sweep without
    re-running inference.
    """
    ensure_dir(output_dir)
    seed_everything(seed)
    resolved_device = resolve_device(device)

    torch = importlib.import_module("torch")
    ultralytics = importlib.import_module("ultralytics")
    model = ultralytics.YOLO(str(checkpoint_path))

    normalized_map = {int(k): int(v) for k, v in raw_to_canonical_id.items()}
    detections: list[Detection] = []
    raw_rows: list[dict[str, Any]] = []
    image_dimensions: dict[str, tuple[int, int]] = {}
    unmapped_pred_count = 0

    use_cuda = resolved_device.startswith("cuda") and torch.cuda.is_available()

    t_start = time.perf_counter()
    for idx in range(0, len(image_paths), max(1, batch_size)):
        batch_paths = image_paths[idx : idx + max(1, batch_size)]
        for p in batch_paths:
            with Image.open(p) as im:
                im = ImageOps.exif_transpose(im)
                image_dimensions[p.name] = im.size

        if use_cuda:
            torch.cuda.synchronize()

        results = model.predict(
            source=[str(p) for p in batch_paths],
            imgsz=imgsz,
            conf=raw_conf_threshold,
            iou=nms_iou_threshold,
            max_det=max_det,
            device=resolved_device,
            verbose=False,
        )

        if use_cuda:
            torch.cuda.synchronize()

        for img_path, res in zip(batch_paths, results):
            img_id = img_path.name
            boxes = res.boxes
            if boxes is None or len(boxes) == 0:
                continue

            xyxy_arr = boxes.xyxy.detach().cpu().numpy()
            conf_arr = boxes.conf.detach().cpu().numpy()
            cls_arr = boxes.cls.detach().cpu().numpy().astype(int)

            for xyxy, conf_val, raw_cid in zip(xyxy_arr, conf_arr, cls_arr):
                raw_cid_int = int(raw_cid)
                if raw_cid_int not in normalized_map:
                    unmapped_pred_count += 1
                    continue
                can_cid = normalized_map[raw_cid_int]
                bbox = (
                    float(xyxy[0]),
                    float(xyxy[1]),
                    float(xyxy[2]),
                    float(xyxy[3]),
                )
                detections.append(
                    Detection(
                        image_id=img_id,
                        class_id=can_cid,
                        confidence=float(conf_val),
                        bbox_xyxy=bbox,
                    )
                )
                raw_rows.append(
                    {
                        "image_id": img_id,
                        "raw_class_id": raw_cid_int,
                        "canonical_class_id": can_cid,
                        "class_name": canonical_classes.get(can_cid, str(can_cid)),
                        "confidence": round(float(conf_val), 6),
                        "x1": round(bbox[0], 3),
                        "y1": round(bbox[1], 3),
                        "x2": round(bbox[2], 3),
                        "y2": round(bbox[3], 3),
                    }
                )

    elapsed_sec = time.perf_counter() - t_start
    fps = len(image_paths) / elapsed_sec if elapsed_sec > 0 else 0.0

    pred_meta = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "checkpoint_path": str(checkpoint_path),
        "device": resolved_device,
        "imgsz": imgsz,
        "batch_size": batch_size,
        "nms_iou_threshold": nms_iou_threshold,
        "raw_conf_threshold": raw_conf_threshold,
        "max_det": max_det,
        "seed": seed,
        "num_images": len(image_paths),
        "num_raw_predictions": len(raw_rows),
        "unmapped_predictions_skipped": unmapped_pred_count,
        "elapsed_seconds": round(elapsed_sec, 4),
        "throughput_fps_wallclock": round(fps, 2),
    }

    write_csv(
        output_dir / "raw_predictions.csv",
        raw_rows,
        fieldnames=[
            "image_id",
            "raw_class_id",
            "canonical_class_id",
            "class_name",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
        ],
    )
    write_json(
        output_dir / "raw_predictions.json",
        {
            "metadata": pred_meta,
            "image_dimensions": {k: list(v) for k, v in image_dimensions.items()},
            "predictions": raw_rows,
        },
    )

    return {
        "metadata": pred_meta,
        "detections": detections,
        "image_dimensions": image_dimensions,
        "raw_rows": raw_rows,
    }
