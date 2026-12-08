"""YOLO object detection annotation parsing, validation, and box geometry helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class YoloBox:
    """A validated YOLO normalized bounding box."""

    line_number: int
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    @property
    def area_ratio(self) -> float:
        """Normalized area fraction of the full image (width * height)."""
        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        """Width divided by height."""
        return self.width / self.height if self.height > 0 else float("inf")

    def to_xyxy(self, img_width: int, img_height: int) -> tuple[float, float, float, float]:
        """Convert normalized YOLO coordinates to pixel [x1, y1, x2, y2]."""
        half_w = (self.width * img_width) / 2.0
        half_h = (self.height * img_height) / 2.0
        cx = self.x_center * img_width
        cy = self.y_center * img_height
        return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)

    def pixel_area(self, img_width: int, img_height: int) -> float:
        """Return box area in square pixels for the given image dimensions."""
        return (self.width * img_width) * (self.height * img_height)


@dataclass(frozen=True)
class AnnotationIssue:
    """Structured issue detected while parsing or validating a YOLO label file."""

    line_number: int
    issue_type: str
    detail: str
    raw_line: str


def _parse_int_strict(token: str) -> int | None:
    """Parse an integer class ID strictly (rejecting floats like '0.5')."""
    try:
        if "." in token or "e" in token.lower():
            return None
        return int(token)
    except ValueError:
        return None


def parse_yolo_lines(
    lines: list[str],
    valid_class_ids: set[int] | None = None,
    boundary_eps: float = 1e-6,
) -> tuple[list[YoloBox], list[AnnotationIssue]]:
    """Parse and strictly validate YOLO annotation text lines.

    An empty file or file containing only blank lines yields ``([], [])``;
    callers treat that as a valid negative/background sample.
    """
    boxes: list[YoloBox] = []
    issues: list[AnnotationIssue] = []

    for idx, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        parts = stripped.split()
        if len(parts) != 5:
            issues.append(
                AnnotationIssue(
                    line_number=idx,
                    issue_type="invalid_yolo_format",
                    detail=f"Expected 5 whitespace-separated fields, found {len(parts)}",
                    raw_line=stripped,
                )
            )
            continue

        class_id = _parse_int_strict(parts[0])
        if class_id is None:
            issues.append(
                AnnotationIssue(
                    line_number=idx,
                    issue_type="invalid_yolo_format",
                    detail=f"Non-integer class_id token: '{parts[0]}'",
                    raw_line=stripped,
                )
            )
            continue

        try:
            x_center, y_center, width, height = (float(p) for p in parts[1:])
        except ValueError:
            issues.append(
                AnnotationIssue(
                    line_number=idx,
                    issue_type="invalid_yolo_format",
                    detail="Non-numeric bounding box coordinate",
                    raw_line=stripped,
                )
            )
            continue

        coords = (x_center, y_center, width, height)
        if any(math.isnan(v) or math.isinf(v) for v in coords):
            issues.append(
                AnnotationIssue(
                    line_number=idx,
                    issue_type="invalid_normalized_coordinate",
                    detail="Coordinate contains NaN or Inf",
                    raw_line=stripped,
                )
            )
            continue

        line_has_error = False

        if valid_class_ids is not None and class_id not in valid_class_ids:
            issues.append(
                AnnotationIssue(
                    line_number=idx,
                    issue_type="invalid_class_id",
                    detail=f"class_id {class_id} not in allowed set {sorted(valid_class_ids)}",
                    raw_line=stripped,
                )
            )
            line_has_error = True

        if width <= 0.0 or height <= 0.0:
            issues.append(
                AnnotationIssue(
                    line_number=idx,
                    issue_type="non_positive_bbox_dimension",
                    detail=f"width={width}, height={height} must both be > 0",
                    raw_line=stripped,
                )
            )
            line_has_error = True

        if (
            x_center < -boundary_eps
            or x_center > 1.0 + boundary_eps
            or y_center < -boundary_eps
            or y_center > 1.0 + boundary_eps
            or width > 1.0 + boundary_eps
            or height > 1.0 + boundary_eps
        ):
            issues.append(
                AnnotationIssue(
                    line_number=idx,
                    issue_type="invalid_normalized_coordinate",
                    detail=(
                        f"Normalized values out of [0, 1]: "
                        f"x={x_center:.6f}, y={y_center:.6f}, w={width:.6f}, h={height:.6f}"
                    ),
                    raw_line=stripped,
                )
            )
            line_has_error = True
        elif width > 0.0 and height > 0.0:
            x1 = x_center - width / 2.0
            y1 = y_center - height / 2.0
            x2 = x_center + width / 2.0
            y2 = y_center + height / 2.0
            if (
                x1 < -boundary_eps
                or y1 < -boundary_eps
                or x2 > 1.0 + boundary_eps
                or y2 > 1.0 + boundary_eps
            ):
                issues.append(
                    AnnotationIssue(
                        line_number=idx,
                        issue_type="bbox_outside_image",
                        detail=(
                            f"Bounding box exceeds [0, 1] image boundaries: "
                            f"[{x1:.6f}, {y1:.6f}, {x2:.6f}, {y2:.6f}]"
                        ),
                        raw_line=stripped,
                    )
                )
                line_has_error = True

        if not line_has_error:
            boxes.append(
                YoloBox(
                    line_number=idx,
                    class_id=class_id,
                    x_center=x_center,
                    y_center=y_center,
                    width=width,
                    height=height,
                )
            )

    return boxes, issues


def parse_yolo_label_file(
    label_path: Path,
    valid_class_ids: set[int] | None = None,
    boundary_eps: float = 1e-6,
) -> tuple[list[YoloBox], list[AnnotationIssue], bool]:
    """Read and parse a YOLO annotation file.

    Returns ``(valid_boxes, issues, is_empty_file)``.
    """
    content = label_path.read_text(encoding="utf-8-sig", errors="replace")
    if not content.strip():
        return [], [], True
    lines = content.splitlines()
    boxes, issues = parse_yolo_lines(
        lines,
        valid_class_ids=valid_class_ids,
        boundary_eps=boundary_eps,
    )
    return boxes, issues, False


def classify_object_size_pixel(
    pixel_area: float,
    small_max: float = 1024.0,
    medium_max: float = 9216.0,
) -> str:
    """Classify bounding box size using COCO-style pixel area thresholds.

    Defaults:
      - small:  area < 32^2 (1,024 px^2)
      - medium: 32^2 <= area < 96^2 (9,216 px^2)
      - large:  area >= 96^2
    """
    if pixel_area < small_max:
        return "small"
    if pixel_area < medium_max:
        return "medium"
    return "large"


def classify_object_size_ratio(
    area_ratio: float,
    small_max: float = 0.01,
    medium_max: float = 0.05,
) -> str:
    """Classify bounding box size using normalized image area ratio (w * h)."""
    if area_ratio < small_max:
        return "small"
    if area_ratio < medium_max:
        return "medium"
    return "large"
