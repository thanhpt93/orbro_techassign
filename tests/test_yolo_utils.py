"""Unit tests for YOLO annotation parsing, validation, and object size bucketing."""

from __future__ import annotations

from pathlib import Path

from fire_smoke.utils.yolo import (
    classify_object_size_pixel,
    classify_object_size_ratio,
    parse_yolo_label_file,
    parse_yolo_lines,
)


def test_parse_valid_yolo_annotations() -> None:
    lines = [
        "1 0.541745 0.500000 0.751510 1.000000",
        "1 0.481221 0.458648 0.492036 0.841852",
        "0 0.638807 0.762171 0.048448 0.343972",
        "0 0.843108 0.411750 0.007675 0.045013",
    ]
    boxes, issues = parse_yolo_lines(lines, valid_class_ids={0, 1})
    assert issues == []
    assert len(boxes) == 4
    assert boxes[0].class_id == 1
    assert boxes[0].area_ratio > 0.75
    assert boxes[3].class_id == 0
    assert boxes[3].area_ratio < 0.001

    x1, y1, x2, y2 = boxes[3].to_xyxy(1920, 1080)
    assert 0 <= x1 < x2 <= 1920
    assert 0 <= y1 < y2 <= 1080


def test_parse_empty_negative_file(tmp_path: Path) -> None:
    empty_file = tmp_path / "neg.txt"
    empty_file.write_text("   \n\n", encoding="utf-8")
    boxes, issues, is_empty = parse_yolo_label_file(empty_file, valid_class_ids={0, 1})
    assert is_empty is True
    assert boxes == []
    assert issues == []


def test_detect_all_yolo_validation_errors() -> None:
    lines = [
        "0 0.5 0.5 0.2",                    # wrong field count
        "0.5 0.5 0.5 0.2 0.2",              # float class id
        "0 abc 0.5 0.2 0.2",                # non-numeric coordinate
        "2 0.5 0.5 0.2 0.2",                # invalid class id
        "0 0.5 0.5 0.0 0.2",                # zero width
        "0 0.5 0.5 0.2 -0.1",               # negative height
        "0 1.2 0.5 0.2 0.2",                # coordinate > 1
        "0 0.05 0.5 0.2 0.2",               # extends left outside [0, 1]
        "0 nan 0.5 0.2 0.2",                # NaN coordinate
        "1 0.5 0.5 0.2 0.2",                # valid line
    ]
    boxes, issues = parse_yolo_lines(lines, valid_class_ids={0, 1})
    assert len(boxes) == 1
    assert boxes[0].class_id == 1

    issue_types = {i.issue_type for i in issues}
    assert "invalid_yolo_format" in issue_types
    assert "invalid_class_id" in issue_types
    assert "non_positive_bbox_dimension" in issue_types
    assert "invalid_normalized_coordinate" in issue_types
    assert "bbox_outside_image" in issue_types


def test_object_size_classification() -> None:
    assert classify_object_size_pixel(500.0) == "small"
    assert classify_object_size_pixel(1024.0) == "medium"
    assert classify_object_size_pixel(9215.9) == "medium"
    assert classify_object_size_pixel(9216.0) == "large"

    assert classify_object_size_ratio(0.00035) == "small"
    assert classify_object_size_ratio(0.025) == "medium"
    assert classify_object_size_ratio(0.75) == "large"
