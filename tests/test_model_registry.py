"""Unit tests for Phase 04 model registry class normalization and checkpoint selection."""

from __future__ import annotations

from fire_smoke.model_registry import normalize_class_mapping, select_checkpoint_file


def test_normalize_class_mapping_handles_inverted_and_aliased_names() -> None:
    canonical = {0: "fire", 1: "smoke"}

    # Inverted order & uppercase
    norm1 = normalize_class_mapping({0: "Smoke", 1: "Fire"}, canonical)
    assert norm1["is_compatible"] is True
    assert norm1["raw_to_canonical_id"] == {0: 1, 1: 0}
    assert norm1["missing_canonical_classes"] == []

    # Aliased names with extra unmapped class
    norm2 = normalize_class_mapping({0: "flame", 1: "smoke_plume", 2: "person"}, canonical)
    assert norm2["is_compatible"] is True
    assert norm2["raw_to_canonical_id"] == {0: 0, 1: 1}
    assert norm2["unmapped_raw_classes"] == {2: "person"}

    # Single-class smoke-only checkpoint must be flagged incompatible (missing fire)
    norm_smoke_only = normalize_class_mapping({0: "smoke"}, canonical)
    assert norm_smoke_only["is_compatible"] is False
    assert norm_smoke_only["missing_canonical_classes"] == ["fire"]

    # Incompatible COCO-like names (never silently mapped!)
    norm3 = normalize_class_mapping({0: "person", 1: "bicycle", 2: "car"}, canonical)
    assert norm3["is_compatible"] is False
    assert set(norm3["missing_canonical_classes"]) == {"fire", "smoke"}


def test_select_checkpoint_file_picks_matching_architecture() -> None:
    files = [
        "README.md",
        "yolo11s_best.pt",
        "yolo11n_best.pt",
        "yolo11m_best.pt",
    ]
    assert select_checkpoint_file(files, architecture_hint="YOLO11n") == "yolo11n_best.pt"
    assert select_checkpoint_file(["best.pt", "last.pt"], architecture_hint="YOLOv8n") == "best.pt"
    assert select_checkpoint_file(["README.md", "config.json"], architecture_hint="YOLOv8n") is None
