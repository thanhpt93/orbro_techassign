"""Unit tests for Phase 01 environment inspection and missing-GPU graceful handling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fire_smoke import environment as env_mod


def test_missing_gpu_never_reported_as_zero(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(env_mod, "_inspect_gpu_via_pynvml", lambda: None)
    monkeypatch.setattr(env_mod, "_inspect_gpu_via_nvidia_smi", lambda: None)
    monkeypatch.setattr(
        env_mod,
        "_inspect_pytorch",
        lambda: {
            "installed": False,
            "version": None,
            "cuda_available": None,
            "cuda_runtime_version": None,
            "cudnn_version": None,
            "cudnn_enabled": None,
            "device_count": None,
            "device_names": [],
            "import_error": "No module named 'torch'",
        },
    )

    info, json_path, md_path = env_mod.run_environment_check(tmp_path)

    assert info["gpu"]["available"] is False
    assert info["gpu"]["monitoring_backend"] == "unavailable"
    assert info["gpu"]["device_count"] is None
    assert info["gpu"]["driver_version"] is None
    assert info["summary"]["gpu_model"] is None
    assert info["summary"]["gpu_vram_gb"] is None
    assert info["summary"]["cuda_available"] is None
    assert info["summary"]["cuda_runtime_version"] is None

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["summary"]["gpu_vram_gb"] is None

    md_text = md_path.read_text(encoding="utf-8")
    assert "Unavailable" in md_text
    assert "| GPU VRAM | 0" not in md_text


def test_collect_environment_basic_fields() -> None:
    info = env_mod.collect_environment_info()
    assert info["os"]["system"]
    assert info["python"]["version"]
    assert info["cpu"]["logical_cores"] >= 1
    assert info["memory"]["total_ram_gb"] > 0
    assert info["packages"]["psutil"] is not None
    assert info["packages"]["pyyaml"] is not None
