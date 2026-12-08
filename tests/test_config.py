"""Unit tests for configuration loading, overrides, and deterministic snapshots."""

from __future__ import annotations

from pathlib import Path

import pytest

from fire_smoke.config import DATASET_ROOT_ENV_VAR, find_project_root, load_config


def test_load_default_configs() -> None:
    root = find_project_root()
    cfg = load_config(project_root=root)

    assert cfg.seed == 42
    assert cfg.canonical_classes == {0: "fire", 1: "smoke"}
    assert cfg.raw_dataset_root == (root / "data/raw/fire&smoke").resolve()
    assert cfg.processed_dataset_root == (root / "data/processed/fire_smoke").resolve()
    assert cfg.manifests_dir == (root / "data/manifests").resolve()
    assert len(cfg.config_hash()) == 64


def test_dataset_root_precedence_env_and_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = find_project_root()
    env_dir = tmp_path / "from_env"
    cli_dir = tmp_path / "from_cli"

    monkeypatch.setenv(DATASET_ROOT_ENV_VAR, str(env_dir))
    cfg_env = load_config(project_root=root)
    assert cfg_env.raw_dataset_root == env_dir.resolve()

    cfg_cli = load_config(project_root=root, dataset_root_override=cli_dir)
    assert cfg_cli.raw_dataset_root == cli_dir.resolve()


def test_config_snapshot_and_hash_deterministic(tmp_path: Path) -> None:
    root = find_project_root()
    cfg_a = load_config(project_root=root)
    cfg_b = load_config(project_root=root)
    assert cfg_a.config_hash() == cfg_b.config_hash()

    snap_path = cfg_a.save_snapshot(tmp_path / "config_snapshot.json")
    assert snap_path.is_file()
    content = snap_path.read_text(encoding="utf-8")
    assert cfg_a.config_hash() in content


def test_missing_config_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(config_dir=tmp_path / "does_not_exist", project_root=tmp_path)
