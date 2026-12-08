"""Configuration loader and validator for ORBRO-Fire-Smoke-Detection-A1."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fire_smoke.utils.hashing import sha256_json
from fire_smoke.utils.io import read_yaml, write_json

DATASET_ROOT_ENV_VAR = "FIRE_SMOKE_DATASET_ROOT"


@dataclass
class AppConfig:
    """Aggregated configuration loaded from configs/*.yaml."""

    project_root: Path
    config_dir: Path
    project: dict[str, Any] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)
    models: dict[str, Any] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)
    evaluation: dict[str, Any] = field(default_factory=dict)
    temporal: dict[str, Any] = field(default_factory=dict)

    def resolve_path(self, path_like: str | Path) -> Path:
        """Resolve a relative path against project_root; preserve absolute paths."""
        path = Path(path_like)
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()

    @property
    def canonical_classes(self) -> dict[int, str]:
        """Return canonical class ID -> class name mapping."""
        raw_map = self.project.get("classes", {}).get("canonical_mapping", {0: "fire", 1: "smoke"})
        return {int(k): str(v) for k, v in raw_map.items()}

    @property
    def seed(self) -> int:
        """Global default random seed."""
        return int(self.project.get("project", {}).get("seed", 42))

    @property
    def raw_dataset_root(self) -> Path:
        """Resolved path to the read-only raw dataset root."""
        raw_str = self.data.get("dataset", {}).get("raw_root", "data/raw/fire&smoke")
        return self.resolve_path(raw_str)

    @property
    def processed_dataset_root(self) -> Path:
        """Resolved path to the prepared processed dataset directory."""
        proc_str = self.data.get("dataset", {}).get("processed_root", "data/processed/fire_smoke")
        return self.resolve_path(proc_str)

    @property
    def manifests_dir(self) -> Path:
        """Resolved path to dataset manifest directory."""
        man_str = self.data.get("dataset", {}).get("manifests_dir", "data/manifests")
        return self.resolve_path(man_str)

    @property
    def audit_output_dir(self) -> Path:
        """Resolved path to Phase 02 dataset analysis output directory."""
        out_str = self.data.get("dataset", {}).get("audit_output_dir", "results/dataset_analysis")
        return self.resolve_path(out_str)

    @property
    def results_dir(self) -> Path:
        """Resolved path to top-level results directory."""
        return self.resolve_path(self.project.get("paths", {}).get("results_dir", "results"))

    @property
    def reports_dir(self) -> Path:
        """Resolved path to reports directory."""
        return self.resolve_path(self.project.get("paths", {}).get("reports_dir", "reports"))

    @property
    def logs_dir(self) -> Path:
        """Resolved path to logs directory."""
        return self.resolve_path(self.project.get("paths", {}).get("logs_dir", "logs"))

    def to_snapshot_dict(self) -> dict[str, Any]:
        """Return a serializable configuration snapshot (using relative/portable fields)."""
        return {
            "project": self.project,
            "data": self.data,
            "models": self.models,
            "training": self.training,
            "evaluation": self.evaluation,
            "temporal": self.temporal,
        }

    def config_hash(self) -> str:
        """Deterministic SHA-256 hash of all loaded configuration sections."""
        return sha256_json(self.to_snapshot_dict())

    def save_snapshot(self, output_path: Path) -> Path:
        """Write configuration snapshot JSON for experiment reproducibility."""
        snapshot = {
            "config_hash": self.config_hash(),
            "sections": self.to_snapshot_dict(),
        }
        return write_json(output_path, snapshot)


def find_project_root(start: Path | None = None) -> Path:
    """Locate the project root by walking upward for pyproject.toml or configs/project.yaml."""
    candidates: list[Path] = []
    if start is not None:
        candidates.append(start.resolve())
    candidates.append(Path.cwd().resolve())
    candidates.append(Path(__file__).resolve().parent)

    for base in candidates:
        current = base if base.is_dir() else base.parent
        for directory in [current, *current.parents]:
            if (directory / "configs" / "project.yaml").is_file() or (
                directory / "pyproject.toml"
            ).is_file():
                return directory
    return Path.cwd().resolve()


def _load_optional_yaml(path: Path, required: bool = False) -> dict[str, Any]:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Required configuration file not found: {path}")
        return {}
    return read_yaml(path)


def load_config(
    config_dir: Path | str | None = None,
    project_root: Path | str | None = None,
    dataset_root_override: Path | str | None = None,
) -> AppConfig:
    """Load all project YAML configuration files with optional overrides.

    Dataset root precedence:
      1. Explicit ``dataset_root_override`` (CLI argument)
      2. Environment variable ``FIRE_SMOKE_DATASET_ROOT``
      3. ``dataset.raw_root`` inside ``configs/data.yaml``
    """
    resolved_root = Path(project_root).resolve() if project_root is not None else find_project_root()
    resolved_config_dir = (
        (resolved_root / config_dir).resolve()
        if config_dir is not None and not Path(config_dir).is_absolute()
        else (Path(config_dir).resolve() if config_dir is not None else resolved_root / "configs")
    )

    if not resolved_config_dir.is_dir():
        raise FileNotFoundError(f"Configuration directory not found: {resolved_config_dir}")

    project_cfg = _load_optional_yaml(resolved_config_dir / "project.yaml", required=True)
    data_cfg = _load_optional_yaml(resolved_config_dir / "data.yaml", required=True)
    models_cfg = _load_optional_yaml(resolved_config_dir / "models.yaml", required=False)
    training_cfg = _load_optional_yaml(resolved_config_dir / "training.yaml", required=False)
    evaluation_cfg = _load_optional_yaml(resolved_config_dir / "evaluation.yaml", required=False)
    temporal_cfg = _load_optional_yaml(resolved_config_dir / "temporal.yaml", required=False)

    env_dataset_root = os.environ.get(DATASET_ROOT_ENV_VAR)
    chosen_dataset_root = dataset_root_override or env_dataset_root
    if chosen_dataset_root:
        data_cfg.setdefault("dataset", {})["raw_root"] = str(chosen_dataset_root)

    return AppConfig(
        project_root=resolved_root,
        config_dir=resolved_config_dir,
        project=project_cfg,
        data=data_cfg,
        models=models_cfg,
        training=training_cfg,
        evaluation=evaluation_cfg,
        temporal=temporal_cfg,
    )
