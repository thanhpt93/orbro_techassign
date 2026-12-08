"""Filesystem I/O, serialization, and logging helpers."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import yaml


def ensure_dir(path: Path) -> Path:
    """Create directory (and parents) if it does not exist, returning the Path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


class _SafeJsonEncoder(json.JSONEncoder):
    """JSON encoder supporting Path and NumPy scalar/array types."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, Path):
            return obj.as_posix()
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, set):
            return sorted(obj)
        return super().default(obj)


def write_json(path: Path, data: Any, indent: int = 2) -> Path:
    """Write data to a JSON file with UTF-8 encoding."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, cls=_SafeJsonEncoder, ensure_ascii=False)
        fh.write("\n")
    return path


def read_json(path: Path) -> Any:
    """Read a JSON file with UTF-8 encoding."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_yaml(path: Path, data: Any) -> Path:
    """Write data to a YAML file with deterministic key ordering disabled."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
    return path


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML mapping file."""
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(loaded).__name__}")
    return loaded


def write_text(path: Path, content: str) -> Path:
    """Write UTF-8 text content to path."""
    ensure_dir(path.parent)
    path.write_text(content, encoding="utf-8")
    return path


def write_csv(
    path: Path,
    rows: Iterable[dict[str, Any]],
    fieldnames: Sequence[str],
) -> Path:
    """Write row dicts to a CSV file with explicit column ordering."""
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def setup_logging(level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Configure and return the project logger."""
    logger = logging.getLogger("fire_smoke")
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if not logger.handlers:
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        if log_file is not None:
            ensure_dir(log_file.parent)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger
