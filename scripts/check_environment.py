"""CLI for Phase 01: Local hardware and software environment inspection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fire_smoke.config import load_config
from fire_smoke.environment import run_environment_check
from fire_smoke.utils.io import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect local CPU, RAM, OS, Python, GPU, NVML, CUDA, PyTorch, and Ultralytics environment."
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Path to YAML configuration directory (default: configs/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write environment.json and environment.md (default: results/environment/).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_config(config_dir=args.config_dir, project_root=PROJECT_ROOT)
    logger = setup_logging(
        level=config.project.get("logging", {}).get("level", "INFO"),
        log_file=config.logs_dir / "environment_check.log",
    )

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else config.results_dir / "environment"
    )
    env_info, json_path, md_path = run_environment_check(output_dir)

    summary = env_info["summary"]
    logger.info("OS: %s", env_info["os"]["platform"])
    logger.info(
        "CPU: %s (%s physical / %s logical cores)",
        env_info["cpu"]["model"],
        env_info["cpu"]["physical_cores"],
        env_info["cpu"]["logical_cores"],
    )
    logger.info("RAM: %s GB", env_info["memory"]["total_ram_gb"])
    logger.info("Python: %s (%s)", env_info["python"]["version"], env_info["python"]["executable"])
    logger.info(
        "GPU: %s | VRAM: %s GB | Driver: %s | Backend: %s",
        summary["gpu_model"] or "Unavailable",
        summary["gpu_vram_gb"] if summary["gpu_vram_gb"] is not None else "Unavailable",
        summary["nvidia_driver_version"] or "Unavailable",
        env_info["gpu"]["monitoring_backend"],
    )
    logger.info(
        "PyTorch: %s | CUDA available: %s | Ultralytics: %s | OpenCV: %s",
        env_info["packages"]["torch"] or "Not installed",
        summary["cuda_available"] if summary["cuda_available"] is not None else "Unavailable",
        env_info["packages"]["ultralytics"] or "Not installed",
        env_info["packages"]["opencv"] or "Not installed",
    )
    logger.info("Saved environment report to %s and %s", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
