"""CLI for Phase 06: Hardware inference & end-to-end latency/FPS/VRAM/CPU benchmarking."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fire_smoke.benchmark import run_benchmark
from fire_smoke.config import load_config
from fire_smoke.utils.io import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark actual model-only and end-to-end inference performance with NVML and psutil."
    )
    parser.add_argument(
        "--devices",
        nargs="+",
        choices=["auto", "cuda", "cpu"],
        default=None,
        help="Devices to benchmark (default: both cuda and cpu if CUDA is available).",
    )
    parser.add_argument(
        "--gpu-frames",
        type=int,
        default=100,
        help="Validation frames per timed repeat on GPU (default: 100).",
    )
    parser.add_argument(
        "--cpu-frames",
        type=int,
        default=30,
        help="Validation frames per timed repeat on CPU (default: 30).",
    )
    parser.add_argument(
        "--cpu-warmup",
        type=int,
        default=10,
        help="Warmup iterations on CPU (default: 10; GPU uses configs/evaluation.yaml warmup=50).",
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
        help="Output directory for benchmark artifacts (default: results/benchmark/).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(config_dir=args.config_dir, project_root=PROJECT_ROOT)
    logger = setup_logging(
        level=config.project.get("logging", {}).get("level", "INFO"),
        log_file=config.logs_dir / "run_benchmark.log",
    )

    payload = run_benchmark(
        config=config,
        devices=args.devices,
        gpu_frames_per_repeat=args.gpu_frames,
        cpu_frames_per_repeat=args.cpu_frames,
        cpu_warmup_iterations=args.cpu_warmup,
        output_dir_override=args.output_dir,
    )

    for r in payload["results"]:
        mo = r["model_only"]
        e2e = r["end_to_end"]
        hw = r["hardware_telemetry"]
        logger.info(
            "%s %-18s | %-6s | model=%.2fms (p50=%.2f p95=%.2f) %.1f FPS | e2e=%.2fms %.1f FPS | VRAM_pt=%sMB",
            r["experiment_id"],
            r["model_id"],
            r["device"],
            mo["mean_ms"],
            mo["p50_ms"],
            mo["p95_ms"],
            mo["fps"],
            e2e["mean_ms"],
            e2e["fps"],
            hw["torch_peak_vram_reserved_mb"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
