"""CLI for Phase 04: Verify Hugging Face metadata and download candidate pretrained fire/smoke checkpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fire_smoke.config import load_config
from fire_smoke.model_registry import verify_and_download_candidates
from fire_smoke.utils.io import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify Hugging Face metadata, revisions, licenses, SHA-256 checksums, "
            "class mappings, and download candidate fire/smoke checkpoints."
        )
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Path to YAML configuration directory (default: configs/).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Inspect remote Hugging Face repository metadata without downloading weights.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for model_metadata.json (default: results/baseline/).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_config(config_dir=args.config_dir, project_root=PROJECT_ROOT)
    logger = setup_logging(
        level=config.project.get("logging", {}).get("level", "INFO"),
        log_file=config.logs_dir / "download_models.log",
    )

    payload = verify_and_download_candidates(
        config=config,
        verify_only=args.verify_only,
        output_dir_override=args.output_dir,
    )

    any_failed = False
    for m in payload["models"]:
        logger.info(
            "Model %-20s | status=%-15s | ckpt=%s | rev=%s | params=%s | raw_names=%s -> %s | license=%s",
            m["id"],
            m["status"],
            m["checkpoint_filename"],
            (m["revision"] or "")[:10],
            m["num_parameters"],
            m["raw_class_mapping"],
            m["raw_to_canonical_id"],
            m["license"],
        )
        if m.get("blocker"):
            logger.warning("  Blocker for %s: %s", m["id"], m["blocker"])
            any_failed = True

    return 1 if (not args.verify_only and all(not m["compatible"] for m in payload["models"])) else (
        0 if not any_failed else 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
