"""CLI for Phase 09: Video metadata extraction, temporal smoothing, event evaluation, and demo rendering."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fire_smoke.config import load_config
from fire_smoke.video_evaluation import evaluate_videos


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate fire/smoke detection & causal temporal smoothing on local MP4/AVI videos."
    )
    parser.add_argument(
        "--videos-dir",
        default="Video_AI/a1_fire",
        help="Directory containing input MP4/AVI videos (default: Video_AI/a1_fire).",
    )
    parser.add_argument(
        "--ground-truth",
        default="data/ground_truth/video_events.csv",
        help="CSV with video event Ground Truth (default: data/ground_truth/video_events.csv).",
    )
    parser.add_argument(
        "--output-dir",
        default="results/video_evaluation",
        help="Output directory for video evaluation artifacts.",
    )
    parser.add_argument(
        "--demo-dir",
        default=None,
        help="Output directory for rendered comparison MP4 demos (default from configs/temporal.yaml).",
    )
    parser.add_argument("--device", default="auto", help="Execution device ('auto', 'cuda:0', 'cpu').")
    parser.add_argument("--no-demos", action="store_true", help="Skip rendering side-by-side MP4 demo videos.")
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Reuse cached per-frame raw predictions if present (fast temporal sweep re-run).",
    )
    parser.add_argument("--config-dir", default=None, help="Path to YAML configuration directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(config_dir=args.config_dir, project_root=PROJECT_ROOT)
    summary = evaluate_videos(
        cfg,
        videos_dir=args.videos_dir,
        ground_truth_csv=args.ground_truth,
        output_dir=args.output_dir,
        demo_dir=args.demo_dir,
        device=args.device,
        render_demos=not args.no_demos,
        use_cache=args.use_cache,
    )
    print(f"[Phase 09 Complete] Selected E05 config: {summary['selected_e05_config']}")
    for row in summary["comparison_table"]:
        print(
            f"  {row['config_name']:32s} | Frame P={row['frame_precision']:.4f} "
            f"R={row['frame_recall']:.4f} F1={row['frame_f1']:.4f} | "
            f"NegFP={row['neg_window_fp_frames']:4d} | Segs={row['predicted_segments']:3d} | "
            f"Onset={row['mean_onset_delay_sec']:.2f}s | AnyF1={row['any_hazard_frame_f1']:.4f}"
        )
    print(f"Timeline plot: {summary['timeline_figure']}")
    print(f"Demo videos ({len(summary['rendered_demo_videos'])}): {summary['rendered_demo_videos']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
