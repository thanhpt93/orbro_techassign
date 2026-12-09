"""Phase 08 (Method 1): Controlled domain fine-tuning with smoke testing & OOM recovery.

Fine-tunes the Validation-selected pretrained fire/smoke detector (E02 -> E03) on the
leakage-free processed Train split, validates on the clean Validation split (never
touching the frozen Test split), records hardware telemetry, plots training curves,
and evaluates the fine-tuned checkpoint with the exact Phase 05 evaluation protocol.
"""

from __future__ import annotations

import csv
import datetime as dt
import gc
import importlib
import shutil
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fire_smoke.benchmark import HardwareMonitor
from fire_smoke.config import AppConfig
from fire_smoke.evaluate import evaluate_model_on_split
from fire_smoke.inference import resolve_device, seed_everything
from fire_smoke.model_registry import (
    inspect_loaded_yolo_checkpoint,
    load_verified_model_metadata,
)
from fire_smoke.utils.hashing import sha256_file
from fire_smoke.utils.io import ensure_dir, read_json, write_json, write_text


def _inspect_checkpoint(
    checkpoint_path: Path,
    canonical_classes: dict[int, str],
) -> dict[str, Any]:
    """Inspect a local `.pt` checkpoint and flatten class normalization & file size fields."""
    raw = inspect_loaded_yolo_checkpoint(checkpoint_path, canonical_classes)
    norm = raw["class_normalization"]
    file_size_mb = round(checkpoint_path.stat().st_size / (1024.0 * 1024.0), 3)
    return {
        "loadable": raw["loadable"],
        "task": raw["task"],
        "file_size_mb": file_size_mb,
        "num_parameters": raw["num_parameters"],
        "raw_class_mapping": norm["raw_names"],
        "raw_to_canonical_id": norm["raw_to_canonical_id"],
        "missing_canonical_classes": norm["missing_canonical_classes"],
        "compatible": bool(norm["is_compatible"]) and raw["task"] == "detect",
    }


def build_batch_schedule(
    requested_batch: int,
    fallback_batches: list[int] | None,
    oom_recovery_enabled: bool = True,
) -> list[int]:
    """Return ordered, deduplicated batch sizes starting at requested_batch."""
    first = max(1, int(requested_batch))
    if not oom_recovery_enabled:
        return [first]
    schedule = [first]
    for b in fallback_batches or [8, 4, 2, 1]:
        b_int = max(1, int(b))
        if b_int < first and b_int not in schedule:
            schedule.append(b_int)
    if 1 not in schedule:
        schedule.append(1)
    return schedule


def is_oom_error(exc: BaseException) -> bool:
    """Return True if an exception indicates a CUDA / device Out-of-Memory error."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    if "outofmemory" in name:
        return True
    return any(
        needle in msg
        for needle in (
            "cuda out of memory",
            "out of memory",
            "cublas_status_alloc_failed",
            "cudnn_status_alloc_failed",
        )
    )


def write_resolved_dataset_yaml(config: AppConfig, output_path: Path) -> Path:
    """Write a dataset YAML with an absolute `path` so Ultralytics resolves it deterministically."""
    processed_root = config.processed_dataset_root.resolve()
    train_dir = processed_root / "train" / "images"
    val_dir = processed_root / "val" / "images"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"Processed train/val directories not found under {processed_root}. "
            "Run `scripts/prepare_dataset.py --apply-split` first."
        )

    payload = {
        "path": processed_root.as_posix(),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {int(k): str(v) for k, v in sorted(config.canonical_classes.items())},
    }
    ensure_dir(output_path.parent)
    with output_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)
    return output_path


def resolve_base_model_entry(
    config: AppConfig,
    weights_override: Path | None = None,
) -> dict[str, Any]:
    """Resolve the Validation-selected baseline checkpoint entry (or an explicit override)."""
    if weights_override is not None:
        ckpt = weights_override.resolve()
        if not ckpt.is_file():
            raise FileNotFoundError(f"Base weights checkpoint not found: {ckpt}")
        inspected = _inspect_checkpoint(ckpt, config.canonical_classes)
        return {
            "id": ckpt.stem,
            "experiment_id": "CUSTOM",
            "architecture": "YOLO",
            "source_repo": "local_override",
            "checkpoint_filename": ckpt.name,
            "revision": "local",
            "local_path": str(ckpt),
            "license": "See base model license",
            **inspected,
        }

    baseline_dir = config.results_dir / "baseline"
    summary_path = baseline_dir / "baseline_summary.json"
    meta_path = baseline_dir / "model_metadata.json"
    if not summary_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"Baseline selection artifacts not found under {baseline_dir}. "
            "Run `scripts/download_models.py` and `scripts/run_baseline.py --split val` first."
        )

    selected = read_json(summary_path)["selected_model"]
    meta = load_verified_model_metadata(meta_path)
    selected_id = str(selected["model_id"])
    for m in meta.get("models", []):
        if str(m.get("id")) == selected_id:
            entry = dict(m)
            entry["experiment_id"] = str(selected.get("experiment_id", "E02"))
            return entry

    raise KeyError(f"Selected baseline model '{selected_id}' not found in {meta_path}")


def execute_with_oom_recovery(
    *,
    batch_schedule: list[int],
    train_fn: Callable[[int], Any],
    cleanup_fn: Callable[[], None] | None = None,
) -> tuple[int, list[dict[str, Any]], Any]:
    """Execute ``train_fn(batch_size)`` with controlled OOM batch-size fallback."""
    attempts: list[dict[str, Any]] = []
    last_exc: BaseException | None = None
    for batch_size in batch_schedule:
        try:
            result = train_fn(batch_size)
            attempts.append({"batch_size": batch_size, "status": "succeeded"})
            return batch_size, attempts, result
        except Exception as exc:  # noqa: BLE001
            if not is_oom_error(exc):
                raise
            last_exc = exc
            attempts.append(
                {
                    "batch_size": batch_size,
                    "status": "cuda_oom",
                    "error": str(exc)[:300],
                }
            )
            if cleanup_fn is not None:
                cleanup_fn()
    raise RuntimeError(
        f"Training failed with Out-of-Memory across all fallback batch sizes {batch_schedule}."
    ) from last_exc


def _parse_ultralytics_results_csv(csv_path: Path) -> list[dict[str, float]]:
    """Parse Ultralytics results.csv stripping whitespace around column names and values."""
    if not csv_path.is_file():
        return []
    rows: list[dict[str, float]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw_row in reader:
            parsed: dict[str, float] = {}
            for k, v in raw_row.items():
                if k is None or v is None:
                    continue
                key = k.strip()
                val_str = v.strip()
                try:
                    parsed[key] = float(val_str)
                except ValueError:
                    continue
            if parsed:
                rows.append(parsed)
    return rows


def _plot_training_curves(
    history: list[dict[str, float]],
    output_path: Path,
    title: str,
) -> bool:
    """Render a 2-panel training loss & validation mAP/P/R curve figure."""
    if not history:
        return False
    epochs = [row.get("epoch", idx + 1) for idx, row in enumerate(history)]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)

    # Panel 1: Losses
    ax0 = axes[0]
    loss_keys = [
        ("train/box_loss", "Train Box Loss", "#2b6cb0", "-"),
        ("train/cls_loss", "Train Cls Loss", "#2f855a", "-"),
        ("val/box_loss", "Val Box Loss", "#2b6cb0", "--"),
        ("val/cls_loss", "Val Cls Loss", "#2f855a", "--"),
    ]
    for key, label, color, ls in loss_keys:
        if all(key in r for r in history):
            ax0.plot(epochs, [r[key] for r in history], label=label, color=color, linestyle=ls, linewidth=1.8)
    ax0.set_title("Training & Validation Losses")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Loss")
    ax0.grid(True, linestyle="--", alpha=0.4)
    ax0.legend(fontsize=8.5)

    # Panel 2: Validation Metrics (Ultralytics per-epoch)
    ax1 = axes[1]
    metric_keys = [
        ("metrics/mAP50(B)", "Val mAP50", "#c53030", "-"),
        ("metrics/mAP50-95(B)", "Val mAP50-95", "#dd6b20", "-"),
        ("metrics/precision(B)", "Val Precision", "#3182ce", "--"),
        ("metrics/recall(B)", "Val Recall", "#38a169", "--"),
    ]
    for key, label, color, ls in metric_keys:
        if all(key in r for r in history):
            ax1.plot(epochs, [r[key] for r in history], label=label, color=color, linestyle=ls, linewidth=1.8)
    ax1.set_title("Ultralytics Validation Metrics by Epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Score")
    ax1.set_ylim(0.0, 1.0)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return True


def _render_training_markdown(
    summary: dict[str, Any],
    baseline_row: dict[str, Any] | None,
) -> str:
    """Render concise Phase 08 E03 fine-tuning report in Markdown."""
    ev = summary.get("val_evaluation") or {}
    m = ev.get("metrics") or {}
    micro = m.get("micro") or {}
    macro = m.get("macro") or {}
    hw = summary.get("hardware_telemetry") or {}
    hp = summary["hyperparameters"]

    lines = [
        f"# Phase 08 — Fine-Tuning Report (`{summary['experiment_id']}` {summary['model_architecture']})",
        "",
        f"- **Generated (UTC):** `{summary['timestamp_utc']}`",
        f"- **Mode:** `{'smoke_test' if summary['smoke_test'] else 'full_training'}` (resumed: `{summary.get('resumed', False)}`)",
        f"- **Base Checkpoint:** `{summary['base_model']['id']}` (`{summary['base_model']['checkpoint_filename']}`)",
        f"- **Finetuned Checkpoint:** `{summary['best_checkpoint_path']}` (SHA-256: `{(summary.get('best_checkpoint_sha256') or 'N/A')[:16]}...`)",
        f"- **Device:** `{summary['device']}` (`{summary.get('gpu_name') or 'CPU'}`)",
        f"- **Duration:** `{summary['elapsed_seconds']:.1f} s` (`{summary['elapsed_seconds'] / 60.0:.2f} min`) over `{summary['epochs_completed']}` epochs (requested `{hp['epochs']}`)",
        f"- **Hyperparameters:** `imgsz={hp['imgsz']}`, `batch={summary['effective_batch_size']}` (requested `{hp['requested_batch']}`), `patience={hp['patience']}`, `optimizer={hp['optimizer']}`, `amp={hp['amp']}`, `seed={hp['seed']}`, `workers={hp['workers']}`",
        "",
        "## 1. Hardware Telemetry During Training",
        "",
        "| Metric | Measured Value |",
        "|---|---:|",
        f"| PyTorch Peak VRAM Allocated / Reserved (MB) | {hw.get('torch_peak_vram_allocated_mb')} / {hw.get('torch_peak_vram_reserved_mb')} |",
        f"| NVML VRAM Max (MB) | {hw.get('nvml_vram_used_mb_max')} |",
        f"| GPU Util Mean / Max (%) | {hw.get('gpu_util_percent_mean')} / {hw.get('gpu_util_percent_max')} |",
        f"| GPU Temp Max (°C) | {hw.get('gpu_temp_c_max')} |",
        f"| GPU Power Max (W) | {hw.get('gpu_power_w_max')} |",
        f"| CPU Util Mean (%) | {hw.get('cpu_percent_mean')} |",
        f"| Process RSS Max (MB) | {hw.get('process_rss_mb_max')} |",
        "",
    ]

    if micro and macro:
        lines.extend(
            [
                "## 2. Clean Validation Evaluation (Exact Phase 05 Protocol, `conf=0.25`, `eval_iou=0.50`)",
                "",
                "| Exp | Model | TP | FP | FN | P | R | F1 | mAP50 | mAP50-95 |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        if baseline_row is not None:
            lines.append(
                f"| `{baseline_row['experiment_id']}` | `{baseline_row['model_id']}` ({baseline_row['architecture']}, zero-shot) | "
                f"{baseline_row['TP']} | {baseline_row['FP']} | {baseline_row['FN']} | "
                f"{float(baseline_row['P']):.4f} | {float(baseline_row['R']):.4f} | {float(baseline_row['F1']):.4f} | "
                f"{float(baseline_row['mAP50']):.4f} | {float(baseline_row['mAP50_95']):.4f} |"
            )
        lines.append(
            f"| `{summary['experiment_id']}` | `{summary['finetuned_model_id']}` ({summary['model_architecture']}, fine-tuned) | "
            f"**{micro['tp']}** | **{micro['fp']}** | **{micro['fn']}** | "
            f"**{micro['precision']:.4f}** | **{micro['recall']:.4f}** | **{micro['f1']:.4f}** | "
            f"**{macro['mAP50']:.4f}** | **{macro['mAP50_95']:.4f}** |"
        )
        lines.append("")

        per_cls = m.get("per_class") or {}
        if per_cls:
            lines.extend(
                [
                    "### Per-Class Clean Validation Metrics (`E03`)",
                    "",
                    "| Class | GT | TP | FP | FN | P | R | F1 | AP50 | AP50-95 |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for cname, st in per_cls.items():
                ap50 = f"{st['ap50']:.4f}" if st.get("ap50") is not None else "N/A"
                ap95 = f"{st['ap50_95']:.4f}" if st.get("ap50_95") is not None else "N/A"
                lines.append(
                    f"| `{cname}` | {st['gt_count']} | {st['tp']} | {st['fp']} | {st['fn']} | "
                    f"{st['precision']:.4f} | {st['recall']:.4f} | {st['f1']:.4f} | {ap50} | {ap95} |"
                )
            lines.append("")

    return "\n".join(lines)


def run_training(
    config: AppConfig,
    *,
    smoke_test: bool = False,
    resume: bool = False,
    epochs_override: int | None = None,
    batch_override: int | None = None,
    imgsz_override: int | None = None,
    patience_override: int | None = None,
    workers_override: int | None = None,
    device_override: str | None = None,
    weights_override: Path | None = None,
    experiment_id: str | None = None,
    run_val_eval: bool = True,
) -> dict[str, Any]:
    """Execute Phase 08 controlled fine-tuning (smoke test, fresh E03, or resumed E03)."""
    train_cfg = config.training.get("training", {})
    smoke_cfg = train_cfg.get("smoke_test", {})
    oom_cfg = train_cfg.get("oom_recovery", {})

    base_entry = resolve_base_model_entry(config, weights_override=weights_override)
    base_ckpt = config.resolve_path(base_entry["local_path"])
    if not base_ckpt.is_file():
        raise FileNotFoundError(f"Resolved base checkpoint not found: {base_ckpt}")

    exp_id = experiment_id or ("E03_smoke" if smoke_test else "E03")
    imgsz = int(imgsz_override if imgsz_override is not None else train_cfg.get("imgsz", 640))
    requested_batch = int(batch_override if batch_override is not None else train_cfg.get("batch", 16))
    epochs = int(
        epochs_override
        if epochs_override is not None
        else (smoke_cfg.get("epochs", 2) if smoke_test else train_cfg.get("epochs", 30))
    )
    patience = int(patience_override if patience_override is not None else train_cfg.get("patience", 10))
    workers = int(workers_override if workers_override is not None else train_cfg.get("workers", 2))
    optimizer = str(train_cfg.get("optimizer", "auto"))
    amp = bool(train_cfg.get("amp", True))
    deterministic = bool(train_cfg.get("deterministic", True))
    save_period = -1 if smoke_test else int(train_cfg.get("save_period", 5))
    seed = int(train_cfg.get("seed", config.seed))

    resolved_device = resolve_device(device_override or str(train_cfg.get("device", "auto")))
    seed_everything(seed)

    train_root = config.resolve_path(train_cfg.get("output_dir", "results/training"))
    run_name = f"{exp_id}_{base_entry['id']}_{imgsz}" if not smoke_test else f"{exp_id}_{imgsz}"
    run_dir = ensure_dir(train_root / run_name)
    dataset_yaml_path = write_resolved_dataset_yaml(config, run_dir / "dataset_resolved.yaml")

    torch = importlib.import_module("torch")
    ultralytics = importlib.import_module("ultralytics")
    use_cuda = resolved_device.startswith("cuda") and torch.cuda.is_available()
    ultralytics_device: Any = 0 if resolved_device == "cuda:0" else resolved_device

    batch_schedule = build_batch_schedule(
        requested_batch=requested_batch,
        fallback_batches=oom_cfg.get("fallback_batch_sizes"),
        oom_recovery_enabled=bool(oom_cfg.get("enabled", True)),
    )

    def _cleanup() -> None:
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    monitor = HardwareMonitor(poll_interval_sec=0.5, enable_gpu=use_cuda)
    monitor.start()
    t0 = time.perf_counter()

    ultralytics_run_dir = run_dir / "ultralytics_run"
    last_ckpt = ultralytics_run_dir / "weights" / "last.pt"

    if resume and last_ckpt.is_file():
        model = ultralytics.YOLO(str(last_ckpt))
        model.train(resume=True)
        del model
        _cleanup()
        effective_batch = requested_batch
        attempts = [{"batch_size": requested_batch, "status": "resumed_succeeded"}]
        ultra_dir = ultralytics_run_dir
    else:
        def _run_attempt(batch_size: int) -> Path:
            if ultralytics_run_dir.exists():
                shutil.rmtree(ultralytics_run_dir, ignore_errors=True)
            model = ultralytics.YOLO(str(base_ckpt))
            model.train(
                data=str(dataset_yaml_path),
                epochs=epochs,
                imgsz=imgsz,
                batch=batch_size,
                patience=patience,
                optimizer=optimizer,
                seed=seed,
                amp=amp,
                save=True,
                save_period=save_period,
                workers=workers,
                device=ultralytics_device,
                deterministic=deterministic,
                project=str(run_dir),
                name="ultralytics_run",
                exist_ok=True,
                plots=True,
                verbose=True,
            )
            del model
            _cleanup()
            return ultralytics_run_dir

        effective_batch, attempts, ultra_dir = execute_with_oom_recovery(
            batch_schedule=batch_schedule,
            train_fn=_run_attempt,
            cleanup_fn=_cleanup,
        )

    session_elapsed_sec = time.perf_counter() - t0
    telemetry = monitor.stop()
    torch_peak_alloc = (
        round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
        if use_cuda
        else None
    )
    torch_peak_res = (
        round(float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0), 2)
        if use_cuda
        else None
    )
    telemetry["torch_peak_vram_allocated_mb"] = torch_peak_alloc
    telemetry["torch_peak_vram_reserved_mb"] = torch_peak_res

    weights_dir = ultra_dir / "weights"
    best_src = weights_dir / "best.pt"
    if not best_src.is_file():
        best_src = weights_dir / "last.pt"
    if not best_src.is_file():
        raise FileNotFoundError(f"Expected trained checkpoint under {weights_dir}, none found.")

    finetuned_model_id = f"{base_entry['id']}_finetuned_{imgsz}"
    if smoke_test:
        final_ckpt_path = best_src
    else:
        ckpt_dir = ensure_dir(config.resolve_path(train_cfg.get("checkpoint_output_dir", "models/finetuned")))
        final_ckpt_path = ckpt_dir / f"{exp_id}_{finetuned_model_id}_best.pt"
        shutil.copy2(best_src, final_ckpt_path)

    ckpt_sha256 = sha256_file(final_ckpt_path)
    ckpt_inspect = _inspect_checkpoint(final_ckpt_path, config.canonical_classes)

    history = _parse_ultralytics_results_csv(ultra_dir / "results.csv")
    total_elapsed_sec = (
        float(history[-1]["time"])
        if history and "time" in history[-1] and history[-1]["time"] > session_elapsed_sec
        else session_elapsed_sec
    )
    curves_path = run_dir / "training_curves.png"
    _plot_training_curves(
        history=history,
        output_path=curves_path,
        title=f"{exp_id} ({base_entry['architecture']}, imgsz={imgsz}, batch={effective_batch})",
    )

    # Evaluate fine-tuned model strictly on clean Validation using exact Phase 05 protocol
    val_eval_payload: dict[str, Any] | None = None
    if run_val_eval:
        finetuned_entry = {
            "id": finetuned_model_id,
            "architecture": base_entry["architecture"],
            "source_repo": f"finetuned_from:{base_entry['source_repo']}",
            "checkpoint_filename": final_ckpt_path.name,
            "revision": base_entry.get("revision"),
            "sha256": ckpt_sha256,
            "file_size_mb": ckpt_inspect["file_size_mb"],
            "num_parameters": ckpt_inspect["num_parameters"],
            "raw_class_mapping": ckpt_inspect["raw_class_mapping"],
            "raw_to_canonical_id": ckpt_inspect["raw_to_canonical_id"],
            "missing_canonical_classes": ckpt_inspect["missing_canonical_classes"],
            "compatible": ckpt_inspect["compatible"],
            "license": base_entry.get("license", "See base model license"),
            "local_path": str(final_ckpt_path),
        }
        val_eval_payload = evaluate_model_on_split(
            config=config,
            experiment_id=exp_id,
            model_entry=finetuned_entry,
            split="val",
            output_dir=run_dir / "eval_val",
            device_override=resolved_device,
        )

    baseline_row: dict[str, Any] | None = None
    baseline_summary_path = config.results_dir / "baseline" / "baseline_summary.json"
    if baseline_summary_path.is_file():
        baseline_row = read_json(baseline_summary_path).get("selected_model")

    summary: dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "experiment_id": exp_id,
        "smoke_test": smoke_test,
        "resumed": bool(resume and last_ckpt.is_file()),
        "config_hash": config.config_hash(),
        "base_model": {
            "id": base_entry["id"],
            "experiment_id": base_entry.get("experiment_id"),
            "architecture": base_entry["architecture"],
            "checkpoint_filename": base_entry["checkpoint_filename"],
            "local_path": str(base_ckpt),
        },
        "finetuned_model_id": finetuned_model_id,
        "model_architecture": base_entry["architecture"],
        "device": resolved_device,
        "gpu_name": torch.cuda.get_device_name(0) if use_cuda else None,
        "hyperparameters": {
            "epochs": epochs,
            "imgsz": imgsz,
            "requested_batch": requested_batch,
            "patience": patience,
            "optimizer": optimizer,
            "amp": amp,
            "deterministic": deterministic,
            "save_period": save_period,
            "workers": workers,
            "seed": seed,
        },
        "effective_batch_size": effective_batch,
        "oom_attempts": attempts,
        "epochs_completed": len(history),
        "elapsed_seconds": round(total_elapsed_sec, 2),
        "session_elapsed_seconds": round(session_elapsed_sec, 2),
        "run_dir": str(run_dir),
        "best_checkpoint_path": str(final_ckpt_path),
        "best_checkpoint_sha256": ckpt_sha256,
        "checkpoint_inspection": ckpt_inspect,
        "hardware_telemetry": telemetry,
        "val_evaluation": val_eval_payload,
    }

    write_json(run_dir / "training_summary.json", summary)
    config.save_snapshot(run_dir / "config_snapshot.json")
    write_text(
        run_dir / "training_report.md",
        _render_training_markdown(summary, baseline_row),
    )
    if not smoke_test:
        write_json(train_root / "latest_training_summary.json", summary)

    return summary


def evaluate_existing_finetuned_model(
    config: AppConfig,
    *,
    weights_override: Path | None = None,
    run_dir_override: Path | None = None,
    device_override: str | None = None,
    experiment_id: str | None = None,
) -> dict[str, Any]:
    """Re-evaluate an already fine-tuned E03 checkpoint on clean Validation without re-training."""
    train_cfg = config.training.get("training", {})
    train_root = config.resolve_path(train_cfg.get("output_dir", "results/training"))
    latest_path = train_root / "latest_training_summary.json"
    if not latest_path.is_file():
        raise FileNotFoundError(f"Latest training summary not found: {latest_path}")

    summary = read_json(latest_path)
    exp_id = experiment_id or str(summary.get("experiment_id", "E03"))
    run_dir = (
        run_dir_override.resolve()
        if run_dir_override is not None
        else config.resolve_path(summary["run_dir"])
    )
    ckpt_path = (
        weights_override.resolve()
        if weights_override is not None
        else config.resolve_path(summary["best_checkpoint_path"])
    )
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Fine-tuned checkpoint not found on this machine: {ckpt_path}. "
            "Run this command on the machine holding the trained E03 weights or pass --weights."
        )

    resolved_device = resolve_device(device_override or str(train_cfg.get("device", "auto")))
    ckpt_sha256 = sha256_file(ckpt_path)
    ckpt_inspect = _inspect_checkpoint(ckpt_path, config.canonical_classes)
    finetuned_entry = {
        "id": summary["finetuned_model_id"],
        "architecture": summary["model_architecture"],
        "source_repo": f"finetuned_from:{summary['base_model'].get('id', 'E02')}",
        "checkpoint_filename": ckpt_path.name,
        "revision": None,
        "sha256": ckpt_sha256,
        "file_size_mb": ckpt_inspect["file_size_mb"],
        "num_parameters": ckpt_inspect["num_parameters"],
        "raw_class_mapping": ckpt_inspect["raw_class_mapping"],
        "raw_to_canonical_id": ckpt_inspect["raw_to_canonical_id"],
        "missing_canonical_classes": ckpt_inspect["missing_canonical_classes"],
        "compatible": ckpt_inspect["compatible"],
        "license": "See base model license",
        "local_path": str(ckpt_path),
    }
    val_eval_payload = evaluate_model_on_split(
        config=config,
        experiment_id=exp_id,
        model_entry=finetuned_entry,
        split="val",
        output_dir=run_dir / "eval_val",
        device_override=resolved_device,
    )

    baseline_row: dict[str, Any] | None = None
    baseline_summary_path = config.results_dir / "baseline" / "baseline_summary.json"
    if baseline_summary_path.is_file():
        baseline_row = read_json(baseline_summary_path).get("selected_model")

    summary["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    summary["val_evaluation"] = val_eval_payload
    write_json(run_dir / "training_summary.json", summary)
    write_text(
        run_dir / "training_report.md",
        _render_training_markdown(summary, baseline_row),
    )
    write_json(latest_path, summary)
    return summary
