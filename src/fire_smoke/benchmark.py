"""Phase 06: Hardware benchmarking with CUDA synchronization, NVML, and psutil.

Measures model-only (in-memory frame) and end-to-end (disk decode + inference)
latency percentiles (mean, std, p50, p95, p99), throughput (FPS), PyTorch peak VRAM,
NVML GPU utilization/memory/temperature/power, and psutil CPU/RAM usage.
Unavailable measurements are recorded as None — never fabricated as zero.
"""

from __future__ import annotations

import datetime as dt
import importlib
import statistics
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
import psutil

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fire_smoke.config import AppConfig
from fire_smoke.inference import resolve_device, seed_everything
from fire_smoke.model_registry import list_candidate_models, load_verified_model_metadata
from fire_smoke.utils.io import ensure_dir, write_csv, write_json, write_text


class HardwareMonitor:
    """Background telemetry sampler using psutil and NVIDIA NVML (pynvml)."""

    def __init__(self, poll_interval_sec: float = 0.1, enable_gpu: bool = True) -> None:
        self.poll_interval_sec = max(0.02, float(poll_interval_sec))
        self.enable_gpu = enable_gpu
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._process = psutil.Process()

        self.cpu_percent_samples: list[float] = []
        self.rss_mb_samples: list[float] = []
        self.gpu_util_samples: list[float] = []
        self.gpu_vram_mb_samples: list[float] = []
        self.gpu_temp_c_samples: list[float] = []
        self.gpu_power_w_samples: list[float] = []
        self.nvml_active = False
        self._pynvml: Any = None
        self._gpu_handle: Any = None

    def start(self) -> None:
        psutil.cpu_percent(interval=None)
        if self.enable_gpu:
            try:
                pynvml = importlib.import_module("pynvml")
                pynvml.nvmlInit()
                self._pynvml = pynvml
                self._gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                self.nvml_active = True
            except Exception:
                self.nvml_active = False
                self._pynvml = None
                self._gpu_handle = None

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.cpu_percent_samples.append(float(psutil.cpu_percent(interval=None)))
                self.rss_mb_samples.append(
                    float(self._process.memory_info().rss) / (1024.0 * 1024.0)
                )
            except Exception:
                pass

            if self.nvml_active and self._pynvml is not None and self._gpu_handle is not None:
                try:
                    util = self._pynvml.nvmlDeviceGetUtilizationRates(self._gpu_handle)
                    self.gpu_util_samples.append(float(util.gpu))
                except Exception:
                    pass
                try:
                    mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._gpu_handle)
                    self.gpu_vram_mb_samples.append(float(mem.used) / (1024.0 * 1024.0))
                except Exception:
                    pass
                try:
                    temp = self._pynvml.nvmlDeviceGetTemperature(
                        self._gpu_handle, self._pynvml.NVML_TEMPERATURE_GPU
                    )
                    self.gpu_temp_c_samples.append(float(temp))
                except Exception:
                    pass
                try:
                    pwr_mw = self._pynvml.nvmlDeviceGetPowerUsage(self._gpu_handle)
                    self.gpu_power_w_samples.append(float(pwr_mw) / 1000.0)
                except Exception:
                    pass

            self._stop_event.wait(self.poll_interval_sec)

    def stop(self) -> dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self.nvml_active and self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass

        def _agg(samples: list[float]) -> tuple[float | None, float | None]:
            if not samples:
                return None, None
            return round(float(statistics.mean(samples)), 2), round(float(max(samples)), 2)

        cpu_mean, cpu_max = _agg(self.cpu_percent_samples)
        rss_mean, rss_max = _agg(self.rss_mb_samples)
        gpu_util_mean, gpu_util_max = _agg(self.gpu_util_samples)
        vram_mean, vram_max = _agg(self.gpu_vram_mb_samples)
        temp_mean, temp_max = _agg(self.gpu_temp_c_samples)
        pwr_mean, pwr_max = _agg(self.gpu_power_w_samples)

        return {
            "sample_count": len(self.rss_mb_samples),
            "nvml_active": self.nvml_active,
            "cpu_percent_mean": cpu_mean,
            "cpu_percent_max": cpu_max,
            "process_rss_mb_mean": rss_mean,
            "process_rss_mb_max": rss_max,
            "gpu_util_percent_mean": gpu_util_mean,
            "gpu_util_percent_max": gpu_util_max,
            "nvml_vram_used_mb_mean": vram_mean,
            "nvml_vram_used_mb_max": vram_max,
            "gpu_temp_c_mean": temp_mean,
            "gpu_temp_c_max": temp_max,
            "gpu_power_w_mean": pwr_mean,
            "gpu_power_w_max": pwr_max,
        }


def compute_latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    """Compute mean, std, min, p50, p95, p99 latency (ms) and throughput FPS."""
    if not latencies_ms:
        raise ValueError("latencies_ms must be non-empty")
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "count": int(arr.size),
        "mean_ms": round(mean_ms, 3),
        "std_ms": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 3),
        "min_ms": round(float(np.min(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def _collect_benchmark_images(config: AppConfig, max_images: int) -> list[Path]:
    val_dir = config.processed_dataset_root / "val" / "images"
    if not val_dir.is_dir():
        raise FileNotFoundError(
            f"Processed Validation images directory not found: {val_dir}"
        )
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    all_imgs = sorted(p for p in val_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not all_imgs:
        raise RuntimeError(f"No images found in {val_dir}")
    # Evenly spaced deterministic subset across the clean Validation set
    if len(all_imgs) <= max_images:
        return all_imgs
    indices = np.linspace(0, len(all_imgs) - 1, num=max_images, dtype=int)
    return [all_imgs[int(i)] for i in indices]


def benchmark_single_model(
    *,
    checkpoint_path: Path,
    model_id: str,
    experiment_id: str,
    architecture: str,
    num_parameters: int | None,
    file_size_mb: float | None,
    image_paths: list[Path],
    device: str,
    imgsz: int = 640,
    conf_threshold: float = 0.25,
    nms_iou_threshold: float = 0.70,
    warmup_iterations: int = 50,
    repeats: int = 3,
    nvml_poll_interval_sec: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark model-only (in-memory) and end-to-end (disk decode + inference) on one device."""
    seed_everything(seed)
    resolved_device = resolve_device(device)
    torch = importlib.import_module("torch")
    ultralytics = importlib.import_module("ultralytics")

    use_cuda = resolved_device.startswith("cuda") and torch.cuda.is_available()
    model = ultralytics.YOLO(str(checkpoint_path))

    # Pre-decode frames into RAM for strictly isolated model-only timing
    decoded_frames: list[np.ndarray] = []
    for p in image_paths:
        frame = cv2.imread(str(p))
        if frame is not None:
            decoded_frames.append(frame)
    if not decoded_frames:
        raise RuntimeError("Failed to decode benchmark frames via OpenCV.")

    # Cap CPU warmup slightly only if user explicitly passed lower count; otherwise follow config
    actual_warmup = int(warmup_iterations)
    for idx in range(actual_warmup):
        frame = decoded_frames[idx % len(decoded_frames)]
        if use_cuda:
            torch.cuda.synchronize()
        _ = model.predict(
            source=frame,
            imgsz=imgsz,
            conf=conf_threshold,
            iou=nms_iou_threshold,
            device=resolved_device,
            verbose=False,
        )
        if use_cuda:
            torch.cuda.synchronize()

    # --- 1. Model-only timing (in-memory numpy array -> preprocess + forward + NMS) ---
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    monitor_model = HardwareMonitor(
        poll_interval_sec=nvml_poll_interval_sec,
        enable_gpu=use_cuda,
    )
    monitor_model.start()

    model_only_latencies_ms: list[float] = []
    model_only_repeat_fps: list[float] = []
    for _ in range(repeats):
        rep_lat: list[float] = []
        for frame in decoded_frames:
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model.predict(
                source=frame,
                imgsz=imgsz,
                conf=conf_threshold,
                iou=nms_iou_threshold,
                device=resolved_device,
                verbose=False,
            )
            if use_cuda:
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            rep_lat.append(dt_ms)
            model_only_latencies_ms.append(dt_ms)
        model_only_repeat_fps.append(round(1000.0 / float(np.mean(rep_lat)), 2))

    telemetry_model = monitor_model.stop()
    torch_peak_alloc_mb = (
        round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
        if use_cuda
        else None
    )
    torch_peak_reserved_mb = (
        round(float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0), 2)
        if use_cuda
        else None
    )

    # --- 2. End-to-end timing (disk JPEG cv2.imread + preprocess + forward + NMS, NO drawing) ---
    e2e_latencies_ms: list[float] = []
    e2e_repeat_fps: list[float] = []
    decode_latencies_ms: list[float] = []
    for _ in range(repeats):
        rep_lat = []
        for img_path in image_paths:
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            frame = cv2.imread(str(img_path))
            t_dec = time.perf_counter()
            decode_latencies_ms.append((t_dec - t0) * 1000.0)
            _ = model.predict(
                source=frame,
                imgsz=imgsz,
                conf=conf_threshold,
                iou=nms_iou_threshold,
                device=resolved_device,
                verbose=False,
            )
            if use_cuda:
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            rep_lat.append(dt_ms)
            e2e_latencies_ms.append(dt_ms)
        e2e_repeat_fps.append(round(1000.0 / float(np.mean(rep_lat)), 2))

    # Release CUDA cache cleanly between runs
    del model
    if use_cuda:
        torch.cuda.empty_cache()

    return {
        "experiment_id": experiment_id,
        "model_id": model_id,
        "architecture": architecture,
        "num_parameters": num_parameters,
        "file_size_mb": file_size_mb,
        "device": resolved_device,
        "gpu_name": torch.cuda.get_device_name(0) if use_cuda else None,
        "imgsz": imgsz,
        "batch_size": 1,
        "warmup_iterations": actual_warmup,
        "repeats": repeats,
        "frames_per_repeat": len(decoded_frames),
        "exclude_visualization": True,
        "model_only": {
            **compute_latency_stats(model_only_latencies_ms),
            "repeat_fps": model_only_repeat_fps,
            "repeat_fps_std": round(float(np.std(model_only_repeat_fps, ddof=1)), 2)
            if len(model_only_repeat_fps) > 1
            else 0.0,
        },
        "end_to_end": {
            **compute_latency_stats(e2e_latencies_ms),
            "repeat_fps": e2e_repeat_fps,
            "jpeg_decode_mean_ms": round(float(np.mean(decode_latencies_ms)), 3),
        },
        "hardware_telemetry": {
            **telemetry_model,
            "torch_peak_vram_allocated_mb": torch_peak_alloc_mb,
            "torch_peak_vram_reserved_mb": torch_peak_reserved_mb,
        },
    }


def _plot_benchmark_comparison(entries: list[dict[str, Any]], output_path: Path) -> None:
    """Create a clean 2-panel latency (p50/p95) and FPS chart comparing models & devices."""
    labels = [f"{e['experiment_id']} {e['architecture']}\n({e['device']})" for e in entries]
    model_p50 = [e["model_only"]["p50_ms"] for e in entries]
    model_p95 = [e["model_only"]["p95_ms"] for e in entries]
    e2e_p50 = [e["end_to_end"]["p50_ms"] for e in entries]
    model_fps = [e["model_only"]["fps"] for e in entries]
    e2e_fps = [e["end_to_end"]["fps"] for e in entries]

    x = np.arange(len(labels))
    width = 0.26

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Panel 1: Latency (ms)
    ax = axes[0]
    b1 = ax.bar(x - width, model_p50, width, label="Model-Only p50 (ms)", color="#2b6cb0")
    b2 = ax.bar(x, model_p95, width, label="Model-Only p95 (ms)", color="#63b3ed")
    b3 = ax.bar(x + width, e2e_p50, width, label="End-to-End p50 (ms)", color="#dd6b20")
    ax.set_ylabel("Latency (ms, lower is better)")
    ax.set_title("Inference Latency (Batch=1, 640x640)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    # Panel 2: Throughput (FPS)
    ax2 = axes[1]
    w2 = 0.34
    f1 = ax2.bar(x - w2 / 2, model_fps, w2, label="Model-Only FPS", color="#2f855a")
    f2 = ax2.bar(x + w2 / 2, e2e_fps, w2, label="End-to-End FPS (incl. 1080p decode)", color="#ed8936")
    ax2.axhline(25.0, color="#c53030", linestyle="--", linewidth=1.2, label="25 FPS Real-Time Target")
    ax2.set_ylabel("Throughput (FPS, higher is better)")
    ax2.set_title("Throughput Comparison (GPU vs CPU)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)
    for bars in (f1, f2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _fmt_opt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val}{suffix}"


def _render_benchmark_markdown(entries: list[dict[str, Any]], timestamp_utc: str) -> str:
    lines = [
        "# Phase 06 — Hardware Performance Benchmark",
        "",
        f"- **Captured (UTC):** `{timestamp_utc}`",
        "- **Protocol:** `batch_size = 1`, `imgsz = 640`, `conf = 0.25`, `nms_iou = 0.70`, `exclude_visualization = True`, CUDA synchronized per iteration.",
        "- **Scopes:** `Model-Only` measures in-memory `np.ndarray` preprocess + network forward + NMS; `End-to-End` adds real 1080p JPEG disk decode (`cv2.imread`) without visualization drawing.",
        "",
        "## 1. Latency & Throughput Summary",
        "",
        "| Exp | Model | Device | Warmup | Repeats x Frames | Model Mean (ms) | Model p50 (ms) | Model p95 (ms) | Model p99 (ms) | Model FPS | E2E Mean (ms) | E2E FPS | Decode (ms) |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for e in entries:
        mo = e["model_only"]
        e2e = e["end_to_end"]
        lines.append(
            f"| `{e['experiment_id']}` | `{e['model_id']}` ({e['architecture']}) | `{e['device']}` | "
            f"{e['warmup_iterations']} | {e['repeats']}x{e['frames_per_repeat']} | "
            f"{mo['mean_ms']:.2f} | {mo['p50_ms']:.2f} | {mo['p95_ms']:.2f} | {mo['p99_ms']:.2f} | "
            f"**{mo['fps']:.2f}** | {e2e['mean_ms']:.2f} | {e2e['fps']:.2f} | {e2e['jpeg_decode_mean_ms']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Resource & NVML Telemetry",
            "",
            "| Exp | Device | PyTorch Peak Alloc / Reserved (MB) | NVML VRAM Max (MB) | GPU Util Mean / Max (%) | GPU Temp Max (°C) | GPU Power Max (W) | CPU Util Mean (%) | Process RSS Max (MB) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for e in entries:
        hw = e["hardware_telemetry"]
        pt_vram = (
            f"{hw['torch_peak_vram_allocated_mb']} / {hw['torch_peak_vram_reserved_mb']}"
            if hw["torch_peak_vram_allocated_mb"] is not None
            else "N/A"
        )
        gpu_util = (
            f"{hw['gpu_util_percent_mean']} / {hw['gpu_util_percent_max']}"
            if hw["gpu_util_percent_mean"] is not None
            else "N/A"
        )
        lines.append(
            f"| `{e['experiment_id']}` ({e['architecture']}) | `{e['device']}` | {pt_vram} | "
            f"{_fmt_opt(hw['nvml_vram_used_mb_max'])} | {gpu_util} | "
            f"{_fmt_opt(hw['gpu_temp_c_max'])} | {_fmt_opt(hw['gpu_power_w_max'])} | "
            f"{_fmt_opt(hw['cpu_percent_mean'])} | {_fmt_opt(hw['process_rss_mb_max'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    config: AppConfig,
    devices: list[str] | None = None,
    gpu_frames_per_repeat: int = 100,
    cpu_frames_per_repeat: int = 30,
    cpu_warmup_iterations: int = 10,
    output_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Run Phase 06 hardware benchmarks across verified 2-class baseline models and devices."""
    bench_cfg = config.evaluation.get("benchmark", {})
    eval_cfg = config.evaluation.get("evaluation", {})
    out_dir = (
        output_dir_override.resolve()
        if output_dir_override is not None
        else config.resolve_path(bench_cfg.get("output_dir", "results/benchmark"))
    )
    ensure_dir(out_dir)

    meta = load_verified_model_metadata(config.results_dir / "baseline" / "model_metadata.json")
    cfg_exp_ids = {
        str(c["id"]): str(c.get("experiment_id"))
        for c in list_candidate_models(config)
        if c.get("experiment_id")
    }
    models = [m for m in meta.get("models", []) if bool(m.get("compatible")) and m.get("local_path")]
    if not models:
        raise RuntimeError("No verified 2-class models available to benchmark.")

    torch = importlib.import_module("torch")
    if devices is None:
        device_list = ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
    else:
        device_list = list(devices)

    imgsz = int(bench_cfg.get("imgsz", 640))
    warmup_gpu = int(bench_cfg.get("warmup_iterations", 50))
    repeats = int(bench_cfg.get("repeats", 3))
    poll_sec = float(bench_cfg.get("nvml_poll_interval_sec", 0.1))
    conf_thr = float(eval_cfg.get("conf_threshold", 0.25))
    nms_iou = float(eval_cfg.get("nms_iou_threshold", 0.70))
    seed = int(eval_cfg.get("seed", config.seed))

    gpu_images = _collect_benchmark_images(config, max_images=gpu_frames_per_repeat)
    cpu_images = _collect_benchmark_images(config, max_images=cpu_frames_per_repeat)

    entries: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []

    for idx, m in enumerate(models, start=1):
        exp_id = cfg_exp_ids.get(str(m["id"]), f"E{idx:02d}")
        ckpt = config.resolve_path(m["local_path"])
        for dev in device_list:
            is_cpu = resolve_device(dev) == "cpu"
            res = benchmark_single_model(
                checkpoint_path=ckpt,
                model_id=str(m["id"]),
                experiment_id=exp_id,
                architecture=str(m["architecture"]),
                num_parameters=m.get("num_parameters"),
                file_size_mb=m.get("file_size_mb"),
                image_paths=cpu_images if is_cpu else gpu_images,
                device=dev,
                imgsz=imgsz,
                conf_threshold=conf_thr,
                nms_iou_threshold=nms_iou,
                warmup_iterations=cpu_warmup_iterations if is_cpu else warmup_gpu,
                repeats=repeats,
                nvml_poll_interval_sec=poll_sec,
                seed=seed,
            )
            entries.append(res)
            mo = res["model_only"]
            e2e = res["end_to_end"]
            hw = res["hardware_telemetry"]
            csv_rows.append(
                {
                    "experiment_id": exp_id,
                    "model_id": res["model_id"],
                    "architecture": res["architecture"],
                    "device": res["device"],
                    "num_parameters": res["num_parameters"],
                    "file_size_mb": res["file_size_mb"],
                    "imgsz": imgsz,
                    "batch_size": 1,
                    "warmup_iterations": res["warmup_iterations"],
                    "repeats": repeats,
                    "frames_per_repeat": res["frames_per_repeat"],
                    "model_mean_ms": mo["mean_ms"],
                    "model_std_ms": mo["std_ms"],
                    "model_p50_ms": mo["p50_ms"],
                    "model_p95_ms": mo["p95_ms"],
                    "model_p99_ms": mo["p99_ms"],
                    "model_fps": mo["fps"],
                    "e2e_mean_ms": e2e["mean_ms"],
                    "e2e_p50_ms": e2e["p50_ms"],
                    "e2e_p95_ms": e2e["p95_ms"],
                    "e2e_fps": e2e["fps"],
                    "jpeg_decode_mean_ms": e2e["jpeg_decode_mean_ms"],
                    "torch_peak_vram_allocated_mb": hw["torch_peak_vram_allocated_mb"],
                    "torch_peak_vram_reserved_mb": hw["torch_peak_vram_reserved_mb"],
                    "nvml_vram_used_mb_max": hw["nvml_vram_used_mb_max"],
                    "gpu_util_percent_mean": hw["gpu_util_percent_mean"],
                    "gpu_util_percent_max": hw["gpu_util_percent_max"],
                    "gpu_temp_c_max": hw["gpu_temp_c_max"],
                    "gpu_power_w_max": hw["gpu_power_w_max"],
                    "cpu_percent_mean": hw["cpu_percent_mean"],
                    "process_rss_mb_max": hw["process_rss_mb_max"],
                }
            )

    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    payload = {
        "timestamp_utc": ts,
        "config_hash": config.config_hash(),
        "results": entries,
    }
    write_json(out_dir / "benchmark_results.json", payload)
    write_csv(out_dir / "benchmark_summary.csv", csv_rows, fieldnames=list(csv_rows[0].keys()))
    write_text(out_dir / "benchmark_report.md", _render_benchmark_markdown(entries, ts))
    _plot_benchmark_comparison(entries, out_dir / "latency_comparison.png")

    return payload
