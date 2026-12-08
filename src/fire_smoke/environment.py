"""Phase 01: Local hardware and software environment inspection.

Detects actual host CPU, RAM, OS, Python, deep learning stack, and GPU details.
Handles unavailable GPU monitoring or uninstalled packages gracefully and NEVER
reports unavailable measurements as zero.
"""

from __future__ import annotations

import datetime as dt
import importlib
import importlib.metadata
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil

from fire_smoke.utils.io import ensure_dir, write_json, write_text


def _get_cpu_model() -> str | None:
    """Detect human-readable CPU model string across OSes."""
    if platform.system() == "Windows":
        try:
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                cleaned = str(value).strip()
                if cleaned:
                    return cleaned
        except Exception:
            pass

    proc = platform.processor().strip()
    return proc if proc else None


def _get_package_version(import_name: str, dist_name: str | None = None) -> str | None:
    """Return installed package version or None if unavailable."""
    try:
        module = importlib.import_module(import_name)
        version = getattr(module, "__version__", None)
        if version is not None:
            return str(version)
    except Exception:
        pass

    target_dist = dist_name or import_name
    try:
        return importlib.metadata.version(target_dist)
    except Exception:
        return None


def _inspect_pytorch() -> dict[str, Any]:
    """Inspect PyTorch, CUDA runtime, and cuDNN availability."""
    try:
        torch = importlib.import_module("torch")
    except Exception as exc:
        return {
            "installed": False,
            "version": None,
            "cuda_available": None,
            "cuda_runtime_version": None,
            "cudnn_version": None,
            "cudnn_enabled": None,
            "device_count": None,
            "device_names": [],
            "import_error": str(exc),
        }

    cuda_available = bool(torch.cuda.is_available())
    cuda_runtime = getattr(torch.version, "cuda", None)
    cudnn_version_raw = None
    cudnn_enabled = None
    try:
        if hasattr(torch.backends, "cudnn"):
            cudnn_enabled = bool(torch.backends.cudnn.enabled)
            ver = torch.backends.cudnn.version()
            cudnn_version_raw = str(ver) if ver is not None else None
    except Exception:
        cudnn_version_raw = None

    device_count = int(torch.cuda.device_count()) if cuda_available else 0
    device_names: list[str] = []
    if cuda_available:
        for idx in range(device_count):
            try:
                device_names.append(str(torch.cuda.get_device_name(idx)))
            except Exception:
                device_names.append(f"CUDA Device {idx} (name unavailable)")

    return {
        "installed": True,
        "version": str(getattr(torch, "__version__", None)),
        "cuda_available": cuda_available,
        "cuda_runtime_version": str(cuda_runtime) if cuda_runtime is not None else None,
        "cudnn_version": cudnn_version_raw,
        "cudnn_enabled": cudnn_enabled,
        "device_count": device_count if cuda_available else None,
        "device_names": device_names,
        "import_error": None,
    }


def _decode_nvml_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace").strip()
    return str(value).strip()


def _format_nvml_cuda_version(raw_version: int | None) -> str | None:
    if raw_version is None:
        return None
    major = raw_version // 1000
    minor = (raw_version % 1000) // 10
    return f"{major}.{minor}"


def _inspect_gpu_via_pynvml() -> dict[str, Any] | None:
    """Query GPU details via NVIDIA NVML (pynvml / nvidia-ml-py)."""
    try:
        pynvml = importlib.import_module("pynvml")
    except Exception:
        return None

    initialized = False
    try:
        pynvml.nvmlInit()
        initialized = True
        driver_version = _decode_nvml_str(pynvml.nvmlSystemGetDriverVersion())

        cuda_driver_version: str | None = None
        if hasattr(pynvml, "nvmlSystemGetCudaDriverVersion_v2"):
            try:
                cuda_driver_version = _format_nvml_cuda_version(
                    int(pynvml.nvmlSystemGetCudaDriverVersion_v2())
                )
            except Exception:
                cuda_driver_version = None

        count = int(pynvml.nvmlDeviceGetCount())
        devices: list[dict[str, Any]] = []
        for idx in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            name = _decode_nvml_str(pynvml.nvmlDeviceGetName(handle))
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            total_bytes = int(mem_info.total)
            uuid: str | None = None
            try:
                uuid = _decode_nvml_str(pynvml.nvmlDeviceGetUUID(handle))
            except Exception:
                uuid = None
            devices.append(
                {
                    "index": idx,
                    "name": name,
                    "vram_total_bytes": total_bytes,
                    "vram_total_mb": round(total_bytes / (1024**2), 2),
                    "vram_total_gb": round(total_bytes / (1024**3), 2),
                    "uuid": uuid,
                }
            )

        return {
            "available": count > 0,
            "monitoring_backend": "pynvml",
            "monitoring_error": None,
            "driver_version": driver_version,
            "cuda_driver_version": cuda_driver_version,
            "device_count": count,
            "devices": devices,
        }
    except Exception as exc:
        return {
            "available": False,
            "monitoring_backend": "pynvml_failed",
            "monitoring_error": str(exc),
            "driver_version": None,
            "cuda_driver_version": None,
            "device_count": None,
            "devices": [],
        }
    finally:
        if initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


def _inspect_gpu_via_nvidia_smi() -> dict[str, Any] | None:
    """Fallback GPU inspection using nvidia-smi CLI if NVML is unavailable."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,driver_version,uuid",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception:
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None

    devices: list[dict[str, Any]] = []
    driver_version: str | None = None
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        idx = int(parts[0])
        name = parts[1]
        vram_mb = float(parts[2])
        driver_version = parts[3] or driver_version
        uuid = parts[4] if len(parts) > 4 else None
        devices.append(
            {
                "index": idx,
                "name": name,
                "vram_total_bytes": int(vram_mb * 1024 * 1024),
                "vram_total_mb": round(vram_mb, 2),
                "vram_total_gb": round(vram_mb / 1024.0, 2),
                "uuid": uuid,
            }
        )

    return {
        "available": len(devices) > 0,
        "monitoring_backend": "nvidia-smi",
        "monitoring_error": None,
        "driver_version": driver_version,
        "cuda_driver_version": None,
        "device_count": len(devices),
        "devices": devices,
    }


def inspect_gpu() -> dict[str, Any]:
    """Inspect GPU hardware gracefully; never report unavailable metrics as zero."""
    nvml_result = _inspect_gpu_via_pynvml()
    if nvml_result is not None and nvml_result.get("monitoring_backend") == "pynvml":
        return nvml_result

    smi_result = _inspect_gpu_via_nvidia_smi()
    if smi_result is not None:
        if nvml_result is not None and nvml_result.get("monitoring_error"):
            smi_result["nvml_error"] = nvml_result["monitoring_error"]
        return smi_result

    error_detail = (
        nvml_result.get("monitoring_error")
        if nvml_result is not None
        else "Neither pynvml nor nvidia-smi is available."
    )
    return {
        "available": False,
        "monitoring_backend": "unavailable",
        "monitoring_error": error_detail,
        "driver_version": None,
        "cuda_driver_version": None,
        "device_count": None,
        "devices": [],
    }


def collect_environment_info() -> dict[str, Any]:
    """Collect complete hardware and software environment metadata."""
    vm = psutil.virtual_memory()
    cpu_physical = psutil.cpu_count(logical=False)
    cpu_logical = psutil.cpu_count(logical=True)

    pytorch_info = _inspect_pytorch()
    gpu_info = inspect_gpu()

    packages = {
        "torch": pytorch_info["version"],
        "torchvision": _get_package_version("torchvision"),
        "ultralytics": _get_package_version("ultralytics"),
        "opencv": _get_package_version("cv2", "opencv-python"),
        "numpy": _get_package_version("numpy"),
        "pandas": _get_package_version("pandas"),
        "matplotlib": _get_package_version("matplotlib"),
        "seaborn": _get_package_version("seaborn"),
        "pillow": _get_package_version("PIL", "pillow"),
        "psutil": _get_package_version("psutil"),
        "pyyaml": _get_package_version("yaml", "PyYAML"),
        "pynvml": _get_package_version("pynvml", "nvidia-ml-py"),
        "pytest": _get_package_version("pytest"),
    }

    primary_gpu = gpu_info["devices"][0] if gpu_info["devices"] else None

    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "cpu": {
            "model": _get_cpu_model(),
            "physical_cores": cpu_physical,
            "logical_cores": cpu_logical,
        },
        "memory": {
            "total_ram_bytes": int(vm.total),
            "total_ram_gb": round(vm.total / (1024**3), 2),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "packages": packages,
        "pytorch": pytorch_info,
        "gpu": gpu_info,
        "summary": {
            "gpu_model": primary_gpu["name"] if primary_gpu else None,
            "gpu_vram_gb": primary_gpu["vram_total_gb"] if primary_gpu else None,
            "nvidia_driver_version": gpu_info["driver_version"],
            "cuda_driver_version": gpu_info["cuda_driver_version"],
            "cuda_runtime_version": pytorch_info["cuda_runtime_version"],
            "cuda_available": pytorch_info["cuda_available"],
            "cudnn_version": pytorch_info["cudnn_version"],
        },
    }


def _fmt(value: Any, suffix: str = "") -> str:
    if value is None:
        return "Unavailable"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return f"{value}{suffix}"


def render_environment_markdown(env_info: dict[str, Any]) -> str:
    """Render environment metadata into a readable Markdown report."""
    os_info = env_info["os"]
    cpu = env_info["cpu"]
    mem = env_info["memory"]
    py = env_info["python"]
    pkgs = env_info["packages"]
    pt = env_info["pytorch"]
    gpu = env_info["gpu"]
    summary = env_info["summary"]

    lines: list[str] = [
        "# Environment Validation Report",
        "",
        f"- **Captured (UTC):** `{env_info['timestamp_utc']}`",
        "",
        "## Hardware Summary",
        "",
        "| Component | Value |",
        "|---|---|",
        f"| Operating System | `{os_info['platform']}` |",
        f"| CPU Model | {_fmt(cpu['model'])} |",
        f"| CPU Physical Cores | {_fmt(cpu['physical_cores'])} |",
        f"| CPU Logical Cores | {_fmt(cpu['logical_cores'])} |",
        f"| Total System RAM | {_fmt(mem['total_ram_gb'], ' GB')} |",
        f"| GPU Model | {_fmt(summary['gpu_model'])} |",
        f"| GPU VRAM | {_fmt(summary['gpu_vram_gb'], ' GB')} |",
        f"| NVIDIA Driver Version | {_fmt(summary['nvidia_driver_version'])} |",
        f"| CUDA Driver Version (NVML) | {_fmt(summary['cuda_driver_version'])} |",
        f"| GPU Monitoring Backend | `{gpu['monitoring_backend']}` |",
        "",
    ]

    if gpu["devices"]:
        lines.extend(
            [
                "### Detected NVIDIA GPUs",
                "",
                "| Index | Name | Total VRAM (MiB) | Total VRAM (GB) |",
                "|---:|---|---:|---:|",
            ]
        )
        for dev in gpu["devices"]:
            lines.append(
                f"| {dev['index']} | {dev['name']} | {dev['vram_total_mb']} | {dev['vram_total_gb']} |"
            )
        lines.append("")
    else:
        lines.extend(
            [
                f"> **GPU Monitoring Notice:** GPU hardware or monitoring is unavailable (`{gpu['monitoring_error']}`). "
                "Unavailable values are explicitly recorded as `Unavailable` / `null` rather than `0`.",
                "",
            ]
        )

    lines.extend(
        [
            "## Software & Deep Learning Stack",
            "",
            "| Component | Version / Status |",
            "|---|---|",
            f"| Python | `{py['version']}` ({py['implementation']}) |",
            f"| PyTorch | {_fmt(pkgs['torch'])} |",
            f"| TorchVision | {_fmt(pkgs['torchvision'])} |",
            f"| CUDA Available (PyTorch) | {_fmt(pt['cuda_available'])} |",
            f"| CUDA Runtime Version (PyTorch) | {_fmt(pt['cuda_runtime_version'])} |",
            f"| cuDNN Version | {_fmt(pt['cudnn_version'])} |",
            f"| Ultralytics | {_fmt(pkgs['ultralytics'])} |",
            f"| OpenCV | {_fmt(pkgs['opencv'])} |",
            f"| NumPy | {_fmt(pkgs['numpy'])} |",
            f"| Pandas | {_fmt(pkgs['pandas'])} |",
            f"| Matplotlib | {_fmt(pkgs['matplotlib'])} |",
            f"| Seaborn | {_fmt(pkgs['seaborn'])} |",
            f"| Pillow | {_fmt(pkgs['pillow'])} |",
            f"| psutil | {_fmt(pkgs['psutil'])} |",
            f"| nvidia-ml-py (NVML) | {_fmt(pkgs['pynvml'])} |",
            f"| pytest | {_fmt(pkgs['pytest'])} |",
            "",
        ]
    )

    if not pt["installed"]:
        lines.extend(
            [
                "## Warnings & Compatibility Notes",
                "",
                "- PyTorch is not yet installed in the active environment; CUDA runtime and cuDNN "
                "status cannot be verified until a compatible PyTorch build is installed.",
                "",
            ]
        )

    return "\n".join(lines)


def run_environment_check(output_dir: Path) -> tuple[dict[str, Any], Path, Path]:
    """Run environment validation and write JSON and Markdown outputs."""
    ensure_dir(output_dir)
    env_info = collect_environment_info()
    json_path = write_json(output_dir / "environment.json", env_info)
    md_path = write_text(output_dir / "environment.md", render_environment_markdown(env_info))
    return env_info, json_path, md_path
