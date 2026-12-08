"""Phase 04: Pretrained fire/smoke model verification, download, and class-mapping normalization.

Verifies actual Hugging Face repository metadata, checkpoint filenames, revisions,
licenses, SHA-256 checksums, parameter counts, and class mappings. Never substitutes
standard COCO weights or fabricates download URLs.
"""

from __future__ import annotations

import datetime as dt
import importlib
import re
from pathlib import Path
from typing import Any

from fire_smoke.config import AppConfig
from fire_smoke.utils.hashing import sha256_file
from fire_smoke.utils.io import ensure_dir, read_json, write_json

_FIRE_ALIASES = {"fire", "flame", "flames", "wildfire", "burning", "spark"}
_SMOKE_ALIASES = {"smoke", "smock", "fume", "fumes", "plume"}


def list_candidate_models(config: AppConfig) -> list[dict[str, Any]]:
    """Return configured candidate pretrained fire/smoke models."""
    return list(config.models.get("models", {}).get("candidates", []))


def normalize_class_mapping(
    raw_names: dict[int, str] | list[str],
    canonical_classes: dict[int, str],
    override_map: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Normalize a checkpoint's native class mapping to the project canonical classes.

    Returns a structured mapping containing:
      - ``raw_names``: ``{raw_id: raw_name}``
      - ``raw_to_canonical_id``: ``{raw_id: canonical_id}``
      - ``unmapped_raw_classes``: ``{raw_id: raw_name}``
      - ``missing_canonical_classes``: list of canonical names absent from the model
      - ``is_compatible``: True iff all canonical classes (fire, smoke) are mapped
    """
    if isinstance(raw_names, list):
        raw_dict = {idx: str(name) for idx, name in enumerate(raw_names)}
    else:
        raw_dict = {int(k): str(v) for k, v in raw_names.items()}

    canonical_by_name = {v.strip().lower(): int(k) for k, v in canonical_classes.items()}
    raw_to_canonical: dict[int, int] = {}
    unmapped: dict[int, str] = {}

    if override_map:
        for raw_id, can_id in override_map.items():
            raw_to_canonical[int(raw_id)] = int(can_id)
        for raw_id, raw_name in raw_dict.items():
            if raw_id not in raw_to_canonical:
                unmapped[raw_id] = raw_name
    else:
        for raw_id, raw_name in raw_dict.items():
            cleaned = raw_name.strip().lower()
            tokens = set(re.split(r"[\s_\-/]+", cleaned))
            if cleaned in canonical_by_name:
                raw_to_canonical[raw_id] = canonical_by_name[cleaned]
            elif (cleaned in _FIRE_ALIASES or bool(tokens & _FIRE_ALIASES)) and "fire" in canonical_by_name:
                raw_to_canonical[raw_id] = canonical_by_name["fire"]
            elif (cleaned in _SMOKE_ALIASES or bool(tokens & _SMOKE_ALIASES)) and "smoke" in canonical_by_name:
                raw_to_canonical[raw_id] = canonical_by_name["smoke"]
            else:
                unmapped[raw_id] = raw_name

    mapped_canonical_ids = set(raw_to_canonical.values())
    missing_canonical = [
        cname for cid, cname in sorted(canonical_classes.items()) if cid not in mapped_canonical_ids
    ]

    return {
        "raw_names": raw_dict,
        "raw_to_canonical_id": raw_to_canonical,
        "unmapped_raw_classes": unmapped,
        "missing_canonical_classes": missing_canonical,
        "is_compatible": len(missing_canonical) == 0,
    }


def select_checkpoint_file(
    repo_files: list[str],
    architecture_hint: str,
    preferred_filename: str | None = None,
) -> str | None:
    """Select the best matching PyTorch/Ultralytics `.pt` checkpoint from a verified repo file list."""
    pt_files = [f for f in repo_files if f.lower().endswith(".pt")]
    if not pt_files:
        return None
    if preferred_filename:
        if preferred_filename in pt_files:
            return preferred_filename
        for f in pt_files:
            if Path(f).name == preferred_filename:
                return f
        return None

    arch = architecture_hint.lower().replace("-", "").replace("_", "")
    # Rank candidates by architecture match, then preference for 'best.pt' / non-last weights
    def _score(path_str: str) -> tuple[int, int, int, str]:
        low = path_str.lower()
        name = Path(low).name
        arch_match = 0
        if arch in low.replace("-", "").replace("_", ""):
            arch_match = 3
        elif "11n" in arch and ("11n" in low or "v11n" in low):
            arch_match = 3
        elif "8n" in arch and ("8n" in low or "v8n" in low):
            arch_match = 3
        elif "nano" in low:
            arch_match = 1

        is_best = 2 if "best" in name else (0 if "last" in name else 1)
        # Avoid large/medium/small variants if nano is requested
        size_penalty = 0
        if arch.endswith("n"):
            for bad in ("11s", "11m", "11l", "11x", "8s", "8m", "8l", "8x"):
                if bad in low and arch not in low:
                    size_penalty = -2
                    break
        return (arch_match + size_penalty, is_best, -len(path_str), path_str)

    ranked = sorted(pt_files, key=_score, reverse=True)
    return ranked[0]


def _extract_readme_metadata(readme_text: str | None) -> dict[str, str | None]:
    """Extract published license and training dataset hints from a Hugging Face README."""
    if not readme_text:
        return {"license_hint": None, "dataset_hint": None}

    license_hint = None
    lic_match = re.search(r"(?im)^license:\s*([^\r\n]+)$", readme_text)
    if lic_match:
        license_hint = lic_match.group(1).strip()

    dataset_hint = None
    ds_lines: list[str] = []
    for line in readme_text.splitlines():
        if re.search(r"dataset|d-fire|dfire|roboflow|kaggle|fire.*smoke", line, re.IGNORECASE):
            cleaned = line.strip(" -*#`")
            if cleaned and len(cleaned) <= 180:
                ds_lines.append(cleaned)
        if len(ds_lines) >= 3:
            break
    if ds_lines:
        dataset_hint = " | ".join(ds_lines)

    return {"license_hint": license_hint, "dataset_hint": dataset_hint}


def inspect_huggingface_repo(
    repo_id: str,
    architecture_hint: str,
    preferred_filename: str | None = None,
) -> dict[str, Any]:
    """Query Hugging Face Hub API for actual repo revision, files, license, and README."""
    hf_hub = importlib.import_module("huggingface_hub")
    api = hf_hub.HfApi()
    info = api.model_info(repo_id=repo_id)

    siblings = [s.rfilename for s in (info.siblings or [])]
    pt_files = [f for f in siblings if f.lower().endswith(".pt")]
    selected_file = select_checkpoint_file(
        siblings,
        architecture_hint=architecture_hint,
        preferred_filename=preferred_filename,
    )

    license_val = None
    card_data = getattr(info, "card_data", None)
    if card_data is not None:
        if isinstance(card_data, dict):
            license_val = card_data.get("license")
        else:
            license_val = getattr(card_data, "license", None)

    readme_text = None
    readme_candidates = [f for f in siblings if Path(f).name.lower() == "readme.md"]
    if readme_candidates:
        try:
            readme_local = hf_hub.hf_hub_download(
                repo_id=repo_id,
                filename=readme_candidates[0],
                revision=info.sha,
            )
            readme_text = Path(readme_local).read_text(encoding="utf-8", errors="replace")
        except Exception:
            readme_text = None

    readme_meta = _extract_readme_metadata(readme_text)
    if not license_val:
        license_val = readme_meta["license_hint"]

    return {
        "repo_id": repo_id,
        "revision": info.sha,
        "last_modified": str(getattr(info, "last_modified", None)),
        "all_pt_files": pt_files,
        "selected_checkpoint_filename": selected_file,
        "license": str(license_val) if license_val else "Not specified in model card",
        "published_training_dataset": readme_meta["dataset_hint"] or "Not specified in model card",
        "tags": list(getattr(info, "tags", []) or []),
    }


def inspect_loaded_yolo_checkpoint(
    checkpoint_path: Path,
    canonical_classes: dict[int, str],
    override_map: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Load a downloaded `.pt` checkpoint with Ultralytics YOLO and verify compatibility."""
    ultralytics = importlib.import_module("ultralytics")
    model = ultralytics.YOLO(str(checkpoint_path))

    raw_names = getattr(model, "names", None)
    if raw_names is None and hasattr(model, "model"):
        raw_names = getattr(model.model, "names", {})

    num_params = None
    try:
        num_params = int(sum(p.numel() for p in model.model.parameters()))
    except Exception:
        num_params = None

    task = str(getattr(model, "task", "unknown"))
    norm = normalize_class_mapping(
        raw_names=raw_names or {},
        canonical_classes=canonical_classes,
        override_map=override_map,
    )

    return {
        "loadable": True,
        "task": task,
        "num_parameters": num_params,
        "class_normalization": norm,
    }


def verify_and_download_candidates(
    config: AppConfig,
    verify_only: bool = False,
    output_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Verify all candidate models from Hugging Face, download checkpoints, and record metadata."""
    candidates = list_candidate_models(config)
    pretrained_root = config.resolve_path(
        config.models.get("models", {}).get("storage", {}).get("pretrained_dir", "models/pretrained")
    )
    baseline_out = (
        output_dir_override.resolve()
        if output_dir_override is not None
        else config.results_dir / "baseline"
    )
    ensure_dir(pretrained_root)
    ensure_dir(baseline_out)

    access_date = dt.date.today().isoformat()
    captured_utc = dt.datetime.now(dt.timezone.utc).isoformat()
    results: list[dict[str, Any]] = []

    hf_hub = importlib.import_module("huggingface_hub")

    for cand in candidates:
        cid = str(cand["id"])
        arch = str(cand["architecture"])
        repo_id = str(cand["huggingface_repo_id"])
        source_repo = str(cand["source_repo"])
        preferred_fn = cand.get("checkpoint_filename")
        override_map = cand.get("class_mapping_override")

        entry: dict[str, Any] = {
            "id": cid,
            "architecture": arch,
            "source_repo": source_repo,
            "huggingface_repo_id": repo_id,
            "access_date": access_date,
            "captured_utc": captured_utc,
            "status": "pending",
            "blocker": None,
            "revision": None,
            "checkpoint_filename": None,
            "all_pt_files_in_repo": [],
            "local_path": None,
            "sha256": None,
            "file_size_bytes": None,
            "file_size_mb": None,
            "num_parameters": None,
            "task": None,
            "license": None,
            "published_training_dataset": None,
            "raw_class_mapping": None,
            "raw_to_canonical_id": None,
            "unmapped_raw_classes": None,
            "missing_canonical_classes": None,
            "compatible": False,
        }

        try:
            remote = inspect_huggingface_repo(
                repo_id=repo_id,
                architecture_hint=arch,
                preferred_filename=preferred_fn,
            )
            entry["revision"] = remote["revision"]
            entry["all_pt_files_in_repo"] = remote["all_pt_files"]
            entry["checkpoint_filename"] = remote["selected_checkpoint_filename"]
            entry["license"] = remote["license"]
            entry["published_training_dataset"] = remote["published_training_dataset"]

            if not remote["selected_checkpoint_filename"]:
                entry["status"] = "blocked"
                entry["blocker"] = (
                    f"No compatible .pt checkpoint found in Hugging Face repo '{repo_id}'. "
                    f"Found .pt files: {remote['all_pt_files']}"
                )
                results.append(entry)
                continue

            if verify_only:
                entry["status"] = "remote_verified"
                results.append(entry)
                continue

            target_dir = ensure_dir(pretrained_root / cid)
            downloaded = Path(
                hf_hub.hf_hub_download(
                    repo_id=repo_id,
                    filename=remote["selected_checkpoint_filename"],
                    revision=remote["revision"],
                    local_dir=str(target_dir),
                )
            ).resolve()

            file_size = downloaded.stat().st_size
            file_sha = sha256_file(downloaded)
            expected_sha = cand.get("expected_sha256")
            if expected_sha and file_sha.lower() != str(expected_sha).lower():
                entry["status"] = "blocked"
                entry["blocker"] = (
                    f"SHA-256 mismatch for {downloaded.name}: expected {expected_sha}, got {file_sha}"
                )
                results.append(entry)
                continue

            try:
                rel_local = downloaded.relative_to(config.project_root).as_posix()
            except ValueError:
                rel_local = downloaded.as_posix()

            entry["local_path"] = rel_local
            entry["sha256"] = file_sha
            entry["file_size_bytes"] = file_size
            entry["file_size_mb"] = round(file_size / (1024 * 1024), 3)

            inspected = inspect_loaded_yolo_checkpoint(
                checkpoint_path=downloaded,
                canonical_classes=config.canonical_classes,
                override_map=override_map,
            )
            norm = inspected["class_normalization"]
            entry["task"] = inspected["task"]
            entry["num_parameters"] = inspected["num_parameters"]
            entry["raw_class_mapping"] = {str(k): v for k, v in norm["raw_names"].items()}
            entry["raw_to_canonical_id"] = {
                str(k): v for k, v in norm["raw_to_canonical_id"].items()
            }
            entry["unmapped_raw_classes"] = {
                str(k): v for k, v in norm["unmapped_raw_classes"].items()
            }
            entry["missing_canonical_classes"] = norm["missing_canonical_classes"]
            entry["compatible"] = bool(norm["is_compatible"] and inspected["task"] == "detect")
            entry["status"] = "verified" if entry["compatible"] else "incompatible"
            if not entry["compatible"]:
                entry["blocker"] = (
                    f"Checkpoint task='{inspected['task']}', missing canonical classes="
                    f"{norm['missing_canonical_classes']}, raw_names={norm['raw_names']}"
                )
        except Exception as exc:
            entry["status"] = "error"
            entry["blocker"] = str(exc)

        results.append(entry)

    payload = {
        "timestamp_utc": captured_utc,
        "canonical_classes": {str(k): v for k, v in sorted(config.canonical_classes.items())},
        "allow_coco_fallback": bool(
            config.models.get("models", {}).get("allow_coco_fallback", False)
        ),
        "models": results,
    }
    write_json(baseline_out / "model_metadata.json", payload)
    return payload


def load_verified_model_metadata(metadata_path: Path) -> dict[str, Any]:
    """Load previously generated results/baseline/model_metadata.json."""
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Model metadata file not found: {metadata_path}. "
            "Run `python scripts/download_models.py` first."
        )
    return read_json(metadata_path)
