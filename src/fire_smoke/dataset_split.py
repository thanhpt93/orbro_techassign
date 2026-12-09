"""Phase 03: Safe, group-aware, leak-checked dataset splitting and verification.

Never modifies, moves, or deletes original files in the raw dataset.
"""

from __future__ import annotations

import csv
import datetime as dt
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from fire_smoke.config import AppConfig
from fire_smoke.dataset_audit import run_dataset_audit
from fire_smoke.utils.hashing import sha256_file, sha256_json
from fire_smoke.utils.io import ensure_dir, read_yaml, write_csv, write_json, write_yaml


class SplitBlockedError(RuntimeError):
    """Raised when unresolved leakage or ambiguous groups block safe dataset splitting."""


class _UnionFind:
    """Disjoint-set union structure for grouping images into leak-free atomic clusters."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _load_group_overrides(override_csv: Path | None) -> dict[str, str]:
    """Load optional manual group overrides mapping filename/rel_path -> verified group_id."""
    if override_csv is None:
        return {}
    if not override_csv.is_file():
        raise FileNotFoundError(f"Group override CSV not found: {override_csv}")
    mapping: dict[str, str] = {}
    with override_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            gid = (row.get("group_id") or "").strip()
            if not gid:
                continue
            rel = (row.get("image_rel_path") or "").strip()
            fname = (row.get("filename") or "").strip()
            if rel:
                mapping[rel] = gid
            if fname:
                mapping[fname] = gid
    return mapping


def _build_leakage_report(
    image_records: list[dict[str, Any]],
    duplicate_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build detailed Train-vs-Val leakage conflict rows with proposed resolutions."""
    conflicts: list[dict[str, Any]] = []

    # 1. Shared verified groups between Train and Val
    group_by_split: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    group_ambiguous: dict[str, bool] = {}
    for rec in image_records:
        gid = rec["group_id"]
        group_by_split[gid][rec["split"]].append(rec["image_rel_path"])
        group_ambiguous[gid] = rec["is_ambiguous_group"]

    for gid, split_map in sorted(group_by_split.items()):
        if "train" in split_map and "val" in split_map and not group_ambiguous.get(gid, False):
            train_items = split_map["train"]
            val_items = split_map["val"]
            proposed = (
                "Reassign all frames of this verified group to a single split "
                f"(e.g., move {len(val_items)} val frame(s) into train in the processed copy, "
                "or re-split all groups from scratch without touching raw files)."
            )
            conflicts.append(
                {
                    "conflict_type": "shared_verified_video_group",
                    "severity": "error",
                    "identifier": gid,
                    "train_count": len(train_items),
                    "val_count": len(val_items),
                    "train_examples": "; ".join(train_items[:5]),
                    "val_examples": "; ".join(val_items[:5]),
                    "proposed_resolution": proposed,
                }
            )

    # 2. Exact & near-duplicate cross-split pairs
    for dup in duplicate_rows:
        if not dup.get("cross_split_leakage"):
            continue
        is_exact = dup["duplicate_type"] == "exact_sha256"
        train_path = dup["rel_path_a"] if dup["split_a"] == "train" else dup["rel_path_b"]
        val_path = dup["rel_path_b"] if dup["split_b"] == "val" else dup["rel_path_a"]
        conflicts.append(
            {
                "conflict_type": dup["duplicate_type"],
                "severity": "error" if is_exact else "warning",
                "identifier": (
                    dup["sha256_a"][:16]
                    if is_exact
                    else f"hamming={dup['hamming_distance']}"
                ),
                "train_count": 1,
                "val_count": 1,
                "train_examples": train_path,
                "val_examples": val_path,
                "proposed_resolution": (
                    "Remove duplicate from processed Val (keep in Train only) or consolidate "
                    "duplicate group into one split before model selection."
                ),
            }
        )

    return conflicts


_STRUCTURED_SITE_RE = re.compile(r"^\d{4}_[A-Za-z]+_([A-Za-z0-9]+)_\d+$")


def _infer_source_category(filename: str, candidate_prefix: str, is_ambiguous: bool) -> str:
    """Infer camera site / dataset source family for stratified Train/Test balancing."""
    if is_ambiguous:
        return f"ambiguous_{candidate_prefix.lower()}"
    stem = Path(filename).stem
    match = _STRUCTURED_SITE_RE.match(stem)
    if match:
        return f"site_{match.group(1)}"
    return candidate_prefix.split("_")[0] if candidate_prefix else "unknown"


def _assign_train_test_by_clusters(
    train_records: list[dict[str, Any]],
    duplicate_rows: list[dict[str, Any]],
    test_ratio: float,
    seed: int,
) -> tuple[dict[int, str], list[dict[str, Any]]]:
    """Deterministically assign original Train images to new 'train' vs 'test' by atomic clusters.

    Atomic clusters merge:
      - Images sharing the same ``group_id``
      - Images that are exact SHA-256 duplicates within Train
      - Images that are perceptual near-duplicates within Train
    This guarantees zero group or duplicate leakage between new Train and Test.
    """
    n = len(train_records)
    if n == 0:
        return {}, []

    uf = _UnionFind(n)
    rel_to_idx = {r["image_rel_path"]: idx for idx, r in enumerate(train_records)}

    # Merge by group_id
    by_group: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(train_records):
        by_group[rec["group_id"]].append(idx)
    for idxs in by_group.values():
        for other in idxs[1:]:
            uf.union(idxs[0], other)

    # Merge by exact SHA-256 within Train
    by_sha: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(train_records):
        by_sha[rec["sha256"]].append(idx)
    for idxs in by_sha.values():
        for other in idxs[1:]:
            uf.union(idxs[0], other)

    # Merge by any near-duplicate pairs whose endpoints are both inside train_pool
    # (including frames reallocated from raw Val during leakage resolution)
    for dup in duplicate_rows:
        ia = rel_to_idx.get(dup["rel_path_a"])
        ib = rel_to_idx.get(dup["rel_path_b"])
        if ia is not None and ib is not None:
            uf.union(ia, ib)

    clusters_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        clusters_map[uf.find(idx)].append(idx)

    # Build cluster feature summaries for stratified assignment
    cluster_items: list[dict[str, Any]] = []
    for root_idx, member_idxs in clusters_map.items():
        group_ids = sorted({train_records[i]["group_id"] for i in member_idxs})
        source_counts = Counter(
            _infer_source_category(
                train_records[i]["filename"],
                train_records[i]["candidate_prefix"],
                bool(train_records[i]["is_ambiguous_group"]),
            )
            for i in member_idxs
        )
        dominant_source = source_counts.most_common(1)[0][0] if source_counts else "unknown"
        fire_boxes = sum(int(train_records[i]["fire_boxes"]) for i in member_idxs)
        smoke_boxes = sum(int(train_records[i]["smoke_boxes"]) for i in member_idxs)
        neg_imgs = sum(1 for i in member_idxs if train_records[i]["is_negative"])
        cluster_items.append(
            {
                "cluster_id": f"cluster_{group_ids[0]}",
                "root_idx": root_idx,
                "member_idxs": member_idxs,
                "group_ids": group_ids,
                "source_prefix": dominant_source,
                "n_images": len(member_idxs),
                "fire_boxes": fire_boxes,
                "smoke_boxes": smoke_boxes,
                "neg_imgs": neg_imgs,
            }
        )

    # Deterministic seeded shuffle, then sort descending by cluster size (greedy bin packing)
    rng = random.Random(seed)
    cluster_items.sort(key=lambda c: c["cluster_id"])
    rng.shuffle(cluster_items)
    cluster_items.sort(key=lambda c: (-c["n_images"], -(c["fire_boxes"] + c["smoke_boxes"])))

    total_imgs = max(1, sum(c["n_images"] for c in cluster_items))
    total_fire = sum(c["fire_boxes"] for c in cluster_items)
    total_smoke = sum(c["smoke_boxes"] for c in cluster_items)
    total_neg = sum(c["neg_imgs"] for c in cluster_items)
    total_source_imgs: Counter[str] = Counter()
    for c in cluster_items:
        total_source_imgs[c["source_prefix"]] += c["n_images"]

    train_ratio = 1.0 - test_ratio
    targets = {
        "train": {
            "n_images": total_imgs * train_ratio,
            "fire_boxes": total_fire * train_ratio,
            "smoke_boxes": total_smoke * train_ratio,
            "neg_imgs": total_neg * train_ratio,
        },
        "test": {
            "n_images": total_imgs * test_ratio,
            "fire_boxes": total_fire * test_ratio,
            "smoke_boxes": total_smoke * test_ratio,
            "neg_imgs": total_neg * test_ratio,
        },
    }

    current = {
        "train": {"n_images": 0, "fire_boxes": 0, "smoke_boxes": 0, "neg_imgs": 0},
        "test": {"n_images": 0, "fire_boxes": 0, "smoke_boxes": 0, "neg_imgs": 0},
    }
    source_img_counts = {"train": Counter(), "test": Counter()}

    def _lockstep_term(tr_val: float, te_val: float, tr_target: float, te_target: float) -> float:
        p_tr = tr_val / max(1e-9, tr_target)
        p_te = te_val / max(1e-9, te_target)
        over_tr = max(0.0, p_tr - 1.0)
        over_te = max(0.0, p_te - 1.0)
        return (p_tr - p_te) ** 2 + 4.0 * (over_tr**2 + over_te**2)

    def _cost_if_placed(split_choice: str, cluster: dict[str, Any]) -> float:
        tr_img = current["train"]["n_images"] + (cluster["n_images"] if split_choice == "train" else 0)
        te_img = current["test"]["n_images"] + (cluster["n_images"] if split_choice == "test" else 0)
        cost = 4.0 * _lockstep_term(
            tr_img, te_img, targets["train"]["n_images"], targets["test"]["n_images"]
        )
        if total_fire > 0:
            tr_f = current["train"]["fire_boxes"] + (cluster["fire_boxes"] if split_choice == "train" else 0)
            te_f = current["test"]["fire_boxes"] + (cluster["fire_boxes"] if split_choice == "test" else 0)
            cost += 2.5 * _lockstep_term(
                tr_f, te_f, targets["train"]["fire_boxes"], targets["test"]["fire_boxes"]
            )
        if total_smoke > 0:
            tr_s = current["train"]["smoke_boxes"] + (cluster["smoke_boxes"] if split_choice == "train" else 0)
            te_s = current["test"]["smoke_boxes"] + (cluster["smoke_boxes"] if split_choice == "test" else 0)
            cost += 2.5 * _lockstep_term(
                tr_s, te_s, targets["train"]["smoke_boxes"], targets["test"]["smoke_boxes"]
            )
        if total_neg > 0:
            tr_n = current["train"]["neg_imgs"] + (cluster["neg_imgs"] if split_choice == "train" else 0)
            te_n = current["test"]["neg_imgs"] + (cluster["neg_imgs"] if split_choice == "test" else 0)
            cost += 1.0 * _lockstep_term(
                tr_n, te_n, targets["train"]["neg_imgs"], targets["test"]["neg_imgs"]
            )

        # Symmetric source/site balance when the source has enough images to split meaningfully
        pref = cluster["source_prefix"]
        src_total = total_source_imgs[pref]
        if src_total > cluster["n_images"]:
            tr_src = source_img_counts["train"][pref] + (
                cluster["n_images"] if split_choice == "train" else 0
            )
            te_src = source_img_counts["test"][pref] + (
                cluster["n_images"] if split_choice == "test" else 0
            )
            cost += 0.5 * _lockstep_term(
                tr_src, te_src, src_total * train_ratio, src_total * test_ratio
            )
        return cost

    assignment: dict[int, str] = {}
    cluster_log: list[dict[str, Any]] = []

    for cluster in cluster_items:
        # Ensure test receives at least one cluster when n_clusters >= 2 and test_ratio > 0
        if len(cluster_items) >= 2 and test_ratio > 0 and current["test"]["n_images"] == 0 and cluster is cluster_items[-1]:
            chosen = "test"
        else:
            cost_train = _cost_if_placed("train", cluster)
            cost_test = _cost_if_placed("test", cluster)
            chosen = "test" if cost_test < cost_train else "train"

        current[chosen]["n_images"] += cluster["n_images"]
        current[chosen]["fire_boxes"] += cluster["fire_boxes"]
        current[chosen]["smoke_boxes"] += cluster["smoke_boxes"]
        current[chosen]["neg_imgs"] += cluster["neg_imgs"]
        source_img_counts[chosen][cluster["source_prefix"]] += cluster["n_images"]

        for idx in cluster["member_idxs"]:
            assignment[idx] = chosen
        cluster_log.append({**cluster, "assigned_split": chosen})

    return assignment, cluster_log


def _materialize_file(src: Path, dst: Path, mode: str) -> None:
    """Copy or hardlink a file into the processed dataset (never moves or mutates src)."""
    ensure_dir(dst.parent)
    if dst.exists():
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            shutil.copy2(src, dst)
            return
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    raise ValueError(f"Unsupported materialization mode: '{mode}'. Use 'copy' or 'hardlink'.")


def verify_processed_dataset(
    processed_root: Path,
    manifest_rows: list[dict[str, Any]],
    canonical_classes: dict[int, str],
) -> dict[str, Any]:
    """Verify the materialized processed dataset before any model training or evaluation."""
    errors: list[str] = []
    split_counts: dict[str, dict[str, int]] = {}
    sha_to_splits: dict[str, set[str]] = defaultdict(set)
    group_to_splits: dict[str, set[str]] = defaultdict(set)

    data_yaml_path = processed_root / "data.yaml"
    if not data_yaml_path.is_file():
        errors.append(f"Missing YOLO data.yaml at {data_yaml_path}")
    else:
        parsed_yaml = read_yaml(data_yaml_path)
        for req_key in ("path", "train", "val", "test", "names"):
            if req_key not in parsed_yaml:
                errors.append(f"Missing key '{req_key}' in {data_yaml_path}")
        yaml_names = parsed_yaml.get("names", {})
        for cid, cname in canonical_classes.items():
            if yaml_names.get(cid) != cname and yaml_names.get(str(cid)) != cname:
                errors.append(
                    f"Class mismatch in data.yaml for class {cid}: expected '{cname}', got '{yaml_names}'"
                )

    expected_by_split: Counter[str] = Counter(r["assigned_split"] for r in manifest_rows)
    for split_name in ("train", "val", "test"):
        img_dir = processed_root / split_name / "images"
        lbl_dir = processed_root / split_name / "labels"
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            errors.append(f"Missing processed directories for split '{split_name}'.")
            split_counts[split_name] = {"images": 0, "labels": 0}
            continue
        imgs = [p for p in img_dir.iterdir() if p.is_file()]
        lbls = [p for p in lbl_dir.iterdir() if p.is_file()]
        split_counts[split_name] = {"images": len(imgs), "labels": len(lbls)}
        if len(imgs) != expected_by_split[split_name]:
            errors.append(
                f"Split '{split_name}' image count mismatch: expected {expected_by_split[split_name]}, found {len(imgs)}"
            )

    for row in manifest_rows:
        target_split = row["assigned_split"]
        dst_img = processed_root / row["processed_image_rel_path"]
        if not dst_img.is_file():
            errors.append(f"Missing materialized image: {dst_img}")
            continue
        actual_sha = sha256_file(dst_img)
        if actual_sha != row["sha256"]:
            errors.append(f"SHA-256 mismatch for {dst_img}")
        sha_to_splits[actual_sha].add(target_split)
        if not row["is_ambiguous_group"]:
            group_to_splits[row["group_id"]].add(target_split)

        if row["processed_label_rel_path"]:
            dst_lbl = processed_root / row["processed_label_rel_path"]
            if not dst_lbl.is_file():
                errors.append(f"Missing materialized label: {dst_lbl}")

    cross_sha = [h for h, s in sha_to_splits.items() if len(s) > 1]
    cross_groups = [g for g, s in group_to_splits.items() if len(s) > 1]
    if cross_sha:
        errors.append(f"{len(cross_sha)} exact SHA-256 duplicate(s) span multiple processed splits.")
    if cross_groups:
        errors.append(f"{len(cross_groups)} verified video group(s) span multiple processed splits.")

    return {
        "verified": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "split_counts": split_counts,
        "cross_split_exact_duplicates": len(cross_sha),
        "cross_split_verified_groups": len(cross_groups),
    }


def run_dataset_split(
    config: AppConfig,
    raw_root_override: Path | None = None,
    processed_root_override: Path | None = None,
    manifests_dir_override: Path | None = None,
    audit_output_dir_override: Path | None = None,
    dry_run: bool = True,
    materialization_mode: str | None = None,
    allow_ambiguous_groups: bool | None = None,
    resolve_val_leakage: str | None = None,
    group_overrides_csv: Path | None = None,
    generate_plots: bool = True,
    exclude_missing_labels: bool = False,
    balance_val_test: bool = False,
) -> dict[str, Any]:
    """Run Phase 02 audit + Phase 03 safe group-based splitting.

    By default runs in ``dry_run=True`` mode so nothing is materialized until explicitly confirmed.
    Refuses to silently proceed when unresolved Train/Val leakage or unverified ambiguous groups
    exist unless explicitly authorized or resolved via ``group_overrides_csv``.
    """
    split_cfg = config.data.get("split", {})
    seed = int(split_cfg.get("seed", config.seed))
    test_ratio = float(split_cfg.get("test_ratio", 0.20))
    train_ratio = float(split_cfg.get("train_ratio", 1.0 - test_ratio))
    mode = materialization_mode or str(split_cfg.get("materialization_mode", "copy"))
    allow_ambig = (
        allow_ambiguous_groups
        if allow_ambiguous_groups is not None
        else bool(split_cfg.get("allow_ambiguous_groups", False))
    )
    val_leak_strategy = resolve_val_leakage or str(
        split_cfg.get("resolve_val_leakage_strategy", "report_only")
    )

    processed_root = (
        processed_root_override.resolve()
        if processed_root_override
        else config.processed_dataset_root
    )
    manifests_dir = (
        manifests_dir_override.resolve() if manifests_dir_override else config.manifests_dir
    )
    ensure_dir(manifests_dir)

    # Step 1: Audit raw dataset (read-only)
    audit_result = run_dataset_audit(
        config=config,
        raw_root_override=raw_root_override,
        output_dir_override=audit_output_dir_override,
        generate_plots=generate_plots,
    )
    image_records: list[dict[str, Any]] = [dict(r) for r in audit_result["image_records"]]
    duplicate_rows: list[dict[str, Any]] = audit_result["duplicate_rows"]

    # Optional manual group overrides (resolves ambiguous groups explicitly)
    overrides = _load_group_overrides(group_overrides_csv)
    if overrides:
        for rec in image_records:
            new_gid = overrides.get(rec["image_rel_path"]) or overrides.get(rec["filename"])
            if new_gid:
                rec["group_id"] = new_gid
                rec["group_confidence"] = "manual_override"
                rec["is_ambiguous_group"] = False
                rec["group_reason"] = "Assigned via user-supplied manual group override CSV."

    # Step 2: Detect Train/Val leakage conflicts & ambiguous groups
    leakage_conflicts = _build_leakage_report(image_records, duplicate_rows)
    ambiguous_records = [r for r in image_records if r["is_ambiguous_group"]]
    corrupted_records = [r for r in image_records if r["is_corrupted"]]

    write_csv(
        manifests_dir / "leakage_report.csv",
        leakage_conflicts,
        fieldnames=[
            "conflict_type",
            "severity",
            "identifier",
            "train_count",
            "val_count",
            "train_examples",
            "val_examples",
            "proposed_resolution",
        ],
    )

    blockers: list[str] = []
    if corrupted_records:
        blockers.append(
            f"{len(corrupted_records)} corrupted image(s) detected; inspect dataset_issues.csv before splitting."
        )
    if ambiguous_records and not allow_ambig:
        blockers.append(
            f"{len(ambiguous_records)} image(s) have ambiguous video group assignments (e.g. generic 'frame_*.jpg'). "
            "Review group_manifest.csv and supply --group-overrides <csv> or pass --allow-ambiguous-groups explicitly."
        )
    if leakage_conflicts and val_leak_strategy == "report_only":
        blockers.append(
            f"{len(leakage_conflicts)} Train/Val leakage conflict(s) detected (see leakage_report.csv). "
            "Pass --resolve-val-leakage reallocate_to_train to propose/apply a leak-free processed split "
            "(raw files remain untouched)."
        )

    # Filter out corrupted images from candidate plan; handle Val leakage if resolution explicitly requested
    excluded_missing_labels: list[str] = []
    usable_records = []
    for r in image_records:
        if r["is_corrupted"]:
            continue
        if exclude_missing_labels and not r["has_label"]:
            excluded_missing_labels.append(r["image_rel_path"])
            continue
        usable_records.append(r)

    train_pool = [r for r in usable_records if r["split"] == "train"]
    val_pool = [r for r in usable_records if r["split"] == "val"]

    reallocated_from_val: list[str] = []
    if leakage_conflicts and val_leak_strategy == "reallocate_to_train":
        train_verified_groups = {
            r["group_id"] for r in train_pool if not r["is_ambiguous_group"]
        }
        train_shas = {r["sha256"] for r in train_pool}
        val_adj: dict[str, set[str]] = defaultdict(set)
        direct_leaking_val_paths: set[str] = set()
        for dup in duplicate_rows:
            if dup["cross_split_leakage"]:
                if dup["split_a"] == "val":
                    direct_leaking_val_paths.add(dup["rel_path_a"])
                if dup["split_b"] == "val":
                    direct_leaking_val_paths.add(dup["rel_path_b"])
            elif dup["split_a"] == "val" and dup["split_b"] == "val":
                val_adj[dup["rel_path_a"]].add(dup["rel_path_b"])
                val_adj[dup["rel_path_b"]].add(dup["rel_path_a"])

        # Seed leaking Val paths from direct group overlap, exact SHA overlap, or cross-split near-duplicates
        leaking_val_paths: set[str] = set(direct_leaking_val_paths)
        for rec in val_pool:
            if (not rec["is_ambiguous_group"] and rec["group_id"] in train_verified_groups) or (
                rec["sha256"] in train_shas
            ):
                leaking_val_paths.add(rec["image_rel_path"])

        # Expand via transitive closure over verified video groups, exact SHA-256, and Val near-duplicates
        # so no video group or near-duplicate cluster is ever split between processed Train/Test and Val.
        val_by_group: dict[str, list[str]] = defaultdict(list)
        val_by_sha: dict[str, list[str]] = defaultdict(list)
        val_meta_by_path: dict[str, dict[str, Any]] = {}
        for rec in val_pool:
            p = rec["image_rel_path"]
            val_meta_by_path[p] = rec
            if not rec["is_ambiguous_group"]:
                val_by_group[rec["group_id"]].append(p)
            val_by_sha[rec["sha256"]].append(p)

        frontier = list(leaking_val_paths)
        while frontier:
            cur = frontier.pop()
            rec = val_meta_by_path.get(cur)
            if rec is None:
                continue
            neighbors: set[str] = set(val_adj.get(cur, set()))
            if not rec["is_ambiguous_group"]:
                neighbors.update(val_by_group.get(rec["group_id"], []))
            neighbors.update(val_by_sha.get(rec["sha256"], []))
            for nxt in neighbors:
                if nxt not in leaking_val_paths:
                    leaking_val_paths.add(nxt)
                    frontier.append(nxt)

        clean_val: list[dict[str, Any]] = []
        for rec in val_pool:
            if rec["image_rel_path"] in leaking_val_paths:
                reallocated_from_val.append(rec["image_rel_path"])
                train_pool.append(rec)
            else:
                clean_val.append(rec)
        val_pool = clean_val

    # Step 3: Split Train pool into new Train (~80%) and independent Test (~20%) by atomic cluster
    train_assignments, cluster_log = _assign_train_test_by_clusters(
        train_records=train_pool,
        duplicate_rows=duplicate_rows,
        test_ratio=test_ratio,
        seed=seed,
    )
    final_train_records = [
        rec for idx, rec in enumerate(train_pool) if train_assignments[idx] == "train"
    ]
    test_pool = [
        rec for idx, rec in enumerate(train_pool) if train_assignments[idx] == "test"
    ]
    rebalanced_from_test_to_val: list[str] = []
    if balance_val_test and len(test_pool) > len(val_pool):
        move_ratio = (len(test_pool) - len(val_pool)) / (2.0 * len(test_pool))
        sub_assignments, _ = _assign_train_test_by_clusters(
            train_records=test_pool,
            duplicate_rows=duplicate_rows,
            test_ratio=move_ratio,
            seed=seed,
        )
        remaining_test: list[dict[str, Any]] = []
        for sub_idx, rec in enumerate(test_pool):
            if sub_assignments[sub_idx] == "test":
                rebalanced_from_test_to_val.append(rec["image_rel_path"])
                val_pool.append(rec)
            else:
                remaining_test.append(rec)
        test_pool = remaining_test

    manifest_rows: list[dict[str, Any]] = []
    checksum_rows: list[dict[str, Any]] = []

    def _make_target_stem(rec: dict[str, Any], used_names: set[str]) -> str:
        base_name = rec["filename"]
        if base_name.lower() not in used_names:
            used_names.add(base_name.lower())
            return Path(base_name).stem
        # Disambiguate rare filename collisions cleanly without overwriting
        suffix = rec["sha256"][:8]
        disambig = f"{rec['stem']}_{suffix}{Path(base_name).suffix}"
        used_names.add(disambig.lower())
        return Path(disambig).stem

    used_names_per_split: dict[str, set[str]] = defaultdict(set)

    def _append_record(rec: dict[str, Any], assigned_split: str) -> None:
        ext = Path(rec["filename"]).suffix
        target_stem = _make_target_stem(rec, used_names_per_split[assigned_split])
        target_img_rel = f"{assigned_split}/images/{target_stem}{ext}"
        target_lbl_rel = f"{assigned_split}/labels/{target_stem}.txt" if rec["has_label"] else ""

        manifest_rows.append(
            {
                "original_split": rec["split"],
                "assigned_split": assigned_split,
                "filename": rec["filename"],
                "raw_image_rel_path": rec["image_rel_path"],
                "raw_label_rel_path": rec["label_rel_path"],
                "processed_image_rel_path": target_img_rel,
                "processed_label_rel_path": target_lbl_rel,
                "group_id": rec["group_id"],
                "group_confidence": rec["group_confidence"],
                "is_ambiguous_group": rec["is_ambiguous_group"],
                "num_boxes": rec["num_boxes"],
                "fire_boxes": rec["fire_boxes"],
                "smoke_boxes": rec["smoke_boxes"],
                "is_negative": rec["is_negative"],
                "sha256": rec["sha256"],
                "dhash_hex": rec["dhash_hex"],
                "image_abs_path": rec["image_abs_path"],
                "label_abs_path": rec["label_abs_path"],
            }
        )
        checksum_rows.append(
            {
                "assigned_split": assigned_split,
                "file_type": "image",
                "processed_rel_path": target_img_rel,
                "raw_rel_path": rec["image_rel_path"],
                "sha256": rec["sha256"],
            }
        )
        if rec["has_label"] and rec["label_abs_path"]:
            lbl_path = Path(rec["label_abs_path"])
            checksum_rows.append(
                {
                    "assigned_split": assigned_split,
                    "file_type": "label",
                    "processed_rel_path": target_lbl_rel,
                    "raw_rel_path": rec["label_rel_path"],
                    "sha256": sha256_file(lbl_path),
                }
            )

    for rec in final_train_records:
        _append_record(rec, "train")
    for rec in test_pool:
        _append_record(rec, "test")
    for rec in val_pool:
        _append_record(rec, "val")

    manifest_rows.sort(key=lambda r: (r["assigned_split"], r["processed_image_rel_path"]))
    checksum_rows.sort(key=lambda r: (r["assigned_split"], r["processed_rel_path"]))

    # Compute deterministic hashes for manifest and frozen test split
    portable_manifest = [
        {k: v for k, v in row.items() if k not in ("image_abs_path", "label_abs_path")}
        for row in manifest_rows
    ]
    manifest_hash = sha256_json(portable_manifest)
    test_rows = [r for r in portable_manifest if r["assigned_split"] == "test"]
    test_manifest_hash = sha256_json(test_rows)

    write_csv(
        manifests_dir / "split_manifest.csv",
        portable_manifest,
        fieldnames=[
            "original_split",
            "assigned_split",
            "filename",
            "raw_image_rel_path",
            "raw_label_rel_path",
            "processed_image_rel_path",
            "processed_label_rel_path",
            "group_id",
            "group_confidence",
            "is_ambiguous_group",
            "num_boxes",
            "fire_boxes",
            "smoke_boxes",
            "is_negative",
            "sha256",
            "dhash_hex",
        ],
    )
    write_csv(
        manifests_dir / "dataset_checksums.csv",
        checksum_rows,
        fieldnames=[
            "assigned_split",
            "file_type",
            "processed_rel_path",
            "raw_rel_path",
            "sha256",
        ],
    )

    # Summarize per-split counts
    split_stats: dict[str, dict[str, Any]] = {}
    for s_name in ("train", "val", "test"):
        s_rows = [r for r in portable_manifest if r["assigned_split"] == s_name]
        split_stats[s_name] = {
            "images": len(s_rows),
            "unique_groups": len({r["group_id"] for r in s_rows}),
            "total_boxes": sum(int(r["num_boxes"]) for r in s_rows),
            "fire_boxes": sum(int(r["fire_boxes"]) for r in s_rows),
            "smoke_boxes": sum(int(r["smoke_boxes"]) for r in s_rows),
            "negative_images": sum(1 for r in s_rows if r["is_negative"]),
        }

    status = "blocked" if blockers else ("dry_run_ready" if dry_run else "applied")
    verification: dict[str, Any] | None = None

    if not dry_run:
        if blockers:
            summary_payload = _build_split_summary(
                status="blocked",
                dry_run=dry_run,
                seed=seed,
                train_ratio=train_ratio,
                test_ratio=test_ratio,
                mode=mode,
                processed_root=processed_root,
                manifest_hash=manifest_hash,
                test_manifest_hash=test_manifest_hash,
                split_stats=split_stats,
                leakage_conflicts=leakage_conflicts,
                reallocated_from_val=reallocated_from_val,
                rebalanced_from_test_to_val=rebalanced_from_test_to_val,
                balance_val_test=balance_val_test,
                excluded_missing_labels=excluded_missing_labels,
                blockers=blockers,
                verification=None,
            )
            write_json(manifests_dir / "split_summary.json", summary_payload)
            raise SplitBlockedError(
                "Dataset split blocked due to unresolved safety checks:\n- "
                + "\n- ".join(blockers)
            )

        # Materialize processed dataset cleanly without touching raw data
        for s_name in ("train", "val", "test"):
            img_dir = processed_root / s_name / "images"
            lbl_dir = processed_root / s_name / "labels"
            if img_dir.exists():
                shutil.rmtree(img_dir)
            if lbl_dir.exists():
                shutil.rmtree(lbl_dir)
            ensure_dir(img_dir)
            ensure_dir(lbl_dir)

        for row in manifest_rows:
            _materialize_file(
                Path(row["image_abs_path"]),
                processed_root / row["processed_image_rel_path"],
                mode=mode,
            )
            if row["processed_label_rel_path"] and row["label_abs_path"]:
                _materialize_file(
                    Path(row["label_abs_path"]),
                    processed_root / row["processed_label_rel_path"],
                    mode=mode,
                )

        # Write portable YOLO data.yaml (relative path to processed root when inside project_root)
        try:
            rel_proc = processed_root.relative_to(config.project_root).as_posix()
        except ValueError:
            rel_proc = processed_root.as_posix()

        yolo_data_yaml = {
            "path": rel_proc,
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
            "names": {int(k): str(v) for k, v in sorted(config.canonical_classes.items())},
        }
        write_yaml(processed_root / "data.yaml", yolo_data_yaml)

        verification = verify_processed_dataset(
            processed_root=processed_root,
            manifest_rows=manifest_rows,
            canonical_classes=config.canonical_classes,
        )
        if not verification["verified"]:
            status = "verification_failed"

    summary_payload = _build_split_summary(
        status=status,
        dry_run=dry_run,
        seed=seed,
        train_ratio=train_ratio,
        test_ratio=test_ratio,
        mode=mode,
        processed_root=processed_root,
        manifest_hash=manifest_hash,
        test_manifest_hash=test_manifest_hash,
        split_stats=split_stats,
        leakage_conflicts=leakage_conflicts,
        reallocated_from_val=reallocated_from_val,
        rebalanced_from_test_to_val=rebalanced_from_test_to_val,
        balance_val_test=balance_val_test,
        excluded_missing_labels=excluded_missing_labels,
        blockers=blockers,
        verification=verification,
    )
    write_json(manifests_dir / "split_summary.json", summary_payload)

    return {
        "summary": summary_payload,
        "manifest_rows": portable_manifest,
        "leakage_conflicts": leakage_conflicts,
        "cluster_log": cluster_log,
        "verification": verification,
        "manifests_dir": manifests_dir,
        "processed_root": processed_root,
    }


def _build_split_summary(
    *,
    status: str,
    dry_run: bool,
    seed: int,
    train_ratio: float,
    test_ratio: float,
    mode: str,
    processed_root: Path,
    manifest_hash: str,
    test_manifest_hash: str,
    split_stats: dict[str, dict[str, Any]],
    leakage_conflicts: list[dict[str, Any]],
    reallocated_from_val: list[str],
    rebalanced_from_test_to_val: list[str],
    balance_val_test: bool,
    excluded_missing_labels: list[str],
    blockers: list[str],
    verification: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": status,
        "dry_run": dry_run,
        "seed": seed,
        "target_ratios": {"train_of_raw_train": train_ratio, "test_of_raw_train": test_ratio},
        "materialization_mode": mode,
        "processed_dataset_root": str(processed_root),
        "manifest_hash": manifest_hash,
        "test_set_frozen": status == "applied",
        "test_manifest_hash": test_manifest_hash,
        "splits": split_stats,
        "leakage_conflict_count": len(leakage_conflicts),
        "reallocated_from_val_count": len(reallocated_from_val),
        "balance_val_test": balance_val_test,
        "rebalanced_from_test_to_val_count": len(rebalanced_from_test_to_val),
        "excluded_missing_label_count": len(excluded_missing_labels),
        "blockers": blockers,
        "verification": verification,
    }
