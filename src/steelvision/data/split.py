"""Deterministic, leakage-aware dataset splitting utilities."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from steelvision.data.integrity import check_split_leakage
from steelvision.data.schemas import ManifestRecord
from steelvision.utils.reproducibility import utc_now_iso


@dataclass
class SplitManifest:
    """Reproducible split assignment metadata and leakage warnings."""

    dataset_id: str
    dataset_version: str
    strategy: str
    seed: int
    grouping_field: str | None
    ratios: dict[str, float]
    created_at: str
    sample_counts: dict[str, int]
    class_distributions: dict[str, dict[str, int]]
    assignments: dict[str, str]  # sample_id -> split
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out


def _validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    total = train_ratio + val_ratio + test_ratio
    if any(r < 0 for r in (train_ratio, val_ratio, test_ratio)):
        raise ValueError("Split ratios must be non-negative.")
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}.")


class _UnionFind:
    """Lightweight disjoint-set structure to merge records sharing any leakage key."""

    def __init__(self, items: list[str]) -> None:
        self._parent = {k: k for k in items}

    def find(self, item: str) -> str:
        while self._parent[item] != item:
            self._parent[item] = self._parent[self._parent[item]]
            item = self._parent[item]
        return item

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self._parent[rb] = ra
            else:
                self._parent[ra] = rb


def assign_group_splits(
    records: list[ManifestRecord],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    respect_official_splits: bool = True,
    dataset_id: str = "unknown",
    dataset_version: str = "unknown",
) -> SplitManifest:
    """Assign records to train/val/test deterministically without splitting source groups.

    Leakage-prevention grouping priority (transitively merged via union-find):
    1. ``group_id`` (e.g., coil/batch/session)
    2. ``parent_image_id`` (keeps augmented/tiled derivatives together)
    3. ``source_image_id``
    4. ``sha256`` checksum (prevents exact duplicate images from crossing splits)
    """
    _validate_ratios(train_ratio, val_ratio, test_ratio)
    warnings: list[str] = []

    if respect_official_splits and any((r.official_split or r.split) is not None for r in records):
        if all((r.official_split or r.split) is not None for r in records):
            assignments: dict[str, str] = {}
            for rec in records:
                chosen = str(rec.official_split or rec.split)
                rec.split = chosen
                rec.assigned_split = chosen
                assignments[rec.sample_id] = chosen
            leakage = check_split_leakage(records)
            for key, items in leakage.items():
                if items:
                    warnings.append(f"Official split contains {key}: {len(items)} shared keys.")
            counts = Counter(assignments.values())
            class_dists: dict[str, Counter[str]] = defaultdict(Counter)
            for rec in records:
                for cid in rec.class_ids:
                    class_dists[str(rec.assigned_split)][str(cid)] += 1
            return SplitManifest(
                dataset_id=dataset_id,
                dataset_version=dataset_version,
                strategy="official_preserved",
                seed=seed,
                grouping_field=None,
                ratios={"train": train_ratio, "val": val_ratio, "test": test_ratio},
                created_at=utc_now_iso(),
                sample_counts=dict(sorted(counts.items())),
                class_distributions={
                    k: dict(sorted(v.items())) for k, v in sorted(class_dists.items())
                },
                assignments=assignments,
                warnings=warnings,
            )
        warnings.append(
            "Partial official split labels found; assigning all records via group-aware split."
        )

    has_group_id = any(r.group_id for r in records)
    has_parent_id = any(r.parent_image_id for r in records)
    has_sha256 = any(r.sha256 for r in records)

    if has_group_id:
        grouping_field = "group_id"
    elif has_parent_id:
        grouping_field = "parent_image_id"
        warnings.append(
            "No production group_id (coil/batch/session) metadata available. Grouping by "
            "parent_image_id prevents derivative leakage but does NOT guarantee production-domain "
            "independence."
        )
    else:
        grouping_field = "source_image_id"
        warnings.append(
            "No group_id or parent_image_id metadata available. Image-level grouping cannot "
            "guarantee coil/batch/camera independence."
        )
    if has_sha256:
        grouping_field = f"{grouping_field}+sha256"

    uf = _UnionFind([rec.sample_id for rec in records])
    key_owner: dict[str, str] = {}
    for rec in records:
        keys: list[str] = []
        if rec.group_id:
            keys.append(f"group:{rec.group_id}")
        if rec.parent_image_id:
            keys.append(f"parent:{rec.parent_image_id}")
        keys.append(f"source:{rec.source_image_id}")
        if rec.sha256:
            keys.append(f"sha256:{rec.sha256}")
        for key in keys:
            if key in key_owner:
                uf.union(rec.sample_id, key_owner[key])
            else:
                key_owner[key] = rec.sample_id

    groups: dict[str, list[ManifestRecord]] = defaultdict(list)
    for rec in records:
        groups[uf.find(rec.sample_id)].append(rec)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n_groups = len(group_keys)
    if n_groups == 0:
        n_train = n_val = 0
        warnings.append("No records provided to split.")
    elif n_groups == 1:
        n_train, n_val = 1, 0
        warnings.append("Only 1 group available; assigning all samples to 'train'.")
    elif n_groups == 2:
        n_train = 1
        n_val = 1 if val_ratio > 0 else 0
        warnings.append("Only 2 groups available; cannot populate all three train/val/test splits.")
    else:
        n_train = int(round(n_groups * train_ratio))
        n_val = int(round(n_groups * val_ratio))
        n_train = max(1, min(n_train, n_groups - 2))
        n_val = max(1, min(n_val, n_groups - n_train - 1))

    assignments = {}
    class_dists = defaultdict(Counter)
    sample_counts: Counter[str] = Counter()

    for idx, gkey in enumerate(group_keys):
        if idx < n_train:
            split_name = "train"
        elif idx < n_train + n_val:
            split_name = "val"
        else:
            split_name = "test"
        for rec in groups[gkey]:
            assignments[rec.sample_id] = split_name
            rec.split = split_name
            rec.assigned_split = split_name
            sample_counts[split_name] += 1
            for cid in rec.class_ids:
                class_dists[split_name][str(cid)] += 1

    leakage = check_split_leakage(records)
    for key, items in leakage.items():
        if items:
            warnings.append(f"Detected {key}: {len(items)} shared keys across splits.")

    return SplitManifest(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        strategy="group_aware_random",
        seed=seed,
        grouping_field=grouping_field,
        ratios={"train": train_ratio, "val": val_ratio, "test": test_ratio},
        created_at=utc_now_iso(),
        sample_counts=dict(sorted(sample_counts.items())),
        class_distributions={k: dict(sorted(v.items())) for k, v in sorted(class_dists.items())},
        assignments=assignments,
        warnings=warnings,
    )
