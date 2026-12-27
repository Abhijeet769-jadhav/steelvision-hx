"""Tests for deterministic, leakage-aware dataset splitting."""

from __future__ import annotations

import pytest

from steelvision.data.integrity import check_split_leakage
from steelvision.data.schemas import ManifestRecord
from steelvision.data.split import assign_group_splits


def _make_records(n_parents: int = 10) -> list[ManifestRecord]:
    recs: list[ManifestRecord] = []
    for i in range(n_parents):
        parent = f"coil_{i:02d}_img.jpg"
        for tile in range(2):
            recs.append(
                ManifestRecord(
                    sample_id=f"{parent}:tile{tile}",
                    dataset_id="syn",
                    dataset_version="1",
                    source_image_id=f"{parent}_t{tile}.jpg",
                    parent_image_id=parent,
                    relative_image_path=f"{parent}_t{tile}.jpg",
                    class_ids=[1 if i % 2 == 0 else 2],
                    has_defect=True,
                )
            )
    return recs


def test_group_split_determinism_and_no_parent_leakage() -> None:
    recs_a = _make_records(12)
    recs_b = _make_records(12)

    split_a = assign_group_splits(recs_a, seed=42, dataset_id="syn", dataset_version="1")
    split_b = assign_group_splits(recs_b, seed=42, dataset_id="syn", dataset_version="1")
    assert split_a.assignments == split_b.assignments

    leakage = check_split_leakage(recs_a)
    assert leakage["parent_image_leakage"] == []
    assert any("production group_id" in w for w in split_a.warnings)


def test_official_splits_are_preserved() -> None:
    recs = [
        ManifestRecord(
            sample_id="s1",
            dataset_id="syn",
            dataset_version="1",
            source_image_id="s1.jpg",
            relative_image_path="s1.jpg",
            split="train",
            class_ids=[1],
        ),
        ManifestRecord(
            sample_id="s2",
            dataset_id="syn",
            dataset_version="1",
            source_image_id="s2.jpg",
            relative_image_path="s2.jpg",
            split="test",
            class_ids=[2],
        ),
    ]
    manifest = assign_group_splits(recs, respect_official_splits=True)
    assert manifest.strategy == "official_preserved"
    assert manifest.assignments == {"s1": "train", "s2": "test"}


def test_invalid_ratios_raise() -> None:
    with pytest.raises(ValueError):
        assign_group_splits(_make_records(3), train_ratio=0.5, val_ratio=0.5, test_ratio=0.5)
