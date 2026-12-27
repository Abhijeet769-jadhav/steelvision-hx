"""Dataset registry, acquisition, extraction, integrity, inventory, and splitting."""

from steelvision.data.extract import (
    UnsafeArchiveError,
    safe_extract,
)
from steelvision.data.registry import (
    DatasetRegistry,
    DatasetSpec,
)
from steelvision.data.schemas import (
    MANIFEST_SCHEMA_VERSION,
    BoundingBox,
    ManifestRecord,
)

__all__ = [
    "BoundingBox",
    "DatasetRegistry",
    "DatasetSpec",
    "MANIFEST_SCHEMA_VERSION",
    "ManifestRecord",
    "UnsafeArchiveError",
    "safe_extract",
]
