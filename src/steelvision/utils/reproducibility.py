"""Determinism and timestamp utilities."""

from __future__ import annotations

import importlib.util
import random
from datetime import datetime, timezone

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed Python ``random``, NumPy, and (if installed) PyTorch deterministically."""
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}")
    random.seed(seed)
    np.random.seed(seed)

    if importlib.util.find_spec("torch") is not None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
