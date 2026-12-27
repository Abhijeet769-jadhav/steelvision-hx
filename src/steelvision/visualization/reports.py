"""Shared non-interactive Matplotlib backend helpers for SteelVision-HX figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def require_matplotlib() -> Any:
    """Import ``matplotlib.pyplot`` using the non-interactive ``Agg`` backend."""
    try:
        import matplotlib

        matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Visualization requires matplotlib. Install optional extras with: "
            "python -m pip install -e '.[visualization]'"
        ) from exc
    return plt


def save_figure(fig: Any, output_path: str | Path, *, dpi: int = 150) -> Path:
    """Save a Matplotlib figure cleanly without requiring an interactive display."""
    plt = require_matplotlib()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out
