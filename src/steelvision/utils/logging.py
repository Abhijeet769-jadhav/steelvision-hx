"""Logging configuration helpers."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging(
    level: str | None = None,
    log_format: str = DEFAULT_LOG_FORMAT,
    log_file: Path | None = None,
) -> logging.Logger:
    """Configure root logging once with optional file output.

    Respects the ``STEELVISION_LOG_LEVEL`` environment variable when ``level`` is omitted.
    """
    resolved_level_name = (level or os.environ.get("STEELVISION_LOG_LEVEL") or "INFO").upper()
    resolved_level = getattr(logging, resolved_level_name, None)
    if not isinstance(resolved_level, int):
        raise ValueError(
            f"Invalid log level '{resolved_level_name}'. Expected DEBUG, INFO, WARNING, or ERROR."
        )

    root = logging.getLogger("steelvision")
    root.setLevel(resolved_level)

    formatter = logging.Formatter(log_format)
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        stream_handler.setLevel(resolved_level)
        root.addHandler(stream_handler)
    else:
        for handler in root.handlers:
            handler.setLevel(resolved_level)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        resolved_target = log_file.resolve()
        has_file_handler = any(
            isinstance(h, logging.FileHandler) and Path(h.baseFilename).resolve() == resolved_target
            for h in root.handlers
        )
        if not has_file_handler:
            file_handler = logging.FileHandler(resolved_target, encoding="utf-8")
            file_handler.setFormatter(formatter)
            file_handler.setLevel(resolved_level)
            root.addHandler(file_handler)

    return root


def get_logger(name: str) -> logging.Logger:
    """Return a namespaced logger under ``steelvision``."""
    if name.startswith("steelvision"):
        return logging.getLogger(name)
    return logging.getLogger(f"steelvision.{name}")
