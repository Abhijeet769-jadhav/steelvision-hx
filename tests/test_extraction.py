"""Tests for safe ZIP/TAR archive extraction and traversal prevention."""

from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from steelvision.data.extract import MARKER_FILENAME, UnsafeArchiveError, safe_extract


def test_safe_zip_extract_is_idempotent(tmp_path: Path) -> None:
    archive = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("nested/hello.txt", "steelvision")

    dest = tmp_path / "extracted"
    first = safe_extract(archive, dest)
    assert first.extracted_files == 1
    assert first.skipped_already_extracted is False
    assert (dest / "nested" / "hello.txt").read_text(encoding="utf-8") == "steelvision"
    assert (dest / MARKER_FILENAME).is_file()
    assert archive.is_file()  # Original archive preserved

    second = safe_extract(archive, dest)
    assert second.skipped_already_extracted is True


def test_zip_traversal_is_blocked(tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.txt", "nope")

    with pytest.raises(UnsafeArchiveError):
        safe_extract(archive, tmp_path / "out")


def test_zip_absolute_path_is_blocked(tmp_path: Path) -> None:
    archive = tmp_path / "abs.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("/etc/passwd", "nope")

    with pytest.raises(UnsafeArchiveError):
        safe_extract(archive, tmp_path / "out")


def test_tar_symlink_is_blocked(tmp_path: Path) -> None:
    archive = tmp_path / "symlink.tar"
    with tarfile.open(archive, "w") as tf:
        info = tarfile.TarInfo(name="bad_link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/tmp/outside"
        tf.addfile(info)

    with pytest.raises(UnsafeArchiveError):
        safe_extract(archive, tmp_path / "out")


def test_safe_tar_gz_extract(tmp_path: Path) -> None:
    archive = tmp_path / "ok.tar.gz"
    payload = b"ok-data"
    with tarfile.open(archive, "w:gz") as tf:
        info = tarfile.TarInfo(name="dir/file.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))

    dest = tmp_path / "tar_out"
    res = safe_extract(archive, dest)
    assert res.extracted_files == 1
    assert (dest / "dir" / "file.txt").read_bytes() == payload
