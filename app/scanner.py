"""Finds candidate image files in a folder."""

from __future__ import annotations

from pathlib import Path

from . import config


def scan_folder(root: Path, recursive: bool = False) -> list[Path]:
    root = Path(root)
    pattern = "**/*" if recursive else "*"
    files = [
        p
        for p in root.glob(pattern)
        if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS
    ]
    return sorted(files)
