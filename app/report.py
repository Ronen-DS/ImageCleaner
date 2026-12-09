"""In-memory results table, CSV/JSON export, and incremental JSONL resume cache."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from . import head
from .classifier import ClassificationResult

_FIELDS = ["filename", "path", "decision", "image_type", "reason", "error"]


def summarize(rows: Iterable[ClassificationResult]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.decision] = counts.get(row.decision, 0) + 1
    return counts


def _atomic_write(path: Path, write_fn) -> None:
    """Writes via a temp file + os.replace so a crash mid-write can never
    leave a half-written/corrupted file at `path`."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        write_fn(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def export_csv(rows: Iterable[ClassificationResult], path: Path) -> None:
    rows = list(rows)

    def _write(f):
        writer = csv.DictWriter(f, fieldnames=_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: getattr(row, k) for k in _FIELDS})

    _atomic_write(path, _write)


# head_score: the classifier head's delete estimate (head.py); head_rejected:
# 1 if the head kept an image the app would otherwise show (only while
# config.USE_HEAD is on).
_MARGIN_FIELDS = ["filename", "path", "decision", "margin_top2", "margin_show", "head_score", "head_rejected"]


def export_margins_csv(rows: Iterable[ClassificationResult], path: Path) -> None:
    """Hidden diagnostics CSV (developer-only, never offered in the UI):
    EVERY scanned image - including categories the user chose not to see -
    with CLIP's margin_top2 / margin_show (see classifier._margins) and the
    classifier head's head_score. Margins and head_score are left blank for
    images CLIP never scored (Tier 1 duplicate/blur/exposure decisions,
    processing errors)."""
    rows = sorted(rows, key=lambda r: r.path.lower())

    def _fmt(value: float | None) -> str:
        return "" if value is None else f"{value:.4f}"

    def _write(f):
        writer = csv.DictWriter(f, fieldnames=_MARGIN_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "filename": row.filename,
                    "path": row.path,
                    "decision": row.decision,
                    "margin_top2": _fmt(row.margin_top2),
                    "margin_show": _fmt(row.margin_show),
                    "head_score": _fmt(row.head_score),
                    "head_rejected": int(head.rejects(row.decision, row.head_score)),
                }
            )

    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, _write)


def export_json(rows: Iterable[ClassificationResult], path: Path) -> None:
    rows = list(rows)
    _atomic_write(path, lambda f: json.dump([asdict(r) for r in rows], f, indent=2))


def append_jsonl(row: ClassificationResult, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(row)) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_jsonl(path: Path) -> list[ClassificationResult]:
    """Tolerates a truncated last line (e.g. process was killed mid-write) by
    skipping it rather than raising and losing every prior row."""
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(ClassificationResult(**json.loads(line)))
            except json.JSONDecodeError:
                continue
    return rows
