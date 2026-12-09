"""Turns classification results into a file-move plan, applies it, and supports undo."""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from . import config
from .classifier import ClassificationResult


@dataclass
class PlannedMove:
    source: str
    destination: str
    decision: str


def build_move_plan(
    rows: Iterable[ClassificationResult],
    source_root: Path,
    excluded_paths: set[str] | None = None,
) -> list[PlannedMove]:
    """Rows with a genuine processing failure (row.error set - crash, timeout,
    exception; distinct from a merely low-confidence UNCLASSIFIED
    result, which has no .error and is still moveable), or whose path is in
    excluded_paths, are skipped."""
    excluded_paths = excluded_paths or set()
    dest_base = Path(source_root) / config.SORTED_SUBFOLDER

    plan: list[PlannedMove] = []
    used_destinations: set[Path] = set()

    for row in rows:
        if row.path in excluded_paths or row.error is not None:
            continue

        src = Path(row.path)
        dest_dir = dest_base / row.decision
        dest = dest_dir / src.name

        counter = 1
        while dest in used_destinations or dest.exists():
            dest = dest_dir / f"{src.stem}_{counter}{src.suffix}"
            counter += 1

        used_destinations.add(dest)
        plan.append(PlannedMove(source=str(src), destination=str(dest), decision=row.decision))

    return plan


def _write_journal_atomic(journal_path: Path, applied: list[dict]) -> None:
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = journal_path.with_suffix(journal_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(applied, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, journal_path)


def apply_moves(plan: list[PlannedMove], journal_path: Path) -> None:
    """Executes the moves and writes an undo journal (overwrites any prior journal
    for this source folder - only the most recent apply can be undone).

    The journal is rewritten atomically after every move (not just at the end),
    so a crash partway through a large batch still leaves an accurate,
    undo-able record of exactly which files were already moved."""
    applied: list[dict] = []
    for move in plan:
        dest = Path(move.destination)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(move.source, str(dest))
        applied.append({**asdict(move), "timestamp": time.time()})
        _write_journal_atomic(journal_path, applied)


def undo_moves(journal_path: Path) -> int:
    if not journal_path.exists():
        return 0

    with open(journal_path, "r", encoding="utf-8") as f:
        applied = json.load(f)

    restored = 0
    for entry in reversed(applied):
        dest = Path(entry["destination"])
        src = Path(entry["source"])
        if dest.exists():
            src.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dest), str(src))
            restored += 1

    journal_path.unlink(missing_ok=True)
    return restored
