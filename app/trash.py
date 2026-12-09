"""Sends files to the Windows Recycle Bin rather than permanently deleting
them - unlike sorter.py's moves (undoable via sorter.undo_moves), a delete
from ImageCleaner has no custom undo of its own, so it relies on Windows'
own Recycle Bin as the safety net instead.

Windows-only (ctypes.windll), matching the rest of this app.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path

_FO_DELETE = 3
_FOF_ALLOWUNDO = 0x0040  # send to Recycle Bin instead of permanent delete
_FOF_NOCONFIRMATION = 0x0010  # ImageCleaner already asks before calling this
_FOF_SILENT = 0x0004  # no OS progress dialog


class _SHFILEOPSTRUCTW(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("wFunc", wintypes.UINT),
        ("pFrom", wintypes.LPCWSTR),
        ("pTo", wintypes.LPCWSTR),
        ("fFlags", ctypes.c_uint16),
        ("fAnyOperationsAborted", wintypes.BOOL),
        ("hNameMappings", ctypes.c_void_p),
        ("lpszProgressTitle", wintypes.LPCWSTR),
    ]


def send_to_recycle_bin(paths: list[str]) -> bool:
    """Returns True if the operation completed without being aborted.
    Individual missing/locked files are skipped by Windows rather than
    failing the whole batch - callers that need to know exactly which
    files survived should re-check Path.exists() afterward."""
    if not paths:
        return True

    # pFrom must be a list of paths separated by, and ending with, a null
    # character (a "double-null-terminated" string) - this is a Windows API
    # quirk of SHFileOperationW, not a Python string formatting choice.
    joined = "\0".join(str(Path(p).resolve()) for p in paths) + "\0\0"

    op = _SHFILEOPSTRUCTW()
    op.hwnd = None
    op.wFunc = _FO_DELETE
    op.pFrom = joined
    op.pTo = None
    op.fFlags = _FOF_ALLOWUNDO | _FOF_NOCONFIRMATION | _FOF_SILENT
    result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    return result == 0 and not op.fAnyOperationsAborted
