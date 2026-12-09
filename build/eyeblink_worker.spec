# PyInstaller spec for the closed-eyes detection sidecar (x64 only - mediapipe
# has no ARM64 Windows wheel, see config.py's "Eye-blink" section).
#
# Build with the x64 .venv-mediapipe interpreter (has mediapipe/opencv, not
# the main app's torch/transformers):
#   .venv-mediapipe\Scripts\python.exe -m PyInstaller build\eyeblink_worker.spec
# Paths below use SPECPATH (this file's own directory, injected by PyInstaller)
# rather than relative-to-cwd paths, so this builds correctly regardless of
# what directory it's invoked from.
#
# Output: dist/eyeblink_worker/eyeblink_worker.exe - invoked directly by the
# frozen main app (see eye_blink.py's frozen-mode branch) in place of
# `EYE_BLINK_PYTHON -m app.eye_blink_worker`.

import os

from PyInstaller.utils.hooks import collect_all

block_cipher = None
PROJECT_ROOT = os.path.dirname(SPECPATH)  # noqa: F821 - SPECPATH is injected by PyInstaller

datas = [
    # Seeds config.BUNDLED_MODELS_DIR ("<bundle root>/bundled_models") so
    # _ensure_model() finds face_landmarker.task already present instead of
    # downloading it on first launch - see app/config.py's seed_bundled_models
    # docstring for why PROJECT_ROOT (and so BUNDLED_MODELS_DIR) resolves to
    # the bundle root once frozen.
    (
        os.path.join(SPECPATH, "bundled_models", "face_landmarker.task"),  # noqa: F821
        "bundled_models",
    ),
]
binaries = []
hiddenimports = []

for pkg in ("mediapipe", "cv2"):
    pkg_datas, pkg_binaries, pkg_hiddenimports = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hiddenimports

a = Analysis(
    [os.path.join(PROJECT_ROOT, "app", "eye_blink_worker.py")],
    pathex=[PROJECT_ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="eyeblink_worker",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="eyeblink_worker",
)
