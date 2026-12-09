# PyInstaller spec for the main ImageCleaner app.
# Build with the .venv interpreter matching the TARGET architecture (native
# ARM64 .venv for an ARM64 build; a separate full x64 env for an x64 build -
# see setup_env.ps1 and build_exe.ps1):
#   <venv>\Scripts\python.exe -m PyInstaller build\imagecleaner.spec
# Paths below use SPECPATH (this file's own directory, injected by
# PyInstaller) rather than relative-to-cwd paths, so this builds correctly
# regardless of what directory it's invoked from.
#
# Bundles (see app/config.py's PROJECT_ROOT/BUNDLED_MODELS_DIR docstrings for
# why these land where the frozen app expects them):
#   - the already-downloaded CLIP model cache (build/bundled_models/) so the
#     app works fully offline from first launch - config.seed_bundled_models()
#     copies it into the real cache location on startup.
#   - the eye-blink sidecar exe (dist/eyeblink_worker/, built separately from
#     build/eyeblink_worker.spec under an x64 interpreter) - a separate x64
#     process even in an ARM64 build, since mediapipe has no ARM64 wheel.
#   - logo_image.jpg (config.LOGO_PATH), only if present - it is optional
#     and not part of the repository; without it the preview pane shows text.
#
# Output: dist/imagecleaner/imagecleaner.exe

import os

from PyInstaller.utils.hooks import collect_all

block_cipher = None
PROJECT_ROOT = os.path.dirname(SPECPATH)  # noqa: F821 - SPECPATH is injected by PyInstaller

eyeblink_sidecar_dist = os.path.join(PROJECT_ROOT, "dist", "eyeblink_worker")
if not os.path.isdir(eyeblink_sidecar_dist):
    raise SystemExit(
        "dist/eyeblink_worker not found - build build/eyeblink_worker.spec "
        "first (under the x64 .venv-mediapipe interpreter)."
    )

bundled_models_dir = os.path.join(PROJECT_ROOT, "build", "bundled_models")

datas = [
    (bundled_models_dir, "bundled_models"),
    (eyeblink_sidecar_dist, "eyeblink_worker"),
]
logo_path = os.path.join(PROJECT_ROOT, "logo_image.jpg")
if os.path.isfile(logo_path):
    datas.append((logo_path, "."))
binaries = []
hiddenimports = []

# torch and transformers both do a lot of dynamic/lazy importing that static
# analysis can't see, and ship non-Python data files (torch's C++ backends,
# transformers' config/tokenizer JSON schemas) - collect_all pulls in
# everything each package's own PyInstaller hook knows to bundle.
for pkg in ("torch", "transformers", "huggingface_hub", "tokenizers", "safetensors"):
    pkg_datas, pkg_binaries, pkg_hiddenimports = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hiddenimports

a = Analysis(
    [os.path.join(PROJECT_ROOT, "imagecleaner.py")],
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
    name="imagecleaner",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="imagecleaner",
)
