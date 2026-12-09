<#
Rebuilds the ImageCleaner standalone .exe(s) after source code changes.

This is the FAST path - it assumes the one-time setup (venvs with
torch/transformers/mediapipe installed, build/bundled_models/ populated) is
already done. If you haven't built before, or a dependency version changed,
run setup_env.ps1 (main + mediapipe venvs) and set up .venv-x64-full (full
x64 stack: pip install -r requirements.txt -r requirements-eyeblink.txt
pyinstaller) yourself first.

Usage:
    .\build_exe.ps1              # rebuild whichever of arm64/x64 already has a build env set up
    .\build_exe.ps1 -Arch arm64  # rebuild just the ARM64 build
    .\build_exe.ps1 -Arch x64    # rebuild just the x64 build

Output:
    dist\imagecleaner\imagecleaner.exe       (ARM64 build)
    dist-x64\imagecleaner\imagecleaner.exe   (x64 build)
    dist\eyeblink_worker\                    (shared sidecar, used by both builds above)
#>

param(
    [ValidateSet("arm64", "x64", "both")]
    [string]$Arch = "both"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Build-Sidecar {
    if (-not (Test-Path ".venv-mediapipe\Scripts\python.exe")) {
        Write-Error ".venv-mediapipe not found - run setup_env.ps1 first."
    }
    Write-Output "Building eye-blink sidecar exe (x64, shared by both builds) ..."
    & ".venv-mediapipe\Scripts\python.exe" -m PyInstaller "build\eyeblink_worker.spec" --distpath dist --workpath build\work --noconfirm
}

function Build-Main([string]$VenvPython, [string]$DistPath, [string]$WorkPath) {
    if (-not (Test-Path $VenvPython)) {
        Write-Error "$VenvPython not found."
    }
    Write-Output "Building main app exe with $VenvPython -> $DistPath ..."
    & $VenvPython -m PyInstaller "build\imagecleaner.spec" --distpath $DistPath --workpath $WorkPath --noconfirm
}

# The sidecar only needs rebuilding if eye_blink_worker.py itself changed -
# but it's fast (~1-2 min), so just always rebuild it for simplicity/safety.
# Both main builds below reference this same dist\eyeblink_worker output.
Build-Sidecar

if ($Arch -eq "arm64" -or $Arch -eq "both") {
    if (Test-Path ".venv\Scripts\python.exe") {
        Build-Main ".venv\Scripts\python.exe" "dist" "build\work"
    } else {
        Write-Output "Skipping ARM64 build - .venv not found."
    }
}

if ($Arch -eq "x64" -or $Arch -eq "both") {
    if (Test-Path ".venv-x64-full\Scripts\python.exe") {
        Build-Main ".venv-x64-full\Scripts\python.exe" "dist-x64" "build\work-x64"
    } else {
        Write-Output "Skipping x64 build - .venv-x64-full not found."
    }
}

Write-Output ""
Write-Output "Done."
Write-Output "  ARM64: dist\imagecleaner\imagecleaner.exe"
Write-Output "  x64:   dist-x64\imagecleaner\imagecleaner.exe"
