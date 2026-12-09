<#
Sets up ImageCleaner's virtual environment for THIS machine.

The only thing that actually needs machine-specific handling now is picking
a Python interpreter that matches the true CPU architecture:

  - On an ARM64 Windows machine (e.g. Snapdragon X Copilot+ PCs), an x64
    Python interpreter still runs - via Prism emulation - which silently
    makes every model call several times slower than native. This script
    detects the true host architecture and picks a matching Python via the
    `py` launcher.
  - That, in turn, is what makes pip resolve the right wheel variant
    (win_amd64 vs win_arm64) for torch/transformers/etc. - both ship
    prebuilt wheels for every platform this app targets, so nothing needs
    to compile from source (unlike the project's previous llama-cpp-python
    dependency, which always built from source and needed a whole separate
    ARM64 compiler toolchain to do it - see git history if curious).

This also creates a second, SEPARATE venv, .venv-mediapipe, always with a
plain x64 interpreter regardless of host architecture. That one's for
closed-eyes detection (see config.py's "Eye-blink" section): mediapipe
depends on opencv-contrib-python, which has no ARM64 Windows wheel at all
and fails to build from source (a real MSVC compiler bug, not fixable with
build flags). Running this one narrow, cheap check under x64 emulation on an
ARM64 host is a non-issue - it costs tens of milliseconds per image, nothing
like the minutes-per-image cost that made emulation unacceptable for the
main model.

Run this instead of `python -m venv .venv` + `pip install -r
requirements.txt` directly.
#>

$ErrorActionPreference = "Stop"

# PROCESSOR_ARCHITEW6432 reports the true host architecture when the current
# process is running emulated (WOW64/Prism); PROCESSOR_ARCHITECTURE reports
# it directly otherwise. Checking W6432 first is what makes this correct
# even if this very script is launched from an emulated x64 shell.
$hostArch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
Write-Output "Detected host architecture: $hostArch"

if (Test-Path .venv) {
    Write-Output ".venv already exists. Delete the .venv folder first if you want this script to switch interpreter/architecture, then re-run."
    exit 0
}

if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    Write-Error "The 'py' launcher isn't on PATH. Install Python from python.org (winget install --id Python.Python.3.13 also works and auto-selects the right architecture for this machine) and re-run."
}

if ($hostArch -eq "ARM64") {
    $tagLine = py -0p | Select-String "arm64" | Select-Object -First 1
    if (-not $tagLine) {
        Write-Error "No native ARM64 Python found. Install one with: winget install --id Python.Python.3.13 --source winget (winget auto-selects the ARM64 build on this machine). Then re-run this script."
    }
    $pyLauncherArg = (($tagLine.ToString()).Trim() -split '\s+')[0]  # e.g. -V:3.13-arm64
} else {
    $pyLauncherArg = "-3"
}
Write-Output "Using interpreter: py $pyLauncherArg"

Write-Output "Creating .venv ..."
& py $pyLauncherArg -m venv .venv

$venvPython = ".venv\Scripts\python.exe"
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r requirements.txt

if (Test-Path .venv-mediapipe) {
    Write-Output ".venv-mediapipe already exists, skipping (delete it first to recreate)."
} else {
    Write-Output "Creating .venv-mediapipe (closed-eyes detection helper, always x64) ..."
    & py -3 -m venv .venv-mediapipe
    & .venv-mediapipe\Scripts\python.exe -m pip install --upgrade pip
    & .venv-mediapipe\Scripts\python.exe -m pip install -r requirements-eyeblink.txt
}

Write-Output ""
Write-Output "Done. Run ImageCleaner with: .venv\Scripts\python.exe imagecleaner.py"
