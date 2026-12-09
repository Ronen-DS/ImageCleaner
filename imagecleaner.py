"""Launch ImageCleaner. Run directly with `python imagecleaner.py`; this is also
the PyInstaller entry point (see build/imagecleaner.spec)."""

import multiprocessing

from app.main import run

if __name__ == "__main__":
    # Required on Windows (and for PyInstaller-frozen executables everywhere)
    # before any multiprocessing.Process is created, otherwise a frozen build
    # re-launches the whole app recursively instead of spawning a worker.
    multiprocessing.freeze_support()
    run()
