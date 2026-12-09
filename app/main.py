"""ImageCleaner entry point."""

from __future__ import annotations

import os

from . import config
from .ui.main_window import MainWindow


def _selftest() -> None:
    """Runs one real classification (no GUI) and writes the result to a file
    next to the exe - since a frozen build runs windowed (console=False),
    this is the only way to see whether torch/transformers/CLIP actually
    work once bundled, without needing full GUI automation. Triggered by
    setting IMAGECLEANER_SELFTEST=1 before launching; not used in normal
    operation."""
    from . import eye_blink, model_manager
    from .classifier import analyze_image

    out_path = config.PROJECT_ROOT / "selftest_result.txt"
    try:
        config.seed_bundled_models()
        clip = model_manager.get_clip()

        # Test image: the logo if it's there (it's optional), otherwise a
        # plain generated gradient saved to a temp file - any image works,
        # the point is only that the whole model pipeline runs.
        test_image = config.LOGO_PATH
        if not test_image.exists():
            import tempfile
            from pathlib import Path

            from PIL import Image

            test_image = Path(tempfile.gettempdir()) / "imagecleaner_selftest.png"
            gradient = Image.linear_gradient("L").convert("RGB").resize((512, 512))
            gradient.save(test_image)

        result = analyze_image(clip, test_image)

        blink_results = list(eye_blink.iter_blink_results([test_image]))
        lines = [
            "OK",
            f"decision={result.decision}",
            f"reason={result.reason}",
            f"eye_blink_sidecar_exe_found={config.EYE_BLINK_SIDECAR_EXE.exists()}",
            f"eye_blink_sidecar_exe_path={config.EYE_BLINK_SIDECAR_EXE}",
            # None here just means "no face in this particular test image"
            # (logo or gradient) OR the subprocess failed - the exe_found line above
            # is what actually confirms the sidecar was even reachable.
            f"eye_blink_result={blink_results[0]!r}",
        ]
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except Exception as exc:
        import traceback

        out_path.write_text(f"FAILED\n{traceback.format_exc()}", encoding="utf-8")
        raise


def run() -> None:
    if os.environ.get("IMAGECLEANER_SELFTEST") == "1":
        _selftest()
        return
    config.seed_bundled_models()
    app = MainWindow()
    app.mainloop()


if __name__ == "__main__":
    run()
