"""Entry point run inside an isolated worker process for AI classification.

Runs in its own OS process (spawned via multiprocessing), so a native crash or
hang inside PyTorch can never take down the GUI process or the rest of the
batch - the supervisor in worker.py just notices the process died or the task
took too long, and replaces it.
"""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

from . import classifier, model_manager

SHUTDOWN = None

# Sentinel task id: reported once, right before this process loads the model
# into memory, so the supervisor can tell the UI it's doing something during
# the one-time (per process) load instead of looking stuck on the first task
# it was handed.
LOADING = "MODEL_LOADING"


def worker_process_main(task_queue: "mp.Queue", result_queue: "mp.Queue") -> None:
    """Each result is sent back as (task_id, result, alternative).

    alternative is normally None. When CLIP labels an image
    LOW_IMAGE_QUALITY, it's CLIP's answer for the same image with that
    category switched off - i.e. what CLIP thinks the image shows. The
    supervisor (worker.py) uses it if a face check then finds the image's
    largest face sharp. Computing it here, while the model is loaded,
    avoids having to start CLIP again later just for those images.
    """
    result_queue.put((LOADING, None, None))

    load_error: str | None = None
    clip = None
    try:
        clip = model_manager.get_clip()
    except Exception as exc:
        load_error = str(exc)

    while True:
        task = task_queue.get()
        if task is SHUTDOWN:
            return

        # rescued = the Tier 1 face rescue judged this image sharp, so CLIP
        # must not label it LOW_IMAGE_QUALITY (see classifier.analyze_image).
        task_id, path_str, rescued = task
        alternative = None

        if load_error is not None:
            result = classifier.ClassificationResult(
                filename=Path(path_str).name,
                path=path_str,
                decision="UNCLASSIFIED",
                reason=f"Model failed to load in worker process: {load_error}",
                error=load_error,
            )
        else:
            try:
                result = classifier.analyze_image(
                    clip, Path(path_str), allow_low_quality=not rescued
                )
                if result.decision == "LOW_IMAGE_QUALITY" and result.error is None:
                    alternative = classifier.analyze_image(
                        clip, Path(path_str), allow_low_quality=False
                    )
            except Exception as exc:
                result = classifier.ClassificationResult(
                    filename=Path(path_str).name,
                    path=path_str,
                    decision="UNCLASSIFIED",
                    reason=str(exc),
                    error=str(exc),
                )

        result_queue.put((task_id, result, alternative))
