"""Client side of the closed-eyes check: invokes eye_blink_worker.py as
a subprocess in its dedicated x64 venv (see config.py's "Eye-blink" section
for why that's a separate venv from the main app), starting it ONCE for the
whole batch of candidate paths rather than once per image - MediaPipe's own
per-image cost is tens of milliseconds, but importing it and loading its
model take about a second, so starting it once is what keeps that overhead
one-time-per-run instead of one-time-per-image.

Runs AFTER CLIP, and only on images CLIP labelled PEOPLE (see
worker.ClassificationWorker._run_eye_stage) - running it earlier, on every
image, made the face detector fire on painted/drawn faces too.

Results stream back one at a time as the worker finishes each image (it
flushes a JSON line immediately after each), rather than waiting for the
whole batch to finish before returning anything - so the caller can report
progress per image instead of looking frozen until the very end.

Fails soft: if the helper venv doesn't exist, the subprocess errors out, or
any single image takes longer than config.EYE_BLINK_PER_IMAGE_TIMEOUT_SECONDS
(the subprocess is killed and the rest of the batch gives up too, rather
than risking an indefinite hang), this yields None for the affected paths -
the caller treats that the same as "no face detected", so those images
simply stay PEOPLE rather than failing the whole run.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
from pathlib import Path
from typing import Callable, Iterator, Optional

from . import config


class FaceCache:
    """Face-detection results for one scan, shared by the two checks that
    need faces: the blur rescue (prefilter.py, Stage 1) and the closed-eyes
    check (worker.py, after CLIP, PEOPLE only).

    - Lazy: detect_batch() only starts the helper process if at least one of
      the paths it's given hasn't been detected yet - no candidates, no
      helper.
    - Batched: each detect_batch() call is ONE helper run for the whole
      list (same efficiency as before), not one round-trip per image.
    - Cached: an image is never detected twice - e.g. a blur-rescued image
      that CLIP then labels PEOPLE reuses its Stage 1 faces for the
      closed-eyes check.

    The helper always returns ALL faces it finds (up to
    config.EYE_BLINK_MAX_FACES); each check picks what it needs from that
    list (closed-eyes looks at all of them, the blur rescue at the largest).
    """

    def __init__(self):
        # path string -> helper result dict, or None if detection failed
        self._results: dict[str, Optional[dict]] = {}

    def detect_batch(
        self,
        paths: list[Path],
        progress_cb: Optional[Callable[[int, int], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Detects faces for every path not already cached, in one batch.
        Calls progress_cb(i, n) after each image; stops early (leaving the
        rest undetected) if should_cancel() returns True."""
        todo = [p for p in paths if str(p) not in self._results]
        if not todo:
            return
        results = iter_blink_results(todo)
        try:
            for i, (path, info) in enumerate(zip(todo, results), start=1):
                self._results[str(path)] = info
                if progress_cb:
                    progress_cb(i, len(todo))
                if should_cancel and should_cancel():
                    return
        finally:
            # Shuts the helper down cleanly even if we stopped early.
            results.close()

    def get(self, path: Path | str) -> Optional[dict]:
        """The cached result for this path (None if never detected or if
        detection failed - both are treated as "no faces")."""
        return self._results.get(str(path))


def closed_eyes_face(eye_info: Optional[dict]) -> Optional[dict]:
    """Returns the first face (of possibly several - see eye_blink_worker.py)
    that qualifies as closed-eyes, or None if no face does. A steep head
    tilt (up or down) makes even the semantic blink score unreliable - e.g.
    looking down at something can score as if the eyes were closed - so a
    face's pitch must also be within tolerance before its blink score is
    trusted at all.

    Closed eyes on a strongly smiling face (smile_score at/above
    config.EYE_BLINK_EXPRESSION_SMILE_THRESHOLD) don't count either: that's
    someone laughing with their eyes squeezed shut on purpose, not an
    accidental blink. If the helper didn't report a smile score (an older
    frozen eyeblink_worker.exe built before it existed), this extra check is
    simply skipped.

    Reads the landmarker's "faces" only. Doesn't look at "face_detected",
    which comes from the separate face detector (see eye_blink_worker.py):
    the two models occasionally disagree, and a blink score is only
    available where the landmarker found the face anyway."""
    if not eye_info:
        return None
    for face in eye_info.get("faces", []):
        blink_score = face.get("blink_score")
        head_pitch = face.get("head_pitch_deg")
        if blink_score is None or head_pitch is None:
            continue
        pitch_ok = abs(head_pitch) <= config.EYE_BLINK_MAX_HEAD_PITCH_DEGREES
        if not pitch_ok or blink_score < config.EYE_BLINK_SCORE_THRESHOLD:
            continue
        smile_score = face.get("smile_score")
        if smile_score is not None and smile_score >= config.EYE_BLINK_EXPRESSION_SMILE_THRESHOLD:
            continue  # eyes shut while smiling/laughing - an expression, not a blink
        return face
    return None


def iter_blink_results(paths: list[Path]) -> Iterator[Optional[dict]]:
    """Yields one {"face_detected": bool, "blink_score": float|None} (or
    None) per path in `paths`, in the same order, as soon as each becomes
    available. Always yields exactly len(paths) items, one per input path.
    """
    if not paths:
        return

    if config.EYE_BLINK_SIDECAR_EXE.exists():
        # Frozen build (see build/eyeblink_worker.spec) - a standalone exe,
        # not a python.exe to invoke with -m.
        command = [str(config.EYE_BLINK_SIDECAR_EXE)]
    elif config.EYE_BLINK_PYTHON.exists():
        command = [str(config.EYE_BLINK_PYTHON), "-m", "app.eye_blink_worker"]
    else:
        for _ in paths:
            yield None
        return

    try:
        proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            bufsize=1,
            cwd=str(config.PROJECT_ROOT),
            # Without this, the child's own stdin/stdout default to the
            # system codepage (often not UTF-8) on Windows, independent of
            # this process's own `encoding="utf-8"` on the pipe ends -
            # non-ASCII filenames (e.g. Hebrew, accented characters) could
            # otherwise round-trip incorrectly or raise on one side only.
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except Exception:
        for _ in paths:
            yield None
        return

    def _feed() -> None:
        for p in paths:
            try:
                proc.stdin.write(str(p) + "\n")
                proc.stdin.flush()
            except Exception:
                # A single bad path (e.g. an encoding edge case) must not
                # abort every path after it - skip just this one. If the
                # pipe itself is broken (child died), every following write
                # will also fail and skip, which is harmless.
                continue
        try:
            proc.stdin.close()
        except Exception:
            pass

    writer = threading.Thread(target=_feed, daemon=True)
    writer.start()

    # Reading happens on its own thread too, so the main generator can apply
    # a per-item timeout via a blocking queue.get() - plain readline() has no
    # way to time out, which is exactly what let one stuck image hang the
    # entire run before this fix.
    line_queue: "queue.Queue[Optional[str]]" = queue.Queue()

    def _read() -> None:
        try:
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                line_queue.put(line)
        except Exception:
            pass
        finally:
            line_queue.put(None)  # sentinel: no more lines will arrive

    reader = threading.Thread(target=_read, daemon=True)
    reader.start()

    gave_up = False
    try:
        for _ in paths:
            if gave_up:
                yield None
                continue

            try:
                line = line_queue.get(timeout=config.EYE_BLINK_PER_IMAGE_TIMEOUT_SECONDS)
            except queue.Empty:
                gave_up = True
                try:
                    proc.kill()
                except Exception:
                    pass
                yield None
                continue

            if line is None:
                gave_up = True
                yield None
                continue

            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                yield None
                continue
            yield None if "error" in entry else entry
    finally:
        writer.join(timeout=5)
        reader.join(timeout=5)
        try:
            proc.stdout.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
