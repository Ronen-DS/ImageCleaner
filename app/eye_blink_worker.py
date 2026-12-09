"""Standalone helper: computes an eye-blink score per image using MediaPipe's
FaceLandmarker, to flag closed-eyes images (only ones CLIP already labelled
PEOPLE - see worker.py) without relying on the
CLIP CLOSED_EYES prompt (unreliable per testing - see classifier.py /
config.py's CLOSED_EYES notes).

Uses the model's own "eyeBlinkLeft"/"eyeBlinkRight" blendshape output (a
semantic 0-1 "is this eye blinking" estimate) rather than the geometric Eye
Aspect Ratio (eyelid height / eye width from landmark positions) used
previously: EAR is fooled by head pose - tilting the head down makes the
eyelid look shorter in the 2D image even when the eye is genuinely open, so
a "looking down" image can score as if the eyes were closed. The blendshape
score is trained to estimate the expression itself, so it's LESS sensitive
to that, but testing showed it's still not immune: a real "looking down,
eyes open" image scored 0.60 (level-head references: 0.72 closed, 0.13
open) - enough to still misfire under a naive threshold. So this also
outputs the head's pitch angle (from output_facial_transformation_matrixes),
and the caller (eye_blink.closed_eyes_face) uses it to distrust the blink score entirely
past a certain tilt rather than trying to numerically correct for it with
only one calibration example to go on. Measured: level-head images sit near
0 degrees (-1.8, -5.9), the looking-down image was -44.2 - a large, clean
gap.

Runs under config.EYE_BLINK_PYTHON (a dedicated, plain x64 venv - NOT the
main app's native-ARM64 venv): mediapipe's opencv-contrib-python dependency
has no ARM64 Windows wheel and fails to build from source (a real MSVC
compiler bug, not fixable here). See config.py's "Eye-blink" section for why
running this one narrow, cheap check under x64 emulation is an acceptable
tradeoff even on an ARM64 host.

Evaluates up to config.EYE_BLINK_MAX_FACES faces per image, not just one:
face *selection* happens before any eye-state analysis (ranked by the
detector's confidence, unrelated to whether eyes are open or shut), so with
num_faces=1 a group/couple image only ever checked one arbitrary person.
Reports a list with one entry per detected face; the caller (eye_blink.closed_eyes_face)
flags the whole image as closed-eyes if ANY face qualifies.

TWO MediaPipe models run on each image, for two different jobs:
- Face Detector (BlazeFace full-range) -> "detections": face PRESENCE,
  position and size. Used for "is there a face" and by the largest-face
  sharpness check (prefilter.largest_face_sharpness). Finds far more faces
  than FaceLandmarker, which is built for close-ups (see config.py's
  FACE_DETECTOR_MODEL_URL for the measurement).
- FaceLandmarker -> "faces": per-face blink score, head pitch and expression
  scores, for the closed-eyes check only (eye_blink.closed_eyes_face).

Protocol: invoked as `python -m app.eye_blink_worker` with cwd set to the
project root. Reads absolute image paths from stdin, one per line, until
EOF. Writes one JSON object per line to stdout, in the same order:
    {"path": "...", "face_detected": true,
     "detections": [{"box": [l, t, r, b], "score": 0.93}, ...],
     "faces": [{"blink_score": 0.74, "head_pitch_deg": -1.8, "box": [l, t, r, b],
        "smile_score": 0.1, "cheek_squint_score": 0.1, "eye_squint_score": 0.2, "jaw_open_score": 0.0}, ...]}
    {"path": "...", "error": "..."}
"face_detected" is true when "detections" is non-empty. Either list can be
empty independently (the landmarker can miss a face the detector finds).

Every "box" is (left, top, right, bottom) in pixels of the full-resolution
image as image_io.open_upright() returns it (turned upright by its EXIF
Orientation tag) - the same loader prefilter.py crops from, so the boxes
line up. Detector boxes come straight from BlazeFace; landmarker boxes are
the extremes of the face's 478 landmarks. Both are tight around the face;
the blur check in prefilter.py pads the box (config.BLUR_FACE_BOX_PADDING)
before cropping.

Deliberately imports nothing from the main app's third-party dependencies
(torch, transformers, etc.) - only config.py, which is pure stdlib, so it
stays loadable from either venv.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np

if not getattr(sys, "frozen", False):
    # Only needed running from source (`python -m app.eye_blink_worker`) so
    # the `app` package is importable - a frozen build (see
    # build/eyeblink_worker.spec) already bundles the `app` package (pulled
    # in via the `from app import config` below) with its own correct import
    # paths, making this unnecessary.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import config  # noqa: E402
from app.image_io import open_upright  # noqa: E402


def _ensure_model(path: Path, url: str) -> Path:
    """Returns the model file, copying it from the bundled models (frozen
    build) or downloading it the first time it's needed."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        bundled = config.BUNDLED_MODELS_DIR / path.name
        if bundled.exists():
            shutil.copyfile(bundled, path)
        else:
            urllib.request.urlretrieve(url, path)
    return path


def _pitch_degrees(transformation_matrix) -> float:
    """Head pitch (rotation around the horizontal/X axis) in degrees, from
    the face's 4x4 pose transformation matrix. More negative = tilted
    further down, per MediaPipe's convention (see module docstring for
    measured reference values)."""
    rotation = np.array(transformation_matrix)[:3, :3]
    return math.degrees(math.atan2(-rotation[2, 1], rotation[2, 2]))


def main() -> None:
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    from mediapipe.tasks.python.core.base_options import BaseOptions

    landmarker_options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(
                _ensure_model(config.FACE_LANDMARKER_MODEL_PATH, config.FACE_LANDMARKER_MODEL_URL)
            )
        ),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=config.EYE_BLINK_MAX_FACES,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    detector_options = vision.FaceDetectorOptions(
        base_options=BaseOptions(
            model_asset_path=str(
                _ensure_model(config.FACE_DETECTOR_MODEL_PATH, config.FACE_DETECTOR_MODEL_URL)
            )
        ),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=config.FACE_DETECTOR_MIN_CONFIDENCE,
    )

    with vision.FaceLandmarker.create_from_options(landmarker_options) as landmarker, \
            vision.FaceDetector.create_from_options(detector_options) as detector:
        for line in sys.stdin:
            path_str = line.strip()
            if not path_str:
                continue
            try:
                # Upright (EXIF orientation applied) - must match how
                # prefilter.py opens the image to crop faces from these boxes.
                image, _ = open_upright(path_str)
                image = image.convert("RGB")
                arr = np.array(image)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=arr)
                width, height = image.size

                # 1. Face presence: BlazeFace. Its bounding_box is already
                #    in pixels (origin = top-left corner, plus width/height).
                detections = []
                for detection in detector.detect(mp_image).detections:
                    bb = detection.bounding_box
                    detections.append(
                        {
                            "box": [bb.origin_x, bb.origin_y, bb.origin_x + bb.width, bb.origin_y + bb.height],
                            "score": detection.categories[0].score if detection.categories else None,
                        }
                    )

                # 2. Blink scores: FaceLandmarker.
                result = landmarker.detect(mp_image)
                faces = []
                # The three lists are per face, in the same order.
                for landmarks, blendshapes, matrix in zip(
                    result.face_landmarks,
                    result.face_blendshapes,
                    result.facial_transformation_matrixes,
                ):
                    scores = {c.category_name: c.score for c in blendshapes}

                    def _both(name: str) -> float:
                        # Average of the Left and Right versions of a blendshape.
                        return (scores.get(f"{name}Left", 0.0) + scores.get(f"{name}Right", 0.0)) / 2

                    blink_score = _both("eyeBlink")
                    # Landmark x/y are fractions (0-1) of image width/height;
                    # convert the outermost ones to pixel coordinates.
                    xs = [lm.x for lm in landmarks]
                    ys = [lm.y for lm in landmarks]
                    box = [min(xs) * width, min(ys) * height, max(xs) * width, max(ys) * height]
                    faces.append(
                        {
                            "blink_score": blink_score,
                            "head_pitch_deg": _pitch_degrees(matrix),
                            "box": box,
                            # Facial-expression context for the blink score
                            # (see eye_blink.closed_eyes_face): eyes shut
                            # while laughing/smiling come with a smile and
                            # raised cheeks; an accidental blink usually
                            # doesn't.
                            "smile_score": _both("mouthSmile"),
                            "cheek_squint_score": _both("cheekSquint"),
                            "eye_squint_score": _both("eyeSquint"),
                            "jaw_open_score": scores.get("jawOpen", 0.0),
                        }
                    )
                print(
                    json.dumps(
                        {
                            "path": path_str,
                            "face_detected": bool(detections),
                            "detections": detections,
                            "faces": faces,
                        }
                    ),
                    flush=True,
                )
            except Exception as exc:
                print(json.dumps({"path": path_str, "error": str(exc)}), flush=True)


if __name__ == "__main__":
    main()
