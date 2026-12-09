"""Tier 1: fast, non-AI checks that cull obvious junk before any AI call.

Just Pillow + numpy:
- difference-hash (dHash) for near-duplicate clustering
- variance of the Laplacian for blur detection
- grayscale histogram tails for blown-out exposure

Runs as two passes:
- Pass 1, every image: duplicates (the best copy of each group is kept, the
  others flagged DUPLICATE), then whole-image sharpness and exposure for the
  kept images. Images
  whose whole-image sharpness is below config.BLUR_VARIANCE_THRESHOLD are
  NOT flagged yet - they're collected as blur candidates.
- Pass 2, blur candidates only: faces are detected for the whole candidate
  list in ONE batch (eye_blink.FaceCache - the helper never starts if there
  are no candidates). If a candidate's largest face, cropped from the
  ORIGINAL full-resolution image and then resized to
  config.BLUR_FACE_CROP_SIZE on its longest side, is sharp enough
  (config.BLUR_FACE_VARIANCE_THRESHOLD), the image is "rescued": not
  flagged blurry, and recorded in TriageResult.rescued so CLIP isn't
  allowed to label it LOW_IMAGE_QUALITY either. Otherwise it's flagged
  LOW_IMAGE_QUALITY exactly as before.

Why the rescue: big smooth areas (a wall, a ceiling, sky) drag the
whole-image score down even when the people in the image are in focus.

Closed-eyes detection does NOT happen here - it runs after CLIP, only on
images CLIP labelled PEOPLE (worker.ClassificationWorker._run_eye_stage).
It does reuse any faces already detected here (same FaceCache).

Deliberately conservative: only the obvious cases are auto-decided here.
Everything ambiguous is left for the AI tier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageFilter

from . import cache as cache_mod
from . import config
from .classifier import ClassificationResult
from .eye_blink import FaceCache
from .image_io import open_upright

_LAPLACIAN_KERNEL = (0, 1, 0, 1, -4, 1, 0, 1, 0)


def _dhash(image: Image.Image, hash_size: int = 8) -> int:
    small = image.convert("L").resize((hash_size + 1, hash_size), Image.LANCZOS)
    arr = np.asarray(small, dtype=np.int16)
    diff = arr[:, :-1] > arr[:, 1:]
    bits = 0
    for value in diff.flatten():
        bits = (bits << 1) | int(value)
    return bits


def _group_duplicates(measured: list["_Measured"]) -> list[list["_Measured"]]:
    """Groups near-identical images together. Each group is compared by its
    FIRST member's dHash (same matching rule as before: within
    config.DEDUP_HAMMING_THRESHOLD bits). An image with no match starts its
    own group, so every image ends up in exactly one group."""
    groups: list[list[_Measured]] = []
    for m in measured:
        for group in groups:
            if (m.dhash ^ group[0].dhash).bit_count() <= config.DEDUP_HAMMING_THRESHOLD:
                group.append(m)
                break
        else:
            groups.append([m])
    return groups


def _best_copy(group: list["_Measured"]) -> "_Measured":
    """The copy to KEEP from a group of duplicates: the most pixels (the
    original rather than a WhatsApp/resized copy), and if tied, the bigger
    file (less compression)."""
    return max(group, key=lambda m: (m.pixels, m.file_size))


def _laplacian_variance(gray: Image.Image) -> float:
    filtered = gray.filter(ImageFilter.Kernel((3, 3), _LAPLACIAN_KERNEL, scale=1))
    arr = np.asarray(filtered, dtype=np.float64)
    return float(arr.var())


def _exposure_fractions(gray: Image.Image) -> tuple[float, float]:
    hist = gray.histogram()
    total = sum(hist) or 1
    dark_fraction = sum(hist[:16]) / total
    bright_fraction = sum(hist[240:]) / total
    return dark_fraction, bright_fraction


def _prefilter_gray(image: Image.Image) -> Image.Image:
    """Greyscale copy, shrunk to at most config.PREFILTER_MAX_DIMENSION on
    its longest side - what the whole-image blur and exposure checks use."""
    gray = image.convert("L")
    if max(gray.size) > config.PREFILTER_MAX_DIMENSION:
        gray.thumbnail((config.PREFILTER_MAX_DIMENSION, config.PREFILTER_MAX_DIMENSION))
    return gray


def whole_image_sharpness(image: Image.Image) -> float:
    """The existing whole-image blur score (unchanged). Public so the
    calibration tool (blur_debug.py) measures exactly what the scan does."""
    return _laplacian_variance(_prefilter_gray(image))


# --- Blur rescue: largest face ----------------------------------------------


@dataclass
class FaceSharpness:
    # Laplacian variance of the padded face crop AFTER resizing it to
    # config.BLUR_FACE_CROP_SIZE on its longest side - the score the rescue
    # decision uses.
    score: float
    # Same measurement on the crop at its original size, before resizing -
    # kept only so the debug tool can show whether resizing removed the
    # dependence on face size.
    raw_score: float
    crop_box: tuple[int, int, int, int]  # padded box actually cropped (original pixels)
    area_fraction: float  # unpadded face box area / whole frame area


def _padded_box(
    box: list[float], width: int, height: int, padding: float
) -> tuple[int, int, int, int]:
    """Grows the box by `padding` x its own width/height (split evenly on
    both sides), clamped to the image edges."""
    left, top, right, bottom = box
    pad_x = (right - left) * padding / 2
    pad_y = (bottom - top) * padding / 2
    return (
        max(0, int(left - pad_x)),
        max(0, int(top - pad_y)),
        min(width, int(right + pad_x)),
        min(height, int(bottom + pad_y)),
    )


def largest_face_sharpness(
    original: Image.Image,
    face_info: Optional[dict],
    save_crop_to: Optional[Path] = None,
) -> Optional[FaceSharpness]:
    """Scores the sharpness of the largest face in the image.

    `original` must be the image exactly as image_io.open_upright() returns
    it - full resolution, not resized, turned upright by its EXIF tag -
    because the face boxes from the helper are in that image's pixel
    coordinates (the helper opens images with the same function).

    Returns None if there's no face at least config.BLUR_FACE_MIN_AREA_FRACTION
    of the frame. If save_crop_to is given, the crop is also saved there as
    a .jpg (used by the debug tool to check the boxes by eye).
    """
    if not face_info or not face_info.get("face_detected"):
        return None

    width, height = original.size
    frame_area = width * height

    # Face boxes come from the face DETECTOR (BlazeFace, "detections"), not
    # the landmarker's "faces" (used only for blink scores) - see
    # eye_blink_worker.py. An older frozen helper that predates the switch
    # sends no "detections", so fall back to its landmarker boxes.
    if "detections" in face_info:
        candidates = face_info["detections"]
    else:
        candidates = face_info.get("faces", [])

    # Pick the largest face that's big enough to judge.
    largest_box = None
    largest_area = 0.0
    for face in candidates:
        box = face.get("box")
        if not box:
            continue
        left, top, right, bottom = box
        area = max(0.0, right - left) * max(0.0, bottom - top)
        if area / frame_area >= config.BLUR_FACE_MIN_AREA_FRACTION and area > largest_area:
            largest_box, largest_area = box, area
    if largest_box is None:
        return None

    crop_box = _padded_box(largest_box, width, height, config.BLUR_FACE_BOX_PADDING)
    # The 3x3 Laplacian needs at least 3 pixels each way.
    if crop_box[2] - crop_box[0] < 3 or crop_box[3] - crop_box[1] < 3:
        return None

    crop = original.crop(crop_box)
    gray_crop = crop.convert("L")
    raw_score = _laplacian_variance(gray_crop)

    # Normalize: resize so the longest side is BLUR_FACE_CROP_SIZE (shrinks
    # big crops, enlarges small ones), so the score reflects sharpness
    # rather than how many pixels the face covers. Still derived from the
    # original-resolution crop, never from the 800px or 224px copies.
    crop_w, crop_h = gray_crop.size
    scale = config.BLUR_FACE_CROP_SIZE / max(crop_w, crop_h)
    new_size = (max(3, round(crop_w * scale)), max(3, round(crop_h * scale)))
    normalized = gray_crop.resize(new_size, Image.LANCZOS)
    score = _laplacian_variance(normalized)

    if save_crop_to is not None:
        # Saved at original size: its purpose is checking the box position.
        crop.convert("RGB").save(save_crop_to, "JPEG", quality=90)

    return FaceSharpness(
        score=score,
        raw_score=raw_score,
        crop_box=crop_box,
        area_fraction=largest_area / frame_area,
    )


def face_sharpness_for_path(path: Path, face_info: Optional[dict]) -> Optional[FaceSharpness]:
    """Opens the ORIGINAL file and scores its largest face. Used by both
    face checks - the Tier 1 blur rescue below and the check on CLIP's
    LOW_IMAGE_QUALITY labels (worker.py) - so they measure identically.
    Any failure counts as "no usable face" (None)."""
    try:
        original, _ = open_upright(path)
        with original:
            return largest_face_sharpness(original, face_info)
    except Exception:
        return None


def face_is_sharp(face: Optional[FaceSharpness]) -> bool:
    return face is not None and face.score >= config.BLUR_FACE_VARIANCE_THRESHOLD


# --- Triage ------------------------------------------------------------------


class TriageResult:
    __slots__ = ("decided", "needs_ai", "hash_by_path", "new_cache_entries", "rescued")

    def __init__(self):
        self.decided: dict[str, ClassificationResult] = {}
        self.needs_ai: list[Path] = []
        self.hash_by_path: dict[str, str] = {}
        self.new_cache_entries: dict[str, ClassificationResult] = {}
        # path -> largest-face sharpness score, for images the face rescue
        # saved from the blur flag. CLIP must not label these
        # LOW_IMAGE_QUALITY (see worker.py / classifier.analyze_image).
        self.rescued: dict[str, float] = {}


@dataclass
class _Measured:
    """Everything pass 1 measures about one image, kept so the decisions can
    be made AFTER every image has been seen (needed to pick the best copy of
    a duplicate group), without opening any file twice."""

    path: Path
    dhash: int
    pixels: int  # width x height of the upright image
    file_size: int  # bytes on disk
    sharpness: float
    dark_fraction: float
    bright_fraction: float


def _exposure_decision(
    path: Path, dark_fraction: float, bright_fraction: float
) -> Optional[ClassificationResult]:
    """LOW_IMAGE_QUALITY result if the image is badly under/overexposed,
    otherwise None."""
    if dark_fraction >= config.EXPOSURE_DARK_FRACTION_THRESHOLD:
        return ClassificationResult(
            filename=path.name,
            path=str(path),
            image_type="severely underexposed image",
            decision="LOW_IMAGE_QUALITY",
            reason=f"Auto-flagged: {dark_fraction:.0%} near-black pixels",
        )
    if bright_fraction >= config.EXPOSURE_BRIGHT_FRACTION_THRESHOLD:
        return ClassificationResult(
            filename=path.name,
            path=str(path),
            image_type="severely overexposed image",
            decision="LOW_IMAGE_QUALITY",
            reason=f"Auto-flagged: {bright_fraction:.0%} near-white pixels",
        )
    return None


def triage_batch(
    paths: list[Path],
    cached: dict[str, dict],
    face_cache: FaceCache,
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> TriageResult:
    """progress_cb(label, i, n) is called per image in each pass."""
    result = TriageResult()

    def _decide(path: Path, decision: ClassificationResult) -> None:
        result.decided[str(path)] = decision
        result.new_cache_entries[result.hash_by_path[str(path)]] = decision

    remaining: list[Path] = []
    for path in paths:
        try:
            content_hash = cache_mod.file_content_hash(path)
        except OSError:
            result.needs_ai.append(path)
            continue

        result.hash_by_path[str(path)] = content_hash

        cache_entry = cached.get(content_hash)
        if cache_entry is not None:
            result.decided[str(path)] = cache_mod.result_from_cache_entry(path, cache_entry)
            continue

        remaining.append(path)

    # -- Pass 1a: measure every image (dHash, size, sharpness, exposure) ----
    # Nothing is decided yet: which copy of a duplicate group to keep can
    # only be chosen once every image has been measured.

    measured: list[_Measured] = []
    total = len(remaining)
    for i, path in enumerate(remaining, start=1):
        if progress_cb:
            progress_cb("checking duplicates/blur/exposure", i, total)

        try:
            # Upright (EXIF orientation applied) - same loader as the face
            # helper and CLIP, so every check sees the same picture.
            image, _ = open_upright(path)
        except Exception:
            result.needs_ai.append(path)
            continue

        with image:
            try:
                gray = _prefilter_gray(image)
                dark_fraction, bright_fraction = _exposure_fractions(gray)
                measured.append(
                    _Measured(
                        path=path,
                        dhash=_dhash(image),
                        pixels=image.size[0] * image.size[1],
                        file_size=path.stat().st_size,
                        sharpness=_laplacian_variance(gray),
                        dark_fraction=dark_fraction,
                        bright_fraction=bright_fraction,
                    )
                )
            except Exception:
                # Any pre-filter failure just falls through to the AI tier,
                # which has its own robust error handling.
                result.needs_ai.append(path)

    # -- Pass 1b: duplicates - keep the best copy, flag the rest ------------
    # The best copy (most pixels, then biggest file - see _best_copy) is the
    # one kept, whatever order the files came in. Before, the FIRST image
    # seen was kept, so e.g. a small WhatsApp copy whose name sorted first
    # got kept while the full-size original was flagged for deletion.

    keepers: set[str] = set()
    for group in _group_duplicates(measured):
        best = _best_copy(group)
        keepers.add(str(best.path))
        for m in group:
            if m is best:
                continue
            result.decided[str(m.path)] = ClassificationResult(
                filename=m.path.name,
                path=str(m.path),
                image_type="duplicate image",
                decision="DUPLICATE",
                reason=f"Near-duplicate of {best.path.name} (that copy is kept: higher resolution)",
            )
            # not cached: duplicate-ness is relative to this batch

    # -- Pass 1c: blur and exposure, for the kept images only ---------------

    candidates: list[_Measured] = []
    for m in measured:
        if str(m.path) not in keepers:
            continue

        if m.sharpness < config.BLUR_VARIANCE_THRESHOLD:
            # Not flagged yet - pass 2 decides, after checking faces.
            candidates.append(m)
            continue

        exposure = _exposure_decision(m.path, m.dark_fraction, m.bright_fraction)
        if exposure is not None:
            _decide(m.path, exposure)
            continue

        result.needs_ai.append(m.path)

    if not candidates or (should_cancel and should_cancel()):
        return result

    # -- Pass 2: face rescue (blur candidates only, one batch) --------------

    face_cache.detect_batch(
        [c.path for c in candidates],
        progress_cb=(lambda i, n: progress_cb("detecting faces in blur candidates", i, n))
        if progress_cb
        else None,
        should_cancel=should_cancel,
    )
    if should_cancel and should_cancel():
        return result

    for c in candidates:
        # Re-opens the ORIGINAL file (upright, full resolution): the face
        # crop must not come from the 800px copy used in pass 1.
        face = face_sharpness_for_path(c.path, face_cache.get(c.path))

        if face_is_sharp(face):
            # Rescued: subject is sharp. Still check exposure, then CLIP.
            exposure = _exposure_decision(c.path, c.dark_fraction, c.bright_fraction)
            if exposure is not None:
                _decide(c.path, exposure)
            else:
                result.rescued[str(c.path)] = face.score
                result.needs_ai.append(c.path)
            continue

        if face is None:
            face_note = "no usable face to rescue it"
        else:
            face_note = (
                f"largest face {face.score:.1f} also below face threshold "
                f"{config.BLUR_FACE_VARIANCE_THRESHOLD:.0f}"
            )
        _decide(
            c.path,
            ClassificationResult(
                filename=c.path.name,
                path=str(c.path),
                image_type="blurry image",
                decision="LOW_IMAGE_QUALITY",
                reason=f"Auto-flagged: sharpness score {c.sharpness:.1f} below threshold; {face_note}",
            ),
        )

    return result
