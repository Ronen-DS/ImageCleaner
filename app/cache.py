"""Global, cross-run cache of classification results keyed by file content hash.

This is separate from the per-folder resume JSONL in report.py (which tracks
"have I finished this run" by path). This cache tracks "have I ever seen these
exact bytes before, in any folder, in any run" by content hash, so identical
images are never re-sent to the AI tier twice.

Only the orchestrating thread (ClassificationWorker) should construct a
CacheWriter - it is not safe for concurrent writers.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

from . import classifier, config
from .classifier import ClassificationResult

_HASH_CHUNK_SIZE = 1024 * 1024

# Sidecar recording which classification config the cache on disk reflects.
# The cache's key (content hash) only tracks "have these file bytes changed" -
# it has no way to know "would this file's classification change under
# today's logic" when we edit categories/prompts/thresholds. Without this,
# old decisions from a since-changed CATEGORY_PROMPTS or threshold silently
# persist forever and get replayed on every future run, e.g. an image cached
# as CLOSED_EYES back when that was a CLIP category would keep coming back
# as CLOSED_EYES even after CLOSED_EYES moved entirely to the Tier-1
# eye-blink check and was removed from CLIP's categories.
_FINGERPRINT_PATH = config.CACHE_DIR / "config_fingerprint.txt"


def classification_config_fingerprint() -> str:
    """Hashes everything that affects a classification decision (CLIP's
    categories/prompts/hierarchy, and every Tier-1 threshold) into one
    string. Any edit to any of these should change this fingerprint."""
    payload = {
        "categories": config.CATEGORIES,
        "category_prompts": classifier.CATEGORY_PROMPTS,
        "priority_order": classifier.PRIORITY_ORDER,
        "merge_groups": classifier.MERGE_GROUPS,
        "clip_model": config.CLIP_MODEL_NAME,
        "clip_bottom_crop_fraction": config.CLIP_BOTTOM_CROP_FRACTION,
        "clip_priority_threshold": config.CLIP_PRIORITY_PROBABILITY_THRESHOLD,
        "clip_general_threshold": config.CLIP_PROBABILITY_THRESHOLD,
        "clip_category_threshold_overrides": config.CLIP_CATEGORY_THRESHOLD_OVERRIDES,
        "dedup_hamming_threshold": config.DEDUP_HAMMING_THRESHOLD,
        "blur_variance_threshold": config.BLUR_VARIANCE_THRESHOLD,
        # How CLIP's description scores become category percentages
        # (classifier._classify_scored_image). Switched from "softmax over
        # all descriptions, keep each category's best percentage" to "keep
        # each category's best raw score, then softmax", which raises every
        # category's percentage, so old CLIP results must be discarded.
        "category_scoring": "best_raw_score_then_softmax",
        "low_quality_merge_excluded": sorted(classifier.LOW_QUALITY_MERGE_EXCLUDED),
        "exposure_dark_threshold": config.EXPOSURE_DARK_FRACTION_THRESHOLD,
        "exposure_bright_threshold": config.EXPOSURE_BRIGHT_FRACTION_THRESHOLD,
        "eye_blink_score_threshold": config.EYE_BLINK_SCORE_THRESHOLD,
        "eye_blink_max_head_pitch_degrees": config.EYE_BLINK_MAX_HEAD_PITCH_DEGREES,
        "eye_blink_max_faces": config.EYE_BLINK_MAX_FACES,
        "eye_blink_expression_smile_threshold": config.EYE_BLINK_EXPRESSION_SMILE_THRESHOLD,
        # Where the closed-eyes check runs in the pipeline. It moved from
        # Tier 1 (every image) to after CLIP (PEOPLE images only), so old
        # cached CLOSED_EYES results - e.g. paintings - must be discarded.
        "closed_eyes_stage": "after_clip_people_only",
        # Blur face rescue (prefilter.py) - any change re-checks images
        # previously flagged blurry.
        "blur_face_variance_threshold": config.BLUR_FACE_VARIANCE_THRESHOLD,
        "blur_face_min_area_fraction": config.BLUR_FACE_MIN_AREA_FRACTION,
        "blur_face_box_padding": config.BLUR_FACE_BOX_PADDING,
        "blur_face_crop_size": config.BLUR_FACE_CROP_SIZE,
        # CLIP's LOW_IMAGE_QUALITY labels are now double-checked with the
        # same face check (worker._run_low_quality_face_stage).
        "clip_low_quality_face_check": True,
        # Images are now turned upright by their EXIF Orientation tag
        # (image_io.py); CLIP's blind rotation retry only runs without one.
        "exif_orientation": "applied; blind_retry_only_without_tag",
        # Face presence/boxes moved from FaceLandmarker to BlazeFace
        # full-range (eye_blink_worker.py), which changes blur rescues and
        # LOW_IMAGE_QUALITY overrides.
        "face_detector": config.FACE_DETECTOR_MODEL_URL,
        "face_detector_min_confidence": config.FACE_DETECTOR_MIN_CONFIDENCE,
        # Classifier head (head.py). head_score is stored on every cached
        # result, so retraining the head must discard old scores. USE_HEAD
        # is deliberately NOT here: it only decides whether the stored
        # score is used to hide images, so toggling it needs no rescan.
        "head_coefficients": config.HEAD_COEFFICIENTS,
        "head_intercept": config.HEAD_INTERCEPT,
        "head_threshold": config.HEAD_THRESHOLD,
        "head_exempt_categories": sorted(config.HEAD_EXEMPT_CATEGORIES),
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _invalidate_if_config_changed() -> None:
    """Archives the on-disk cache (rather than deleting it outright, in case
    it's ever needed for debugging) and starts fresh whenever the
    classification config has changed since it was written."""
    current = classification_config_fingerprint()
    stored = (
        _FINGERPRINT_PATH.read_text(encoding="utf-8").strip()
        if _FINGERPRINT_PATH.exists()
        else None
    )
    if stored == current:
        return

    if config.CACHE_PATH.exists():
        stamp = time.strftime("%Y%m%d-%H%M%S")
        archived = config.CACHE_PATH.with_name(
            f"{config.CACHE_PATH.stem}.stale-{stamp}{config.CACHE_PATH.suffix}"
        )
        config.CACHE_PATH.rename(archived)

    _FINGERPRINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    _FINGERPRINT_PATH.write_text(current, encoding="utf-8")


def file_content_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def load_cache() -> dict[str, dict]:
    """Returns {content_hash: result_dict}. Tolerates a truncated last line
    (e.g. process was killed mid-write) by skipping it rather than raising.
    Always checks the classification config fingerprint first (see
    _invalidate_if_config_changed) - even when the caller is about to ignore
    the result (use_cache=False), this must still run so a stale cache file
    doesn't sit there unarchived and get appended to anyway.
    """
    _invalidate_if_config_changed()

    if not config.CACHE_PATH.exists():
        return {}

    cache: dict[str, dict] = {}
    with open(config.CACHE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            cache[entry["content_hash"]] = entry["result"]
    return cache


def result_from_cache_entry(path: Path, entry: dict) -> ClassificationResult:
    data = dict(entry)
    data["filename"] = path.name
    data["path"] = str(path)
    return ClassificationResult(**data)


class CacheWriter:
    def __init__(self):
        config.CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(config.CACHE_PATH, "a", encoding="utf-8")

    def write(self, content_hash: str, result: ClassificationResult) -> None:
        # DUPLICATE decisions are relative to the current batch (which other
        # files happened to be scanned alongside this one) and must never be
        # cached globally - a file that's a duplicate in one folder may be the
        # only copy in another.
        if result.decision == "DUPLICATE":
            return
        payload = asdict(result)
        payload.pop("filename", None)
        payload.pop("path", None)
        line = json.dumps({"content_hash": content_hash, "result": payload})
        self._fh.write(line + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def close(self) -> None:
        self._fh.close()
