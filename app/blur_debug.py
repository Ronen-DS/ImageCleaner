"""Calibration tool for the blur face rescue (see prefilter.py / config.py).

Point it at ONE small folder of hand-picked images (e.g. 20 you know are
sharp and 20 you know are blurry, all with faces). For EVERY image in it -
not only blur candidates - it prints:
  - the whole-image sharpness score (exactly what the scan computes), and
    whether that makes the image a blur CANDIDATE (score below
    BLUR_VARIANCE_THRESHOLD) - only candidates ever reach the face rescue
  - the largest face's score before resizing ("raw") and after resizing to
    BLUR_FACE_CROP_SIZE ("norm" - the one the rescue uses), plus the crop's
    original pixel size, so you can see whether resizing removed the
    dependence on face size
  - what the scan's blur check would decide
  - whether the face counts as sharp - which also decides whether a CLIP
    LOW_IMAGE_QUALITY label on that image would be overridden (this tool
    doesn't run CLIP itself)
and saves each face crop (at original size) as a .jpg, so you can check by
eye that the boxes really sit on the faces.

It doesn't run CLIP and doesn't read or write the app's cache, so it never
changes the app's results.

Usage (from the ImageCleaner folder):
    .\\.venv\\Scripts\\python.exe -m app.blur_debug "C:\\path\\to\\test_folder"
    .\\.venv\\Scripts\\python.exe -m app.blur_debug "C:\\path\\to\\test_folder" --crop-size 512

--crop-size overrides config.BLUR_FACE_CROP_SIZE for this run only (handy
for comparing 256 vs 512 without editing config.py).
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

from . import config, prefilter, scanner
from .eye_blink import FaceCache
from .image_io import open_upright

# This is a calibration tool for a small hand-picked folder, not a library
# scan - running MediaPipe at full resolution over thousands of images to
# tune one number isn't practical.
MAX_IMAGES = 200


def main() -> int:
    # Image names can contain non-English letters (e.g. Hebrew); don't let
    # the console's encoding crash the printout.
    sys.stdout.reconfigure(errors="replace")

    parser = argparse.ArgumentParser(prog="python -m app.blur_debug")
    parser.add_argument("folder", help="folder of hand-picked test images")
    parser.add_argument(
        "--crop-size",
        type=int,
        default=None,
        help=f"face crop longest side for this run (default: config value, "
        f"{config.BLUR_FACE_CROP_SIZE})",
    )
    args = parser.parse_args()

    if args.crop_size is not None:
        # Only affects this run of this tool - config.py isn't changed.
        config.BLUR_FACE_CROP_SIZE = args.crop_size

    folder = Path(args.folder)
    if not folder.is_dir():
        print(f"Not a folder: {folder}")
        return 2

    images = scanner.scan_folder(folder, recursive=False)
    if not images:
        print(f"No images ({', '.join(config.SUPPORTED_EXTENSIONS)}) found in {folder}")
        return 1
    if len(images) > MAX_IMAGES:
        print(
            f"{len(images)} images found - this tool is meant for a small hand-picked "
            f"folder (max {MAX_IMAGES}). Copy your test images into a separate folder."
        )
        return 1

    # A new subfolder per run, so crops from different runs never mix.
    stamp = time.strftime("%Y%m%d-%H%M%S")
    crops_dir = (
        config.BLUR_DEBUG_CROPS_DIR / f"{folder.name}_crop{config.BLUR_FACE_CROP_SIZE}_{stamp}"
    )
    crops_dir.mkdir(parents=True, exist_ok=True)

    # Faces for ALL images in the folder, in one batch (that's the point of
    # calibrating: sharp images need face scores too).
    print(f"Detecting faces in {len(images)} image(s)...")
    face_cache = FaceCache()
    face_cache.detect_batch(images)
    if all(face_cache.get(p) is None for p in images):
        print(
            "WARNING: the face helper returned nothing for any image - it may be "
            "missing (.venv-mediapipe) or failing. Face scores below will all be empty."
        )

    full_thr = config.BLUR_VARIANCE_THRESHOLD
    face_thr = config.BLUR_FACE_VARIANCE_THRESHOLD
    rows = []

    for i, path in enumerate(images, start=1):
        row = {
            "file": path.name,
            "full_score": "",
            "candidate": "",
            "face_raw": "",
            "face_norm": "",
            "crop_px": "",
            "face_area_pct": "",
            "face_sharp": "",
            "outcome": "",
            "crop_file": "",
        }
        try:
            original, _ = open_upright(path)  # same loader as the scan
            with original:
                full = prefilter.whole_image_sharpness(original)
                crop_path = crops_dir / f"{i:03d}_{path.stem}.jpg"
                face = prefilter.largest_face_sharpness(
                    original, face_cache.get(path), save_crop_to=crop_path
                )
        except Exception as exc:
            row["outcome"] = f"ERROR: {exc}"
            rows.append(row)
            continue

        is_candidate = full < full_thr
        row["full_score"] = f"{full:.1f}"
        row["candidate"] = "YES" if is_candidate else "no"
        if face is not None:
            left, top, right, bottom = face.crop_box
            row["face_raw"] = f"{face.raw_score:.1f}"
            row["face_norm"] = f"{face.score:.1f}"
            row["crop_px"] = f"{right - left}x{bottom - top}"
            row["face_area_pct"] = f"{face.area_fraction:.1%}"
            row["crop_file"] = crop_path.name
        # Whether the face check passes - this decides both the blur rescue
        # (for candidates) and whether a CLIP LOW_IMAGE_QUALITY label would
        # be overridden (for any image).
        row["face_sharp"] = "YES" if prefilter.face_is_sharp(face) else "no"

        # What the scan's blur check would decide (exposure/CLIP not included).
        if not is_candidate:
            row["outcome"] = "sharp (whole image)"
        elif face is not None and face.score >= face_thr:
            row["outcome"] = "RESCUED"
        elif face is None:
            row["outcome"] = "BLURRY (flagged, no usable face)"
        else:
            row["outcome"] = "BLURRY (flagged, face below threshold)"
        rows.append(row)

    # -- Print the table --------------------------------------------------
    print()
    print(
        f"Whole-image threshold: {full_thr:g}    Face threshold (on norm): {face_thr:g}    "
        f"Crop size: {config.BLUR_FACE_CROP_SIZE}px    Padding: {config.BLUR_FACE_BOX_PADDING:.0%}"
    )
    print()
    header = (
        f"{'file':<36} {'full':>7} {'cand?':>5} {'face raw':>9} {'face norm':>9} "
        f"{'crop px':>11} {'face %':>7} {'sharp?':>6}  outcome (blur check)"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        name = r["file"] if len(r["file"]) <= 36 else r["file"][:33] + "..."
        print(
            f"{name:<36} {r['full_score']:>7} {r['candidate']:>5} {r['face_raw'] or '-':>9} "
            f"{r['face_norm'] or '-':>9} {r['crop_px'] or '-':>11} "
            f"{r['face_area_pct'] or '-':>7} {r['face_sharp']:>6}  {r['outcome']}"
        )
    print()
    print(
        "sharp? = face norm >= face threshold. For a blur candidate it decides the rescue; "
        "for ANY image it also decides whether a CLIP LOW_IMAGE_QUALITY label gets overridden."
    )

    # -- Does this set actually exercise the rescue? -----------------------
    n_candidates = sum(1 for r in rows if r["candidate"] == "YES")
    n_candidates_with_face = sum(1 for r in rows if r["candidate"] == "YES" and r["face_norm"])
    n_rescued = sum(1 for r in rows if r["outcome"] == "RESCUED")
    print()
    print(
        f"Blur candidates (whole-image score < {full_thr:g}): {n_candidates} of {len(rows)}  |  "
        f"with a usable face: {n_candidates_with_face}  |  rescued: {n_rescued}"
    )
    if n_candidates == 0:
        print(
            "NOTE: no image here is a blur candidate, so the face rescue never runs on "
            "this set. Add images that are currently being flagged blurry."
        )

    # Same table as a CSV, so it can be sorted in Excel.
    csv_path = crops_dir / "blur_scores.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print()
    print(f"Face crops and blur_scores.csv saved in: {crops_dir}")
    print("Open a few crops first and check each one shows a face.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
