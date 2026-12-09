"""One shared way to open images, used by EVERY part of the app that looks
at pixels: the Tier 1 checks (prefilter.py), the face helper
(eye_blink_worker.py), the face crops, CLIP (classifier.py) and the debug
tool (blur_debug.py).

Phones often store an image's pixels sideways or upside down and add an EXIF
"Orientation" tag saying how to turn it for display - that's why an image
looks upright in Windows Photos. open_upright() applies that tag, so every
check sees the image the way you do.

It MUST be the only loader: the face helper returns face boxes in the
coordinates of the image it looked at, and prefilter.py crops faces using
those boxes. If the two opened the image differently (one rotated, one
not), the crops would land in the wrong place.

Deliberately imports only Pillow (no numpy/torch), so it also loads in the
face helper's separate .venv-mediapipe environment.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

# EXIF tag number for "Orientation".
_ORIENTATION_TAG = 0x0112


def open_upright(path: Path | str) -> tuple[Image.Image, bool]:
    """Opens an image and turns it upright using its EXIF Orientation tag.

    Returns (image, has_orientation_tag). has_orientation_tag is False when
    the file has no Orientation tag - then nothing says which way is up,
    and the image is returned exactly as stored. CLIP uses this to decide
    whether to try its blind 90/180/270 rotation retry (classifier.py).

    The returned image is a fully loaded, independent copy - the file is
    closed before returning, so callers don't need a `with` block.
    """
    with Image.open(path) as stored:
        has_orientation_tag = _ORIENTATION_TAG in stored.getexif()
        # exif_transpose returns a new, rotated/flipped copy (or a plain
        # copy when there's nothing to do).
        upright = ImageOps.exif_transpose(stored)
        upright.load()
    return upright, has_orientation_tag
