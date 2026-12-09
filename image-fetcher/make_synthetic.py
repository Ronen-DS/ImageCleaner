r"""Makes synthetic "messy" photos from the clean images the fetcher downloaded.

Some real-life junk is hard to find with a clear license (a finger over the
lens, pocket shots, heavily compressed images), so this script fakes it by
damaging clean photos in realistic ways:

  finger       - a blurred, skin-toned blob covering a corner, like a finger
                 partly in front of the lens
  pocket       - a zoomed-in, very blurry, very dark, warm-tinted, noisy frame,
                 like a photo taken by accident inside a pocket or bag
  compressed   - shrunk, saved as a very low-quality JPEG, then blown back up,
                 so it's blocky and smeared
  motion_blur  - streaked along one direction, like the camera moved
  too_dark     - nearly black with grainy noise, like a badly underexposed shot
  washed_out   - far too bright with flat contrast, like a badly overexposed shot

Input:  ../downloaded_images and image-fetcher/manifest.json (written by
        fetch_images.py). Only CLEAN topics are used as sources: any topic
        whose name contains a word from MESSY_TOPIC_WORDS is skipped.
Output: ../synthetic_images/<effect>_<n>.jpg and
        image-fetcher/synthetic_manifest.json (which source each file came
        from, the effect and its settings, and the source's license - a
        synthetic image is a modified copy, so the original license still
        applies to it).

Run from the project root:
    .venv\Scripts\python.exe image-fetcher\make_synthetic.py
"""

import io
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

# --- Settings you can change -------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIR = PROJECT_ROOT / "downloaded_images"
MANIFEST_PATH = Path(__file__).resolve().parent / "manifest.json"
OUTPUT_DIR = PROJECT_ROOT / "synthetic_images"
OUTPUT_MANIFEST_PATH = Path(__file__).resolve().parent / "synthetic_manifest.json"

# Which effects to make, and how many images of each.
EFFECTS = ["finger", "pocket", "compressed", "motion_blur", "too_dark", "washed_out"]
IMAGES_PER_EFFECT = 5

# A topic counts as "messy" (and is NOT used as a source) if its name
# contains any of these words. Clean photos make the most realistic fakes.
MESSY_TOPIC_WORDS = [
    "blur", "focus", "dark", "expos", "finger", "thumb", "pocket", "accident",
    "flare", "glare", "eyes", "blink", "resolution", "pixel", "compress",
    "tilt", "framed", "quality", "shake", "motion",
]

# Sources are shrunk to this size first (keeps it fast; phone-photo-like size).
MAX_SIDE = 1024

# Same seed = same output every run, so results are repeatable.
SEED = 42


# --- Helpers -----------------------------------------------------------------


def add_noise(image: Image.Image, strength: float, rng: random.Random) -> Image.Image:
    """Adds random grain (like a phone sensor in low light). strength is the
    noise's standard deviation in brightness levels (0-255)."""
    arr = np.asarray(image, dtype=np.float32)
    noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, strength, arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))


def tint(image: Image.Image, red: float, green: float, blue: float) -> Image.Image:
    """Multiplies each colour channel, e.g. (1.1, 0.85, 0.6) = warm/orange."""
    arr = np.asarray(image, dtype=np.float32) * np.array([red, green, blue], dtype=np.float32)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


# --- The effects ----------------------------------------------------------------
# Each takes a clean RGB image and a random generator, and returns
# (damaged image, dict of the settings used - saved in the manifest).


def effect_finger(image, rng):
    """A blurry, skin-toned blob coming in from one corner."""
    w, h = image.size
    corner = rng.choice(["top-left", "top-right", "bottom-left", "bottom-right"])
    size = rng.uniform(0.45, 0.65)  # blob radius as a fraction of the image width
    rx, ry = w * size, w * size * 1.3  # a bit taller than wide, like a fingertip
    cx = 0 if "left" in corner else w
    cy = 0 if "top" in corner else h

    # Mask: white where the finger is. Blurred because a finger that close to
    # the lens is completely out of focus, then the blur is "pushed" back up
    # (x1.8, capped at fully white) so the finger is SOLID in the middle and
    # only its edge is soft. Without that push the whole blob came out
    # see-through, like a tinted haze rather than a finger.
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=w * 0.05))
    mask = mask.point(lambda v: min(255, int(v * 1.8)))

    # Finger colour: a pinkish-orange skin tone (light shines through it),
    # darker towards the corner it comes from.
    skin = (rng.randint(190, 225), rng.randint(120, 160), rng.randint(95, 130))
    finger = Image.new("RGB", (w, h), skin)
    shade = Image.radial_gradient("L").resize((w * 2, h * 2))  # dark centre, light edge
    shade = shade.crop((w - cx, h - cy, 2 * w - cx, 2 * h - cy))  # dark spot at the corner
    finger = Image.composite(finger, tint(finger, 0.55, 0.45, 0.4), shade)
    finger = finger.filter(ImageFilter.GaussianBlur(radius=w * 0.02))

    return Image.composite(finger, image, mask), {"corner": corner, "size": round(size, 2), "skin_rgb": skin}


def effect_pocket(image, rng):
    """Zoomed-in, very blurry, very dark, warm and noisy."""
    w, h = image.size
    zoom = rng.uniform(2.5, 4.0)
    cw, ch = int(w / zoom), int(h / zoom)
    left, top = rng.randint(0, w - cw), rng.randint(0, h - ch)
    out = image.crop((left, top, left + cw, top + ch)).resize((w, h), Image.BILINEAR)
    out = out.filter(ImageFilter.GaussianBlur(radius=w * rng.uniform(0.015, 0.03)))
    darkness = rng.uniform(0.08, 0.18)
    out = ImageEnhance.Brightness(out).enhance(darkness)
    out = tint(out, 1.15, 0.85, 0.6)  # warm, like light through fabric
    out = add_noise(out, 6, rng)
    return out, {"zoom": round(zoom, 2), "brightness": round(darkness, 2)}


def effect_compressed(image, rng):
    """Shrunk, saved as a terrible JPEG, then blown back up - blocky."""
    w, h = image.size
    scale = rng.uniform(0.08, 0.15)
    quality = rng.randint(3, 8)
    small = image.resize((max(8, int(w * scale)), max(8, int(h * scale))), Image.BILINEAR)
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    out = Image.open(buffer).convert("RGB").resize((w, h), Image.NEAREST)
    return out, {"scale": round(scale, 2), "jpeg_quality": quality}


def effect_motion_blur(image, rng):
    """Averages many shifted copies along one direction - like camera shake."""
    length = rng.randint(25, 60)  # streak length in pixels
    angle = rng.uniform(0, 180)  # streak direction in degrees
    dx, dy = math.cos(math.radians(angle)), math.sin(math.radians(angle))

    arr = np.asarray(image, dtype=np.float32)
    h, w = arr.shape[:2]
    # Pad the edges (copying the edge pixels) so the shifts don't wrap around.
    pad = length
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    total = np.zeros_like(arr)
    for i in range(length):
        offset = i - length / 2
        sx, sy = int(round(offset * dx)), int(round(offset * dy))
        total += padded[pad + sy : pad + sy + h, pad + sx : pad + sx + w]
    out = Image.fromarray(np.clip(total / length, 0, 255).astype(np.uint8))
    return out, {"length_px": length, "angle_deg": round(angle, 1)}


def effect_too_dark(image, rng):
    """Nearly black with grain, like an underexposed night shot."""
    darkness = rng.uniform(0.06, 0.15)
    out = ImageEnhance.Brightness(image).enhance(darkness)
    out = add_noise(out, 5, rng)
    return out, {"brightness": round(darkness, 2)}


def effect_washed_out(image, rng):
    """Far too bright, flat contrast, like an overexposed shot."""
    brightness = rng.uniform(1.8, 2.4)
    contrast = rng.uniform(0.35, 0.55)
    out = ImageEnhance.Contrast(image).enhance(contrast)
    out = ImageEnhance.Brightness(out).enhance(brightness)
    return out, {"brightness": round(brightness, 2), "contrast": round(contrast, 2)}


EFFECT_FUNCTIONS = {
    "finger": effect_finger,
    "pocket": effect_pocket,
    "compressed": effect_compressed,
    "motion_blur": effect_motion_blur,
    "too_dark": effect_too_dark,
    "washed_out": effect_washed_out,
}


# --- Main ----------------------------------------------------------------------


def load_clean_sources() -> list[dict]:
    """Manifest entries from clean topics whose file actually exists."""
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"No manifest at {MANIFEST_PATH} - run fetch_images.py first.")
    entries = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    clean = []
    for entry in entries:
        topic = entry.get("topic", "").lower()
        if any(word in topic for word in MESSY_TOPIC_WORDS):
            continue
        path = PROJECT_ROOT / entry["file"]
        if not path.exists():
            path = SOURCE_DIR / Path(entry["file"]).name  # in case "file" is just a name
        if path.exists():
            clean.append({**entry, "_path": path})
    if not clean:
        raise SystemExit("No clean source images found in the manifest.")
    return clean


def main() -> None:
    rng = random.Random(SEED)
    sources = load_clean_sources()
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"{len(sources)} clean source images from {len({s['topic'] for s in sources})} topics")

    manifest = []
    for effect in EFFECTS:
        # Different sources for each effect where possible, so the same photo
        # doesn't show up damaged six different ways.
        picks = rng.sample(sources, min(IMAGES_PER_EFFECT, len(sources)))
        for n, source in enumerate(picks, start=1):
            with Image.open(source["_path"]) as original:
                image = original.convert("RGB")
            image.thumbnail((MAX_SIDE, MAX_SIDE))
            damaged, settings = EFFECT_FUNCTIONS[effect](image, rng)

            out_path = OUTPUT_DIR / f"{effect}_{n}.jpg"
            damaged.save(out_path, "JPEG", quality=90)
            manifest.append(
                {
                    "file": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "effect": effect,
                    "settings": settings,
                    "source_file": source["file"],
                    "source_topic": source.get("topic"),
                    "source_url": source.get("source_url"),
                    "license": f"Modified from source; original license: {source.get('license')}",
                    "author": source.get("author"),
                }
            )
        print(f"  {effect}: {len(picks)} images")

    OUTPUT_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Done: {len(manifest)} images in {OUTPUT_DIR}, manifest at {OUTPUT_MANIFEST_PATH}")


if __name__ == "__main__":
    main()
