"""Builds features.csv (and optionally uncertain.csv) for train_head.py.

See FEATURES.md for the column spec. Run with the APP's environment (it
needs the app's CLIP model, torch and transformers):

    .venv\\Scripts\\python.exe extract_features.py <app_eval.csv> --out <folder>
        [--uncertain-dir <folder of unsure images>]

<app_eval.csv> is the per-image CSV from tools/measure_baseline.py (the
current app's decision for every image). It supplies label (from the
Delete/Keep folder), app_category and app_shown, and says which images are
DUPLICATEs - those are excluded, as FEATURES.md asks (decided before CLIP).

Every number is computed exactly the way the app computes it:
  - images are opened with image_io.open_upright, so EXIF Orientation is
    applied first (no sideways embeddings)
  - CLIP input: RGB, bottom CLIP_BOTTOM_CROP_FRACTION cropped off, then the
    app's own CLIP processor (same model: config.CLIP_MODEL_NAME)
  - laplacian_variance / dark_frac / bright_frac: prefilter.py's own
    functions on its own shrunken greyscale copy
Embeddings come from the IMAGE encoder (projected, 512 numbers), L2-normalised.
A self-check on the first image proves they're the vectors behind the app's
CLIP scores: 100 x (image embedding . text embedding) must reproduce them.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from PIL import Image

from app import classifier, config, model_manager, prefilter
from app.image_io import open_upright

EXIF_MAKE, EXIF_MODEL = 271, 272
NUMERIC = ["laplacian_variance", "dark_frac", "bright_frac", "pixels", "aspect_ratio", "has_exif"]
EMB_DIM = 512


def has_camera_exif(path: Path) -> int:
    """1 if the file's EXIF names a camera Make or Model, else 0. A camera
    original almost always has these; received/downloaded images usually
    have them stripped."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
        return int(any(str(exif.get(tag, "")).strip(" \x00") for tag in (EXIF_MAKE, EXIF_MODEL)))
    except Exception:
        return 0


def _as_tensor(output) -> torch.Tensor:
    """get_image_features/get_text_features return a plain tensor in older
    transformers and an output object (embedding in pooler_output) in 5.x."""
    return output if isinstance(output, torch.Tensor) else output.pooler_output


def image_embedding(clip, image: Image.Image) -> torch.Tensor:
    """L2-normalised CLIP image embedding of an already-upright RGB image,
    preprocessed exactly like classifier.analyze_image."""
    model, processor = clip
    cropped = classifier._crop_bottom(image, config.CLIP_BOTTOM_CROP_FRACTION)
    pixels = processor(images=cropped, return_tensors="pt")["pixel_values"]
    with torch.no_grad():
        emb = _as_tensor(model.get_image_features(pixel_values=pixels))[0]
    assert emb.shape == (EMB_DIM,), f"unexpected embedding shape {tuple(emb.shape)}"
    return emb / emb.norm()


def self_check(clip, image: Image.Image) -> None:
    """Proves the embedding is the one behind the app's CLIP scores: the
    app's logits must equal logit_scale x (image emb . text emb)."""
    model, processor = clip
    cropped = classifier._crop_bottom(image, config.CLIP_BOTTOM_CROP_FRACTION)
    inputs = processor(text=classifier._ALL_TEXTS, images=cropped, return_tensors="pt", padding=True)
    with torch.no_grad():
        app_logits = model(**inputs).logits_per_image[0]
        text = _as_tensor(model.get_text_features(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]))
    text = text / text.norm(dim=-1, keepdim=True)
    ours = model.logit_scale.exp() * (text @ image_embedding(clip, image))
    diff = (ours - app_logits).abs().max().item()
    print(f"Self-check: embedding reproduces the app's CLIP scores (max diff {diff:.2e})")
    if diff > 1e-3:
        sys.exit("Self-check FAILED - embedding doesn't match the app's CLIP pipeline.")


def features_for(clip, path: Path) -> dict:
    image, _ = open_upright(path)  # EXIF Orientation applied
    with image:
        rgb = image.convert("RGB")
        gray = prefilter._prefilter_gray(image)
        dark, bright = prefilter._exposure_fractions(gray)
        width, height = image.size
        row = {
            "laplacian_variance": prefilter._laplacian_variance(gray),
            "dark_frac": dark,
            "bright_frac": bright,
            "pixels": width * height,
            "aspect_ratio": width / height,
            "has_exif": has_camera_exif(path),
        }
    emb = image_embedding(clip, rgb).tolist()
    row.update({f"emb_{i}": v for i, v in enumerate(emb)})
    return row


def write_csv(rows: list[dict], path: Path) -> None:
    fields = ["filename", "label", "app_category", "app_shown"] + NUMERIC + [f"emb_{i}" for i in range(EMB_DIM)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("app_eval_csv", help="per-image CSV from tools/measure_baseline.py")
    ap.add_argument("--out", required=True, help="folder for features.csv / uncertain.csv")
    ap.add_argument("--uncertain-dir", default=None, help="folder of the images you were unsure about")
    ap.add_argument("--uncertain-only", action="store_true",
                    help="only (re)build uncertain.csv; leave features.csv as it is")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.uncertain_only:
        if not args.uncertain_dir:
            sys.exit("--uncertain-only needs --uncertain-dir")
        write_uncertain(model_manager.get_clip(), Path(args.uncertain_dir), out)
        return

    with open(args.app_eval_csv, newline="", encoding="utf-8-sig") as f:
        app_rows = list(csv.DictReader(f))
    duplicates = [r for r in app_rows if r["decision"] == "DUPLICATE"]
    keep_rows = [r for r in app_rows if r["decision"] != "DUPLICATE"]
    print(f"{len(app_rows)} images in the app evaluation; excluding {len(duplicates)} DUPLICATE(s):")
    for r in duplicates:
        print(f"  {r['label']:6s} {r['filename']}")

    clip = model_manager.get_clip()
    first, _ = open_upright(keep_rows[0]["path"])
    self_check(clip, first.convert("RGB"))

    rows = []
    for i, r in enumerate(keep_rows, start=1):
        rows.append({
            "filename": r["filename"],
            "label": r["label"],
            "app_category": r["decision"],
            "app_shown": int(r["shown"] == "True"),
            **features_for(clip, Path(r["path"])),
        })
        if i % 50 == 0:
            print(f"  {i}/{len(keep_rows)}", flush=True)
    write_csv(rows, out / "features.csv")

    if args.uncertain_dir:
        write_uncertain(clip, Path(args.uncertain_dir), out)


def write_uncertain(clip, folder: Path, out: Path) -> None:
    """uncertain.csv: same columns as features.csv for the images you were
    unsure about (FEATURES.md keeps them out of training)."""
    from app import scanner

    unsure = scanner.scan_folder(folder, recursive=True)
    write_csv(
        # label is ignored for these; "unknown" (not blank) so pandas
        # reads it as text - an all-blank column breaks train_head's load.
        [{"filename": p.name, "label": "unknown", "app_category": "", "app_shown": "",
          **features_for(clip, p)} for p in unsure],
        out / "uncertain.csv",
    )


if __name__ == "__main__":
    main()
