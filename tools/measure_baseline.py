"""Measures the CURRENT app (priority-walk rule + classifier head) against
hand labels.

Labels come from the folder each image sits in (any other subfolder is
ignored):
    <folder>/Delete/...  -> you'd delete it
    <folder>/Keep/...    -> you'd keep it
The default <folder> is Train_test_images/ in the project root (git-ignored:
labelled images never go into version control).

Runs the app's REAL scan pipeline (Tier 1 pre-filter, CLIP worker processes,
face check, closed-eyes check) on the whole folder, no GUI, then reports:
  - precision: of the images the app SHOWS, the fraction you labelled delete
  - recall:    of the images you labelled delete, the fraction the app shows
  - precision per predicted category (which categories cause false positives)
  - every false positive (shown, but you keep it) with category and p_delete
and writes diagnostics/baseline_eval_<timestamp>.csv with one row per image.

"Shown" = the decision is one of the results table's default categories
(all ticked in the dialog), or UNCLASSIFIED because processing failed.
Low-confidence UNCLASSIFIED is kept.

p_delete is NOT part of the old rule - it's computed here on the side, for
false positives only, as a diagnostic: the total probability CLIP gives the
delete-side categories (SHOWN_CLIP_CATEGORIES), using the same softmax over
per-category best scores the app uses. It ignores the rotation retry and
face check, and for images Tier 1 decided before CLIP (no margins) it's what
CLIP WOULD have said.

The classifier head (app/head.py) is applied exactly as in the app: an image
the app would show is kept if head.rejects() says so. head_score and
head_rejected are written for every image.

Usage: .venv\\Scripts\\python.exe tools\\measure_baseline.py [--head on|off] [--folder <path>]
       (--head default: config.USE_HEAD)
"""

import csv
import queue
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import classifier, config, head, report, scanner  # noqa: E402

# --head on|off overrides config.USE_HEAD for this run. Only the shown/kept
# rule reads it (head_score is always computed), so it's set here in the
# main process; the CLIP worker processes don't need it.
if "--head" in sys.argv:
    config.USE_HEAD = sys.argv[sys.argv.index("--head") + 1].lower() == "on"
from app.image_io import open_upright  # noqa: E402
from app.worker import ClassificationWorker  # noqa: E402

FOLDER = PROJECT_ROOT / "Train_test_images"
if "--folder" in sys.argv:
    FOLDER = Path(sys.argv[sys.argv.index("--folder") + 1]).resolve()

# Only Delete/ and Keep/ are labelled. The folder may also hold other
# subfolders (e.g. duplicates, uncertain); leave them out of the scan entirely (not
# just the report), so duplicate grouping sees the same images as the
# original baseline run. The worker lists images with scanner.scan_folder,
# so wrap that function to drop everything outside Delete/Keep.
_original_scan_folder = scanner.scan_folder


def _labelled_only(folder, recursive=False):
    return [
        p for p in _original_scan_folder(folder, recursive=recursive)
        if Path(p).relative_to(FOLDER).parts[0].lower() in ("delete", "keep")
    ]


scanner.scan_folder = _labelled_only

# The results table's default categories (ui/dialogs.DEFAULT_CATEGORIES).
# UNCLASSIFIED is shown only for processing failures (error set); a
# low-confidence UNCLASSIFIED is kept (see ui/results_view.add_row).
SHOWN_DECISIONS = classifier.SHOWN_CLIP_CATEGORIES | {"DUPLICATE", "CLOSED_EYES"}


def is_shown(r) -> bool:
    """Same rule as ui/results_view.add_row: a shown category (or a
    processing failure), unless the classifier head vetoes it."""
    app_shows = r.decision in SHOWN_DECISIONS or (r.decision == "UNCLASSIFIED" and r.error is not None)
    return app_shows and not head.rejects(r.decision, r.head_score)


def label_of(path: str) -> str:
    """'delete' or 'keep', from the top-level folder under FOLDER."""
    top = Path(path).relative_to(FOLDER).parts[0].lower()
    assert top in ("delete", "keep"), f"image outside Delete/Keep: {path}"
    return top


def run_scan() -> list[classifier.ClassificationResult]:
    results_path = Path(tempfile.mkdtemp()) / "results.jsonl"
    q: "queue.Queue" = queue.Queue()
    worker = ClassificationWorker(
        source_folder=FOLDER,
        recursive=True,  # Delete/ and Keep/ are subfolders
        progress_queue=q,
        results_path=results_path,
        resume=False,
        use_cache=False,  # same as the app: always classify from scratch
    )
    started = time.time()
    worker.start()
    while True:
        event = q.get()
        if event.kind == "result" and event.data["index"] % 50 == 0:
            print(f"  {event.data['index']}/{event.data['total']}", flush=True)
        if event.kind in ("done", "cancelled", "error"):
            break
    worker.join()
    if event.kind != "done":
        sys.exit(f"Scan ended with {event.kind}: {event.data.get('message', '')}")
    rows = report.load_jsonl(results_path)
    print(f"Scanned {len(rows)} images in {time.time() - started:.0f}s")
    return rows


def p_delete_for(paths: list[str]) -> dict[str, float]:
    """Diagnostic p_delete per image (see module docstring)."""
    import torch

    from app import model_manager

    model, processor = model_manager.get_clip()
    out = {}
    for path in paths:
        image, _ = open_upright(path)
        image = classifier._crop_bottom(image.convert("RGB"), config.CLIP_BOTTOM_CROP_FRACTION)
        inputs = processor(text=classifier._ALL_TEXTS, images=image, return_tensors="pt", padding=True)
        with torch.no_grad():
            logits = model(**inputs).logits_per_image[0].tolist()
        best: dict[str, float] = {}
        for category, raw in zip(classifier._ALL_CATEGORIES, logits):
            best[category] = max(best.get(category, raw), raw)
        cats = list(best)
        probs = torch.tensor([best[c] for c in cats]).softmax(dim=0).tolist()
        out[path] = sum(p for c, p in zip(cats, probs) if c in classifier.SHOWN_CLIP_CATEGORIES)
    return out


def pct(a: int, b: int) -> str:
    return f"{a}/{b} = {a / b:.1%}" if b else f"{a}/0 = n/a"


def main() -> None:
    print(f"Measuring the current app on {FOLDER}")
    rows = run_scan()

    data = [
        {
            "filename": r.filename,
            "path": r.path,
            "label": label_of(r.path),
            "decision": r.decision,
            "shown": is_shown(r),
            "clip_scored": r.margin_top2 is not None,
            "margin_show": r.margin_show,
            "head_score": r.head_score,
            "head_rejected": head.rejects(r.decision, r.head_score),
            "reason": r.reason,
        }
        for r in rows
    ]
    print(f"Classifier head: USE_HEAD={config.USE_HEAD}, threshold {config.HEAD_THRESHOLD}")
    vetoed = [d for d in data if d["head_rejected"]
              and (d["decision"] in SHOWN_DECISIONS)]
    print(f"  images the app would show but the head kept: {len(vetoed)}")
    for d in vetoed:
        print(f"    {d['filename']}  [{d['label']}]  {d['decision']}  head_score {d['head_score']:.3f}")

    shown = [d for d in data if d["shown"]]
    deletes = [d for d in data if d["label"] == "delete"]
    tp = [d for d in shown if d["label"] == "delete"]
    fp = [d for d in shown if d["label"] == "keep"]

    print(f"\nLabels: {len(deletes)} delete, {len(data) - len(deletes)} keep  "
          f"(app shows {len(shown)} of {len(data)})")
    print(f"\n=== PRECISION (shown images you labelled delete): {pct(len(tp), len(shown))}")
    print(f"=== RECALL    (delete images the app shows):      {pct(len(tp), len(deletes))}")

    print("\n=== Precision by predicted category (shown categories) ===")
    print(f"  {'category':28s} {'shown':>5} {'delete':>6} {'keep(FP)':>8}  precision")
    for cat in sorted({d["decision"] for d in shown}, key=lambda c: -sum(d["decision"] == c for d in shown)):
        in_cat = [d for d in shown if d["decision"] == cat]
        n_del = sum(d["label"] == "delete" for d in in_cat)
        print(f"  {cat:28s} {len(in_cat):5d} {n_del:6d} {len(in_cat) - n_del:8d}  {n_del / len(in_cat):.0%}")

    print("\n=== Where the missed deletes went (labelled delete, app keeps) ===")
    missed = [d for d in deletes if not d["shown"]]
    for cat in sorted({d["decision"] for d in missed}, key=lambda c: -sum(d["decision"] == c for d in missed)):
        print(f"  {cat:28s} {sum(d['decision'] == cat for d in missed):4d}")

    # Diagnostic p_delete for the false positives.
    print(f"\nComputing p_delete for {len(fp)} false positives...")
    pd = p_delete_for([d["path"] for d in fp])
    for d in data:
        d["p_delete"] = pd.get(d["path"])

    print("\n=== FALSE POSITIVES (shown, but you labelled keep) ===")
    print(f"  {'category':28s} {'p_delete':>8}  {'margin_show':>11}  filename   [* = decided by Tier 1, before CLIP]")
    for d in sorted(fp, key=lambda d: (d["decision"], -d["p_delete"])):
        ms = "" if d["margin_show"] is None else f"{d['margin_show']:+.4f}"
        star = "" if d["clip_scored"] else " *"
        print(f"  {d['decision']:28s} {d['p_delete']:8.4f}  {ms:>11}  {d['filename']}{star}")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    head_tag = "head-on" if config.USE_HEAD else "head-off"
    out = config.DIAGNOSTICS_DIR / f"baseline_eval_{stamp}_{head_tag}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["filename", "path", "label", "decision", "shown", "clip_scored", "margin_show",
              "head_score", "head_rejected", "p_delete", "reason"]
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)
    print(f"\nPer-image CSV: {out}")


if __name__ == "__main__":
    # Required on Windows: the CLIP worker processes re-import this file.
    main()
