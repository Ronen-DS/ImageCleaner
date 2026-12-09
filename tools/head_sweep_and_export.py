"""Classifier head: threshold sweep against the CURRENT app, and export of
the final head into app/config.py.

Run with the training environment (requirements-train.txt):
    .venv-train\\Scripts\\python.exe tools\\head_sweep_and_export.py <app_eval.csv>            (sweep only)
    .venv-train\\Scripts\\python.exe tools\\head_sweep_and_export.py <app_eval.csv> --export   (also write config.py)

<app_eval.csv> is the per-image CSV written by tools/measure_baseline.py
(run with --head off, so the sweep sees what the app shows WITHOUT the head).
Options: --features (default diagnostics/head/features.csv, from
extract_features.py) and --labels (default labels/labels.csv).

Head = LogisticRegression(C=1, class_weight="balanced") on the 512-d CLIP
image embedding ONLY (L2-normalised, from extract_features.py) - the
"CLIP only" model of train_head.py. Numeric and face features are left
out: both ablations showed they hurt.

Training labels = the labels CSV (columns filename, label = keep/delete).
features.csv rows whose label disagrees with it (an image re-labelled after
the features were extracted) are dropped.

The sweep uses OUT-OF-FOLD scores (each image scored by a model that never
saw it), simulating the app's rule:
    shown = app_shows AND (head_score is None OR category exempt OR head_score >= T)
head_score is None for images the app decides before CLIP (Tier 1: blur,
exposure, duplicates) - there's no CLIP embedding for them in the app, so
the head can't act on them. That's the clip_scored column of the eval CSV.

--export trains on ALL labelled images and rewrites the block between
"# BEGIN GENERATED HEAD" and "# END GENERATED HEAD" in app/config.py
(HEAD_COEFFICIENTS, HEAD_INTERCEPT). HEAD_THRESHOLD / USE_HEAD are set by
hand, outside that block. In-sample scores of the exported head are saved to
diagnostics/head/final_head_insample.csv, to check the app's wiring against.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
HEAD = ROOT / "diagnostics" / "head"
CONFIG = ROOT / "app" / "config.py"

# Command-line arguments (see the module docstring).
parser = argparse.ArgumentParser()
parser.add_argument("app_eval", help="per-image CSV from tools/measure_baseline.py --head off")
parser.add_argument("--features", default=str(HEAD / "features.csv"))
parser.add_argument("--labels", default=str(ROOT / "labels" / "labels.csv"))
parser.add_argument("--export", action="store_true", help="also write the trained head into app/config.py")
args = parser.parse_args()
APP_EVAL = Path(args.app_eval)
SEED = 0
THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
# Must match config.HEAD_EXEMPT_CATEGORIES: categories the head never vetoes.
EXEMPT = {"CLOSED_EYES"}


def make_model():
    return LogisticRegression(max_iter=5000, class_weight="balanced", C=1.0, random_state=SEED)


# ------------------------------------------------------------------ data
labels = pd.read_csv(args.labels, encoding="utf-8-sig")
labelled = set(zip(labels.filename, labels.label))
feat = pd.read_csv(args.features)
before = len(feat)
feat = feat[[(f, l) in labelled for f, l in zip(feat.filename, feat.label)]].reset_index(drop=True)
print(f"features: {before} rows -> {len(feat)} after matching the labels file")

app = pd.read_csv(APP_EVAL, encoding="utf-8-sig")
assert feat.filename.is_unique and app.filename.is_unique
df = feat.merge(app[["filename", "decision", "shown", "clip_scored"]], on="filename", validate="1:1")
assert len(df) == len(feat) == len(app), "features and app run cover different images"
emb = [f"emb_{i}" for i in range(512)]
X = df[emb].to_numpy()
y = (df.label == "delete").to_numpy().astype(int)
app_shown = df.shown.astype(str).eq("True").to_numpy()
head_applies = df.clip_scored.astype(str).eq("True").to_numpy() & ~df.decision.isin(EXEMPT).to_numpy()
print(f"{len(df)} labelled images: {y.sum()} delete, {len(y) - y.sum()} keep")
print(f"app shows {app_shown.sum()}; head can act on {(app_shown & head_applies).sum()} of them "
      f"(the rest were decided before CLIP, or are exempt: {sorted(EXEMPT)})")


def oof_scores(seed):
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(make_model(), X, y, cv=cv, method="predict_proba")[:, 1]


def evaluate(shown):
    tp = int((shown & (y == 1)).sum())
    n = int(shown.sum())
    return tp / n, tp / y.sum(), n


base_p, base_r, base_n = evaluate(app_shown)
scores = oof_scores(SEED)
other_seeds = [oof_scores(s) for s in range(1, 5)]

print(f"\nBaseline (current app, no head): precision {base_p:.1%}  recall {base_r:.1%}  shown {base_n}")
print("\nThreshold sweep, out-of-fold (seed 0); last column = precision/recall range over 5 CV seeds")
print(f"  {'T':>4} | {'shown':>5} | {'precision':>9} | {'recall':>6} | {'FP removed':>10} | {'deletes lost':>12} | 5-seed range")
for t in THRESHOLDS:
    shown = app_shown & (~head_applies | (scores >= t))
    p, r, n = evaluate(shown)
    fp_removed = int((app_shown & ~shown & (y == 0)).sum())
    lost = int((app_shown & ~shown & (y == 1)).sum())
    ranges = [evaluate(app_shown & (~head_applies | (s >= t)))[:2] for s in [scores] + other_seeds]
    ps, rs = [a for a, _ in ranges], [b for _, b in ranges]
    print(f"  {t:4.2f} | {n:5d} | {p:9.1%} | {r:6.1%} | {fp_removed:10d} | {lost:12d} | "
          f"P {min(ps):.1%}-{max(ps):.1%}, R {min(rs):.1%}-{max(rs):.1%}")

print("\nWhat the head removes, per threshold (out-of-fold score in brackets):")
for t in THRESHOLDS:
    gone = app_shown & head_applies & (scores < t)
    fps = [f"{f} ({s:.2f})" for f, s, l in zip(df.filename, scores, y) if l == 0 and gone[df.filename == f].any()]
    tds = [f"{f} ({s:.2f})" for f, s, l in zip(df.filename, scores, y) if l == 1 and gone[df.filename == f].any()]
    print(f"  T={t:.2f}  false positives removed: {', '.join(fps) or '-'}")
    print(f"          real deletes lost:        {', '.join(tds) or '-'}")

print("\nExempt images (head score shown for information only):")
for f, d, s, l in zip(df.filename, df.decision, scores, df.label):
    if d in EXEMPT:
        print(f"  {f}  {d}  label={l}  out-of-fold head score {s:.3f}")

# ---------------------------------------------------------------- export
if args.export:
    final = make_model().fit(X, y)
    coef = final.coef_[0]
    intercept = float(final.intercept_[0])

    lines = ["# BEGIN GENERATED HEAD - written by tools/head_sweep_and_export.py --export.",
             f"# Trained on {len(y)} labelled images ({y.sum()} delete / {len(y) - y.sum()} keep),",
             "# CLIP image embedding only, LogisticRegression(C=1, class_weight='balanced').",
             "# Do not edit by hand - re-run the script instead.",
             "HEAD_COEFFICIENTS = ["]
    for i in range(0, 512, 6):
        lines.append("    " + " ".join(f"{c:.9g}," for c in coef[i:i + 6]))
    lines += ["]", f"HEAD_INTERCEPT = {intercept:.9g}", "# END GENERATED HEAD"]
    block = "\n".join(lines)

    text = CONFIG.read_text(encoding="utf-8")
    pattern = re.compile(r"# BEGIN GENERATED HEAD.*?# END GENERATED HEAD", re.S)
    assert pattern.search(text), "config.py has no GENERATED HEAD markers"
    CONFIG.write_text(pattern.sub(lambda _: block, text), encoding="utf-8")
    print(f"\nExported head to {CONFIG} (intercept {intercept:.4f})")

    insample = final.predict_proba(X)[:, 1]
    HEAD.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"filename": df.filename, "label": df.label, "insample_head_score": insample,
                  "oof_head_score": scores}).to_csv(HEAD / "final_head_insample.csv", index=False)
    print(f"In-sample scores -> {HEAD / 'final_head_insample.csv'}")
