#!/usr/bin/env python3
"""
Train a classifier head on CLIP embeddings to predict keep vs delete.

Input: a CSV produced on your machine (see FEATURES.md / the spec below).
Output: baseline comparison, learning curve, ablation, error breakdown.

Run:  python train_head.py features.csv --out results/
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     learning_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             precision_score, recall_score)

SEED = 0
NUMERIC = ["laplacian_variance", "dark_frac", "bright_frac",
           "pixels", "aspect_ratio", "has_exif"]


# ---------------------------------------------------------------- data

def load(path):
    df = pd.read_csv(path)

    emb_cols = sorted([c for c in df.columns if c.startswith("emb_")],
                      key=lambda c: int(c.split("_")[1]))
    if not emb_cols:
        raise SystemExit("No emb_* columns found. See the CSV spec.")

    missing = [c for c in ["filename", "label"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")

    # label: 1 = delete, 0 = keep. Accepts "delete"/"keep" or 1/0.
    if not pd.api.types.is_numeric_dtype(df["label"]):
        df["label"] = (df["label"].astype(str).str.strip().str.lower()
                       .isin(["delete", "del", "d", "1", "true"])).astype(int)
    else:
        df["label"] = df["label"].astype(int)

    numeric = [c for c in NUMERIC if c in df.columns]
    if len(numeric) < len(NUMERIC):
        print(f"  note: numeric columns present: {numeric}")

    return df, emb_cols, numeric


def build_model(emb_cols, numeric):
    """
    CLIP embeddings are already unit-normalised, so they are passed through
    untouched. Only the numeric features are standardised -- and the scaler
    lives INSIDE the pipeline so it is fitted on training folds only.
    """
    transformers = [("emb", "passthrough", emb_cols)]
    if numeric:
        transformers.append(("num", StandardScaler(), numeric))

    return Pipeline([
        ("features", ColumnTransformer(transformers)),
        ("clf", LogisticRegression(max_iter=5000,
                                   class_weight="balanced",
                                   C=1.0,
                                   random_state=SEED)),
    ])


# ------------------------------------------------------- evaluation


def oof_scores(model, X, y, cv):
    """Out-of-fold predicted probabilities: every image scored by a model
    that never saw it during training."""
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]


def precision_at_recall(y, scores, target_recall):
    """Highest precision achievable at or above a given recall."""
    prec, rec, thr = precision_recall_curve(y, scores)
    ok = rec >= target_recall
    if not ok.any():
        return None, None, None
    i = np.argmax(prec[ok])
    idx = np.where(ok)[0][i]
    threshold = thr[idx] if idx < len(thr) else thr[-1]
    return prec[idx], rec[idx], threshold


def precision_at_n_shown(y, scores, n):
    """Precision if we show the n highest-scoring images."""
    order = np.argsort(-scores)[:n]
    shown = np.zeros(len(y), bool)
    shown[order] = True
    return (precision_score(y, shown, zero_division=0),
            recall_score(y, shown, zero_division=0),
            scores[order].min())


# ------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--baseline-precision", type=float, default=0.817)
    ap.add_argument("--baseline-recall", type=float, default=0.758)
    ap.add_argument("--baseline-shown", type=int, default=142)
    ap.add_argument("--uncertain", default=None,
                    help="optional CSV of the images you were unsure about")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    df, emb_cols, numeric = load(args.csv)

    y = df["label"].to_numpy()
    print(f"\n{len(df)} images | delete={y.sum()} ({y.mean():.1%}) "
          f"keep={len(y)-y.sum()} | base rate {y.mean():.1%}")

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    # ---- ablation: embeddings only vs embeddings + numeric -------------
    print("\n=== Ablation ===")
    results = {}
    for name, nums in [("CLIP only", []), ("CLIP + numeric", numeric)]:
        if name == "CLIP + numeric" and not nums:
            continue
        cols = emb_cols + nums
        model = build_model(emb_cols, nums)
        scores = oof_scores(model, df[cols], y, cv)
        ap_score = average_precision_score(y, scores)
        results[name] = {"scores": scores, "ap": ap_score}
        print(f"  {name:16}  average precision = {ap_score:.3f}")

    best = max(results, key=lambda k: results[k]["ap"])
    scores = results[best]["scores"]
    print(f"  -> using '{best}' for the comparisons below")

    # ---- like-for-like against the current app -------------------------
    print("\n=== Classifier head vs current app ===")
    print(f"  current app:        precision {args.baseline_precision:.1%}  "
          f"recall {args.baseline_recall:.1%}  ({args.baseline_shown} shown)")

    p, r, t = precision_at_recall(y, scores, args.baseline_recall)
    if p is not None:
        print(f"  head @ same recall: precision {p:.1%}  recall {r:.1%}  "
              f"(threshold {t:.3f})")

    p2, r2, t2 = precision_at_n_shown(y, scores, args.baseline_shown)
    print(f"  head @ {args.baseline_shown} shown:  precision {p2:.1%}  "
          f"recall {r2:.1%}  (threshold {t2:.3f})")

    # ---- what precision costs in recall --------------------------------
    print("\n=== Precision / recall trade-off ===")
    print("  target precision | achievable recall | threshold | n shown")
    prec, rec, thr = precision_recall_curve(y, scores)
    for target in (0.85, 0.90, 0.95, 0.98):
        ok = prec[:-1] >= target
        if ok.any():
            i = np.where(ok)[0][np.argmax(rec[:-1][ok])]
            n = int((scores >= thr[i]).sum())
            print(f"       {target:.0%}        |      {rec[i]:.1%}       "
                  f"|   {thr[i]:.3f}   |   {n}")
        else:
            print(f"       {target:.0%}        |   not reachable")

    # ---- learning curve ------------------------------------------------
    print("\n=== Learning curve ===")
    model = build_model(emb_cols, numeric if best != "CLIP only" else [])
    cols = emb_cols + (numeric if best != "CLIP only" else [])
    sizes = [50, 100, 200, 300, 400]
    sizes = [s for s in sizes if s < len(df) * 0.8] + [int(len(df) * 0.8)]

    train_sizes, train_sc, val_sc = learning_curve(
        model, df[cols], y,
        train_sizes=sizes, cv=cv,
        scoring="average_precision", n_jobs=-1, random_state=SEED,
    )
    for n, v in zip(train_sizes, val_sc):
        print(f"  n={n:4d}   AP = {v.mean():.3f} ± {v.std():.3f}")

    plt.figure(figsize=(7, 4.5))
    m, s = val_sc.mean(1), val_sc.std(1)
    plt.plot(train_sizes, m, "o-", color="#c9752f", label="validation")
    plt.fill_between(train_sizes, m - s, m + s, color="#c9752f", alpha=.18)
    plt.axhline(y.mean(), ls="--", color="#8d96a2",
                label=f"base rate ({y.mean():.1%})")
    plt.xlabel("training images"); plt.ylabel("average precision")
    plt.title("Does more labelling help?")
    plt.legend(); plt.grid(alpha=.25); plt.tight_layout()
    plt.savefig(out / "learning_curve.png", dpi=160)
    print(f"  plot -> {out / 'learning_curve.png'}")

    slope = (m[-1] - m[-2]) / (train_sizes[-1] - train_sizes[-2]) * 100
    print(f"  slope over the last step: {slope:+.4f} AP per 100 images")
    print("  (near zero => more labels will not help much)")

    # ---- errors, grouped by the app's own category ---------------------
    thr_used = t2
    df = df.copy()                      # de-fragment before adding columns
    df["head_score"] = scores
    df["head_shows"] = (scores >= thr_used).astype(int)

    if "app_category" in df.columns:
        print(f"\n=== Head's errors by the app's category "
              f"(threshold {thr_used:.3f}) ===")
        fp = df[(df.head_shows == 1) & (df.label == 0)]
        fn = df[(df.head_shows == 0) & (df.label == 1)]
        print(f"  false positives ({len(fp)}):")
        for cat, n in fp["app_category"].value_counts().items():
            print(f"    {cat:30} {n}")
        print(f"  false negatives ({len(fn)}):")
        for cat, n in fn["app_category"].value_counts().items():
            print(f"    {cat:30} {n}")

    df[["filename", "label", "head_score", "head_shows"] +
       (["app_category"] if "app_category" in df.columns else [])] \
        .sort_values("head_score", ascending=False) \
        .to_csv(out / "head_scores.csv", index=False)

    # ---- the images you were unsure about ------------------------------
    if args.uncertain:
        unc, ucols, unums = load(args.uncertain)
        final = build_model(emb_cols, numeric if best != "CLIP only" else [])
        final.fit(df[cols], y)
        us = final.predict_proba(unc[emb_cols +
                                     (numeric if best != "CLIP only" else [])])[:, 1]
        print("\n=== Your 'unsure' images ===")
        print(f"  mean score {us.mean():.3f}, "
              f"{(np.abs(us - .5) < .2).mean():.0%} within 0.3-0.7")
        print("  (clustered near 0.5 = the model shares your uncertainty)")
        pd.DataFrame({"filename": unc["filename"], "score": us}) \
            .to_csv(out / "uncertain_scores.csv", index=False)

    json.dump({k: float(v["ap"]) for k, v in results.items()},
              open(out / "summary.json", "w"), indent=2)
    print(f"\nWritten to {out}/\n")


if __name__ == "__main__":
    main()
