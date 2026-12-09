# features.csv — what the extraction step must produce

`train_head.py` takes one CSV. Build it on the machine with the images; no
images need to leave it. One row per labelled image.

## Required columns

| Column | What |
|---|---|
| `filename` | image filename (for joining results back) |
| `label` | `delete` or `keep` (also accepts 1 / 0) |
| `emb_0` … `emb_511` | the CLIP **image** embedding, L2-normalised |

Use the same CLIP model the app uses (`clip-vit-base-patch32`), the same
preprocessing, and **apply EXIF orientation before encoding** — otherwise the
embeddings carry the sideways-image bug.

## Strongly recommended

| Column | Where it comes from |
|---|---|
| `app_category` | the category the app currently assigns (for error analysis) |
| `app_shown` | 1 if the app currently surfaces it, else 0 |

## Numeric features (the ablation tests whether they help)

| Column | Source |
|---|---|
| `laplacian_variance` | Stage 1 blur measure, already computed |
| `dark_frac` | Stage 1 exposure: fraction of near-black pixels |
| `bright_frac` | Stage 1 exposure: fraction of near-white pixels |
| `pixels` | width × height |
| `aspect_ratio` | width / height |
| `has_exif` | 1 if EXIF holds a camera Make or Model, else 0 |

`has_exif` is **not** currently computed anywhere in the app — it needs adding
(PIL `Image.getexif()`, tags 271 `Make` / 272 `Model`). It is the only signal
that directly distinguishes a camera original from a received or downloaded
image, which is the category sitting at 81% precision.

Any missing numeric column is skipped with a note; the script still runs.

## Important

- **Exclude duplicates.** They are decided before CLIP runs and have no
  embedding in the pipeline.
- **Exclude the uncertain images** from this file. Put them in a second CSV
  with the same columns (label can be anything) and pass it as `--uncertain`.
- Embeddings must be from the *image* encoder, not the text encoder.

## Running

```bash
python train_head.py features.csv --out results/ \
    --uncertain uncertain.csv \
    --baseline-precision 0.817 \
    --baseline-recall 0.758 \
    --baseline-shown 142
```

## What it reports

1. **Class balance** and base rate.
2. **Ablation** — average precision with CLIP embeddings alone vs with the
   numeric features appended. Tells you whether the numeric features earn
   their place.
3. **Like-for-like comparison** against the current app, at matched recall and
   at matched number shown.
4. **Precision/recall trade-off** — what recall you keep at 85/90/95/98%
   precision, and how many images each shows.
5. **Learning curve** — average precision against training-set size, with a
   variance band, plus the slope of the last step. A near-zero slope means more
   labelling will not help.
6. **Errors grouped by the app's category** — where the head fails.
7. **Scores for the uncertain images** — if they cluster near 0.5, the model
   shares your uncertainty, which is the expected and desirable result.

All methodology details that are easy to get wrong are handled: the scaler is
fitted inside each CV fold (no leakage), CLIP dimensions are passed through
unscaled, splits are stratified, and the learning curve keeps the test folds
fixed while only the training size varies.
