# ImageCleaner

**AI image analysis with a vision-language model, prompt engineering and a personalized
classification head, running fully on-device.**

ImageCleaner analyzes a personal image library and proposes which images to delete: duplicates,
blurred or badly exposed shots, closed eyes, screenshots, downloaded media, documents and other
clutter. It combines a frozen foundation model (OpenAI **CLIP**) used **zero-shot** through
**prompt engineering** with a lightweight **classification head** trained on top of the model's
image embeddings, so that its suggestions adapt to one user's own keep/delete decisions.

All inference runs locally on CPU in a Windows desktop application. No image ever leaves the
machine.

![ImageCleaner architecture](docs/architecture.svg)

> **Data privacy.** This repository contains **no images, no labels and no image filenames**.
> The evaluation set is private. The only artifact derived from it is the trained head itself
> (512 coefficients and one intercept in `app/config.py`), from which no image can be
> reconstructed.

---

## AI techniques at a glance

| Technique | What it does here |
|---|---|
| **Vision-language model (VLM)** | CLIP ViT-B/32 embeds each image and a set of text descriptions into one shared 512-d space; their similarity classifies the image without any task-specific training (zero-shot). |
| **Prompt engineering** | 91 natural-language prompts across 19 categories, refined through systematic error analysis against labelled data. Each change was measured end to end. |
| **Decision logic on model outputs** | A per-category softmax, probability merges between related categories, and a priority hierarchy with calibrated thresholds. When the model is not confident, the image is kept rather than guessed. |
| **Classification head (transfer learning)** | Logistic regression trained on the frozen CLIP image embedding, using the user's own keep/delete labels. Deployed as a *veto gate* on the zero-shot output. |
| **Classical computer vision** | Perceptual hashing (dHash) for near-duplicates, Laplacian-variance blur detection and histogram-based exposure checks, all fast and without AI. |
| **Face analysis** | MediaPipe BlazeFace (face detection) and FaceLandmarker blendshapes (eye-blink and smile scores, head pose) for closed-eye detection and a face-based "sharpness rescue". |
| **Evaluation methodology** | Precision/recall on a hand-labelled set, out-of-fold cross-validation, threshold sweeps, ablations and a strict separation of in-sample and out-of-sample results. |

## 1. Pipeline

1. **Classical computer vision pre-filter.** Near-duplicates (64-bit difference hash, Hamming
   distance ≤ 6; the highest-resolution copy is kept), blur (variance of the Laplacian) and
   exposure (fraction of near-black / near-white pixels). Obvious cases are decided here at a
   fraction of the AI cost.
2. **Zero-shot AI image analysis (CLIP).** One forward pass per image scores all 91 prompts
   together. Each category keeps its best-matching prompt, and a softmax over categories turns
   the scores into probabilities. Related categories can pool probability (for example a person
   in a travel scene), and a priority hierarchy with per-tier thresholds makes the final call.
   Images without an EXIF orientation that look "low quality" are retried at 90/180/270°.
3. **Face analysis.** Runs in a crash-isolated x64 helper process. The largest detected face,
   cropped from the full-resolution image, can overrule a whole-image blur verdict. Images
   classified as `PEOPLE` are checked for closed eyes, with gates on head pitch and smiling.
4. **Classification head.** A deletion candidate from steps 1–3 is shown only if the head
   agrees (`head_score ≥ 0.25`). The head reuses the embedding from step 2, so it costs one dot
   product per image.
5. **Human in the loop.** The user reviews the suggestions in the app, sorts images into
   `_Sorted/<category>` (undoable) or sends them to the Recycle Bin.

Categories proposed for deletion by default: `DUPLICATE`, `CLOSED_EYES`, `LOW_IMAGE_QUALITY`,
`SCREENSHOTS_AND_UI`, `DOWNLOADED_MEDIA_AND_MEMES`, `DOCUMENTS_AND_PAPERWORK`, `NSFW`, `GENERIC`.
The content categories (`PEOPLE`, `ANIMALS`, `SCENERY_AND_TRAVEL`, `ARCHITECTURE`, ...) act as
*absorbers*: their purpose is to attract ordinary images so that they are kept.

## 2. Prompt engineering

The zero-shot classifier is only as good as its text prompts. They were developed with an
error-driven loop:

1. Run the full application on the labelled set.
2. Group the false positives and missed deletions by the category the model chose.
3. Add, narrow or split prompts so that the confused images get a better "home" category
   (for example, adding architecture prompts so landmark images stop falling into `GENERIC`).
4. Re-run end to end and keep the change only if precision improves without losing recall.
   Every change is recorded with its measured effect.

Two lessons came out of this loop. A prompt that is too broad can "steal" images from other
categories (one over-broad artwork prompt pulled people images away from the closed-eyes check
until it was narrowed). And scoring all categories in **one shared softmax** is essential: an
earlier two-stage cascade let categories in different stages win without ever competing.

## 3. Classification head on top of the foundation model

Zero-shot prompts encode a *generic* idea of clutter. What one person actually deletes is
personal. The head learns that difference from the user's own labels, without fine-tuning CLIP.

**Model.**

```
head_score = σ(w · e + b)      e = L2-normalized CLIP image embedding (512-d)
```

This is a logistic regression with C = 1 and balanced class weights. The foundation model stays
frozen; only 513 parameters are learned.

**Why a veto gate and not a replacement.** On its own the head underperforms the zero-shot
system (average precision 0.855, below the app at equal recall): a linear model trained on a
few hundred labels cannot match the knowledge in a hand-built prompt hierarchy. As a *second
opinion* it helps. It may only **keep** an image the zero-shot pipeline would show, and it never
relabels anything. Decisions made without an embedding (the classical pre-filter) or on
full-resolution face crops (`CLOSED_EYES`) are outside its reach by design.

**Training and validation protocol.**
- 466 hand-labelled images (153 delete / 313 keep). Images the labeller was unsure about are
  excluded from training and used separately as a calibration probe.
- Every reported head number is **out-of-fold**: stratified 5-fold cross-validation, so each
  image is scored by a head that never saw it. Stability is checked across 5 random seeds.
- The threshold is chosen by simulating the gate on top of a *real* end-to-end run of the
  application, not on the head in isolation.
- Primary metric: **precision of the suggestions** (a wrong deletion suggestion costs the
  user's trust), with recall reported alongside.

**Ablation: what the head should see** (average precision, out-of-fold):

| head input | AP |
|---|---|
| CLIP image embedding only | **0.855** |
| + numeric features (blur, exposure, size, aspect, EXIF) or face features (3 variants) | 0.799 – 0.842 |

Hand-crafted features *hurt*. The embedding already carries the signal, and extra dimensions add
variance with only a few hundred samples, so the deployed head uses the embedding alone.

**Calibration.** On the images the labeller marked *uncertain* (never used in training), head
scores cluster around 0.5 (median 0.529; 94% within 0.3–0.7, against ~60% for labelled images).
The model is uncertain where the human is.

## 4. Results

Every row is a complete pipeline configuration measured on the same 466 labelled images.
A "real run" is the actual application end to end. "Simulated" means a decision rule replayed
on a real run's stored outputs.

| # | configuration | measured by | precision | recall | shown |
|---|---|---|---|---|---|
| 1 | zero-shot baseline (unclassified images shown) | real run | 81.7% | 75.8% | 142 |
| 2 | classification head **alone** | out-of-fold | AP 0.855; below the app at equal recall | | |
| 3 | #1 + head gate @ 0.35 | simulated | 92.5% | 72.5% | 120 |
| 4 | #3 + unconfident images kept | simulated | 93.6% | 67.3% | 110 |
| 6 | unconfident kept + BlazeFace + prompt fixes (no head) | real run | 87.1% | 70.6% | 124 |
| 8 | #6 + further prompt engineering (no head) | real run | 90.8% | 70.6% | 119 |
| **9** | **#8 + head gate @ 0.25 (current version)** | **out-of-fold** | **92.3%** | **70.6%** | **117** |
| 9a | same, wiring check | real run, in-sample | 93.1% | 70.6% | 116 |

**Threshold sweep for the head gate** (out-of-fold, on top of #8):

| threshold | shown | precision | recall | false positives removed | true deletions lost |
|---|---|---|---|---|---|
| none | 119 | 90.8% | 70.6% | – | – |
| 0.20 | 119 | 90.8% | 70.6% | 0 | 0 |
| **0.25** | **117** | **92.3%** | **70.6%** | **2** | **0** |
| 0.30 | 115 | 93.0% | 69.9% | 3 | 1 |
| 0.35 | 109 | 94.5% | 67.3% | 5 | 5 |
| 0.40 | 106 | 94.3% | 65.4% | 5 | 8 |
| 0.45 | 97 | 96.9% | 61.4% | 8 | 14 |
| 0.50 | 87 | 97.7% | 55.6% | 9 | 23 |

**Findings.**
1. **Prompt engineering and the head compete for the same errors.** On the original baseline the
   head gate added 10.8 points of precision (#1 → #3). After prompt engineering had fixed most of
   those errors (#8), the head removes 2 more false positives at no cost in recall. Above 0.25,
   every additional false positive it removes costs about one true deletion, which is why the
   deployed threshold is low.
2. **A small head on a strong foundation model is data-efficient.** 513 trained parameters and a
   few hundred labels give a measurable, cross-validated gain without fine-tuning the backbone.
3. **Detector choice matters.** In the images CLIP labels `PEOPLE`, FaceLandmarker found faces in
   23, BlazeFace short-range in 27 and BlazeFace full-range in 35. Switching detectors changed
   which images could be checked for closed eyes at all.

**Limitations.**
- One labeller, one library. The head is personal by design and will not transfer as it is.
  The tools in `tools/` exist so that anyone can retrain it on their own labels.
- n = 466 is small: thresholds near 0.35 move by about ±0.03 between cross-validation reshuffles.
- The deployed head was trained on all 466 images, so a real run on them (#9a) is in-sample and
  only confirms the wiring. #9 is the honest estimate.

## 5. Engineering

- **Crash isolation.** CLIP runs in a pool of worker processes. A native crash or hang is
  detected, the worker is replaced and the image is retried once, so the GUI never freezes.
- **Cross-platform architecture handling.** The app runs natively on ARM64 Windows. MediaPipe
  has no ARM64 wheel, so face analysis runs in a separate x64 helper process that is started
  once per batch.
- **Reproducibility.** One image loader (`image_io.open_upright`) applies EXIF orientation for
  every model, so face boxes, crops and embeddings always refer to the same pixels. Results are
  cached by file content hash, and the cache invalidates itself whenever any prompt, threshold
  or head coefficient changes (the hash of the configuration is stored with it).
- **Safety.** Moves are journaled and undoable, and deletions go to the Windows Recycle Bin.

## 6. Repository layout

```
imagecleaner.py             entry point (GUI)
app/
  classifier.py             CLIP prompts, probability merges, priority hierarchy
  head.py                   classification head: score and veto rule
  config.py                 thresholds and the generated head coefficients
  prefilter.py              classical CV: dHash, Laplacian blur, exposure, face rescue
  eye_blink.py              client for the face-analysis helper process
  eye_blink_worker.py       MediaPipe helper (BlazeFace + FaceLandmarker)
  worker.py, ai_worker.py   crash-isolated CLIP worker pool
  cache.py                  content-hash cache with a configuration fingerprint
  image_io.py               the single image loader (EXIF orientation)
  ui/                       Tkinter interface
extract_features.py         CLIP embeddings + numeric features → features.csv
train_head.py               head study: ablation, learning curve, error analysis
FEATURES.md                 features.csv specification
tools/
  measure_baseline.py       end-to-end evaluation of the real pipeline on a labelled folder
  head_sweep_and_export.py  out-of-fold threshold sweep; --export writes the head into config.py
image-fetcher/              builds openly licensed test sets (Wikimedia Commons, NASA)
docs/architecture.svg       the schematic above
build/, build_exe.ps1       PyInstaller recipes (ARM64 and x64)
```

## 7. Installation

Windows 10/11, Python 3.10+ (developed on 3.13).

```powershell
.\setup_env.ps1                      # .venv (app, native architecture) + .venv-mediapipe (x64 face helper)
.venv\Scripts\python.exe imagecleaner.py
```

The CLIP model (~600 MB) and the MediaPipe models are downloaded on first use into
`%LOCALAPPDATA%\ImageCleaner\models`.

## 8. Training the head on your own images

1. Sort a sample of your images into `Train_test_images/Delete/` and `Train_test_images/Keep/`.
   This folder is git-ignored; a few hundred images is enough to start.
2. Measure the application without the head:
   `.venv\Scripts\python.exe tools\measure_baseline.py --head off`
3. Extract CLIP embeddings:
   `.venv\Scripts\python.exe extract_features.py diagnostics\baseline_eval_<stamp>_head-off.csv --out diagnostics\head`
4. Write a labels CSV (`filename,label` with `keep`/`delete`) and create the training
   environment: `py -m venv .venv-train`, then `.venv-train\Scripts\pip install -r requirements-train.txt`.
5. Sweep thresholds, then export the head into `app/config.py`:
   `.venv-train\Scripts\python.exe tools\head_sweep_and_export.py diagnostics\baseline_eval_<stamp>_head-off.csv --labels <labels.csv> [--export]`
6. Set `HEAD_THRESHOLD` in `app/config.py` from the sweep. The result cache invalidates itself,
   because the head coefficients are part of its fingerprint.

`train_head.py` gives the fuller study (ablation, learning curve, errors by category). See
`FEATURES.md`.
