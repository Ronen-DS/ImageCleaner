"""Central configuration and paths for ImageCleaner."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

APP_NAME = "ImageCleaner"

# Resolves to the real project root running from source, and to the frozen
# bundle's root when running as a PyInstaller build (see build/*.spec) -
# PyInstaller's frozen importer still sets a module's __file__ to where it
# would live relative to the bundle root, even though the bytecode itself
# loads from the bundled archive. LOGO_PATH and BUNDLED_MODELS_DIR below both
# rely on this to find their bundled files without needing a separate
# sys.frozen/_MEIPASS check.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOGO_PATH = PROJECT_ROOT / "logo_image.jpg"

# Pre-downloaded model files bundled into a frozen build (see
# build/imagecleaner.spec and build/eyeblink_worker.spec) so it works fully
# offline from first launch instead of downloading ~600MB+ on the first run.
# Doesn't exist running from source - seed_bundled_models() and
# eye_blink_worker.py's _ensure_model() both check .exists() before using it.
BUNDLED_MODELS_DIR = PROJECT_ROOT / "bundled_models"

# --- Storage locations -------------------------------------------------

def _local_app_data() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    if base:
        return Path(base) / APP_NAME
    return Path.home() / f".{APP_NAME.lower()}"


APP_DATA_DIR = _local_app_data()
MODELS_DIR = APP_DATA_DIR / "models"
REPORTS_DIR = APP_DATA_DIR / "reports"
CACHE_DIR = APP_DATA_DIR / "cache"
# Developer-only diagnostics (e.g. the hidden margins CSV written after every
# scan - see report.export_margins_csv). Never shown to the user in the app.
# Running from source (python imagecleaner.py): inside the project folder,
# so it's right next to the code. Packaged build (sys.frozen is set by
# PyInstaller): AppData, since the bundle's own folder isn't a safe place
# to write.
if getattr(sys, "frozen", False):
    DIAGNOSTICS_DIR = APP_DATA_DIR / "diagnostics"
else:
    DIAGNOSTICS_DIR = PROJECT_ROOT / "diagnostics"

for _d in (MODELS_DIR, REPORTS_DIR, CACHE_DIR, DIAGNOSTICS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def seed_bundled_models() -> None:
    """One-time copy of BUNDLED_MODELS_DIR's contents into MODELS_DIR, so a
    frozen build works fully offline from first launch. Call once at app
    startup, before anything tries to load a model. No-op running from
    source (BUNDLED_MODELS_DIR doesn't exist) and a no-op on every launch
    after the first (destination files already present)."""
    if not BUNDLED_MODELS_DIR.exists():
        return
    for item in BUNDLED_MODELS_DIR.iterdir():
        dest = MODELS_DIR / item.name
        if dest.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, dest)
        else:
            shutil.copyfile(item, dest)

# Global, cross-folder/cross-run cache of classification results keyed by file
# content hash (see cache.py). This is what lets a crash or a re-run never
# re-pay for an image that was already classified, regardless of which folder
# it's scanned from.
CACHE_PATH = CACHE_DIR / "classification_cache.jsonl"

# --- Model ---------------------------------------------------------------
# CLIP (see app/classifier.py for the zero-shot prompt set), run via
# Hugging Face `transformers` + PyTorch. A single forward pass per image
# (image encoder + text encoder, compared by cosine similarity) instead of
# token-by-token generation - this is what makes the AI tier fast on CPU.

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# Cropped off the bottom of every image before CLIP sees it (see
# classifier._crop_bottom), to strip a timestamp/watermark bar. CLIP's own
# processor already center-crops to a square internally, but that's
# symmetric top/bottom and not a substitute for this - see that function's
# docstring for why a watermark can still survive it.
CLIP_BOTTOM_CROP_FRACTION = 0.05

# All categories are scored together in ONE CLIP forward pass (see
# classifier.CATEGORY_PROMPTS), so every category's probability is directly
# comparable - this is what makes a real priority hierarchy possible (see
# classifier.PRIORITY_ORDER): each priority tier's category is checked
# against CLIP_PRIORITY_PROBABILITY_THRESHOLD using its OWN raw probability,
# not requiring it to be the single highest-scoring category. A high-priority
# category can then win even when some lower-priority category scored higher
# overall - a two-pass cascade tried earlier failed at exactly this, because
# splitting categories into separate CLIP calls meant they never competed on
# a shared scale at all.
#
# Originally calibrated at 0.25 against a 5-image sample under an earlier,
# smaller category set. Raised to 0.35 after real-world use with the current
# (larger) category set produced too many false positives - more categories
# competing in the same shared softmax means any one category's "real but
# weak" score sits lower on average, so the bar needs to sit higher too.
# Retune again if real usage shows false positives (raise it) or missed
# catches (lower it).
#
# NOTE: these 0.35 bars were tuned when category percentages were each
# category's best share of a softmax over ALL descriptions (categories
# totalled only ~63-99%). Category percentages now come from a softmax over
# each category's best raw score, so they total 100% and run 1.0-1.6x higher
# than before (classifier._classify_scored_image). Kept at 0.35 for now; if
# real folders show confident wrong labels where UNCLASSIFIED used to be,
# raise both bars.
#
# Raised 0.35 -> 0.45 (both bars, one cutoff for every category) for the
# deletion-focused product, so a weak guess doesn't land in a shown
# category. 0.70 was tried first: every junk test image still passed (lowest
# 71%), but real images in hidden categories (PEOPLE 47-69%, SPORTS 67%)
# fell to UNCLASSIFIED, which the results always show, and skipped the
# closed-eyes check.
CLIP_PRIORITY_PROBABILITY_THRESHOLD = 0.45

# The last priority tier is a group of equal-priority categories (no stated
# order between them) - the best-scoring one wins, but still needs its own
# RAW probability (not renormalized against just this group - that
# renormalization is exactly what caused the two-pass cascade's false
# confidence) to clear this bar, or the image falls through to UNCLASSIFIED
# instead. Lowered 0.50 -> 0.40 -> 0.35 (now matching the priority-tier bar
# above) as the bottom tier grew to 8 categories - more categories sharing
# this one softmax means any single one's "real but weak" score sits lower
# on average, so the bar needs to come down to compensate.
CLIP_PROBABILITY_THRESHOLD = 0.45

# Per-category bars that replace the two above for that category only
# (classifier._threshold_for), e.g. {"GENERIC": 0.40}. Currently none: every
# category uses the single 0.45 cutoff.
CLIP_CATEGORY_THRESHOLD_OVERRIDES: dict[str, float] = {}

# --- Classifier head (second opinion on shown images) ----------------------
# A logistic regression trained on hand-labelled images (a local labels file;
# the images and labels are private and not part of this repository) that reads CLIP's image embedding - computed anyway during classification,
# so it costs one dot product and no extra model:
#     head_score = sigmoid(HEAD_COEFFICIENTS . embedding + HEAD_INTERCEPT)
# An image the app would show is only shown if head_score >= HEAD_THRESHOLD.
# An image the head rejects is KEPT, not relabelled - its category stays
# (see app/head.py and ui/results_view.add_row).
#
# The head can't act on images decided before CLIP (Tier 1 duplicates, blur
# and exposure flags): they have no embedding, so head_score is None and the
# app's decision stands.
#
# USE_HEAD = False switches it off completely (A/B testing, or going back).
# head_score is still computed and written to the diagnostics CSV either way.
USE_HEAD = True

# Chosen 2026-12-07 from an out-of-fold sweep against the current app
# (90.8% precision / 70.6% recall, 119 shown, 466 labelled images):
#   0.25 -> 92.3% / 70.6%: removes 2 false positives, loses no real deletes
#   0.30 -> 93.0% / 69.9%: 3 removed, 1 real delete lost
#   0.35 -> 94.5% / 67.3%: 5 removed, 5 lost
# Above 0.25 every removed false positive costs about one real delete.
# Re-check with tools/head_sweep_and_export.py after retraining or after
# prompt changes (the sweep depends on what the app shows).
HEAD_THRESHOLD = 0.25

# Categories the head never vetoes. CLOSED_EYES comes from the face/blink
# check on full-resolution faces, which the head (one 224px CLIP view of the
# whole image) can't see - the same reasoning as the face-veto exemptions.
HEAD_EXEMPT_CATEGORIES = {"CLOSED_EYES"}

# BEGIN GENERATED HEAD - written by tools/head_sweep_and_export.py --export.
# Trained on 466 labelled images (153 delete / 313 keep),
# CLIP image embedding only, LogisticRegression(C=1, class_weight='balanced').
# Do not edit by hand - re-run the script instead.
HEAD_COEFFICIENTS = [
    -0.387034488, -0.196948644, -0.0255885557, 0.297232922, 0.501079651, -0.0325191962,
    -0.101216632, 0.0338384571, -0.403388212, -0.0553219924, 0.0984285189, 0.300801872,
    0.164721646, 0.060448306, 0.0952480603, 0.0937151426, 0.558088613, 0.107511139,
    -0.0187465221, 0.0927057472, 0.162019687, -0.255844814, 0.0969000958, 0.156197303,
    -0.206323434, 0.00278911926, 0.122255022, 0.275081051, 0.241655629, 0.328327175,
    0.33944929, 0.236373947, -0.331287367, 0.0803847033, -0.812560584, -0.2636099,
    0.103413807, -0.429839359, 0.128577781, -2.19917033, -0.593507305, -0.0931219038,
    0.00483266424, -0.348098394, -0.373690573, 1.12417654, -0.150754287, -0.564557434,
    0.196939372, 0.0319814618, 0.129227136, -0.561990252, 0.171671471, -0.0857859499,
    -0.147815128, -0.524812254, -0.346039983, -0.474634791, 0.303949607, 0.246564003,
    -1.12686745, 0.183147132, -0.120513029, -0.277232124, 0.256003473, -0.0902937336,
    -0.0166560028, -1.56747295, -0.121113035, -0.341926674, 0.308046845, 0.198383445,
    0.060794856, -0.0393687271, 0.759489907, -0.368010616, 0.278579851, -0.0693903735,
    -0.0947626464, -0.379252237, 0.0628442866, 0.328754251, -0.408075364, 0.893633689,
    -0.271050639, -0.0872085912, 0.372715866, 0.193939954, -0.669419645, 0.131207943,
    0.298782356, 0.517598704, 0.385131865, 0.664835043, 0.193120726, 0.258584743,
    0.287514534, 0.589411755, 0.530066285, 0.162262443, -0.369881156, -0.551411539,
    0.112903085, 0.0586697159, -0.505398202, 0.380045436, -1.15282874, 0.130896003,
    -0.190301535, 0.162775064, -0.160062351, 0.302832567, -0.133243587, 0.316640205,
    -0.054710588, -0.27580875, -0.431274972, -0.373520417, -0.287345875, 0.304966489,
    -0.260648428, -0.624591239, -0.0214236261, 0.108809319, 0.50709266, -0.363561906,
    -0.0938482759, -0.106222673, -0.0975505758, 0.521103293, 0.108386392, -0.685317618,
    0.144482986, 0.0480638258, 0.0139102301, 0.518457694, 0.108723701, -0.0396832102,
    0.0856397665, 0.44718033, -0.191591467, 0.0664982742, -0.18174876, 0.0968020446,
    0.357744817, -0.16481129, -0.00409650796, 0.288067134, 0.308058014, -0.0815955788,
    0.15589273, 0.057899534, 0.330816888, 0.00968196118, -0.06919265, 0.0873964208,
    -0.188788852, 0.463021623, 0.122034182, -0.699622948, 0.0302927852, 0.381303631,
    0.175994578, -0.102968164, 0.536844835, 0.0118411301, -0.952525585, -0.101143423,
    0.303176372, -0.460272689, 0.170380161, -0.0837643083, -0.0780421915, 0.244184937,
    0.293768167, 0.0220645375, 3.31955592, 0.0885599665, -0.149647653, 0.0905051757,
    -0.174195744, -0.419627039, -0.0830329829, -0.128621674, 0.0707192109, 0.211951449,
    0.513359707, 0.332307454, -0.465403223, -0.360411885, -0.178740022, -0.532731395,
    0.103951095, 0.0589270438, -0.512433178, -0.0574715795, 0.161543764, -0.00654815548,
    0.197084767, 0.0294808535, 0.180527621, 0.0334834927, -0.114119224, -0.387116767,
    -0.0623577348, 0.298227823, -0.0716137347, 0.16931277, -0.276704175, -0.483916841,
    0.528462016, 0.067142459, -0.0496224925, 0.518253, -0.0911544483, 0.531294481,
    0.120155607, -0.176808066, 1.40749876, 0.420056765, 0.306633278, -0.861744984,
    -0.304046751, -0.236940129, 0.34151856, 0.0207111111, 0.166260864, 0.642423094,
    -0.176357565, -0.202514536, 0.575776524, 0.224363836, 0.304363773, -0.608968369,
    -0.0793403712, 0.126970584, -0.0796058745, 0.0705073722, -0.713517202, -0.498831623,
    -0.20580667, 0.0302824665, 0.232539081, 0.124817868, 0.16762247, 0.211412611,
    -0.0186975002, 0.0584190631, 0.801444409, 0.269617784, 0.103478894, 0.00674597415,
    -0.0168431071, -0.0874106758, 0.260303713, -0.329549974, -0.116019216, 0.111881014,
    -1.29087538, 0.455164969, 0.50369694, 0.00504680064, 0.0708765111, 1.16108818,
    0.0785217745, 0.232830784, -0.67470377, 0.0801660261, -0.164174568, 0.124524573,
    -0.370980788, 0.144216097, -0.890931176, 0.09822326, 0.374646083, 0.0605159657,
    -0.0239843627, -0.41273778, 0.343281013, -0.0136277942, -0.287251066, 0.112249561,
    -0.388431036, 0.601291563, 0.248586312, 0.0588224022, 1.15175176, -0.347119994,
    0.401597821, -0.234721906, 0.469766964, -0.0965799042, 0.00310036236, 0.243005576,
    -0.393392648, 0.437927428, -0.235567056, -0.00172932959, -0.0973316102, -0.0857538495,
    0.0467324493, -0.195280096, 0.0886765357, -0.174093964, -0.121414534, 0.0610549464,
    -0.235531523, -0.0643745518, -0.23582211, 0.0949439335, 0.0651804949, 0.0877223684,
    0.0487270026, 0.151869919, -0.278307785, -0.0692265511, 0.0204900628, -0.379786596,
    0.147187468, 0.468056283, 0.0424481602, 0.364986053, 0.193326412, 0.0952671487,
    -0.346049193, 0.0643065197, -0.339189039, -0.643926929, 0.260312461, -0.0932871007,
    0.252500087, -0.227569336, -0.106065263, 0.0318044254, 0.218403256, -0.361739488,
    0.27283374, 0.252909684, 0.35460976, 0.368872082, 0.210473022, 0.337237113,
    0.16777841, 0.0854188889, -0.111301361, -0.235779452, 0.121658965, 0.332806869,
    0.309820667, 0.0432277639, 0.541769367, 0.102498625, -0.625839275, 0.216122107,
    0.477512834, -0.666225414, 0.12796587, 1.16194365, -0.721537735, -0.118595997,
    -0.670096674, 0.0677764436, 0.618395618, 0.0339375562, -0.520435157, 0.139152837,
    0.155265719, 0.989556776, 0.2454713, 0.143920112, 0.0765222576, -0.201871967,
    -0.183251795, -0.180557163, -0.16670695, -0.273142633, -1.30428455, 0.385055375,
    -1.15588816, -0.0245085651, -0.264688492, 0.739510497, -0.225784425, 0.219296832,
    -0.0064668957, -0.0881259428, -0.00147126539, -0.169609025, -0.12899592, -1.76211747,
    -0.281505188, 0.400947278, 0.183037685, -0.132081639, 0.426573203, -0.0710569872,
    0.249248993, -0.0514882731, -0.352764438, 0.747886894, -0.0526762202, -0.0108181912,
    -0.268653611, 0.264997554, -0.0763577206, 0.0842000013, -0.121928416, 0.142621806,
    -0.112769717, 0.157488359, -0.828893, -0.0269537511, 0.430098654, 0.442384976,
    0.333281667, -0.32076659, 0.0694694735, 0.0513627039, 0.0260363385, -0.0491945802,
    -0.190895971, -0.152558564, -0.463360839, 0.550236166, 0.101344101, 0.0196160421,
    0.0799808181, -0.79934053, -0.99165749, -0.190629247, 0.189745, 0.100588571,
    -1.00326084, -0.326412474, 0.0303897822, -0.108443264, 0.383138171, 0.341808568,
    -0.0837618198, 0.0523265826, 0.130762701, -0.237766504, 0.14239802, 0.0650456071,
    0.00760478355, 0.186810695, 0.0798297304, 0.0458724365, 0.416977368, -0.102112891,
    0.401582886, 0.310408128, 0.08232292, 0.316250032, -0.136538509, 0.214243998,
    0.148017619, 0.00512050558, 0.434539805, 0.403938215, 0.363267055, 0.000456913913,
    0.0852861359, -0.18012333, -0.268408182, -0.40978967, -0.137901647, -0.168099271,
    0.270130956, 0.185568327, 0.113276578, -0.0536646712, 0.174359757, 0.125096602,
    -0.630136713, 0.13888818, -0.024645485, -0.093245131, 0.163276149, 0.281536804,
    -0.113033559, 0.243671846, 0.0533761184, -0.220027556, 0.0289580645, 0.263450091,
    -0.0664323092, 0.312658307, 0.0022606149, -0.365756172, 0.036835338, 0.251232013,
    0.0957990778, 0.589312383, -0.169937427, 0.45708034, -0.112948043, -0.171254454,
    0.179209568, -0.333440208, 0.0559250922, 0.315164504, -0.255547434, -0.384265205,
    0.427442067, 0.163366878, -0.0863973881, 0.0472575831, -0.215086074, 0.642797833,
    0.220196242, -0.0535142034,
]
HEAD_INTERCEPT = 0.396148099
# END GENERATED HEAD

# --- Categories ------------------------------------------------------------
# Must stay in sync with the categories classifier.CATEGORY_PROMPTS assigns,
# plus "UNCLASSIFIED" - a merged category covering both "no priority
# tier confidently matched" and genuine processing failures (crash/timeout/
# exception; see ClassificationResult.error, which still distinguishes the
# two internally for retry/sorting logic even though they share one visible
# label) - and "DUPLICATE" (Tier 1 only, prefilter.py) and "CLOSED_EYES" (the
# eye check that runs after CLIP, only on PEOPLE images - see
# worker.ClassificationWorker._run_eye_stage) - never assigned by CLIP itself.

CATEGORIES = [
    "PEOPLE",
    "SCENERY_AND_TRAVEL",
    "ANIMALS",
    "COOKING",
    "SPORTS",
    "SCREENSHOTS_AND_UI",
    "DOWNLOADED_MEDIA_AND_MEMES",
    "DOCUMENTS_AND_PAPERWORK",
    "ARTWORK",
    "NSFW",
    "SCIENTIFIC_AND_MICROSCOPY",
    "GENERIC",
    "RELIGIOUS",
    "CARS",
    "MUSIC",
    "ARCHITECTURE",
    "PLANTS_AND_FLOWERS",
    "CELEBRATIONS_AND_HOLIDAYS",
    "CLOSED_EYES",
    "LOW_IMAGE_QUALITY",
    "UNCLASSIFIED",
    "DUPLICATE",
]

# .gif: almost never a camera image - usually a downloaded meme/reaction
# animation, so a good cleanup candidate. Only the first frame is analysed
# (Pillow opens a GIF on frame 0).
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".gif")

SORTED_SUBFOLDER = "_Sorted"

# --- Tier 1 pre-filter thresholds ------------------------------------------
# Tuned aggressive: catch as many blurry/dark/bright images as possible in the
# fast non-AI tier, to keep the slow AI tier's queue small. This trades a
# higher chance of misflagging an occasional legit soft-focus or
# intentionally dark/bright image for much faster overall runs. Tune per your
# image library if you find it's too trigger-happy (raise BLUR_VARIANCE_
# THRESHOLD's ceiling down, or push the exposure fractions back up toward
# 0.98, to fall back toward the AI tier for more borderline cases).

DEDUP_HAMMING_THRESHOLD = 6  # of 64 bits in the difference-hash; lower = stricter match

# Laplacian variance is content-dependent (a sharp image of a plain wall/sky
# scores low too), so it can't cleanly separate "moderately blurry" from
# "naturally low-detail but sharp" - calibrated against a 52-image real sample
# where the lowest legitimately-sharp score was ~44. This sits just below
# that, so most real blur gets caught fast, at the cost of occasionally
# catching a legitimately low-detail-but-sharp shot too.

# --- Eye-blink (closed-eyes) pre-filter --------------------------------------
# mediapipe (Google's face landmark library) has no working ARM64 Windows
# install path: it depends on opencv-contrib-python, which has no ARM64
# wheel at all, and building it from source hits a real MSVC compiler bug
# compiling numpy's ARM64 SIMD code - not something fixable here. Rather than
# drop the feature, it runs in a separate, dedicated x64 (not ARM64) helper
# venv (see setup_env.ps1 / app/eye_blink_worker.py), invoked as a subprocess
# from eye_blink.py (after CLIP, on PEOPLE images only - see worker.py). Eye detection is cheap - tens of milliseconds per image,
# measured - so running it under x64 emulation on an ARM64 host is a
# non-issue; only the multi-minute VLM/CLIP inference cost mattered for the
# earlier ARM64 migration.
EYE_BLINK_VENV_DIR = PROJECT_ROOT / ".venv-mediapipe"
EYE_BLINK_PYTHON = EYE_BLINK_VENV_DIR / "Scripts" / "python.exe"

# A frozen build (see build/imagecleaner.spec) bundles the eye-blink worker
# as its own separate frozen exe (see build/eyeblink_worker.spec) rather than
# EYE_BLINK_PYTHON, which won't exist in a frozen build at all - still a
# separate x64 process even when the main app itself is a native ARM64 build,
# for the same reason as EYE_BLINK_PYTHON above (mediapipe has no ARM64
# wheel). eye_blink.py checks this path first and falls back to
# EYE_BLINK_PYTHON if it doesn't exist (i.e. running from source).
EYE_BLINK_SIDECAR_EXE = PROJECT_ROOT / "eyeblink_worker" / "eyeblink_worker.exe"

FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
FACE_LANDMARKER_MODEL_PATH = MODELS_DIR / "face_landmarker.task"

# Face PRESENCE (is there a face, where, how big) comes from MediaPipe's
# Face Detector with the BlazeFace FULL-RANGE model (faces up to ~5 m away),
# not from FaceLandmarker: the landmarker is built for close-up faces and
# missed half of them. Measured on 466 hand-labelled images, faces found in
# the 46 images CLIP labels PEOPLE: landmarker 23, BlazeFace short-range 27,
# BlazeFace full-range 35. FaceLandmarker is still used, but only for the
# blink score (eye_blink.closed_eyes_face), where close-up landmarks are
# exactly what's needed.
FACE_DETECTOR_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_full_range/float16/latest/blaze_face_full_range.tflite"
)
FACE_DETECTOR_MODEL_PATH = MODELS_DIR / "blaze_face_full_range.tflite"
# A detection below this confidence (0-1) doesn't count as a face.
# 0.5 is MediaPipe's own default.
FACE_DETECTOR_MIN_CONFIDENCE = 0.5

# How many faces to evaluate per image. Was 1 (only the single
# most-confidently-detected face, regardless of eye state - face selection
# happens before any eye-state analysis, so it's not "whichever person's
# eyes are most closed"), which meant a group/couple image only ever checked
# one arbitrary person. Raised so a closed-eyes image is caught regardless of
# which person in the frame has their eyes shut.
EYE_BLINK_MAX_FACES = 10

# MediaPipe's own "eyeBlinkLeft"/"eyeBlinkRight" blendshape score (0-1,
# averaged across both eyes) - at/above this = closed. Replaced the earlier
# geometric Eye Aspect Ratio approach (eyelid height / eye width from
# landmark positions): EAR is fooled by head pose, since tilting the head
# down makes the eyelid look shorter in the 2D image even when the eye is
# genuinely open. This blendshape is a semantic "is this eye blinking"
# estimate from the model itself, not just eyelid geometry, so it should be
# far less sensitive to that. Calibrated on two examples: genuinely closed
# eyes scored ~0.70-0.74, genuinely open eyes scored
# ~0.09-0.16 - comfortable separation, so this sits roughly in the middle.
# Retune if real usage disagrees (raise for false positives, lower for
# missed closed-eye images).
EYE_BLINK_SCORE_THRESHOLD = 0.5

# Even the blink-score blendshape above isn't immune to head pose: a real
# "looking down, eyes open" image scored 0.60 on it (above the 0.5 threshold
# - a false positive) at a measured pitch of -44.2 degrees. Originally set to
# 20 to guard against that, but that turned out to sit on the wrong side of
# a second data point: a real image with genuinely, fully closed eyes at a
# perfectly ordinary head tilt of +21.9 degrees was then wrongly suppressed
# by the gate too. So the real boundary sits somewhere between "+22 must be
# allowed" and "-44 must be blocked" - raised to 30 as a value comfortably on
# the right side of both, pending more real examples to narrow it further.
# Rather than try to numerically correct blink_score for pitch with only a
# couple of calibration points, this just distrusts blink_score entirely
# past this cutoff and leaves the image as PEOPLE instead of auto-flagging
# CLOSED_EYES. Retune if real images with legitimate head tilt
# are getting skipped (raise it), or downward-look false positives are still
# getting through (lower it).
EYE_BLINK_MAX_HEAD_PITCH_DEGREES = 30.0

# Closed eyes on a strongly SMILING face are treated as an expression
# (laughing with eyes squeezed shut, on purpose), not an accidental blink,
# so that face doesn't make the image CLOSED_EYES. Uses MediaPipe's
# "mouthSmileLeft/Right" blendshape (0-1, averaged) - see
# eye_blink.closed_eyes_face. Measured on a small test set: a laughing face
# with eyes shut scored smile 0.62 at blink 0.53; smiling open-eyed
# faces 0.62-0.75; neutral faces 0.00-0.01. ("cheekSquint" was also tried
# but MediaPipe returned 0.00 for every face, and "jawOpen" was only 0.04 on
# the laughing face, so neither is used.)
# PROVISIONAL - set before any accidental-blink images were measured. The
# risk to watch: people blink while smiling too (posed group images), so a
# smiling accidental blink at/above this would now be missed. Calibrate on
# real blink images: raise it if smiling blinks are being missed, lower it
# if laughing shots are still flagged.
EYE_BLINK_EXPRESSION_SMILE_THRESHOLD = 0.5

# Max time to wait for any single image's eye-check result before giving up
# on the rest of the whole batch (kills the subprocess; every remaining
# image just skips the check, same as if the helper venv were missing).
# Normal cost is tens of milliseconds per image plus roughly a one-time ~1s
# startup, so this has a lot of margin - it exists purely so one stuck image
# can't silently stall (or, pre-fix, permanently hang) Tier 1 for the whole
# run.
EYE_BLINK_PER_IMAGE_TIMEOUT_SECONDS = 30

BLUR_VARIANCE_THRESHOLD = 40.0

# --- Blur rescue: sharp face in an otherwise low-texture image -----------
# The whole-image score above gets dragged down by big smooth areas (a
# wall, a ceiling, sky) even when the people in the image are perfectly sharp.
# So an image that scores below BLUR_VARIANCE_THRESHOLD gets a second look:
# its LARGEST face is cropped from the ORIGINAL full-resolution image and
# scored the same way. If that crop is sharp enough, the image is "rescued"
# - not flagged blurry, and CLIP is also not allowed to label it
# LOW_IMAGE_QUALITY (see classifier.analyze_image's allow_low_quality).
# The same face check (same threshold) also double-checks images that CLIP
# itself labels LOW_IMAGE_QUALITY: a sharp largest face overrides CLIP's
# label (see worker.ClassificationWorker._run_low_quality_face_stage).
#
# BLUR_FACE_VARIANCE_THRESHOLD is NOT comparable to BLUR_VARIANCE_THRESHOLD:
# Laplacian variance depends on region size, resolution and content, so a
# face crop scores on its own scale. 100 is a deliberately conservative
# placeholder - it may rescue nothing at all until calibrated. Calibrate it
# with the debug tool (python -m app.blur_debug <folder>) on known sharp and
# known blurry images, then set it between the two groups.
BLUR_FACE_VARIANCE_THRESHOLD = 100.0

# Ignore faces smaller than this fraction of the whole frame's area - tiny
# background faces are too few pixels to judge sharpness from.
BLUR_FACE_MIN_AREA_FRACTION = 0.01

# How much to grow the face box before cropping, as a fraction of its own
# width/height (0.25 = 25% wider and 25% taller, split evenly on both
# sides). The detector's box is tight around the face, so the raw box is
# mostly smooth skin, which scores low even when in focus; padding pulls in
# the hair edge, eyebrows and chin, where sharpness actually shows.
# (Tuned on FaceLandmarker mesh boxes; BlazeFace boxes, used since the
# switch, are similar - a little taller, covering more forehead.)
BLUR_FACE_BOX_PADDING = 0.25

# Before scoring, the face crop (taken from the original full-resolution
# image) is resized so its LONGEST side is exactly this many pixels.
# Without this the face score depends mostly on how many pixels the face
# covers, not on sharpness: measured sharp faces scored ~500-2500 as small
# crops (50-170px) but only ~45-265 as large phone-image crops (600-1500px),
# because at high resolution each edge is spread over more pixels.
# Trade-off: shrinking a crop also shrinks its blur, so too small a target
# can make a genuinely blurry face look sharp. Compare 256 vs 512 with the
# debug tool (python -m app.blur_debug <folder> --crop-size 512) before
# settling. Changing this changes the face-score scale, so
# BLUR_FACE_VARIANCE_THRESHOLD must be re-calibrated after any change.
BLUR_FACE_CROP_SIZE = 256

# Where the debug tool (app/blur_debug.py) saves each face crop as a .jpg,
# so you can check by eye that the boxes really sit on the faces.
BLUR_DEBUG_CROPS_DIR = PROJECT_ROOT / "blur_debug_crops"
# Fraction of near-black pixels for an image to be auto-flagged dark. Real
# underexposed indoor/night shots are usually well above this; normal daytime
# images are usually far below it.
EXPOSURE_DARK_FRACTION_THRESHOLD = 0.75
# Bright/blown-out gets a higher bar than dark: legitimate images (beach,
# snow, sky) can have large genuinely-white regions, so this stays more
# conservative than the dark threshold to avoid catching those.
EXPOSURE_BRIGHT_FRACTION_THRESHOLD = 0.85
PREFILTER_MAX_DIMENSION = 800  # downscale target for blur/exposure analysis only

# --- Tier 3 crash-resilient worker pool -------------------------------------
# CLIP's forward pass is a small fraction of the old generative-VLM's cost, so
# this is far shorter than it needs to be for a hung/crashed worker - a
# single image taking anywhere near this long means something is genuinely
# wrong, not just "the model is slow".
PER_IMAGE_TIMEOUT_SECONDS = int(os.environ.get("IMAGECLEANER_TIMEOUT_SECONDS", "60"))


def detect_worker_count() -> int:
    """How many parallel AI worker processes to run.

    PyTorch already multithreads internally per call, so spawning one worker
    per core oversubscribes and slows things down; half the logical cores is
    a reasonable default. Override with the IMAGECLEANER_WORKERS env var.
    """
    override = os.environ.get("IMAGECLEANER_WORKERS")
    if override is not None:
        try:
            return max(1, int(override))
        except ValueError:
            pass

    cores = os.cpu_count() or 2
    return max(1, cores // 2)


def detect_threads_per_worker() -> int:
    """How many CPU threads each Tier-3 worker process's PyTorch instance
    should use internally (torch.set_num_threads).

    PyTorch defaults to using all logical cores per process. With several
    worker *processes* running at once (detect_worker_count()), leaving that
    default means every process independently claims all cores and they
    fight each other for CPU instead of cooperating - throughput gets worse,
    not better, as more workers run. Split the machine's cores evenly across
    the worker processes instead.
    """
    cores = os.cpu_count() or 2
    return max(1, cores // detect_worker_count())


# --- Per-source-folder state files -----------------------------------------

def _key_for(folder: Path) -> str:
    return hashlib.sha1(str(Path(folder).resolve()).encode("utf-8")).hexdigest()[:16]


def results_path_for(folder: Path) -> Path:
    """Incremental JSONL of classification results for this folder (resume cache)."""
    return REPORTS_DIR / f"results_{_key_for(folder)}.jsonl"


def margins_csv_path_for(folder: Path) -> Path:
    """Hidden diagnostics CSV for one scan of this folder. Named after the
    folder plus a timestamp, so every run keeps its own file to compare."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return DIAGNOSTICS_DIR / f"margins_{Path(folder).name}_{stamp}.csv"


def move_journal_path_for(folder: Path) -> Path:
    """Undo journal for the last 'Apply Moves' run against this folder."""
    return REPORTS_DIR / f"moves_{_key_for(folder)}.json"
