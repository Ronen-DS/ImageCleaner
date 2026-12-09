"""
fetch_images.py - build test sets of openly licensed images
for testing an image-cleaning / image-classification app.

There are two "batches", each 20 topics x 5 images = 100 images:

  Batch 1 (the default)
    - 10 "clean" topics (dogs, food, mountains, ...)
    - 10 "messy" topics: bad shots an image cleaner should spot
      (blurry, too dark, finger over the lens, heavy JPEG compression, ...)
    - saved to ./downloaded_images, manifest ./image-fetcher/manifest.json

  Batch 2
    - 20 everyday "what's really on people's phones" topics
      (selfies, receipts, parking signs, car damage, fireworks, ...)
    - real photographs preferred: files whose title/categories say
      painting, drawing, illustration, render, diagram ... are skipped
    - saved to ./downloaded_images_batch2, manifest ./image-fetcher/manifest_batch2.json

Images come ONLY from two official open APIs:
    - Wikimedia Commons API  (only public domain / CC0 / CC BY / CC BY-SA files)
    - NASA Image and Video Library API (NASA media is generally not copyrighted)

If a topic can't be filled with 5 properly licensed images, it is dropped and
the next topic from that batch's BACKUP list is tried instead.
(We never lower the licensing standard to fill a topic.)

Resuming: if a run is stopped part-way, just run it again. Topics that are
already complete in the manifest (all 5 files present) are kept and skipped.
Use --fresh to throw away this batch's images and start over.

How to run (from the project root):
    .venv\\Scripts\\python.exe -u image-fetcher\\fetch_images.py              (batch 1)
    .venv\\Scripts\\python.exe -u image-fetcher\\fetch_images.py --batch 2    (batch 2)
    add --fresh to start that batch from scratch
(-u just makes the progress messages appear immediately.)

Only the Python standard library is used for HTTP. Pillow (already in .venv)
is used to check that every saved file really is an image.
Memory use is kept small: downloads stream straight to disk, and images are
opened one at a time, checked, and closed.
Downloaded files are treated as plain data: they are only written to disk
and checked, never executed.
"""

import argparse
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# Folders are found relative to this file, so the script works from anywhere.
SCRIPT_DIR = Path(__file__).resolve().parent          # ./image-fetcher
PROJECT_ROOT = SCRIPT_DIR.parent                       # project root

IMAGES_PER_TOPIC = 5

# A generic, descriptive User-Agent (Wikimedia asks for one). No personal details.
USER_AGENT = "ImageCleanerTestFetcher/1.0 (image test-set builder)"

TIMEOUT_SECONDS = 30        # give up on a single request after this long
POLITE_DELAY_SECONDS = 2.0  # pause before every request (Wikimedia rate-limits fast clients)
MAX_RETRIES = 6             # retries for temporary errors (timeouts, 429, 5xx)
THUMB_WIDTH = 1024          # ask Wikimedia for a ~1024px wide version, not the huge original
MIN_IMAGE_SIDE = 200        # reject tiny images (icons etc.) - except where a topic says otherwise
MAX_ORIGINAL_BYTES = 5_000_000   # for "use_original" topics, skip originals bigger than this
MAX_DOWNLOAD_BYTES = 20_000_000  # safety limit for any single download
DUPLICATE_DISTANCE = 6      # fingerprints this close (out of 64 bits) count as near-duplicates

WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
NASA_SEARCH_API = "https://images-api.nasa.gov/search"
NASA_ASSET_API = "https://images-api.nasa.gov/asset/"
NASA_LICENSE = ("NASA media (public domain, see "
                "https://www.nasa.gov/nasa-brand-center/images-and-media/)")

# Words in a file's title or categories that mean "this is not a photograph".
# Used for batches that want real photos only (topics can opt out with allow_art).
NOT_A_PHOTO_PATTERN = re.compile(
    r"\b(paintings?|painted by|oil on canvas|watercolou?rs?|drawings?|sketch(es)?|"
    r"illustrations?|engravings?|etchings?|lithographs?|woodcuts?|prints? by|"
    r"renders?|renderings?|3d models?|cgi|diagrams?|charts?|maps?|logos?|icons?|"
    r"clip ?art|cartoons?|comics?|posters?|screenshots?|vector|google art project)\b",
    re.IGNORECASE)

# ---------------------------------------------------------------------------
# Topics
#
# Each topic is a small dict:
#   name      - used in file names and the manifest
#   api       - "nasa" or "wikimedia"
#   search    - text search, OR
#   category  - a Commons category to take files from.
#               (Category names were checked to exist via the API.)
#   min_side  - (optional) smallest allowed width/height in pixels
#   use_original - (optional) download the original file instead of a
#               1024px thumbnail, because resizing would hide the defect
#               (e.g. pixelation or compression blocks).
#   portrait_only - (optional) only accept images taller than they are wide
#   allow_art - (optional) for photo-only batches: don't skip art/drawings,
#               because the topic itself is art (graffiti, kids' drawings)
# ---------------------------------------------------------------------------

# ----- Batch 1 -----
CLEAN_TOPICS = [
    {"name": "space",           "api": "nasa",      "search": "nebula galaxy telescope"},
    {"name": "street_scenes",   "api": "wikimedia", "search": "busy street pedestrians city"},
    {"name": "food_dishes",     "api": "wikimedia", "search": "food dish plate meal"},
    {"name": "dogs",            "api": "wikimedia", "search": "dog portrait"},
    {"name": "cats",            "api": "wikimedia", "search": "domestic cat"},
    {"name": "mountains",       "api": "wikimedia", "search": "mountain peak landscape"},
    {"name": "architecture",    "api": "wikimedia", "search": "cathedral building facade"},
    {"name": "portraits",       "api": "wikimedia", "search": "portrait photograph person"},
    {"name": "paintings",       "api": "wikimedia", "search": "oil painting on canvas museum"},
    {"name": "old_manuscripts", "api": "wikimedia", "search": "medieval manuscript page"},
]

MESSY_TOPICS = [
    {"name": "blurry_out_of_focus", "api": "wikimedia", "category": "Erroneous focus adjustment"},
    {"name": "motion_blur",         "api": "wikimedia", "category": "Blur from camera motion"},
    {"name": "underexposed",        "api": "wikimedia", "category": "Underexposed images"},
    {"name": "overexposed",         "api": "wikimedia", "category": "Overexposed images"},
    {"name": "finger_in_frame",     "api": "wikimedia", "category": "Accidental finger in frame"},
    {"name": "lens_flare",          "api": "wikimedia", "category": "Lens flares"},
    {"name": "heavy_jpeg_compression", "api": "wikimedia",
     "category": "Images with excessive JPEG compression", "use_original": True},
    {"name": "low_resolution",      "api": "wikimedia", "category": "Low-resolution images",
     "min_side": 16, "use_original": True},
    {"name": "tilted_framing",      "api": "wikimedia", "category": "Dutch angle"},
    {"name": "closed_eyes",         "api": "wikimedia", "category": "Blinking"},
]

BACKUP_MESSY_TOPICS = [
    {"name": "accidental_feet_shot",  "api": "wikimedia", "category": "Feet of the photographer"},
    {"name": "photographer_shadow",   "api": "wikimedia", "category": "Shadow of the photographer"},
    {"name": "out_of_focus",          "api": "wikimedia", "category": "Out-of-focus"},
]

# ----- Batch 2: everyday phone-photo topics -----
BATCH2_TOPICS = [
    {"name": "tiktok_style",        "api": "wikimedia", "search": "selfie smartphone photo",
     "portrait_only": True},
    {"name": "ufo_alien_spaceship", "api": "wikimedia", "search": "UFO flying saucer photo"},
    {"name": "rocks_minerals",      "api": "wikimedia", "search": "mineral specimen crystal photo"},
    {"name": "stadium",             "api": "wikimedia", "search": "football stadium stands photo"},
    {"name": "concert_crowd",       "api": "wikimedia", "search": "concert crowd stage lights"},
    {"name": "fireworks",           "api": "wikimedia", "search": "fireworks night sky photo"},
    {"name": "receipts_tickets",    "api": "wikimedia", "search": "receipt OR \"boarding pass\" OR \"train ticket\""},
    {"name": "whiteboard_notes",    "api": "wikimedia", "search": "whiteboard notes classroom"},
    {"name": "car_damage",          "api": "wikimedia", "search": "damaged car dent accident"},
    {"name": "product_labels",      "api": "wikimedia", "search": "\"nutrition facts\" label"},
    {"name": "parking_signs",       "api": "wikimedia", "search": "parking garage level sign"},
    {"name": "medical_scans",       "api": "wikimedia", "search": "X-ray radiograph"},
    {"name": "home_repair",         "api": "wikimedia", "search": "water damage mold wall"},
    {"name": "airplane_window",     "api": "wikimedia", "search": "view from airplane window wing clouds"},
    {"name": "birthday_cake",       "api": "wikimedia", "search": "birthday cake candles"},
    {"name": "wedding",             "api": "wikimedia", "search": "wedding bride groom ceremony photo"},
    {"name": "graffiti_street_art", "api": "wikimedia", "search": "graffiti street art wall",
     "allow_art": True},
    {"name": "tattoos",             "api": "wikimedia", "search": "tattoo arm photo"},
    {"name": "cosplay_costumes",    "api": "wikimedia", "search": "cosplay costume convention"},
    {"name": "restaurant_menu",     "api": "wikimedia", "search": "restaurant menu board"},
]

BATCH2_BACKUP_TOPICS = [
    {"name": "aquarium_fish",       "api": "wikimedia", "search": "aquarium fish tank photo"},
    {"name": "christmas_lights",    "api": "wikimedia", "search": "christmas lights house night"},
    {"name": "snowstorm",           "api": "wikimedia", "search": "snowstorm street snow"},
    {"name": "gym_workout",         "api": "wikimedia", "search": "gym workout weights"},
    {"name": "hospital_room",       "api": "wikimedia", "search": "hospital room bed"},
    {"name": "broken_phone_screen", "api": "wikimedia", "search": "cracked smartphone screen"},
    {"name": "balcony_sunset",      "api": "wikimedia", "search": "sunset view from balcony"},
    {"name": "kids_drawings",       "api": "wikimedia", "search": "child drawing crayon",
     "allow_art": True},
]

# Each batch: where it saves, and its topic "groups".
# A group is (main topics, backup topics, how many full topics we need).
BATCHES = {
    "1": {
        "output_dir": PROJECT_ROOT / "downloaded_images",
        "manifest": SCRIPT_DIR / "manifest.json",
        "photos_only": False,
        "groups": [(CLEAN_TOPICS, [], 10),
                   (MESSY_TOPICS, BACKUP_MESSY_TOPICS, 10)],
    },
    "2": {
        "output_dir": PROJECT_ROOT / "downloaded_images_batch2",
        "manifest": SCRIPT_DIR / "manifest_batch2.json",
        "photos_only": True,
        "groups": [(BATCH2_TOPICS, BATCH2_BACKUP_TOPICS, 20)],
    },
}

# Only these image types are accepted (no SVG, TIFF, GIF, PDF, video...).
ALLOWED_MIME_TO_EXT = {
    "image/jpeg": "jpg",
    "image/png": "png",
}
IMAGE_SUFFIXES = (".jpg", ".png", ".part")   # file types this script creates


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def slugify(text):
    """Turn 'Street Scenes!' into 'street_scenes' (safe for file names)."""
    text = re.sub(r"[^a-z0-9]+", "_", text.lower())
    return text.strip("_")


def strip_html(text):
    """Wikimedia 'Artist' values often contain HTML links; keep only the text."""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", "", text)      # remove tags
    text = html.unescape(text)               # &amp; -> &
    return " ".join(text.split())            # tidy whitespace


def open_url(url, params=None):
    """
    Open a URL and return the response (use it in a 'with' block).

    * adds our User-Agent header
    * waits POLITE_DELAY_SECONDS before each request
    * retries temporary problems (timeouts, HTTP 429 and 5xx) with growing waits,
      and respects the server's "Retry-After" header when it sends one
    * raises an exception if it still fails, so the caller can skip that candidate
    """
    if params:
        url = url + "?" + urllib.parse.urlencode(params)

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        time.sleep(POLITE_DELAY_SECONDS)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            return urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS)
        except urllib.error.HTTPError as error:
            last_error = error
            # 429 = "too many requests", 5xx = server trouble: worth retrying.
            if error.code == 429 or error.code >= 500:
                wait = 2 ** attempt
                retry_after = error.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    wait = max(wait, int(retry_after) + 1)
                print(f"    HTTP {error.code}, retrying in {wait}s ...")
                time.sleep(wait)
                continue
            raise  # other errors (404, 403...) won't fix themselves
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            last_error = error
            wait = 2 ** attempt
            print(f"    network problem ({error}), retrying in {wait}s ...")
            time.sleep(wait)
    raise RuntimeError(f"giving up after {MAX_RETRIES} attempts: {last_error}")


def get_json(url, params=None):
    """Download a URL and decode it as JSON."""
    with open_url(url, params) as response:
        return json.load(response)


def download_to_file(url, path):
    """
    Stream a download straight into a file, a small piece at a time,
    so the whole image never has to sit in memory.
    """
    total = 0
    with open_url(url) as response, open(path, "wb") as out:
        while True:
            chunk = response.read(64 * 1024)     # 64 KB at a time
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_DOWNLOAD_BYTES:
                raise RuntimeError("file is unexpectedly large")
            out.write(chunk)


def license_is_allowed(license_name):
    """
    Accept only public domain, CC0, CC BY and CC BY-SA.
    Reject anything 'NonCommercial' (NC) or 'NoDerivatives' (ND), and
    anything we don't recognise (GFDL-only, fair use, unknown...).
    """
    if not license_name:
        return False
    name = license_name.lower().strip()
    words = re.split(r"[\s\-_]+", name)
    if "nc" in words or "nd" in words:
        return False
    if "public domain" in name or name.startswith("pd") or "cc0" in name:
        return True
    if name.startswith("cc by") or name.startswith("cc-by"):
        return True
    return False


def title_key(title):
    """
    A simplified title used to spot near-duplicates such as
    'Cathedral facade (5).jpg' and 'Cathedral facade (6).jpg':
    lower case, without the file extension, digits and punctuation.
    """
    stem = re.sub(r"^file:", "", title.lower())
    stem = re.sub(r"\.[a-z]+$", "", stem)
    return re.sub(r"[^a-z]+", "", stem)


def fingerprint_distance(a, b):
    """How many of the 64 fingerprint bits differ (0 = looks identical)."""
    return bin(a ^ b).count("1")


def check_image_file(path, expected_ext, min_side):
    """
    Check one downloaded file.
    Returns (problem, fingerprint):
      problem     - None if the file is a real, decodable JPEG/PNG of sensible
                    size, otherwise a short text explaining what is wrong
      fingerprint - a 64-bit number summarising what the picture looks like,
                    used to spot near-identical images
    """
    # 1) Magic bytes: the first bytes of a file tell us its real type.
    with open(path, "rb") as f:
        head = f.read(8)
    if expected_ext == "jpg" and not head.startswith(b"\xff\xd8\xff"):
        return "not a JPEG (bad file signature)", None
    if expected_ext == "png" and not head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "not a PNG (bad file signature)", None

    # 2) Let Pillow check the file structure, then fully decode the pixels.
    #    Each image is opened, checked and closed before the next one.
    try:
        with Image.open(path) as img:
            img.verify()                      # quick structural check
        with Image.open(path) as img:
            img.load()                        # actually decode the pixels
            width, height = img.size
            # "Difference hash": shrink to 9x8 grey pixels and record whether
            # each pixel is brighter than its right-hand neighbour.
            small = img.convert("L").resize((9, 8))
            pixels = small.tobytes()          # 72 brightness values, 0-255
    except Exception as error:               # Pillow raises many error types
        return f"Pillow could not read it ({error})", None

    if min(width, height) < min_side:
        return f"too small ({width}x{height})", None

    fingerprint = 0
    for row in range(8):
        for col in range(8):
            left = pixels[row * 9 + col]
            right = pixels[row * 9 + col + 1]
            fingerprint = (fingerprint << 1) | (1 if left > right else 0)
    return None, fingerprint


# ---------------------------------------------------------------------------
# Finding candidate images from each API
# ---------------------------------------------------------------------------

def wikimedia_candidates(topic, photos_only):
    """
    Yield candidate images from Wikimedia Commons for one topic: either a
    text search or the files inside a category.
    Each candidate is a dict with download_url, source_url, license, author, ext.
    Results are fetched page by page, only as many as we need.
    """
    # Settings shared by both kinds of query: which file details we want back.
    params = {
        "action": "query",
        "format": "json",
        "prop": "imageinfo",
        "iiprop": "url|mime|size|extmetadata",
        "iiurlwidth": THUMB_WIDTH,
        "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Categories",
    }
    if "category" in topic:
        # All files in the category ("generator" = feed these pages into imageinfo).
        params.update({
            "generator": "categorymembers",
            "gcmtitle": "Category:" + topic["category"],
            "gcmtype": "file",
            "gcmlimit": 40,
        })
    else:
        # Text search; "filetype:bitmap" limits results to raster images.
        params.update({
            "generator": "search",
            "gsrsearch": f"{topic['search']} filetype:bitmap",
            "gsrnamespace": 6,                # namespace 6 = "File:" pages
            "gsrlimit": 40,
        })

    # Should we skip paintings, drawings, renders, diagrams ...?
    skip_non_photos = photos_only and not topic.get("allow_art")

    for _page_number in range(8):             # at most 8 pages (320 files)
        data = get_json(WIKIMEDIA_API, params)
        pages = data.get("query", {}).get("pages", {})
        # Search results carry an 'index' (rank); keep that order when present.
        for page in sorted(pages.values(), key=lambda p: p.get("index", 0)):
            info_list = page.get("imageinfo")
            if not info_list:
                continue
            info = info_list[0]
            ext = ALLOWED_MIME_TO_EXT.get(info.get("mime"))
            if ext is None:
                continue                      # SVG, TIFF, GIF, PDF, video ...
            meta = info.get("extmetadata", {})
            license_name = meta.get("LicenseShortName", {}).get("value", "")
            if not license_is_allowed(license_name):
                continue

            title = page.get("title", "")
            if skip_non_photos:
                categories = meta.get("Categories", {}).get("value", "")
                if NOT_A_PHOTO_PATTERN.search(title + " | " + categories):
                    continue

            if topic.get("portrait_only") and info.get("height", 0) <= info.get("width", 0):
                continue                      # we want tall, phone-style pictures

            # Normally take the ~1024px thumbnail. For defect topics where
            # resizing would hide the defect, take the original if not huge.
            download_url = info.get("thumburl") or info.get("url")
            if topic.get("use_original"):
                if info.get("size", 0) > MAX_ORIGINAL_BYTES:
                    continue
                download_url = info.get("url")

            yield {
                "api": "wikimedia",
                "title": title,
                "download_url": download_url,
                "source_url": info.get("descriptionurl", ""),
                "license": license_name,
                "license_url": meta.get("LicenseUrl", {}).get("value", ""),
                "author": strip_html(meta.get("Artist", {}).get("value", "")),
                "ext": ext,
            }
        # Ask for the next page of results, if there is one.
        if "continue" not in data:
            return
        params.update(data["continue"])


def nasa_candidates(topic):
    """Yield candidate images from the NASA Image and Video Library."""
    for page_number in range(1, 4):           # at most 3 pages of results
        data = get_json(NASA_SEARCH_API, {
            "q": topic["search"], "media_type": "image", "page": page_number})
        items = data.get("collection", {}).get("items", [])
        if not items:
            return
        for item in items:
            info = (item.get("data") or [{}])[0]
            nasa_id = info.get("nasa_id")
            if not nasa_id:
                continue
            # The asset list gives every size NASA has (orig, large, medium...).
            try:
                assets = get_json(NASA_ASSET_API + urllib.parse.quote(nasa_id))
            except Exception as error:
                print(f"    skip {nasa_id}: asset list failed ({error})")
                continue
            hrefs = [a.get("href", "") for a in
                     assets.get("collection", {}).get("items", [])]
            # Prefer the medium (~1024px) rendition, then large, then small.
            chosen = None
            for size in ("~medium", "~large", "~small"):
                for href in hrefs:
                    lower = href.lower()
                    if size in lower and lower.endswith((".jpg", ".jpeg", ".png")):
                        chosen = href
                        break
                if chosen:
                    break
            if not chosen:
                continue
            # Some NASA links use http://; switch to https.
            chosen = chosen.replace("http://", "https://", 1)
            ext = "png" if chosen.lower().endswith(".png") else "jpg"
            author = (info.get("photographer") or info.get("secondary_creator")
                      or info.get("center") or "NASA")
            yield {
                "api": "nasa",
                "title": info.get("title", ""),
                "download_url": urllib.parse.quote(chosen, safe=":/~%"),
                "source_url": "https://images.nasa.gov/details/"
                              + urllib.parse.quote(nasa_id),
                "license": NASA_LICENSE,
                "license_url": "https://www.nasa.gov/nasa-brand-center/images-and-media/",
                "author": author,
                "ext": ext,
            }


# ---------------------------------------------------------------------------
# Main work
# ---------------------------------------------------------------------------

def fetch_topic(topic, batch, used_urls, failures):
    """
    Download IMAGES_PER_TOPIC good images for one topic.
    Returns the list of manifest entries (may be shorter than 5 if the
    topic ran out of acceptable candidates).
    """
    name = topic["name"]
    slug = slugify(name)
    output_dir = batch["output_dir"]
    min_side = topic.get("min_side", MIN_IMAGE_SIDE)
    entries = []
    fingerprints = []        # one per saved image, to catch near-duplicates
    title_keys = set()       # simplified titles of saved images

    if topic["api"] == "nasa":
        candidates = nasa_candidates(topic)
    else:
        candidates = wikimedia_candidates(topic, batch["photos_only"])

    try:
        for candidate in candidates:
            if len(entries) == IMAGES_PER_TOPIC:
                break
            url = candidate["download_url"]
            if not url or url in used_urls:
                continue                      # same file already used elsewhere
            used_urls.add(url)

            # Near-duplicate by name, e.g. "Facade (5)" vs "Facade (6)".
            # (Only for longer names: short ones like "IMG_1234" say nothing.)
            key = title_key(candidate["title"])
            if len(key) > 12 and key in title_keys:
                continue

            n = len(entries) + 1
            filename = f"{slug}_{n}.{candidate['ext']}"
            final_path = output_dir / filename
            temp_path = output_dir / (filename + ".part")

            # Download into a temporary ".part" file first.
            try:
                download_to_file(url, temp_path)
            except Exception as error:
                if temp_path.exists():
                    temp_path.unlink()
                failures.append(f"{name}: download failed for {url} ({error})")
                print(f"    skip (download failed): {candidate['title']}")
                continue

            # Check that it really is an image; if not, throw it away.
            problem, fingerprint = check_image_file(temp_path, candidate["ext"], min_side)
            if problem is None:
                for other in fingerprints:
                    if fingerprint_distance(fingerprint, other) <= DUPLICATE_DISTANCE:
                        problem = "looks almost identical to an image already saved"
                        break
            if problem:
                temp_path.unlink()
                failures.append(f"{name}: rejected {candidate['title']} ({problem})")
                print(f"    skip ({problem}): {candidate['title']}")
                continue

            temp_path.replace(final_path)     # good file: give it its real name
            fingerprints.append(fingerprint)
            title_keys.add(key)
            print(f"    saved {filename}  [{candidate['license']}]  {candidate['title']}")
            entries.append({
                "file": f"{output_dir.name}/{filename}",
                "topic": name,
                "source_url": candidate["source_url"],
                "download_url": url,
                "license": candidate["license"],
                "license_url": candidate["license_url"],
                "author": candidate["author"],
                "api": candidate["api"],
                "title": candidate["title"],
            })
    except Exception as error:
        # A search / category request itself failed; record it and move on.
        failures.append(f"{name}: search failed ({error})")
        print(f"    search failed: {error}")

    return entries


def save_manifest(manifest, path):
    """Write the manifest (saved after every topic so progress isn't lost)."""
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def load_complete_topics(manifest_path):
    """
    For resuming: read an earlier manifest and return {topic name: entries}
    for every topic that has all its images present on disk.
    """
    if not manifest_path.exists():
        return {}
    old_entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_topic = {}
    for entry in old_entries:
        by_topic.setdefault(entry["topic"], []).append(entry)
    complete = {}
    for topic_name, entries in by_topic.items():
        all_there = all((PROJECT_ROOT / e["file"]).exists() for e in entries)
        if len(entries) == IMAGES_PER_TOPIC and all_there:
            complete[topic_name] = entries
    return complete


def urls_used_by_other_batches(this_batch):
    """
    Download URLs already used by the OTHER batches' manifests (read only),
    so the same picture never appears in two batches.
    """
    urls = set()
    for batch_id, batch in BATCHES.items():
        if batch_id == this_batch or not batch["manifest"].exists():
            continue
        for entry in json.loads(batch["manifest"].read_text(encoding="utf-8")):
            urls.add(entry["download_url"])
    return urls


def main():
    # ---- Command-line options ----
    parser = argparse.ArgumentParser(description="Download a test set of openly licensed images.")
    parser.add_argument("--batch", choices=sorted(BATCHES), default="1",
                        help="which topic set to download (default: 1)")
    parser.add_argument("--fresh", action="store_true",
                        help="delete this batch's images and start over instead of resuming")
    args = parser.parse_args()

    batch = BATCHES[args.batch]
    output_dir = batch["output_dir"]
    manifest_path = batch["manifest"]

    # Windows consoles can choke on some characters in file titles; replace them.
    sys.stdout.reconfigure(errors="replace")
    output_dir.mkdir(exist_ok=True)
    print(f"Batch {args.batch}: images -> {output_dir}, manifest -> {manifest_path}")

    if args.fresh:
        # Start over: remove only this batch's own image/.part files.
        for old_file in output_dir.iterdir():
            if old_file.is_file() and old_file.suffix.lower() in IMAGE_SUFFIXES:
                old_file.unlink()
        complete = {}
    else:
        complete = load_complete_topics(manifest_path)
        if complete:
            print(f"Resuming: {len(complete)} topics already complete will be kept.")

    manifest = []
    failures = []
    used_urls = urls_used_by_other_batches(args.batch)
    for entries in complete.values():
        used_urls.update(e["download_url"] for e in entries)
    final_topics = []        # topics that ended up with 5 images
    unfilled_topics = []     # topics we had to give up on

    for main_topics, backup_topics, wanted in batch["groups"]:
        group = main_topics + backup_topics
        # Topics finished in an earlier run count straight away.
        filled = sum(1 for t in group if t["name"] in complete)
        for topic in group:
            name = topic["name"]
            if name in complete:
                print(f"\n== {name}: already complete, keeping it ==")
                manifest.extend(complete[name])
                final_topics.append(name)
                continue
            if filled == wanted:
                continue                      # enough topics already; skip the rest
            source = (f"Category:{topic['category']}" if "category" in topic
                      else f"search: {topic['search']}")
            print(f"\n== {name} ({topic['api']}, {source}) ==")
            entries = fetch_topic(topic, batch, used_urls, failures)
            if len(entries) == IMAGES_PER_TOPIC:
                manifest.extend(entries)
                final_topics.append(name)
                filled += 1
            else:
                # Not enough properly licensed images: drop the topic entirely
                # (keeping its files would leave a half-filled topic).
                print(f"    only {len(entries)} usable images - dropping this topic")
                for entry in entries:
                    (PROJECT_ROOT / entry["file"]).unlink()
                unfilled_topics.append(f"{name} ({source}, only {len(entries)} usable)")
            save_manifest(manifest, manifest_path)

    save_manifest(manifest, manifest_path)

    # Tidy up: remove leftover files in this batch's folder that aren't in the
    # manifest (e.g. from a run that was stopped half-way through a topic).
    in_manifest = {Path(e["file"]).name for e in manifest}
    for path in output_dir.iterdir():
        if (path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                and path.name not in in_manifest):
            path.unlink()

    # ---- Final summary ----
    print("\n================ SUMMARY ================")
    for name in final_topics:
        count = sum(1 for e in manifest if e["topic"] == name)
        print(f"  {name:24s} {count}")
    print(f"  TOTAL                    {len(manifest)}")
    for api_name in ("wikimedia", "nasa"):
        count = sum(1 for e in manifest if e["api"] == api_name)
        print(f"  from {api_name:10s}          {count}")

    print("\n  Licenses:")
    license_counts = {}
    for entry in manifest:
        license_counts[entry["license"]] = license_counts.get(entry["license"], 0) + 1
    for license_name, count in sorted(license_counts.items(), key=lambda x: -x[1]):
        print(f"    {count:3d}  {license_name}")

    print(f"\n  Topics that could not be filled: {unfilled_topics or 'none'}")
    print(f"\n  Skipped / failed candidates: {len(failures)}")
    for message in failures:
        print(f"    - {message}")
    print(f"\nManifest written to {manifest_path}")


if __name__ == "__main__":
    main()
