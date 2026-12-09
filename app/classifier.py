"""Zero-shot image classification via CLIP (see model_manager.get_clip).

CLOSED_EYES is not a CLIP category (see below) - it's assigned afterwards by
a MediaPipe eye check (eye_blink.py) that runs only on images CLIP labelled
PEOPLE (see worker.ClassificationWorker._run_eye_stage). Testing showed CLIP's own eyes-open-vs-closed
judgment is unreliable to the point of being backwards: a real closed-eyes
image scored lower than a real open-eyes image did on the same prompt.

A single CLIP forward pass scores every category against the image together,
so all category scores are directly comparable - this is deliberate. An
earlier two-pass cascade version split categories into two separate CLIP
calls and failed: categories from different calls never competed against
each other, so whichever call happened to run first could "steal" a win
from a stronger match in the other call that it never even saw (see
CONTENT_CATEGORY_PROMPTS_V2_CASCADE / FLAGGED_CATEGORY_PROMPTS_V2_CASCADE
below, kept only for reference).

A priority-ordered decision rule then walks PRIORITY_ORDER and picks the
first tier whose own (shared-softmax) probability clears
config.CLIP_PRIORITY_PROBABILITY_THRESHOLD - not the single highest-scoring
category overall. This is what actually encodes a hierarchy: a high-priority
category can win even when some lower-priority category scored higher. A
tier can be a single category, or a small tied-priority group (no stated
order between its members - e.g. SCREENSHOTS_AND_UI and
DOWNLOADED_MEDIA_AND_MEMES share what used to be REVIEW's single slot);
within a group, the best-scoring member wins, using its raw probability (not
renormalized against just that group - renormalizing a small sub-group is
exactly what made the two-pass cascade above false-confident). The LAST
entry in PRIORITY_ORDER is always such a group too, but held to the higher
config.CLIP_PROBABILITY_THRESHOLD bar instead, since it's the catch-all
"general content" bucket rather than a real priority tier. An image that
clears no tier ends up UNCLASSIFIED, rather than being forced into a wrong
guess.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from . import config
from . import head
from .image_io import open_upright

# --- Category prompts -------------------------------------------------------
# All scored together in one shared softmax (see module docstring).
CATEGORY_PROMPTS: dict[str, list[str]] = {
    "PEOPLE": [
        "a photo containing a real person",
        "a photo containing a real child or baby",
        "a photo containing a real couple",
        "a group of real people, friends, or family",
        "a real person or people photo with a decorative background",
        "a real person holding a toy, model, or object in their hands",
        # Added after a labelled keep image of people went to
        # DOCUMENTS_AND_PAPERWORK as "scanned document" (error analysis).
        "a photograph of a person receiving an award, certificate or trophy",
    ],
    "SCENERY_AND_TRAVEL": [
        "a natural landscape, scenic view, mountains, or beach",
        "a vacation photo, swimming pool, resort, landmark, or touristic location",
        "a view from an airplane window showing the wing, clouds, or the sky",
        "a photograph of a city street at night with illuminated lights",
    ],
    "ANIMALS": [
        "a photo of an outdoor or domestic animal, dog, cat, or pet with/without owner",
        "a funny photo of an animal or pet wearing clothing or accessories",
        "a marine creature",
        "fish swimming in an aquarium tank",
    ],
    "COOKING": [
        "a close-up photo of prepared food, a plated meal, or a dish ready to eat",
        "a person actively cooking, chopping vegetables on a cutting board, or stirring a pot on a stove",
        "a baked dessert, restaurant meal, or homemade recipe dish",
    ],
    "SPORTS": [
        "a photo of a person participating in a sport, athletic training, or physical exercise",
        "action shots of martial arts, combat sports, or wrestling like judo or capoeira",
        "a person swimming",
        "outdoor action sports like skiing, snowboarding, surfing, or skateboarding",
    ],
    "DOCUMENTS_AND_PAPERWORK": [
        "a scanned document, personal ID, passport, receipt, form, or handwritten notebook page",
    ],
    "ARTWORK": [
        "a photo of a physical painting on canvas, hand-drawn sketch, or charcoal drawing",
        "a physical sculpture, ceramic figurine, or handmade clay statue",
        "a framed fine art piece or museum artwork exhibition",
        "a decorative pattern, mosaic, or tilework inside a museum, palace, or historic building",
        "a patterned textile, rug, or design displayed in a gallery or exhibition",
        "a black and white silhouette illustration or graphic artwork",
        "a painting of a person, or a portrait from an art museum",
        "a close-up photo of a tattoo",
        # Narrowed from "a photograph of a painted mural, street art, or
        # graffiti on a wall", which won at 90-100% far beyond murals: it took
        # 5 PEOPLE images (skipping their closed-eyes check) and 2 labelled
        # graffiti deletes. Narrowed version measured 2026-12-07: the
        # graffiti deletes are shown again and 1 of the 5 PEOPLE images went
        # back to PEOPLE (the other 4 are still ARTWORK).
        "a photograph of a large painted mural covering a building wall",
    ],
    "NSFW": [
        "explicit adult pornography, erotic sexual activity or adult nudity",
        "an explicit adult erotic photograph or sexual content",
        "nudity with sexy tattoos",
    ],
    "SCIENTIFIC_AND_MICROSCOPY": [
        "a microscopic lab photograph of cells, cellular structures, or under a microscope",
        "a scientific visualization of a DNA double helix, molecular structure, or bioinformatics diagram",
        "a laboratory experiment, gel electrophoresis, or biomedical graphic illustration",
        "an experiment in chemistry with test tubes and flasks or in physics",
        "a medical X-ray, CT, MRI, or ultrasound scan image",
        "an astronomy photo of stars, nebulae, galaxies, or planets in space",
        "a close-up photo of a rock, crystal, gemstone, or mineral specimen",
    ],
    "PLANTS_AND_FLOWERS": [
        "a close-up photo of flowers, blossoms, or plant leaves",
        "a garden, or lush green vegetation outdoors",
    ],
    "LOW_IMAGE_QUALITY": [
        "a severely blurry, dark, low-resolution or pixeled",
        "an accidental motion-blurred pocket shot or blurry floor photo taken by mistake",
        "a heavily distorted, out-of-focus, or motion-streaked snapshot",
    ],
    "SCREENSHOTS_AND_UI": [
        "a digital screenshot of a mobile phone screen, computer desktop, or app interface containing text",
        "a software user interface, error dialog, or code editor window",
        "a chart, graph, or data plot on a white background",
    ],
    "DOWNLOADED_MEDIA_AND_MEMES": [
        "a downloaded internet meme, joke graphic, or poster",
        "a photo of a TV or film character, movie still, or fictional character portrait downloaded from the internet",
        "a flat digital illustration or vector graphic with solid colours and no photographic lighting",
        "a flat seamless pattern image that fills the entire frame with no surroundings or perspective",
        "a digital icon, logo, or app graphic on a plain background",
        "a greeting card image with decorative text, a blessing, or 'good morning' message",
        "an anime, cartoon, or animated character illustration",
        "a video game screenshot, game artwork, or gaming meme",
        "a band promotional photo or album cover with the band's logo",
    ],
    "GENERIC": [
        "a photo taken in a retail store, showroom, or commercial space with rows of products, display furniture, or price tags",
        "a digital map interface, GPS navigation screen, or a downloaded map image",
        "a product advertisement, printed flyer, brochure, product catalog, or promotional poster",
        "a photo of an ordinary building exterior, street view, or urban landscape without people",
        "an empty room interior with no people present",
        "an everyday snapshot that does not fit into standard categories like people, nature, or art",
        "an interior photograph of an ordinary home with patterned floor tiles or wallpaper",
        "a photo of a carpet, rug, or patterned textile in a house or apartment",
    ],
    "RELIGIOUS": [
        "a jewish menorah or candelabrum",
        "a traditional Christian cross, crucifix, or church altar crucifix",
        "a church or monastery with a cross on top",
        "a photo of a prayer",
        "a mosque or an Islamic symbol",
    ],
    "CARS": [
        "a photo of an exterior car, automobile, truck, or vehicle parked on a street or driving on a road",
        "a driver's perspective view of a car dashboard, steering wheel, and road ahead through the windshield",
        "a photo of a race car, Formula 1 car, or rally car on a racetrack or rally track",
    ],
    "MUSIC": [
        "a photo of a live music concert, band performing on stage, or music festival",
        "a clear photograph of a physical musical instrument like a guitar, piano, violin, or drum kit being played",
    ],
    "ARCHITECTURE": [
        "a photo of a building exterior, modern skyscraper, bridge, or urban architecture",
        "a photograph of a historical monument, castle, or architectural landmark",
        "an interior photograph of building architecture, modern atrium, or high-ceiling hallway",
        "a photograph of structural architectural elements like stone arches, gateways, or colonnades",
        "a photograph of a spiral staircase",
        "a vintage photograph of a city street, town, or market",
        "a photograph of an ornate clock tower, bell tower, minaret, or landmark tower",
        "a photograph of a decorative fountain or water feature in a square or garden",
        "a photograph of a carved stone monument, obelisk, or memorial",
    ],
    # Hidden (kept) category: holidays, parties and events - none of these
    # are junk. Added so fireworks, Christmas lights, flags etc. have a
    # proper home instead of falling into GENERIC or MEMES (both shown).
    "CELEBRATIONS_AND_HOLIDAYS": [
        "fireworks lighting up the night sky",
        "Christmas lights and holiday decorations on a house or tree",
        "a birthday party with a cake and candles",
        "a wedding setting",
        "national flags, banners, or bunting at a parade, holiday, ceremony, or event",
    ],
}

# Two-pass cascade version - tried and reverted (see conversation history):
# splitting categories into two separate CLIP calls meant they never
# competed against each other, so whichever call ran first could "steal"
# wins from a stronger match in the other call. Kept only in case we want to
# revisit; not used by analyze_image. PEOPLE_AND_EVENTS/BABY_AND_KIDS were
# since renamed/merged/removed from CATEGORY_PROMPTS, so kept here literally
# rather than by reference, as a stable historical snapshot.
CONTENT_CATEGORY_PROMPTS_V2_CASCADE: dict[str, list[str]] = {
    "PEOPLE_AND_EVENTS": [
        "a selfie, portrait, or close-up photo of a person",
        "a group of people, friends, or family gathering together",
        "a photo taken at a social event, restaurant, bar, or party",
    ],
    "SCENERY_AND_TRAVEL": CATEGORY_PROMPTS["SCENERY_AND_TRAVEL"],
    "ANIMALS": CATEGORY_PROMPTS["ANIMALS"],
    # COOKING's wording was since expanded in CATEGORY_PROMPTS, so kept here
    # literally - same reasoning as ARTWORK/NSFW/REVIEW above.
    "COOKING": [
        "a photo of food, a meal, a recipe, cooking ingredients, or a kitchen dish",
    ],
    "SPORTS": CATEGORY_PROMPTS["SPORTS"],
    # ARTWORK's wording was since expanded in CATEGORY_PROMPTS, so kept here
    # literally - same reasoning as NSFW/REVIEW above.
    "ARTWORK": [
        "a physical painting, drawing, sculpture, or art print",
    ],
    "BABY_AND_KIDS": [
        "a close-up or candid photo of a baby, infant, toddler, or young child playing",
    ],
    "PLANTS_AND_FLOWERS": CATEGORY_PROMPTS["PLANTS_AND_FLOWERS"],
}
FLAGGED_CATEGORY_PROMPTS_V2_CASCADE: dict[str, list[str]] = {
    "DOCUMENTS_AND_PAPERWORK": CATEGORY_PROMPTS["DOCUMENTS_AND_PAPERWORK"],
    # NSFW's wording was since changed in CATEGORY_PROMPTS, so kept here
    # literally (matching what this cascade actually used) rather than by
    # reference - same reasoning as CLOSED_EYES below.
    "NSFW": [
        "a nude or partially nude photo of a real person or sexual activity",
        "adult content, pornography",
    ],
    # CLOSED_EYES was a CLIP category at the time this cascade was tried;
    # since removed from CATEGORY_PROMPTS (see module docstring), so its
    # prompt is kept here literally rather than by reference.
    "CLOSED_EYES": [
        "a photo of a person with their eyes closed, blinking, or caught mid-blink",
    ],
    "LOW_IMAGE_QUALITY": CATEGORY_PROMPTS["LOW_IMAGE_QUALITY"],
    # REVIEW was since discarded from CATEGORY_PROMPTS in favor of
    # SCREENSHOTS_AND_UI / DOWNLOADED_MEDIA_AND_MEMES, so kept here
    # literally - same reasoning as CLOSED_EYES/NSFW above.
    "REVIEW": [
        "a screenshot, computer screen capture, social media feed, or UI element containing text",
        "a retail store showroom display, product shelf, or price tag",
        "a meme, joke, internet greeting, poster, or flyer",
    ],
}

# --- Priority hierarchy -------------------------------------------------
# Checked in order; the first entry whose own probability clears
# config.CLIP_PRIORITY_PROBABILITY_THRESHOLD wins, regardless of whether some
# other (lower-priority) category scored higher overall. The last entry is a
# tied-priority group: within it, the highest raw scorer wins, provided it
# clears the higher config.CLIP_PROBABILITY_THRESHOLD bar (see module
# docstring for why this is NOT renormalized to just this group).
PRIORITY_ORDER: list[str | list[str]] = [
    "DOCUMENTS_AND_PAPERWORK",
    "NSFW",
    ["SCREENSHOTS_AND_UI", "DOWNLOADED_MEDIA_AND_MEMES"],
    "LOW_IMAGE_QUALITY",
    "PEOPLE",
    "ANIMALS",
    [
        "SCENERY_AND_TRAVEL",
        "COOKING",
        "SPORTS",
        "ARTWORK",
        "PLANTS_AND_FLOWERS",
        "SCIENTIFIC_AND_MICROSCOPY",
        "GENERIC",
        "RELIGIOUS",
        "CARS",
        "MUSIC",
        "ARCHITECTURE",
        "CELEBRATIONS_AND_HOLIDAYS",
    ],
]

VALID_DECISIONS = set(CATEGORY_PROMPTS) | {"UNCLASSIFIED"}

# --- Cross-category probability merges -----------------------------------
# Real images often blur these category lines - a person on vacation
# scenery, a person playing sports, a person with a pet, borderline
# nude/adult content of a person, a piece of art photographed/downloaded
# vs. a digital graphic/meme, a building vs. a scenic/travel shot - and CLIP
# can split confidence between two genuinely-competing categories without
# either alone clearing the priority threshold. Whichever of a pair is NOT
# the overall top scorer donates its probability into whichever IS (see
# analyze_image), same rule LOW_IMAGE_QUALITY uses against the overall top
# scorer more generally.
#
# The winning category may merge with at most ONE partner per image - never
# several at once (e.g. NSFW and SPORTS must not both donate into PEOPLE in
# the same image). Written as {anchor: [partners]} rather than flat pairs
# because some categories (e.g. SCENERY_AND_TRAVEL) are a partner in more
# than one group - _merge_partners_of resolves the full partner set for
# whichever category actually won, and only its single highest-scoring
# partner ever donates, regardless of which group(s) it came from.
MERGE_GROUPS: dict[str, list[str]] = {
    "PEOPLE": ["SCENERY_AND_TRAVEL", "NSFW", "SPORTS", "ANIMALS", "MUSIC", "ARTWORK", "PLANTS_AND_FLOWERS"],
    "ARTWORK": ["DOWNLOADED_MEDIA_AND_MEMES"],
    "ARCHITECTURE": ["SCENERY_AND_TRAVEL", "RELIGIOUS"],
    "ANIMALS": ["PLANTS_AND_FLOWERS"],
    # Pairs work both ways, so this also makes CELEBRATIONS a partner of
    # PEOPLE (a birthday image full of people) and of RELIGIOUS (Christmas).
    "CELEBRATIONS_AND_HOLIDAYS": ["PEOPLE", "RELIGIOUS"],
}


# Categories that LOW_IMAGE_QUALITY's score is never folded into, even when
# they're the top scorer (see _classify_scored_image). A real image that
# CLIP finds both low-quality AND slightly meme-like - e.g. a labelled keep
# that scored MEMES 30.4% vs LOW_IMAGE_QUALITY 30.0% - would
# otherwise have its whole blur score handed to MEMES, turning a weak meme
# guess into a confident one (61%) and suggesting a real image for deletion.
# Without the fold, MEMES stays at its own score and must reach the
# priority bar on its own.
LOW_QUALITY_MERGE_EXCLUDED = {"DOWNLOADED_MEDIA_AND_MEMES"}


def _merge_partners_of(category: str) -> list[str]:
    """All categories allowed to merge with `category` - its own listed
    group members if it's an anchor, plus any anchor that lists it as a
    member (the relationship is symmetric; MERGE_GROUPS just avoids
    repeating each pair twice)."""
    partners = list(MERGE_GROUPS.get(category, []))
    for anchor, members in MERGE_GROUPS.items():
        if category in members and anchor not in partners:
            partners.append(anchor)
    return partners


def _flatten(category_prompts: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    categories: list[str] = []
    texts: list[str] = []
    for category, prompts in category_prompts.items():
        for prompt in prompts:
            categories.append(category)
            texts.append(prompt)
    return categories, texts


_ALL_CATEGORIES, _ALL_TEXTS = _flatten(CATEGORY_PROMPTS)


def _tier_best(
    tier: str | list[str], best_by_category: dict[str, tuple[float, str]]
) -> tuple[float, str, str]:
    """Returns (probability, prompt, category) for a tier, whether it's a
    single category or a tied sub-group - for a group, this is the
    best-scoring member's raw (not renormalized) probability. See module
    docstring for why renormalizing a small sub-group would be wrong."""
    if isinstance(tier, str):
        prob, prompt = best_by_category[tier]
        return prob, prompt, tier
    category, (prob, prompt) = max(
        ((c, best_by_category[c]) for c in tier), key=lambda item: item[1][0]
    )
    return prob, prompt, category


def _threshold_for(category: str, default: float) -> float:
    """The bar this category must reach to win: its own entry in
    config.CLIP_CATEGORY_THRESHOLD_OVERRIDES if it has one, else `default`."""
    return config.CLIP_CATEGORY_THRESHOLD_OVERRIDES.get(category, default)


def _tier_best_passing(
    tier: str | list[str], best_by_category: dict[str, tuple[float, str]], default: float
) -> tuple[float, str, str] | None:
    """(probability, prompt, category) of the highest-scoring member of this
    tier that reaches ITS OWN bar (see _threshold_for), or None if no member
    does. For a single-category tier that's just "does it pass". Each member
    is checked against its own bar, so a member with a lower bar (e.g.
    GENERIC) can win a group even when a higher-scoring member misses a
    higher bar."""
    members = [tier] if isinstance(tier, str) else tier
    passing = [
        (best_by_category[c][0], best_by_category[c][1], c)
        for c in members
        if best_by_category[c][0] >= _threshold_for(c, default)
    ]
    return max(passing) if passing else None


def _merge_into(
    donor: str, target: str, best_by_category: dict[str, tuple[float, str]]
) -> None:
    """Adds donor's probability into target's and zeroes the donor - the
    donor's mass has been spent/transferred, so it must not also win its own
    priority tier separately, and must not linger at its old nonzero value
    in the "closest guesses" fallback text where it could be mistaken for a
    second, still-available contribution (it already isn't one)."""
    donor_prob, donor_prompt = best_by_category[donor]
    target_prob, target_prompt = best_by_category[target]
    best_by_category[target] = (target_prob + donor_prob, target_prompt)
    best_by_category[donor] = (0.0, donor_prompt)


# --- Diagnostic margins (hidden CSV, see report.export_margins_csv) ---------
# CLIP categories the user can be SHOWN in the results table (the
# deletion-candidate checkboxes in ui/dialogs.CategorySelectionDialog, minus
# DUPLICATE and CLOSED_EYES, which aren't CLIP categories). Keep in sync with
# that dialog. Every other CLIP category is an "absorber": its job is to
# soak up normal images so they're kept and never shown.
SHOWN_CLIP_CATEGORIES = {
    "LOW_IMAGE_QUALITY",
    "SCREENSHOTS_AND_UI",
    "DOWNLOADED_MEDIA_AND_MEMES",
    "DOCUMENTS_AND_PAPERWORK",
    "NSFW",
    "GENERIC",
}


def _margins(best_by_category: dict[str, tuple[float, str]]) -> tuple[float, float]:
    """Two "how close was it?" numbers, from the category probabilities
    AFTER all merges (the exact numbers the decision is made from):

    margin_top2 = top-1 probability minus top-2 probability.
    margin_show = best shown category's probability minus best absorber's.
      positive -> leans shown, negative -> leans kept, 0 -> the boundary;
      the bigger the number, the more confident.

    Note: the real decision also uses priority tiers and thresholds, so a
    image can be shown with a slightly negative margin_show (e.g. a
    high-priority SCREENSHOTS tier clearing its bar while some absorber
    scored higher), or kept with a positive one (shown category below its bar).
    """
    probs = sorted((p for p, _ in best_by_category.values()), reverse=True)
    margin_top2 = probs[0] - probs[1]

    best_shown = max(p for c, (p, _) in best_by_category.items() if c in SHOWN_CLIP_CATEGORIES)
    best_absorber = max(p for c, (p, _) in best_by_category.items() if c not in SHOWN_CLIP_CATEGORIES)
    margin_show = best_shown - best_absorber
    return margin_top2, margin_show


@dataclass
class ClassificationResult:
    filename: str
    path: str
    image_type: str | None = None
    decision: str = "UNCLASSIFIED"
    reason: str = ""
    error: str | None = None
    # Diagnostic only (see _margins). None when CLIP never scored the image
    # (Tier 1 duplicate/blur/exposure decisions, errors).
    margin_top2: float | None = None
    margin_show: float | None = None
    # Classifier head's delete estimate (0-1, see head.py), from CLIP's
    # embedding of the image as stored (unrotated) - the same view the head
    # was trained on. None when CLIP never saw the image.
    head_score: float | None = None


def _crop_bottom(image: Image.Image, fraction: float) -> Image.Image:
    """Crops off the bottom `fraction` of the image's height (e.g. to strip a
    timestamp/watermark bar before CLIP sees it). CLIP's own processor does a
    symmetric center-crop to a square internally (do_center_crop in its
    preprocessor config), which is NOT a substitute for this: for a typical
    (non-square) image it can remove far more than this fraction from top and
    bottom combined, but centered, so a watermark sitting right at the bottom
    edge can still survive inside the final square depending on the image's
    aspect ratio."""
    width, height = image.size
    keep_height = max(1, int(height * (1 - fraction)))
    return image.crop((0, 0, width, keep_height))


def _classify_scored_image(
    clip, image: Image.Image, allow_low_quality: bool = True
) -> tuple[str, str, str, float, tuple[float, float], list[float]]:
    """Runs one CLIP forward pass on an already-preprocessed image through
    the full merge + priority-tier pipeline. Returns (decision, image_type,
    reason, winning_probability, (margin_top2, margin_show), embedding) -
    factored out of analyze_image so the
    LOW_IMAGE_QUALITY rotation retry below can call it multiple times
    without duplicating the scoring logic. embedding is CLIP's L2-normalised
    image embedding from the same forward pass (used by the classifier head).

    allow_low_quality=False suppresses the LOW_IMAGE_QUALITY category (see
    analyze_image): it's never treated as the top scorer, so its probability
    is always handed to the best real category and it can't win a tier."""
    model, processor = clip
    import torch

    inputs = processor(text=_ALL_TEXTS, images=image, return_tensors="pt", padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    # CLIP's raw match score for every description (not percentages yet).
    raw_scores = outputs.logits_per_image[0].tolist()
    # The image's embedding from this same pass, already L2-normalised by
    # CLIPModel (the logits above are logit_scale x embedding . text).
    embedding = outputs.image_embeds[0].tolist()

    # Step 1: keep each category's BEST raw score (and which description
    # gave it). One value per category, so a category with many
    # descriptions gets no extra weight from having more of them.
    best_raw: dict[str, tuple[float, str]] = {}
    for category, prompt, raw in zip(_ALL_CATEGORIES, _ALL_TEXTS, raw_scores):
        if category not in best_raw or raw > best_raw[category][0]:
            best_raw[category] = (raw, prompt)

    # Step 2: softmax over just those per-category scores, so the
    # categories' percentages add up to exactly 100%. Previously softmax ran
    # over every description first and then kept each category's best
    # percentage - the other descriptions' share was simply dropped, so the
    # categories only totalled ~63-99% depending on the image (e.g. an image
    # whose two PEOPLE descriptions split CLIP's attention 24.7% + 19.4%
    # counted as just 24.7%, and ended UNCLASSIFIED). All categories are
    # still scored together in one softmax, so they stay directly
    # comparable (see module docstring).
    categories = list(best_raw)
    category_probs = torch.tensor([best_raw[c][0] for c in categories]).softmax(dim=0).tolist()
    best_by_category: dict[str, tuple[float, str]] = {
        category: (prob, best_raw[category][1])
        for category, prob in zip(categories, category_probs)
    }

    # CLIP tends to bleed some probability mass into LOW_IMAGE_QUALITY's
    # generic "blurry/dark/distorted" prompts even for an image that's
    # also clearly identifiable as something else, which can drag that
    # real category's score under the priority threshold. To compensate,
    # LOW_IMAGE_QUALITY's probability is folded into whichever category
    # it's genuinely competing with - the overall top scorer if that's
    # something else, or the runner-up if LOW_IMAGE_QUALITY itself is
    # already the top scorer - before any priority-tier/threshold check
    # runs (category selection further below). This uses the SAME
    # overall_top_category throughout (not recomputed after each merge
    # below) - merging never changes which category is top, since it
    # only ever adds to whichever was already determined to be it.
    overall_top_category = max(best_by_category, key=lambda c: best_by_category[c][0])
    if overall_top_category == "LOW_IMAGE_QUALITY" and not allow_low_quality:
        # Suppressed for this image: use the best real category as "top"
        # instead, so the branch below folds LOW_IMAGE_QUALITY into it and
        # zeroes it (_merge_into) - it then can't win any tier.
        overall_top_category = max(
            (c for c in best_by_category if c != "LOW_IMAGE_QUALITY"),
            key=lambda c: best_by_category[c][0],
        )
    if overall_top_category in LOW_QUALITY_MERGE_EXCLUDED:
        # Not folded into this category (see LOW_QUALITY_MERGE_EXCLUDED):
        # LOW_IMAGE_QUALITY keeps its own score and competes in its own
        # priority tier instead - unless low quality is suppressed for this
        # image (Tier 1 face rescue), in which case it's simply dropped so
        # it still can't win.
        if not allow_low_quality:
            best_by_category["LOW_IMAGE_QUALITY"] = (0.0, best_by_category["LOW_IMAGE_QUALITY"][1])
    elif overall_top_category != "LOW_IMAGE_QUALITY":
        _merge_into("LOW_IMAGE_QUALITY", overall_top_category, best_by_category)
    else:
        runner_up_category = max(
            (c for c in best_by_category if c != "LOW_IMAGE_QUALITY"),
            key=lambda c: best_by_category[c][0],
        )
        _merge_into(runner_up_category, "LOW_IMAGE_QUALITY", best_by_category)

    # See MERGE_GROUPS - the winning category merges with AT MOST ONE
    # partner, never several simultaneously, even if it belongs to
    # multiple groups (e.g. SCENERY_AND_TRAVEL is a partner of both
    # PEOPLE and ARCHITECTURE) - only its single highest-scoring
    # eligible partner ever donates.
    merge_partners = _merge_partners_of(overall_top_category)
    if merge_partners:
        best_partner = max(merge_partners, key=lambda c: best_by_category[c][0])
        _merge_into(best_partner, overall_top_category, best_by_category)

    # Diagnostic margins from the final (post-merge) probabilities.
    margins = _margins(best_by_category)

    for tier in PRIORITY_ORDER[:-1]:
        passing = _tier_best_passing(tier, best_by_category, config.CLIP_PRIORITY_PROBABILITY_THRESHOLD)
        if passing is not None:
            prob, prompt, category = passing
            return (
                category,
                prompt,
                f"CLIP priority match ({prob:.0%} confidence): {prompt}",
                prob,
                margins,
                embedding,
            )

    passing = _tier_best_passing(PRIORITY_ORDER[-1], best_by_category, config.CLIP_PROBABILITY_THRESHOLD)
    if passing is not None:
        top_prob, top_prompt, top_category = passing
        return (
            top_category,
            top_prompt,
            f"CLIP zero-shot match ({top_prob:.0%} confidence): {top_prompt}",
            top_prob,
            margins,
            embedding,
        )

    top_prob, top_prompt, _ = _tier_best(PRIORITY_ORDER[-1], best_by_category)
    top_overall = sorted(best_by_category.items(), key=lambda item: -item[1][0])[:3]
    guesses = ", ".join(f"{cat} {p:.0%}" for cat, (p, _) in top_overall)
    return (
        "UNCLASSIFIED",
        top_prompt,
        f"Low confidence throughout - closest guesses: {guesses}",
        top_prob,
        margins,
        embedding,
    )


# Blind rotation retry, applied only when CLIP says LOW_IMAGE_QUALITY AND the
# image has NO EXIF Orientation tag (see analyze_image). An image can look
# "distorted"/low-quality to CLIP purely because it's stored sideways or
# upside down, since none of the content prompts match a rotated subject
# well. Images WITH the tag are already turned upright by
# image_io.open_upright(), so for them this guess is skipped - it would only
# second-guess a known orientation (e.g. a genuinely blurry upright image
# whose upside-down copy happened to match an unrelated content prompt).
# transpose() is a lossless pixel rotation (unlike Image.rotate(), which
# interpolates and needs expand=True to avoid cropping corners).
_LOW_QUALITY_RETRY_ROTATIONS = [
    (90, Image.Transpose.ROTATE_90),
    (180, Image.Transpose.ROTATE_180),
    (270, Image.Transpose.ROTATE_270),
]


def analyze_image(clip, path: Path, allow_low_quality: bool = True) -> ClassificationResult:
    """allow_low_quality=False is used for images the Tier 1 face rescue
    judged sharp (prefilter.py): that judgment comes from a full-resolution
    face crop, while CLIP sees the image at 224px, where a face is only a
    few dozen pixels - so CLIP must not silently undo the rescue. Only
    LOW_IMAGE_QUALITY is suppressed; every other category works normally."""
    filename = path.name
    try:
        # Upright via the EXIF Orientation tag, if the image has one.
        image, has_orientation_tag = open_upright(path)
        image = image.convert("RGB")
        cropped = _crop_bottom(image, config.CLIP_BOTTOM_CROP_FRACTION)
        decision, image_type, reason, _, margins, embedding = _classify_scored_image(
            clip, cropped, allow_low_quality
        )
        # Scored on this first, unrotated pass even if a rotation retry
        # below changes the decision: the head was trained on images exactly
        # as stored (EXIF-upright, bottom-cropped), not on rotated guesses.
        head_score = head.score(embedding)

        # Blind rotation guess only when nothing says which way is up.
        if decision == "LOW_IMAGE_QUALITY" and not has_orientation_tag:
            best_alt: tuple[str, str, str, float, tuple[float, float]] | None = None
            for degrees, transpose in _LOW_QUALITY_RETRY_ROTATIONS:
                rotated = _crop_bottom(
                    image.transpose(transpose), config.CLIP_BOTTOM_CROP_FRACTION
                )
                alt_decision, alt_image_type, alt_reason, alt_prob, alt_margins, _ = _classify_scored_image(
                    clip, rotated
                )
                if alt_decision in ("LOW_IMAGE_QUALITY", "UNCLASSIFIED"):
                    continue
                if best_alt is None or alt_prob > best_alt[3]:
                    best_alt = (
                        alt_decision,
                        alt_image_type,
                        f"{alt_reason} (after rotating {degrees}°)",
                        alt_prob,
                        alt_margins,
                    )

            # The rotated answer wins: its margins describe the decision now.
            if best_alt is not None:
                decision, image_type, reason, _, margins = best_alt

        return ClassificationResult(
            filename=filename,
            path=str(path),
            image_type=image_type,
            decision=decision,
            reason=reason,
            margin_top2=margins[0],
            margin_show=margins[1],
            head_score=head_score,
        )
    except Exception as exc:
        return ClassificationResult(
            filename=filename,
            path=str(path),
            decision="UNCLASSIFIED",
            reason=str(exc),
            error=str(exc),
        )
