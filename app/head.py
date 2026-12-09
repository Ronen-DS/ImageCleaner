"""Classifier head: a second opinion on images the app would show.

A logistic regression trained on hand-labelled images (see config.py's
"Classifier head" section and tools/head_sweep_and_export.py). It reads
the same CLIP image embedding the classifier already computes, so scoring a
image is one dot product:

    head_score = sigmoid(HEAD_COEFFICIENTS . embedding + HEAD_INTERCEPT)

head_score is the head's estimate (0-1) that the user would delete the image.

Pure Python, no numpy/torch: imported by the UI as well as the CLIP worker.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

from . import config


def score(embedding: Optional[Sequence[float]]) -> Optional[float]:
    """head_score for one L2-normalised CLIP image embedding (512 floats).
    None if there's no embedding or no trained head in config."""
    if embedding is None or not config.HEAD_COEFFICIENTS:
        return None
    if len(embedding) != len(config.HEAD_COEFFICIENTS):
        raise ValueError(
            f"embedding has {len(embedding)} values, head expects {len(config.HEAD_COEFFICIENTS)}"
        )
    z = config.HEAD_INTERCEPT + sum(c * e for c, e in zip(config.HEAD_COEFFICIENTS, embedding))
    return 1.0 / (1.0 + math.exp(-z))


def rejects(decision: str, head_score: Optional[float]) -> bool:
    """True if the head vetoes showing this image: the head is on, the image
    has a score (CLIP saw it), its category isn't exempt, and the score is
    below HEAD_THRESHOLD. A rejected image is kept, not relabelled."""
    return (
        config.USE_HEAD
        and head_score is not None
        and decision not in config.HEAD_EXEMPT_CATEGORIES
        and head_score < config.HEAD_THRESHOLD
    )
