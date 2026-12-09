"""Downloads and loads CLIP (via Hugging Face `transformers` + PyTorch)."""

from __future__ import annotations

import threading
from typing import Callable, Optional

from huggingface_hub import snapshot_download

from . import config

# CLIP repos on the Hub ship the same weights redundantly in 4 formats
# (safetensors/pytorch/tensorflow/flax, ~600MB each - ~2.4GB total). We only
# ever load safetensors, so this skips downloading the other three.
_ALLOW_PATTERNS = [
    "*.json",
    "*.txt",
    "*.safetensors",
]


def is_model_cached() -> bool:
    try:
        snapshot_download(
            config.CLIP_MODEL_NAME,
            cache_dir=str(config.MODELS_DIR),
            allow_patterns=_ALLOW_PATTERNS,
            local_files_only=True,
        )
        return True
    except Exception:
        return False


def ensure_model_files(progress_cb: Optional[Callable[[str], None]] = None) -> None:
    """Makes sure the CLIP model files exist locally, downloading them from
    Hugging Face on first run. Safe to call on every launch."""

    def _report(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    if not is_model_cached():
        _report(f"Downloading {config.CLIP_MODEL_NAME} (one-time, ~600MB)...")
        snapshot_download(
            config.CLIP_MODEL_NAME,
            cache_dir=str(config.MODELS_DIR),
            allow_patterns=_ALLOW_PATTERNS,
        )

    _report("Model ready.")


_clip_lock = threading.Lock()
_clip_instance = None  # (model, processor) tuple, cached per worker process


def get_clip():
    """Lazily loads and caches a single CLIP (model, processor) pair for this
    process."""
    global _clip_instance

    with _clip_lock:
        if _clip_instance is not None:
            return _clip_instance

        import torch
        from transformers import CLIPModel, CLIPProcessor

        # Must happen before any model call - see detect_threads_per_worker's
        # docstring for why (CPU oversubscription across worker processes).
        torch.set_num_threads(config.detect_threads_per_worker())

        model = CLIPModel.from_pretrained(
            config.CLIP_MODEL_NAME, cache_dir=str(config.MODELS_DIR)
        )
        model.eval()
        processor = CLIPProcessor.from_pretrained(
            config.CLIP_MODEL_NAME, cache_dir=str(config.MODELS_DIR)
        )

        _clip_instance = (model, processor)
        return _clip_instance
