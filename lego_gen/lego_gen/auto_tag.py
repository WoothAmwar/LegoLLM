"""RAM++ (Recognize Anything Plus) whole-image auto-tagging.

Produces the free-text concept list fed into `segmentation.segment_concepts`, so the
pipeline never requires a hand-typed `--concepts` list: RAM++ looks at the whole photo
and names everything it recognizes, and each of those tags becomes a SAM3 concept
query. SAM3 already skips (and logs) any concept with zero matches
(`segmentation.segment_concepts`), so tags RAM++ emits that aren't segmentable objects
(e.g. scene-level or attribute tags like "indoor", "wood") simply drop out downstream
with no special-casing needed here.
"""

from __future__ import annotations

import gc
import logging
from typing import List

import torch
from PIL import Image

from ram import get_transform, inference_ram
from ram.models import ram_plus

logger = logging.getLogger(__name__)

DEFAULT_TAGGER_CHECKPOINT = "/home/anwar/legoLLM/recognize-anything/pretrained/ram_plus_swin_large_14m.pth"
DEFAULT_IMAGE_SIZE = 384


def build_tagger(
    checkpoint: str = DEFAULT_TAGGER_CHECKPOINT,
    image_size: int = DEFAULT_IMAGE_SIZE,
    device: str = "cuda",
):
    """Loads the RAM++ swin_l tagging model."""
    model = ram_plus(pretrained=checkpoint, image_size=image_size, vit="swin_l")
    model.eval()
    return model.to(device)


def detect_concepts(
    image_path: str,
    max_tags: int = 12,
    checkpoint: str = DEFAULT_TAGGER_CHECKPOINT,
    image_size: int = DEFAULT_IMAGE_SIZE,
    device: str = "cuda",
    tagger=None,
) -> List[str]:
    """Auto-detects the concepts present in `image_path` via RAM++ whole-image tagging.

    Args:
        image_path: path to the input image.
        max_tags: caps the number of tags handed to SAM3/the T5 prompt encoder -
            RAM++ can return 15-30+ tags on a busy scene, and each becomes its own
            regional prompt/mask, which both lengthens the combined T5 sequence and
            adds SAM3 + regional-attention compute per concept (see README's OOM
            mitigation notes). Tags are kept in RAM++'s own return order and simply
            truncated, not re-ranked by confidence (RAM++'s `generate_tag` doesn't
            expose per-tag scores through the public `inference_ram` helper).
        tagger: an already-built model (from `build_tagger`) to reuse instead of
            loading a fresh one. If omitted, one is built and torn down internally
            (see `free_tagger`).

    Returns:
        Deduplicated, order-preserved list of concept strings, capped at `max_tags`.
    """
    own_tagger = tagger is None
    if tagger is None:
        tagger = build_tagger(checkpoint, image_size, device)

    transform = get_transform(image_size=image_size)
    image = transform(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        tags, _ = inference_ram(image, tagger)

    concepts = [t.strip() for t in tags.split("|") if t.strip()]
    concepts = concepts[:max_tags]
    logger.info("auto_tag: RAM++ detected %d concept(s) (capped at %d): %s", len(concepts), max_tags, concepts)

    if own_tagger:
        free_tagger(tagger)

    return concepts


def free_tagger(tagger) -> None:
    """Releases the RAM++ model from GPU memory.

    Like SAM3 (see `segmentation.free_processor`), RAM++ and the Flux regional-
    generation pipeline cannot both fit in 8GB VRAM at once, so callers must free the
    tagger before loading SAM3/Flux.
    """
    del tagger
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
