"""SAM3-based concept segmentation.

Given an image and a list of free-text concepts (e.g. "mountain", "tree"), returns
one or more binary instance masks per concept. Encodes the image once and reuses
that encoding for every concept's text prompt (`Sam3Processor.set_image` is the
expensive call; `set_text_prompt` is cheap and can be called repeatedly against the
same `state`).
"""

from __future__ import annotations

import gc
import logging
from typing import Dict, List

import numpy as np
import torch
from PIL import Image

from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

logger = logging.getLogger(__name__)


def build_processor(
    confidence_threshold: float = 0.5,
    resolution: int = 1008,
    device: str = "cuda",
) -> Sam3Processor:
    """Builds the SAM3 image model and wraps it in a Sam3Processor."""
    model = build_sam3_image_model(device=device, load_from_HF=True)
    return Sam3Processor(
        model,
        resolution=resolution,
        device=device,
        confidence_threshold=confidence_threshold,
    )


def segment_concepts(
    image_path: str,
    concepts: List[str],
    confidence_threshold: float = 0.5,
    resolution: int = 1008,
    device: str = "cuda",
    processor: Sam3Processor | None = None,
) -> Dict[str, List[np.ndarray]]:
    """Segments `image_path` into per-concept instance masks.

    Args:
        image_path: path to the input image.
        concepts: list of short noun-phrase concepts, e.g. ["mountain", "lake", "tree"].
        confidence_threshold: SAM3 presence-score threshold for keeping an instance.
        resolution: SAM3 input resolution (must match `Sam3Processor` default unless
            you know what you're doing).
        device: torch device for the SAM3 model.
        processor: an already-built `Sam3Processor` to reuse (skips rebuilding the
            model). If omitted, a new one is built and torn down internally is left
            to the caller (see `segmentation.free_processor`).

    Returns:
        dict mapping each concept that matched at least one instance to a list of
        boolean numpy arrays of shape (H, W). Concepts with zero matches are logged
        and omitted from the result (never raises).
    """
    own_processor = processor is None
    if processor is None:
        processor = build_processor(confidence_threshold, resolution, device)

    image = Image.open(image_path).convert("RGB")

    results: Dict[str, List[np.ndarray]] = {}
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        state = processor.set_image(image)
        for concept in concepts:
            # set_text_prompt explicitly overwrites the previous text prompt's language
            # features in `state["backbone_out"]` and re-runs grounding, so calling it
            # repeatedly against the same `state` (built from one set_image call) is the
            # intended reuse pattern - the image is only encoded once.
            state = processor.set_text_prompt(concept, state)

            masks = state.get("masks")
            if masks is None or masks.shape[0] == 0:
                logger.warning("segmentation: no matches for concept '%s' - skipping", concept)
                continue

            scores = state.get("scores")
            # masks has shape (N, 1, H, W); drop the singleton channel dim so each
            # instance mask is (H, W), matching this function's documented contract
            # (mask_utils.feather() requires a 2D array for cv2.GaussianBlur).
            instance_masks = [m.squeeze(0).detach().cpu().numpy().astype(bool) for m in masks]
            results[concept] = instance_masks
            logger.info(
                "segmentation: concept '%s' matched %d instance(s), scores=%s",
                concept,
                len(instance_masks),
                [round(float(s), 3) for s in scores.detach().cpu().tolist()] if scores is not None else None,
            )

    if own_processor:
        free_processor(processor)

    return results


def free_processor(processor: Sam3Processor) -> None:
    """Releases the SAM3 model from GPU memory.

    SAM3 and the Flux regional-generation pipeline cannot both fit in 8GB VRAM at
    once, so callers must free SAM3 before loading the generation pipeline.
    """
    del processor.model
    del processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
