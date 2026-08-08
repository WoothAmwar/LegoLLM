"""Crops individual object instances out of a LEGO-styled scene image, using the
same SAM3 instance masks that drove the 2D regional generation, to produce one
tightly-cropped RGBA cutout per instance - the hand-off artifact for the separate
Hunyuan3D-2.1 image-to-3D stage (see `pipeline_3d.py` and `../../lego3d/`).

Deliberately operates on *per-instance* masks (`segmentation.segment_concepts`'s
return value / `pipeline.run_pipeline(..., return_instance_masks=True)`'s second
return value), not the unioned per-concept masks used for regional generation
(`mask_utils.union_masks`): if a photo has two dogs, the concept "dog" has one
region/prompt for 2D generation, but must produce two separate cutouts (and
therefore two separate 3D meshes) here.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


@dataclass
class ObjectCutout:
    name: str  # unique key, e.g. "dog_0"
    concept: str  # e.g. "dog"
    instance_index: int
    bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1), pixels in the *output* image


def _resize_mask(mask: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Nearest-neighbor resizes a boolean mask from SAM3's original-photo resolution
    to the (possibly smaller, `max_dim`-capped) generated output image's resolution."""
    if mask.shape[1] == target_w and mask.shape[0] == target_h:
        return mask.astype(bool)
    resized = cv2.resize(mask.astype(np.uint8), (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    return resized.astype(bool)


def _soft_alpha(mask: np.ndarray, dilate_px: int, feather_sigma: float) -> np.ndarray:
    """Dilates then feathers a binary mask into a uint8 alpha channel in [0, 255].

    Dilation gives the cutout a few pixels of margin beyond the mask computed on the
    *original* (pre-generation) photo - the regional LEGO-ification pass can add
    visual mass just outside that original silhouette (studs, brick corners), and a
    hard mask would clip exactly to the pre-generation outline instead. Feathering
    then anti-aliases the resulting edge for a clean cutout, rather than leaving a
    jagged binary boundary for Hunyuan3D's own recenter/resize preprocessing
    (`hy3dshape.preprocessors.ImageProcessorV2`) to work from.
    """
    m = mask.astype(np.uint8) * 255
    if dilate_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1,) * 2)
        m = cv2.dilate(m, kernel)
    if feather_sigma > 0:
        ksize = max(3, int(feather_sigma * 4) | 1)
        m = cv2.GaussianBlur(m, (ksize, ksize), sigmaX=feather_sigma)
    return m


def cutout_instances(
    image: Image.Image,
    concept_instance_masks: Dict[str, List[np.ndarray]],
    padding_ratio: float = 0.12,
    dilate_px: int = 3,
    feather_sigma: float = 2.0,
    min_side: int = 48,
) -> Dict[str, Tuple[Image.Image, ObjectCutout]]:
    """Crops one RGBA cutout per (concept, instance) pair out of `image`.

    Args:
        image: the final LEGO-styled scene image, e.g. `pipeline.run_pipeline`'s
            (or `kontext_pipeline.run_pipeline`'s) return value.
        concept_instance_masks: per-concept list of original-photo-resolution
            boolean instance masks - `segmentation.segment_concepts`'s return value,
            or either pipeline's `return_instance_masks=True` second return value.
        padding_ratio: extra margin added around each instance's tight bounding box,
            as a fraction of the box's longer side - gives Hunyuan3D's own
            recenter/border_ratio preprocessing room to work with instead of an
            edge-to-edge crop.
        dilate_px / feather_sigma: see `_soft_alpha`.
        min_side: instances whose bounding box is smaller than this many pixels (in
            the output image, both dimensions) are skipped - too small to be a
            meaningful separate 3D object, usually a segmentation false positive or
            a heavily occluded sliver of something otherwise already captured.

    Returns:
        Dict keyed by a unique name (`f"{concept}_{instance_index}"`) ->
        `(RGBA cutout, ObjectCutout metadata)`, in `concept_instance_masks` iteration
        order.
    """
    out_w, out_h = image.size
    image_np = np.array(image.convert("RGBA"))

    results: Dict[str, Tuple[Image.Image, ObjectCutout]] = {}
    for concept, instance_masks in concept_instance_masks.items():
        for i, mask in enumerate(instance_masks):
            resized_mask = _resize_mask(mask, out_w, out_h)
            ys, xs = np.nonzero(resized_mask)
            if ys.size == 0:
                logger.warning(
                    "object_cutout: '%s' instance %d has an empty mask after resize - skipping", concept, i
                )
                continue

            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            if (x1 - x0) < min_side or (y1 - y0) < min_side:
                logger.info(
                    "object_cutout: '%s' instance %d bbox %dx%d smaller than min_side=%d - skipping",
                    concept,
                    i,
                    x1 - x0,
                    y1 - y0,
                    min_side,
                )
                continue

            box_w, box_h = x1 - x0, y1 - y0
            pad = int(round(max(box_w, box_h) * padding_ratio))
            px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
            px1, py1 = min(out_w, x1 + pad), min(out_h, y1 + pad)

            alpha = _soft_alpha(resized_mask, dilate_px=dilate_px, feather_sigma=feather_sigma)
            cutout_rgb = image_np[py0:py1, px0:px1, :3]
            cutout_alpha = alpha[py0:py1, px0:px1]
            cutout = np.dstack([cutout_rgb, cutout_alpha])

            name = f"{concept}_{i}"
            results[name] = (
                Image.fromarray(cutout, mode="RGBA"),
                ObjectCutout(name=name, concept=concept, instance_index=i, bbox=(px0, py0, px1, py1)),
            )
            logger.info(
                "object_cutout: '%s' -> bbox=%s size=%dx%d", name, (px0, py0, px1, py1), px1 - px0, py1 - py0
            )

    return results


def save_cutouts(
    cutouts: Dict[str, Tuple[Image.Image, ObjectCutout]],
    out_dir: str,
    scene_image: Image.Image | None = None,
) -> Path:
    """Writes each cutout to `<out_dir>/objects/<name>.png`, the full scene to
    `<out_dir>/scene.png` (if given), and a `manifest.json` describing every cutout.

    This is the file-based hand-off to the separately-installed Hunyuan3D-2.1 stack
    (`../../lego3d/`), which needs its own Python environment and cannot be imported
    into this pipeline's interpreter - it pins its own (older) `diffusers`/
    `transformers`/`accelerate`, the same reason flux1-dev and Kontext already live
    in separate environments here (see the README's ".venv-kontext" section).
    """
    out_path = Path(out_dir)
    objects_dir = out_path / "objects"
    objects_dir.mkdir(parents=True, exist_ok=True)

    if scene_image is not None:
        scene_image.save(out_path / "scene.png")

    manifest = []
    for name, (img, meta) in cutouts.items():
        file_path = objects_dir / f"{name}.png"
        img.save(file_path)
        entry = asdict(meta)
        entry["file"] = str(file_path.relative_to(out_path))
        manifest.append(entry)

    manifest_path = out_path / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("object_cutout: saved %d object cutout(s) + manifest to %s", len(manifest), out_path)
    return manifest_path
