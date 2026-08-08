"""Mask post-processing: merge instances, feather edges, and resize to the shape the
regional Flux attention mechanism expects.

Important caveat (see README): the regional attention mechanism vendored in
`third_party/regional_flux` ultimately casts each region's mask to a *boolean*
attention mask (`nearest-exact` interpolation onto the latent grid, then any
non-zero value counts as True). Feathering therefore does not create a continuous
soft blend inside attention itself - region boundaries are hard at the attention
level. What feathering *does* buy us is anti-aliased downsampling: blurring a
pixel-space binary mask before resizing it down to the (H/8, W/8) latent grid
avoids a jagged, single-latent-cell staircase edge that a naive nearest-neighbor
resize of a hard mask would produce. Global visual consistency across regions
instead comes from the pipeline's `base_ratio` blend against a whole-image base
prompt pass, not from soft masking.
"""

from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def union_masks(masks: List[np.ndarray]) -> np.ndarray:
    """Logical OR across all instance masks of a single concept."""
    if not masks:
        raise ValueError("union_masks requires at least one mask")
    union = np.zeros_like(masks[0], dtype=bool)
    for m in masks:
        union |= m.astype(bool)
    return union


def feather(mask: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    """Gaussian-blurs a binary mask into a float mask in [0, 1]."""
    float_mask = mask.astype(np.float32)
    if sigma <= 0:
        return float_mask
    ksize = max(3, int(sigma * 4) | 1)  # odd kernel size, ~4 sigma wide
    return cv2.GaussianBlur(float_mask, (ksize, ksize), sigmaX=sigma)


def build_background_mask(concept_masks: Dict[str, np.ndarray]) -> np.ndarray:
    """Everything not covered by any (unioned) concept mask."""
    if not concept_masks:
        raise ValueError("build_background_mask requires at least one concept mask")
    any_mask = np.zeros_like(next(iter(concept_masks.values())), dtype=bool)
    for m in concept_masks.values():
        any_mask |= m.astype(bool)
    return ~any_mask


def to_latent_tensor(
    mask: np.ndarray,
    height: int,
    width: int,
    vae_scale_factor: int = 8,
    feather_sigma: float = 4.0,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Feathers + anti-alias-downsamples a full-resolution mask to the packed Flux
    latent grid (height/vae_scale_factor, width/vae_scale_factor), thresholded back
    to a clean 0/1 mask (see module docstring for why this stays boolean).

    This matches the shape `RegionalFluxControlNetPipeline` expects for each entry
    in `joint_attention_kwargs['regional_masks']` (see
    `third_party/regional_flux/pipeline_flux_controlnet_regional.py`, where masks
    are interpolated to `(height // vae_scale_factor, width // vae_scale_factor)`).
    """
    soft = feather(mask, sigma=feather_sigma)
    soft_t = torch.from_numpy(soft).to(device=device, dtype=dtype)[None, None, :, :]
    target_h = height // vae_scale_factor
    target_w = width // vae_scale_factor
    resized = F.interpolate(soft_t, size=(target_h, target_w), mode="area")
    binary = (resized.squeeze(0).squeeze(0) > 0.5).to(dtype)
    return binary
