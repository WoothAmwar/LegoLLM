"""Orchestrator: image -> RAM++ auto-tagged concepts -> per-concept SAM3 masks ->
mask processing -> LEGO prompts -> single regional Flux generation pass -> output
image.

Also exposes a CLI:

    python -m lego_gen.pipeline \\
        --image photo.jpg \\
        --lora /path/to/lora.safetensors \\
        --controlnet depth \\
        --out lego_output.png
"""

from __future__ import annotations

import argparse
import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from lego_gen import auto_tag, mask_utils, prompts, regional_generate, segmentation
from lego_gen.third_party.regional_flux.pipeline_flux_controlnet_regional import (
    RegionalFluxControlNetPipeline,
)

logger = logging.getLogger(__name__)


def _resolve_generation_size(orig_w: int, orig_h: int, max_dim: int, multiple: int = 16) -> Tuple[int, int]:
    """Scales (orig_w, orig_h) down (never up) so the longer side is `max_dim`,
    rounding both dimensions to a multiple of `multiple` (Flux requires dimensions
    divisible by 16: vae_scale_factor=8 times the 2x2 patchify)."""
    scale = min(max_dim / max(orig_w, orig_h), 1.0)
    w = max(multiple, round(orig_w * scale / multiple) * multiple)
    h = max(multiple, round(orig_h * scale / multiple) * multiple)
    return w, h


def run_pipeline(
    image_path: str,
    lora_path: str,
    controlnet_type: str = "depth",
    base_prompt: Optional[str] = None,
    concept_prompts: Optional[Dict[str, str]] = None,
    background_prompt: Optional[str] = None,
    max_tags: int = 12,
    tagger_checkpoint: str = auto_tag.DEFAULT_TAGGER_CHECKPOINT,
    confidence_threshold: float = 0.5,
    feather_sigma: float = 4.0,
    quantize: bool = True,
    max_dim: int = 768,
    device: str = "cuda",
    pipe: Optional[RegionalFluxControlNetPipeline] = None,
    return_instance_masks: bool = False,
    **generation_kwargs,
) -> Union[Image.Image, Tuple[Image.Image, Dict[str, List[np.ndarray]]]]:
    """Runs the full image-to-LEGO regional generation pipeline.

    Every object RAM++ recognizes in the photo is automatically segmented and
    regionally LEGO-ified - there is no manual concept list to pass in.

    Args:
        image_path: input photo path.
        lora_path: path to the user's Flux LoRA `.safetensors` (or a HF repo id).
            Ignored if `pipe` is already provided.
        controlnet_type: "depth" or "canny" - which structure-preserving conditioning
            to derive from the input image.
        base_prompt / background_prompt / concept_prompts: see `prompts.build_prompts`.
            `concept_prompts` keys should match whatever RAM++ names things (e.g.
            "dog", "couch") - anything not overridden falls back to the default
            per-concept LEGO template.
        max_tags / tagger_checkpoint: see `auto_tag.detect_concepts`.
        confidence_threshold / feather_sigma: see `segmentation.segment_concepts` /
            `mask_utils.feather`.
        quantize: NF4-quantize the transformer + T5 encoder (needed on 8GB-class GPUs).
            Ignored if `pipe` is already provided.
        max_dim: generation resolution cap (longer side, in pixels); the other side
            is scaled to preserve the input image's aspect ratio. Never upscales.
        pipe: an already-built `RegionalFluxControlNetPipeline` (e.g. from
            `regional_generate.load_pipeline`) to reuse instead of building a fresh
            one - lets a long-lived caller (the FastAPI service) amortize the
            expensive load across requests.
        return_instance_masks: if True, also return the per-concept, per-instance
            SAM3 masks (original-photo resolution, pre-union) used to build this
            image's regions - needed by `object_cutout.cutout_instances` to crop
            individual objects (not just concepts) out of the result for the
            image-to-3D stage (see `pipeline_3d.py`). These are the *un-unioned*
            masks: a concept with two instances (e.g. two dogs) still has two
            separate entries here, unlike `region_masks`, which is one merged mask
            per concept.
        **generation_kwargs: forwarded to `regional_generate.generate` (e.g.
            `num_inference_steps`, `guidance_scale`, `seed`, `mask_inject_steps`,
            `base_ratio`, `controlnet_conditioning_scale`, or an explicit
            `width`/`height` override).

    Returns:
        The generated PIL image, or `(image, concept_instance_masks)` if
        `return_instance_masks=True`.
    """
    image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size

    width = generation_kwargs.pop("width", None)
    height = generation_kwargs.pop("height", None)
    if width is None or height is None:
        width, height = _resolve_generation_size(orig_w, orig_h, max_dim)

    logger.info("stage 1/5: auto-tagging (RAM++, max_tags=%d)", max_tags)
    concepts = auto_tag.detect_concepts(
        image_path, max_tags=max_tags, checkpoint=tagger_checkpoint, device=device
    )
    if not concepts:
        raise RuntimeError("RAM++ detected no tags in this image - nothing to regionally condition")
    logger.info("stage 1/5: auto-detected concepts: %s", concepts)

    logger.info("stage 2/5: segmentation - concepts: %s", concepts)
    concept_instance_masks = segmentation.segment_concepts(
        image_path, concepts, confidence_threshold=confidence_threshold, device=device
    )
    matched = list(concept_instance_masks.keys())
    missing = [c for c in concepts if c not in matched]
    if missing:
        logger.warning("stage 2/5: no SAM3 matches for auto-detected concept(s): %s", missing)
    if not matched:
        raise RuntimeError(
            "none of the RAM++-detected concepts matched anything in SAM3 - nothing to regionally condition"
        )
    logger.info("stage 2/5: matched concepts: %s", {c: len(m) for c, m in concept_instance_masks.items()})

    logger.info("stage 3/5: mask processing (feather_sigma=%.2f, target=%dx%d)", feather_sigma, width, height)
    unioned = {c: mask_utils.union_masks(m) for c, m in concept_instance_masks.items()}
    background_pixel_mask = mask_utils.build_background_mask(unioned)

    region_masks = {
        c: mask_utils.to_latent_tensor(m, height, width, feather_sigma=feather_sigma, device=device)
        for c, m in unioned.items()
    }
    background_mask = mask_utils.to_latent_tensor(
        background_pixel_mask, height, width, feather_sigma=feather_sigma, device=device
    )

    logger.info("stage 4/5: prompt construction")
    resolved_base_prompt, resolved_background_prompt, region_prompts = prompts.build_prompts(
        matched,
        base_prompt=base_prompt,
        background_prompt=background_prompt,
        concept_prompts=concept_prompts,
    )
    logger.info("stage 4/5: base_prompt=%r", resolved_base_prompt)
    for c, p in region_prompts.items():
        logger.info("stage 4/5: region[%s]=%r", c, p)

    if pipe is None:
        logger.info(
            "stage 5/5: loading regional Flux pipeline (controlnet=%s, quantize=%s)", controlnet_type, quantize
        )
        pipe = regional_generate.load_pipeline(lora_path, controlnet_type=controlnet_type, quantize=quantize)
    else:
        logger.info("stage 5/5: reusing already-loaded regional Flux pipeline")
    control_image = regional_generate.preprocess_control_image(image, controlnet_type, device=device)

    logger.info("stage 5/5: generating (%dx%d)", width, height)
    result = regional_generate.generate(
        pipe,
        base_prompt=resolved_base_prompt,
        background_prompt=resolved_background_prompt,
        region_prompts=region_prompts,
        region_masks=region_masks,
        background_mask=background_mask,
        control_image=control_image,
        controlnet_type=controlnet_type,
        image=image,
        width=width,
        height=height,
        **generation_kwargs,
    )
    if return_instance_masks:
        return result, concept_instance_masks
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Image-to-LEGO regional Flux generation")
    parser.add_argument("--image", required=True, help="input photo path")
    parser.add_argument("--lora", required=True, help="path to LoRA .safetensors (or HF repo id)")
    parser.add_argument("--controlnet", default="depth", choices=["depth", "canny"])
    parser.add_argument("--base-prompt", default=None)
    parser.add_argument("--background-prompt", default=None)
    parser.add_argument(
        "--concept-prompts",
        default=None,
        help="path to a {concept: prompt} JSON file - keys should match RAM++'s own "
        "tag names (e.g. 'dog', 'couch') since concepts are now auto-detected, not "
        "hand-typed",
    )
    parser.add_argument(
        "--max-tags",
        type=int,
        default=12,
        help="cap on auto-detected RAM++ tags fed into SAM3/regional generation "
        "(each tag adds a region + T5 prompt tokens - lower this if you hit OOM on a busy scene)",
    )
    parser.add_argument("--tagger-checkpoint", default=auto_tag.DEFAULT_TAGGER_CHECKPOINT)
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--feather-sigma", type=float, default=4.0)
    parser.add_argument("--max-dim", type=int, default=768)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--steps", type=int, default=28, dest="num_inference_steps")
    parser.add_argument("--guidance", type=float, default=3.5, dest="guidance_scale")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--mask-inject-steps", type=int, default=10)
    parser.add_argument("--base-ratio", type=float, default=0.3)
    parser.add_argument("--controlnet-conditioning-scale", type=float, default=0.6)
    parser.add_argument(
        "--strength",
        type=float,
        default=0.45,
        help="img2img noise strength (0-1): how far generation departs from the "
        "original photo. Lower hews closer to the original; higher allows more "
        "restyling freedom but drifts further from it.",
    )
    parser.add_argument("--no-quantize", action="store_true", help="disable NF4 quantization (needs >=24GB VRAM)")
    parser.add_argument("--out", default="lego_output.png")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()

    concept_prompts = prompts.load_concept_prompts(args.concept_prompts) if args.concept_prompts else None

    image = run_pipeline(
        image_path=args.image,
        lora_path=args.lora,
        controlnet_type=args.controlnet,
        base_prompt=args.base_prompt,
        background_prompt=args.background_prompt,
        concept_prompts=concept_prompts,
        max_tags=args.max_tags,
        tagger_checkpoint=args.tagger_checkpoint,
        confidence_threshold=args.confidence_threshold,
        feather_sigma=args.feather_sigma,
        quantize=not args.no_quantize,
        max_dim=args.max_dim,
        width=args.width,
        height=args.height,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        mask_inject_steps=args.mask_inject_steps,
        base_ratio=args.base_ratio,
        controlnet_conditioning_scale=args.controlnet_conditioning_scale,
        strength=args.strength,
    )
    image.save(args.out)
    logger.info("saved output to %s", args.out)


if __name__ == "__main__":
    main()
