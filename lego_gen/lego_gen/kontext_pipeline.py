"""Orchestrator: image -> RAM++ auto-tagged concepts -> per-concept SAM3 masks ->
mask processing -> LEGO editing instructions -> single regional FLUX.1 Kontext [dev]
editing pass -> output image.

Mirrors `pipeline.py` (the flux1-dev + LoRA + ControlNet workflow) stage-for-stage,
swapped onto `flux1-kontext-dev`: same RAM++ auto-tagging, same SAM3 segmentation,
same mask post-processing, same regional-attention technique. One thing drops out,
because Kontext doesn't need it (see `kontext_regional_generate.py`'s module
docstring for the full rationale):

- `controlnet_type` / `--controlnet` / `strength` / `--strength`: Kontext's own
  image-context conditioning anchors structure and appearance in one mechanism.

`--lora` is still here, and unlike flux1-dev's required `--lora`, it has a project
default (`DEFAULT_LORA_PATH` - Leg0W0rld, see below) rather than being mandatory:
plain Kontext follows LEGO-ification instructions without any fine-tuning, but a
Kontext-specific style LoRA makes the effect much stronger/more consistent, the same
way `lego_struct_v1` does for flux1-dev - so the CLI uses it by default rather than
requiring the weaker no-LoRA path to be opted into by accident. Pass `--lora ''` to
explicitly run plain Kontext instead. When `lora_path` is set (including via the
default) and `--base-prompt`/`--background-prompt` aren't explicitly overridden, they
default to that LoRA's documented trigger phrase
(`kontext_prompts.LEG0WORLD_TRIGGER_PROMPT`) instead of
`kontext_prompts.DEFAULT_BASE_PROMPT` - see `main()`. Note `run_pipeline`'s own
`lora_path` parameter default is still `None` (library-level, not CLI-level) - see
`DEFAULT_LORA_PATH`'s own docstring for why.

Also exposes a CLI:

    python -m lego_gen.kontext_pipeline \\
        --image photo.jpg \\
        --out lego_output.png

Must be run from `.venv-kontext` (newer `diffusers`), not the `sam3` conda env the
rest of `lego_gen` uses - see the README's ".venv-kontext" setup section.
"""

from __future__ import annotations

import argparse
import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from lego_gen import auto_tag, kontext_prompts, kontext_regional_generate, mask_utils, segmentation
from lego_gen.third_party.regional_flux.pipeline_flux_kontext_regional import (
    RegionalFluxKontextPipeline,
)

logger = logging.getLogger(__name__)

# The project's default Kontext-compatible style LoRA (see README's "Optional style
# LoRA" section) - trained specifically for the "real LEGO diorama" look this whole
# project targets, and makes Kontext's LEGO-ification far stronger/more consistent
# than the plain, un-fine-tuned model. Used as the CLI's default `--lora` (see
# `_parse_args`) so `python -m lego_gen.kontext_pipeline --image photo.jpg` with no
# other flags actually exercises this pipeline's intended look, not the weaker
# no-LoRA fallback. Deliberately NOT the default of `run_pipeline`'s own `lora_path`
# parameter - `kontext_service.py` calls `run_pipeline` with a pre-built `pipe` it
# caches without a LoRA, and `run_pipeline` computes the Leg0W0rld trigger-phrase
# prompt purely from `lora_path is not None`, independent of what `pipe` actually has
# loaded; defaulting the parameter itself would make the service silently *prompt*
# for Leg0W0rld's style against a pipe that was never given its weights.
DEFAULT_LORA_PATH = "/home/anwar/legoLLM/lego_gen/model/Leg0W0rld.safetensors"

# Kontext's own latent packing needs height/width divisible by 16 (vae_scale_factor=8,
# doubled for 2x2 patchify) - same requirement as flux1-dev, so this helper is
# identical to pipeline._resolve_generation_size.
def _resolve_generation_size(orig_w: int, orig_h: int, max_dim: int, multiple: int = 16) -> Tuple[int, int]:
    """Scales (orig_w, orig_h) down (never up) so the longer side is `max_dim`,
    rounding both dimensions to a multiple of `multiple`."""
    scale = min(max_dim / max(orig_w, orig_h), 1.0)
    w = max(multiple, round(orig_w * scale / multiple) * multiple)
    h = max(multiple, round(orig_h * scale / multiple) * multiple)
    return w, h


def run_pipeline(
    image_path: str,
    base_prompt: Optional[str] = None,
    concept_prompts: Optional[Dict[str, str]] = None,
    background_prompt: Optional[str] = None,
    max_tags: int = 12,
    tagger_checkpoint: str = auto_tag.DEFAULT_TAGGER_CHECKPOINT,
    confidence_threshold: float = 0.5,
    feather_sigma: float = 4.0,
    quantize: bool = True,
    transformer_path: Optional[str] = None,
    lora_path: Optional[str] = None,
    max_dim: int = 768,
    device: str = "cuda",
    pipe: Optional[RegionalFluxKontextPipeline] = None,
    return_instance_masks: bool = False,
    **generation_kwargs,
) -> Union[Image.Image, Tuple[Image.Image, Dict[str, List[np.ndarray]]]]:
    """Runs the full image-to-LEGO regional Kontext editing pipeline.

    Every object RAM++ recognizes in the photo is automatically segmented and
    regionally LEGO-ified - there is no manual concept list to pass in, matching
    `pipeline.run_pipeline`.

    Args:
        image_path: input photo path.
        base_prompt / background_prompt / concept_prompts: see
            `kontext_prompts.build_prompts`. `concept_prompts` keys should match
            whatever RAM++ names things (e.g. "dog", "couch").
        max_tags / tagger_checkpoint: see `auto_tag.detect_concepts`.
        confidence_threshold / feather_sigma: see `segmentation.segment_concepts` /
            `mask_utils.feather`.
        quantize: NF4-quantize the transformer + T5 encoder (needed on 8GB-class
            GPUs). Ignored if `pipe` is already provided.
        max_dim: generation resolution cap (longer side, in pixels); the other side
            is scaled to preserve the input image's aspect ratio. Never upscales.
        pipe: an already-built `RegionalFluxKontextPipeline` (e.g. from
            `kontext_regional_generate.load_pipeline`) to reuse instead of building a
            fresh one. Ignored if provided.
        transformer_path: see `kontext_regional_generate.load_pipeline` - local
            single-file checkpoint override; defaults to the sharded HF download,
            which needs no system memory-limit changes. Ignored if `pipe` is given.
        lora_path: optional Kontext-compatible style LoRA to load (e.g.
            `model/Leg0W0rld.safetensors`). Ignored if `pipe` is given.
        return_instance_masks: if True, also return the per-concept, per-instance
            SAM3 masks (original-photo resolution, pre-union) - see
            `pipeline.run_pipeline`'s docstring for the same flag; used by
            `object_cutout.cutout_instances` for the image-to-3D stage.
        **generation_kwargs: forwarded to `kontext_regional_generate.generate` (e.g.
            `num_inference_steps`, `guidance_scale`, `seed`, `mask_inject_steps`,
            `base_ratio`, or an explicit `width`/`height` override).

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

    # vae_scale_factor=16 (NOT mask_utils.to_latent_tensor's default of 8) - Kontext's
    # packed latent grid is height/16 x width/16 (2x2 patchify on top of the 8x VAE
    # downsample), not height/8 x width/8. See
    # `pipeline_flux_kontext_regional.py`'s module docstring for why these two
    # pipelines' mask grids are not interchangeable.
    region_masks = {
        c: mask_utils.to_latent_tensor(m, height, width, vae_scale_factor=16, feather_sigma=feather_sigma, device=device)
        for c, m in unioned.items()
    }
    background_mask = mask_utils.to_latent_tensor(
        background_pixel_mask, height, width, vae_scale_factor=16, feather_sigma=feather_sigma, device=device
    )

    logger.info("stage 4/5: prompt construction")
    if lora_path is not None:
        # A loaded style LoRA (e.g. Leg0W0rld) was trained to respond to its own
        # specific trigger phrase - fall back to that instead of
        # kontext_prompts.DEFAULT_BASE_PROMPT (generic Kontext instruction, tuned for
        # the un-fine-tuned model) when the caller hasn't given an explicit override.
        base_prompt = base_prompt or kontext_prompts.LEG0WORLD_TRIGGER_PROMPT
        background_prompt = background_prompt or kontext_prompts.LEG0WORLD_TRIGGER_PROMPT
    resolved_base_prompt, resolved_background_prompt, region_prompts = kontext_prompts.build_prompts(
        matched,
        base_prompt=base_prompt,
        background_prompt=background_prompt,
        concept_prompts=concept_prompts,
    )
    logger.info("stage 4/5: base_prompt=%r", resolved_base_prompt)
    for c, p in region_prompts.items():
        logger.info("stage 4/5: region[%s]=%r", c, p)

    if pipe is None:
        logger.info("stage 5/5: loading regional Kontext pipeline (quantize=%s)", quantize)
        pipe = kontext_regional_generate.load_pipeline(
            quantize=quantize, transformer_path=transformer_path, lora_path=lora_path
        )
    else:
        logger.info("stage 5/5: reusing already-loaded regional Kontext pipeline")

    logger.info("stage 5/5: generating (%dx%d)", width, height)
    result = kontext_regional_generate.generate(
        pipe,
        image=image,
        base_prompt=resolved_base_prompt,
        background_prompt=resolved_background_prompt,
        region_prompts=region_prompts,
        region_masks=region_masks,
        background_mask=background_mask,
        width=width,
        height=height,
        **generation_kwargs,
    )
    if return_instance_masks:
        return result, concept_instance_masks
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Image-to-LEGO regional FLUX.1 Kontext [dev] editing")
    parser.add_argument("--image", required=True, help="input photo path")
    parser.add_argument("--base-prompt", default=None)
    parser.add_argument("--background-prompt", default=None)
    parser.add_argument(
        "--concept-prompts",
        default=None,
        help="path to a {concept: prompt} JSON file - keys should match RAM++'s own "
        "tag names (e.g. 'dog', 'couch') since concepts are auto-detected, not "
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
    parser.add_argument("--no-quantize", action="store_true", help="disable NF4 quantization (needs >=24GB VRAM)")
    parser.add_argument(
        "--transformer-path",
        default=None,
        help="local single-file flux1-kontext-dev.safetensors to load instead of the default "
        "sharded HF download - only use this if your machine has enough RAM/overcommit headroom "
        "to mmap a 23.8GB file at once (see kontext_regional_generate.load_pipeline's docstring)",
    )
    parser.add_argument(
        "--lora",
        dest="lora_path",
        default=DEFAULT_LORA_PATH,
        help="path to a Kontext-compatible style LoRA .safetensors to load - defaults to this "
        "project's Leg0W0rld LoRA (unlike flux1-dev's required --lora, this one already has a "
        "default so no flag is needed to use it). When set (including the default) and "
        "--base-prompt/--background-prompt are omitted, they default to that LoRA's documented "
        "trigger phrase (kontext_prompts.LEG0WORLD_TRIGGER_PROMPT) instead of the generic Kontext "
        "default. Pass --lora '' (empty string) to run plain, un-fine-tuned Kontext instead.",
    )
    parser.add_argument("--out", default="lego_kontext_output.png")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()

    concept_prompts = kontext_prompts.load_concept_prompts(args.concept_prompts) if args.concept_prompts else None
    # "--lora ''" is this CLI's documented opt-out into plain, un-fine-tuned Kontext -
    # run_pipeline's own lora_path contract is "None means no LoRA", so normalize the
    # empty string here rather than passing it through as a (invalid) load path.
    lora_path = args.lora_path or None

    image = run_pipeline(
        image_path=args.image,
        base_prompt=args.base_prompt,
        background_prompt=args.background_prompt,
        concept_prompts=concept_prompts,
        max_tags=args.max_tags,
        tagger_checkpoint=args.tagger_checkpoint,
        confidence_threshold=args.confidence_threshold,
        feather_sigma=args.feather_sigma,
        quantize=not args.no_quantize,
        transformer_path=args.transformer_path,
        lora_path=lora_path,
        max_dim=args.max_dim,
        width=args.width,
        height=args.height,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        mask_inject_steps=args.mask_inject_steps,
        base_ratio=args.base_ratio,
    )
    image.save(args.out)
    logger.info("saved output to %s", args.out)


if __name__ == "__main__":
    main()
