"""Orchestrator: photo -> LEGO-styled scene image (flux1-dev+LoRA or Kontext) ->
per-object RGBA cutouts, using the same SAM3 instance masks that drove the 2D
regional generation -> `<out-dir>/scene.png` + `<out-dir>/objects/*.png` +
`<out-dir>/manifest.json`.

This is stage 1 of the image-to-3D-LEGO pipeline and runs in this project's
existing environment (`sam3` conda env, or `.venv-kontext` for `--backend kontext`).
Stage 2 (`../../lego3d/lego3d/run_batch.py`) reads this stage's output directory and
turns each object cutout into a textured 3D mesh via Hunyuan3D-2.1 - it lives in a
separate Python environment (`lego3d/.venv-hunyuan3d`) because Hunyuan3D-2.1 pins its
own (older) `diffusers`/`transformers`/`accelerate`, incompatible with both of this
project's existing environments. See `../../lego3d/README.md` for why, and
`../../run_lego3d_pipeline.sh` for a single command that chains both stages.

Defaults to `--backend kontext` with `kontext_pipeline.DEFAULT_LORA_PATH` (Leg0W0rld)
- this project's primary/recommended 2D pipeline, not flux1-dev - so the plain CLI
call below already exercises Kontext + its style LoRA with no extra flags needed:

CLI:

    python -m lego_gen.pipeline_3d \\
        --image photo.jpg \\
        --out-dir workdir/

    # explicit flux1-dev + ControlNet + LoRA path instead:
    python -m lego_gen.pipeline_3d \\
        --image photo.jpg \\
        --backend flux --lora /path/to/lora.safetensors \\
        --out-dir workdir/
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

from lego_gen import object_cutout, segmentation

logger = logging.getLogger(__name__)


def _resegment_on_generated(
    image: Image.Image,
    concept_instance_masks: Dict[str, List[np.ndarray]],
    confidence_threshold: float,
    device: str,
) -> Dict[str, List[np.ndarray]]:
    """Re-runs SAM3 against the *generated* LEGO image for each concept that survived
    to this point, and swaps those masks in for the cutout crop.

    Without this, `object_cutout.cutout_instances` crops using the *pre-generation*
    instance masks (`return_instance_masks=True`'s second return value) - the same
    masks that drove regional generation itself. Kontext's image-editing conditioning
    is structure-preserving but not pixel-exact, and the regional-attention mask is
    only enforced down to the (coarse) packed latent grid, not per-pixel (see
    `mask_utils.py`) - so an object's silhouette can shift or grow during generation
    (e.g. a rug or cushion "puffing up" past its original outline once LEGO-ified).
    Cropping with the old mask against the new image then pulls in neighboring
    objects' pixels (observed: a "carpet" cutout that also contained part of an
    adjacent ottoman). Re-running SAM3 on the actual output image crops against what's
    really there instead.

    Falls back to the pre-generation mask for any concept SAM3 doesn't re-match in the
    generated (stylized) image, rather than dropping that object outright - LEGO-
    ification can make something harder for SAM3 to recognize under its original name.
    """
    concepts = list(concept_instance_masks.keys())
    with tempfile.NamedTemporaryFile(suffix=".png") as tmp:
        image.convert("RGB").save(tmp.name)
        regenerated = segmentation.segment_concepts(
            tmp.name, concepts, confidence_threshold=confidence_threshold, device=device
        )

    merged = dict(concept_instance_masks)
    merged.update(regenerated)
    missing = set(concepts) - set(regenerated)
    if missing:
        logger.warning(
            "pipeline_3d: SAM3 didn't re-match %s against the generated image - keeping "
            "pre-generation mask(s) for cutout (may be misaligned)",
            sorted(missing),
        )
    return merged


def run_pipeline_3d(
    image_path: str,
    out_dir: str,
    backend: str = "kontext",
    padding_ratio: float = 0.12,
    dilate_px: int = 3,
    cutout_feather_sigma: float = 2.0,
    min_side: int = 48,
    resegment_generated: bool = True,
    **pipeline_kwargs,
) -> Path:
    """Runs the 2D LEGO pipeline, then crops per-instance object cutouts from the
    result for the (separate-environment) 3D stage.

    Args:
        image_path: input photo path.
        out_dir: output directory - written to as described in the module docstring.
        backend: "kontext" (default - `kontext_pipeline.run_pipeline`; pass
            `lora_path=kontext_pipeline.DEFAULT_LORA_PATH` explicitly, or rely on the
            CLI's own default, since this function itself forwards whatever
            `lora_path` you give it in `**pipeline_kwargs` with no substitution) or
            "flux" (`pipeline.run_pipeline`, `lora_path` required).
        padding_ratio / dilate_px / cutout_feather_sigma / min_side: forwarded to
            `object_cutout.cutout_instances`.
        resegment_generated: re-run SAM3 against the generated LEGO image (instead of
            reusing the pre-generation instance masks) before cropping - see
            `_resegment_on_generated`'s docstring. Costs one extra SAM3 pass; defaults
            to on since it fixes real cutout/generated-image misalignment.
        **pipeline_kwargs: forwarded to the selected backend's `run_pipeline` (e.g.
            `lora_path`, `controlnet_type`, `max_tags`, `num_inference_steps`,
            `guidance_scale`, `seed`, ...). `confidence_threshold`/`device`, if given,
            are also reused for the `resegment_generated` SAM3 pass.

    Returns:
        Path to the written `manifest.json`.
    """
    if backend == "flux":
        from lego_gen import pipeline as backend_module
    elif backend == "kontext":
        from lego_gen import kontext_pipeline as backend_module
    else:
        raise ValueError(f"backend must be 'flux' or 'kontext', got {backend!r}")

    logger.info("pipeline_3d: running 2D LEGO pipeline (backend=%s)", backend)
    image, concept_instance_masks = backend_module.run_pipeline(
        image_path=image_path, return_instance_masks=True, **pipeline_kwargs
    )
    num_instances = sum(len(v) for v in concept_instance_masks.values())
    logger.info(
        "pipeline_3d: 2D pass done - %d concept(s), %d instance(s) total",
        len(concept_instance_masks),
        num_instances,
    )

    if resegment_generated:
        logger.info("pipeline_3d: re-segmenting the generated image for tighter cutout masks")
        concept_instance_masks = _resegment_on_generated(
            image,
            concept_instance_masks,
            confidence_threshold=pipeline_kwargs.get("confidence_threshold", 0.5),
            device=pipeline_kwargs.get("device", "cuda"),
        )

    logger.info(
        "pipeline_3d: cropping per-instance cutouts (padding_ratio=%.2f, dilate_px=%d, "
        "feather_sigma=%.2f, min_side=%d)",
        padding_ratio,
        dilate_px,
        cutout_feather_sigma,
        min_side,
    )
    cutouts = object_cutout.cutout_instances(
        image,
        concept_instance_masks,
        padding_ratio=padding_ratio,
        dilate_px=dilate_px,
        feather_sigma=cutout_feather_sigma,
        min_side=min_side,
    )
    if not cutouts:
        raise RuntimeError(
            "no object cutouts survived (min_side may be too strict, or the scene had no "
            "large-enough segmented instances) - nothing to hand off to the 3D stage"
        )

    manifest_path = object_cutout.save_cutouts(cutouts, out_dir, scene_image=image)
    logger.info(
        "pipeline_3d: wrote %d object cutout(s) to %s - run lego3d/lego3d/run_batch.py on this "
        "directory next",
        len(cutouts),
        out_dir,
    )
    return manifest_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Photo -> LEGO-styled scene -> per-object RGBA cutouts (stage 1 of image-to-3D-LEGO)"
    )
    parser.add_argument("--image", required=True, help="input photo path")
    parser.add_argument("--out-dir", required=True, help="output directory (scene.png, objects/, manifest.json)")
    parser.add_argument("--backend", default="kontext", choices=["flux", "kontext"])

    parser.add_argument(
        "--lora",
        dest="lora_path",
        default=None,
        help="LoRA .safetensors (or HF repo id) - required for --backend flux. For --backend "
        "kontext (the default), defaults to this project's Leg0W0rld LoRA "
        "(kontext_pipeline.DEFAULT_LORA_PATH) if omitted; pass --lora '' to run plain, "
        "un-fine-tuned Kontext instead.",
    )
    parser.add_argument("--controlnet", dest="controlnet_type", default="depth", choices=["depth", "canny"])
    parser.add_argument(
        "--strength",
        type=float,
        default=0.45,
        help="flux1-dev only: img2img noise strength (0-1) - see pipeline.py's --strength",
    )
    parser.add_argument("--controlnet-conditioning-scale", type=float, default=0.6)
    parser.add_argument("--no-quantize", action="store_true", help="disable NF4 quantization (needs a bigger GPU)")

    # kontext-only
    parser.add_argument(
        "--transformer-path",
        default=None,
        help="kontext only: local flux1-kontext-dev.safetensors override - see kontext_pipeline.py",
    )

    # shared 2D-pipeline knobs
    parser.add_argument("--base-prompt", default=None)
    parser.add_argument("--background-prompt", default=None)
    parser.add_argument("--concept-prompts", default=None, help="path to a {concept: prompt} JSON file")
    parser.add_argument("--max-tags", type=int, default=12)
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--feather-sigma", type=float, default=4.0, help="regional-mask feathering (2D generation)")
    parser.add_argument(
        "--max-dim",
        type=int,
        default=768,
        help="2D generation resolution cap - raise this for sharper object crops feeding the 3D "
        "stage, VRAM/time permitting",
    )
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--steps", type=int, default=28, dest="num_inference_steps")
    parser.add_argument("--guidance", type=float, default=3.5, dest="guidance_scale")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--mask-inject-steps", type=int, default=10)
    parser.add_argument("--base-ratio", type=float, default=0.3)

    # object-cutout knobs
    parser.add_argument(
        "--padding-ratio",
        type=float,
        default=0.12,
        help="extra margin around each instance's bounding box before cropping",
    )
    parser.add_argument("--dilate-px", type=int, default=3, help="mask dilation before cutting out (pixels)")
    parser.add_argument("--cutout-feather-sigma", type=float, default=2.0, help="cutout alpha edge feathering")
    parser.add_argument(
        "--min-side", type=int, default=48, help="skip instances smaller than this many pixels on either side"
    )
    parser.add_argument(
        "--no-resegment",
        action="store_true",
        help="skip re-running SAM3 against the generated image for cutout masks (uses the "
        "pre-generation masks only - faster, but a cutout can then include neighboring "
        "objects if something shifted during generation; see _resegment_on_generated)",
    )

    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()

    if args.backend == "flux":
        if not args.lora_path:
            raise SystemExit("--lora is required for --backend flux (see pipeline.py)")
        from lego_gen import prompts as prompt_module
    else:
        from lego_gen import kontext_pipeline, kontext_prompts as prompt_module

        # Mirrors kontext_pipeline.py's own CLI default logic (see its DEFAULT_LORA_PATH
        # docstring): omitted --lora -> this project's Leg0W0rld LoRA; explicit --lora ''
        # -> opt out into plain, un-fine-tuned Kontext.
        if args.lora_path is None:
            args.lora_path = kontext_pipeline.DEFAULT_LORA_PATH
        elif args.lora_path == "":
            args.lora_path = None
    concept_prompts = prompt_module.load_concept_prompts(args.concept_prompts) if args.concept_prompts else None

    pipeline_kwargs = dict(
        base_prompt=args.base_prompt,
        background_prompt=args.background_prompt,
        concept_prompts=concept_prompts,
        max_tags=args.max_tags,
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
    )
    if args.backend == "flux":
        pipeline_kwargs.update(
            lora_path=args.lora_path,
            controlnet_type=args.controlnet_type,
            strength=args.strength,
            controlnet_conditioning_scale=args.controlnet_conditioning_scale,
        )
    else:
        pipeline_kwargs.update(lora_path=args.lora_path, transformer_path=args.transformer_path)

    run_pipeline_3d(
        image_path=args.image,
        out_dir=args.out_dir,
        backend=args.backend,
        padding_ratio=args.padding_ratio,
        dilate_px=args.dilate_px,
        cutout_feather_sigma=args.cutout_feather_sigma,
        min_side=args.min_side,
        resegment_generated=not args.no_resegment,
        **pipeline_kwargs,
    )


if __name__ == "__main__":
    main()
