"""Simple image editor using FLUX.1 Kontext [dev]: image + text instruction -> edited image.

This is the model used exactly as advertised - a single instruction-following edit
pass, no LoRA, no ControlNet, no regional prompting/masking (see
`lego_gen/kontext_pipeline.py` for the full LEGO-ification workflow that layers all
of that on top, mirroring the existing flux1-dev + LoRA pipeline). BFL's own usage
pattern for Kontext: https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev

Loading strategy (8GB-class GPU): the 12B transformer is loaded from the local
single-file checkpoint (`lego_gen/model/flux1-kontext-dev.safetensors`, BFL's raw
checkpoint format) and NF4-quantized via bitsandbytes; everything else (VAE, CLIP,
T5, tokenizers, scheduler) comes from the gated `black-forest-labs/FLUX.1-Kontext-dev`
HF repo - you need a Hugging Face account with access to it and to be logged in
(`huggingface-cli login`), same requirement as `black-forest-labs/FLUX.1-dev`
elsewhere in this project.

Must be run from `.venv-kontext` (needs `diffusers>=0.35` for `FluxKontextPipeline`),
NOT the `sam3` conda env the rest of `lego_gen` uses - see the README's
".venv-kontext" setup section for why this model needs its own environment.

    source .venv-kontext/bin/activate
    python kontext_edit.py \\
        --image photo.jpg \\
        --prompt "Turn the car into a red convertible, keep everything else the same" \\
        --out edited.png

Optionally, pass `--lora path/to/lora.safetensors` to load a Kontext-specific style
LoRA (e.g. `model/Leg0W0rld.safetensors` - see README) via `pipe.load_lora_weights()`.
If `--lora` is given and `--prompt` is omitted, `--prompt` defaults to
`LEG0WORLD_TRIGGER_PROMPT` below (that LoRA's documented required trigger phrase) -
pass `--prompt` explicitly to override.
"""

from __future__ import annotations

import argparse
import logging
from typing import Optional

import torch
from PIL import Image

from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig
from diffusers import FluxKontextPipeline, FluxTransformer2DModel
from transformers import BitsAndBytesConfig as TransformersBitsAndBytesConfig
from transformers import T5EncoderModel

logger = logging.getLogger(__name__)

DEFAULT_TRANSFORMER_PATH = "/home/anwar/legoLLM/lego_gen/model/flux1-kontext-dev.safetensors"
DEFAULT_MODEL_PATH = "black-forest-labs/FLUX.1-Kontext-dev"

# Leg0W0rld (https://civitai.com/models/1843646/leg0w0rld-kontext-lora) is a Kontext
# LoRA fine-tuned specifically for "real photo -> LEGO miniature diorama" (baseplates,
# studs, bricks, tiles, minifigures), trained on 38 curated before/after image pairs.
# Per its model card, this exact phrase is the documented trigger - the LoRA was
# trained to respond to it specifically, not just any LEGO-themed wording.
LEG0WORLD_TRIGGER_PROMPT = "Convert the picture into a Leg0W0rld miniature, entirely made out of Lego bricks and blocks"


def load_pipeline(
    quantize: bool = True,
    transformer_path: Optional[str] = None,
    model_path: str = DEFAULT_MODEL_PATH,
    lora_path: Optional[str] = None,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> FluxKontextPipeline:
    """Builds a plain (non-regional, no masks) Kontext pipeline - see module docstring.

    `transformer_path`: local path to `flux1-kontext-dev.safetensors` to
    `from_single_file`-load instead of the default sharded HF download. Off by
    default - loading that single 23.8GB file needs one `mmap()` covering the whole
    file, which fails with `Cannot allocate memory` on RAM-constrained machines under
    the kernel's default `vm.overcommit_memory=0` heuristic (hit on this project's
    16GB dev box) unless `vm.overcommit_memory=1` is set system-wide. The default
    instead downloads+loads `model_path`'s `transformer/` subfolder, diffusers'
    standard *sharded* format (three ~10GB files, each independently well under a
    16GB box's commit limit) - costs an extra ~24GB download versus reusing the local
    file, but needs no system changes. Pass a path here if your machine has enough
    RAM/overcommit headroom and you'd rather avoid that download.
    """
    diffusers_quant_config = None
    transformers_quant_config = None
    if quantize:
        diffusers_quant_config = DiffusersBitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype
        )
        transformers_quant_config = TransformersBitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype
        )

    if transformer_path is not None:
        logger.info("loading Kontext transformer (quantize=%s) from local single-file %s", quantize, transformer_path)
        transformer = FluxTransformer2DModel.from_single_file(
            transformer_path, quantization_config=diffusers_quant_config, torch_dtype=compute_dtype
        )
    else:
        logger.info("loading Kontext transformer (quantize=%s) from sharded %s/transformer", quantize, model_path)
        transformer = FluxTransformer2DModel.from_pretrained(
            model_path,
            subfolder="transformer",
            quantization_config=diffusers_quant_config,
            torch_dtype=compute_dtype,
        )

    text_encoder_2 = None
    if quantize:
        logger.info("loading T5 text encoder (NF4) from %s", model_path)
        text_encoder_2 = T5EncoderModel.from_pretrained(
            model_path,
            subfolder="text_encoder_2",
            quantization_config=transformers_quant_config,
            torch_dtype=compute_dtype,
        )

    pipe_kwargs = dict(transformer=transformer, torch_dtype=compute_dtype)
    if text_encoder_2 is not None:
        pipe_kwargs["text_encoder_2"] = text_encoder_2

    logger.info("assembling FluxKontextPipeline from %s", model_path)
    pipe = FluxKontextPipeline.from_pretrained(model_path, **pipe_kwargs)

    # Deliberately no `device_map="balanced"` here (tried first; reverted). It
    # dispatches vae/text_encoder/tokenizers/scheduler via accelerate hooks
    # (`AlignDevicesHook`) - in practice on this project's 8GB GPU that produced a
    # CLIP text_encoder with weights left on cpu but *no working hook* to shuttle
    # inputs to it, crashing with "Expected all tensors to be on the same device"
    # inside its embedding layer the first time it was actually called (a real
    # accelerate/diffusers rough edge when mixing pre-built quantized component
    # overrides with balanced auto-dispatch for the rest). The CLIP text_encoder
    # (~0.5GB) and VAE (~0.3GB) are tiny next to the ~9GB of NF4-quantized
    # transformer+T5 that actually needs the 8GB budget, so there's no real memory
    # benefit to offloading them anyway - just place everything on cuda directly, no
    # hooks involved. bnb-quantized params are already on cuda from their own
    # from_pretrained/from_single_file calls above; `.to("cuda")` on those is a
    # correctly-handled no-op.
    pipe.to("cuda")

    if lora_path is not None:
        logger.info("loading LoRA weights from %s", lora_path)
        pipe.load_lora_weights(lora_path)

    return pipe


def edit_image(
    pipe: FluxKontextPipeline,
    image: Image.Image,
    prompt: str,
    guidance_scale: float = 3.5,
    num_inference_steps: int = 28,
    seed: Optional[int] = None,
) -> Image.Image:
    """Runs one Kontext edit: `image` conditions the model via context tokens (no
    ControlNet/img2img strength needed - see `kontext_regional_generate.py`), `prompt`
    is the plain-language editing instruction. Resolution is handled automatically by
    `FluxKontextPipeline` (`_auto_resize=True`), which snaps to Kontext's own
    preferred-resolution buckets - the officially recommended zero-config behavior.
    """
    generator = torch.Generator("cuda")
    if seed is not None:
        generator = generator.manual_seed(seed)

    result = pipe(
        image=image,
        prompt=prompt,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        generator=generator,
    )
    return result.images[0]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Edit an image with FLUX.1 Kontext [dev]")
    parser.add_argument("--image", required=True, help="input image path")
    parser.add_argument(
        "--prompt",
        default=None,
        help="text instruction describing the edit to apply - required unless --lora is given, in "
        "which case it defaults to LEG0WORLD_TRIGGER_PROMPT (that LoRA's documented trigger phrase)",
    )
    parser.add_argument(
        "--lora",
        dest="lora_path",
        default=None,
        help="path to a Kontext LoRA .safetensors to load (e.g. model/Leg0W0rld.safetensors)",
    )
    parser.add_argument("--steps", type=int, default=28, dest="num_inference_steps")
    parser.add_argument("--guidance", type=float, default=3.5, dest="guidance_scale")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-quantize", action="store_true", help="disable NF4 quantization (needs >=24GB VRAM)")
    parser.add_argument(
        "--transformer-path",
        default=None,
        help="local single-file flux1-kontext-dev.safetensors to load instead of the default "
        "sharded HF download - only use this if your machine has enough RAM/overcommit headroom "
        "to mmap a 23.8GB file at once (see load_pipeline's docstring)",
    )
    parser.add_argument("--out", default="kontext_output.png")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()

    prompt = args.prompt
    if prompt is None:
        if args.lora_path is None:
            raise SystemExit("--prompt is required unless --lora is given")
        prompt = LEG0WORLD_TRIGGER_PROMPT
        logger.info("--prompt omitted with --lora set - defaulting to LEG0WORLD_TRIGGER_PROMPT: %r", prompt)

    image = Image.open(args.image).convert("RGB")
    pipe = load_pipeline(
        quantize=not args.no_quantize, transformer_path=args.transformer_path, lora_path=args.lora_path
    )
    result = edit_image(
        pipe,
        image,
        prompt,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.num_inference_steps,
        seed=args.seed,
    )
    result.save(args.out)
    logger.info("saved output to %s", args.out)


if __name__ == "__main__":
    main()
