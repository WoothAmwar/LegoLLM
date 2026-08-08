"""Loads a quantized, regional-attention-patched FLUX.1 Kontext [dev] pipeline and
runs a single regional editing pass.

Mirrors `regional_generate.py` (the flux1-dev + LoRA + ControlNet pipeline) but for
`flux1-kontext-dev`. One thing is structurally different from that pipeline, because
Kontext doesn't need it:

- No ControlNet, no img2img `strength`: Kontext's own native conditioning - VAE-
  encoding the unnoised source image and concatenating its tokens onto the
  noise-latent sequence every step (see
  `third_party/regional_flux/pipeline_flux_kontext_regional.py`'s module docstring) -
  already anchors structure/appearance to the input image. ControlNet (structure)
  and img2img strength (appearance) in the flux1-dev pipeline were standing in for
  exactly that.

Loading strategy mirrors `regional_generate.load_pipeline`: the 12B transformer is
loaded from the local single-file `flux1-kontext-dev.safetensors` (BFL's raw
checkpoint format - `model/`) and NF4-quantized for the 8GB-class GPU target;
everything else (VAE, CLIP, T5, tokenizers, scheduler) comes from the gated
`black-forest-labs/FLUX.1-Kontext-dev` HF repo via one `.from_pretrained(...)` call,
same as `regional_generate.py` does for flux1-dev's non-transformer components.
`model/ae.safetensors` is BFL's Flux VAE and is architecturally identical across
every Flux variant, but is intentionally unused here - kept local-file-free for the
VAE/text encoders mirrors the existing flux1-dev code path exactly rather than
introducing a second, single-file-config-detection-dependent loading path for just
one component.

Needs a separate, newer `diffusers` (0.35.2+, for `FluxKontextPipeline`) than the
`diffusers==0.31.0` pinned for the flux1-dev regional pipeline - see
`requirements-kontext.txt` and the README's ".venv-kontext" setup section. Do not
`pip install` this into the `sam3` conda env; it would break the flux1-dev pipeline.

LoRA is optional here (unlike flux1-dev, which requires one) - Kontext follows plain
editing instructions without any fine-tuning. But base Kontext also has no learned
concept of a strong, consistent "everything is LEGO" material/style; a Kontext-
specific style LoRA (e.g. Leg0W0rld,
https://civitai.com/models/1843646/leg0w0rld-kontext-lora, trained on real-photo ->
LEGO-miniature before/after pairs) closes that gap the same way `lego_struct_v1`
does for flux1-dev. `load_pipeline`'s `lora_path` loads one via
`pipe.load_lora_weights()` - this vendored patched transformer already supports PEFT
LoRA injection unmodified (`transformer_flux.py`'s forward already calls
`scale_lora_layers`/`unscale_lora_layers`), and loading a LoRA onto an NF4-quantized
base is the same QLoRA-style pattern `regional_generate.py` already uses for
flux1-dev, so this is a proven-compatible combination in this codebase.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import torch
from PIL import Image

from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig
from transformers import BitsAndBytesConfig as TransformersBitsAndBytesConfig
from transformers import T5EncoderModel

from lego_gen.third_party.regional_flux.pipeline_flux_controlnet_regional import (
    RegionalFluxAttnProcessor2_0,
)
from lego_gen.third_party.regional_flux.pipeline_flux_kontext_regional import (
    RegionalFluxKontextPipeline,
)
from lego_gen.third_party.regional_flux.transformer_flux import (
    FluxTransformer2DModel as PatchedFluxTransformer2DModel,
)

logger = logging.getLogger(__name__)

DEFAULT_TRANSFORMER_PATH = "/home/anwar/legoLLM/lego_gen/model/flux1-kontext-dev.safetensors"
DEFAULT_MODEL_PATH = "black-forest-labs/FLUX.1-Kontext-dev"


def load_pipeline(
    quantize: bool = True,
    transformer_path: Optional[str] = None,
    model_path: str = DEFAULT_MODEL_PATH,
    lora_path: Optional[str] = None,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> RegionalFluxKontextPipeline:
    """Builds the full Kontext + regional-attention pipeline.

    Args:
        quantize: if True, loads the transformer and T5 text encoder in NF4 via
            bitsandbytes. Required to fit an 8GB-class GPU (the raw transformer
            checkpoint alone is ~23.8GB in bf16).
        lora_path: optional path to a Kontext-compatible LoRA `.safetensors` (or HF
            repo id) to load via `pipe.load_lora_weights()` - see module docstring.
            Never hardcoded - always passed through from the caller.
        transformer_path: local path to `flux1-kontext-dev.safetensors` (BFL's raw,
            *monolithic* single-file checkpoint format) to `from_single_file`-load
            instead of the default sharded HF download below. Off by default: loading
            a single 23.8GB file requires one `mmap()` call covering the whole file,
            which fails with `Cannot allocate memory` on RAM-constrained machines
            under the kernel's default `vm.overcommit_memory=0` heuristic (observed on
            this project's 16GB dev box - `CommitLimit` there is ~12.3GB, well under
            23.8GB) unless `vm.overcommit_memory=1` is set. Only pass this if your
            machine has enough RAM/overcommit headroom and you'd rather avoid the
            extra download below.
        model_path: HF repo id supplying every non-transformer component (VAE, CLIP,
            T5, tokenizers, scheduler) - gated, requires `huggingface-cli login` with
            access granted, same as `black-forest-labs/FLUX.1-dev`. Also supplies the
            transformer itself when `transformer_path` is omitted (the default): its
            `transformer/` subfolder is diffusers' standard *sharded* checkpoint
            format (three ~10GB files, each independently well under the 12.3GB
            `CommitLimit` above), loaded and NF4-quantized shard-by-shard exactly like
            `regional_generate.load_pipeline` already does for flux1-dev's
            transformer - no single mmap ever covers more than one ~10GB shard, so
            this works without any system memory-limit changes. Costs an extra ~24GB
            download versus reusing the local `flux1-kontext-dev.safetensors` (which
            sits unused in `model/` as a result - see README).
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
        transformer = PatchedFluxTransformer2DModel.from_single_file(
            transformer_path,
            quantization_config=diffusers_quant_config,
            torch_dtype=compute_dtype,
        )
    else:
        logger.info("loading Kontext transformer (quantize=%s) from sharded %s/transformer", quantize, model_path)
        transformer = PatchedFluxTransformer2DModel.from_pretrained(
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

    logger.info("assembling RegionalFluxKontextPipeline from %s", model_path)
    pipe = RegionalFluxKontextPipeline.from_pretrained(model_path, **pipe_kwargs)

    _patch_regional_attention(pipe)

    # Deliberately no `device_map="balanced"` here (tried first; reverted). It
    # dispatches vae/text_encoder/tokenizers/scheduler via accelerate hooks
    # (`AlignDevicesHook`) - in practice on this project's 8GB GPU that produced a
    # CLIP text_encoder with weights left on cpu but *no working hook* to shuttle
    # inputs to it, crashing inside its embedding layer the first time it was
    # actually called (a real accelerate/diffusers rough edge when mixing pre-built
    # quantized component overrides with balanced auto-dispatch for the rest). The
    # CLIP text_encoder (~0.5GB) and VAE (~0.3GB) are tiny next to the ~9GB of
    # NF4-quantized transformer+T5 that actually needs the 8GB budget, so there's no
    # real memory benefit to offloading them anyway - just place everything on cuda
    # directly, no hooks involved. This pipeline's `__call__` hardcodes
    # `device = self.transformer.device` throughout (see
    # `pipeline_flux_kontext_regional.py`), so every component it touches must
    # actually live there - `.to("cuda")` guarantees that now that nothing is
    # hook-dispatched. bnb-quantized params are already on cuda from their own
    # from_pretrained/from_single_file calls above; `.to("cuda")` on those is a
    # correctly-handled no-op.
    pipe.to("cuda")

    if lora_path is not None:
        logger.info("loading LoRA weights from %s", lora_path)
        pipe.load_lora_weights(lora_path)

    return pipe


def swap_lora(pipe: RegionalFluxKontextPipeline, lora_path: Optional[str]) -> None:
    """Hot-swaps the loaded LoRA without rebuilding the whole pipeline.

    `lora_path=None` unloads whatever LoRA is currently loaded (if any) and leaves
    the pipeline running plain, un-fine-tuned Kontext - unlike flux1-dev's LoRA
    (always required, see `regional_generate.swap_lora`), Kontext's is optional, so
    "swap to no LoRA" is a valid target here.
    """
    pipe.unload_lora_weights()
    if lora_path is not None:
        pipe.load_lora_weights(lora_path)


def _patch_regional_attention(pipe: RegionalFluxKontextPipeline) -> None:
    """Swaps every transformer-block attention processor for the regional one.

    Required even though `pipe.transformer` is already the patched
    `transformer_flux.FluxTransformer2DModel` class: that class's blocks still
    default to the *stock* `diffusers.models.attention_processor.FluxAttnProcessor2_0`
    (see `transformer_flux.py`'s `FluxTransformerBlock.__init__` /
    `FluxSingleTransformerBlock.__init__`), which doesn't accept the extra
    `hidden_states_base` / `base_ratio` / `additional_kwargs` arguments the patched
    blocks' `forward()` passes to `self.attn(...)`. Identical to
    `regional_generate._patch_regional_attention`.
    """
    attn_procs = {}
    for name in pipe.transformer.attn_processors.keys():
        if "transformer_blocks" in name and name.endswith("attn.processor"):
            attn_procs[name] = RegionalFluxAttnProcessor2_0()
        else:
            attn_procs[name] = pipe.transformer.attn_processors[name]
    pipe.transformer.set_attn_processor(attn_procs)
    logger.info("patched %d attention processors for regional prompting", len(attn_procs))


def generate(
    pipe: RegionalFluxKontextPipeline,
    image: Image.Image,
    base_prompt: str,
    background_prompt: str,
    region_prompts: Dict[str, str],
    region_masks: Dict[str, torch.Tensor],
    background_mask: torch.Tensor,
    width: int = 768,
    height: int = 768,
    num_inference_steps: int = 28,
    guidance_scale: float = 3.5,
    seed: Optional[int] = None,
    mask_inject_steps: int = 10,
    base_ratio: float = 0.3,
    double_inject_blocks_interval: int = 1,
    single_inject_blocks_interval: int = 1,
) -> Image.Image:
    """Runs the single regional-prompted Kontext editing pass.

    `region_masks` / `region_prompts` must share the same keys (concepts) and must
    already be resized to the packed Kontext latent grid (`height // 16, width // 16`
    - see `mask_utils.to_latent_tensor(..., vae_scale_factor=16)`, NOT the flux1-dev
    pipeline's `vae_scale_factor=8` default). Order is preserved via dict iteration
    order - the background prompt/mask is appended last, matching
    `regional_generate.generate`'s convention.

    `image`: the original photo - Kontext's own conditioning mechanism (see
    `pipeline_flux_kontext_regional.py`) anchors generation to it; there is no
    `strength` knob here (see module docstring for why).
    """
    if set(region_prompts.keys()) != set(region_masks.keys()):
        raise ValueError("region_prompts and region_masks must have exactly the same concept keys")

    regional_prompts = [region_prompts[c] for c in region_prompts] + [background_prompt]
    regional_masks = [region_masks[c] for c in region_prompts] + [background_mask]

    joint_attention_kwargs = {
        "regional_prompts": regional_prompts,
        "regional_masks": regional_masks,
        "double_inject_blocks_interval": double_inject_blocks_interval,
        "single_inject_blocks_interval": single_inject_blocks_interval,
        "base_ratio": base_ratio,
    }

    generator = torch.Generator("cuda")
    if seed is not None:
        generator = generator.manual_seed(seed)

    logger.info(
        "generating: %dx%d, steps=%d, guidance=%.2f, mask_inject_steps=%d, base_ratio=%.2f, regions=%d",
        width,
        height,
        num_inference_steps,
        guidance_scale,
        mask_inject_steps,
        base_ratio,
        len(regional_prompts) - 1,
    )

    result = pipe(
        image=image,
        prompt=base_prompt,
        width=width,
        height=height,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        mask_inject_steps=mask_inject_steps,
        generator=generator,
        joint_attention_kwargs=joint_attention_kwargs,
    )
    return result.images[0]
