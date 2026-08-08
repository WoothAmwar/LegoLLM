"""Loads a quantized, ControlNet + regional-attention-patched Flux.1-dev pipeline
and runs a single generation pass.

Memory strategy (8GB-class GPU): per the official diffusers bitsandbytes+Flux guide
(https://huggingface.co/docs/diffusers/main/en/quantization/bitsandbytes), the
supported way to combine bnb quantization with automatic GPU/CPU spillover is
`device_map="auto"` on the pipeline constructor - NOT `enable_sequential_cpu_offload()`,
which the same guide does not document alongside quantized weights and which has
known incompatibilities with bitsandbytes' device placement. We therefore: quantize
the transformer and T5 text encoder to NF4 individually, pass them into the pipeline
as pre-built component overrides, and let `device_map="auto"` spill whatever doesn't
fit (typically the ControlNet and/or VAE) onto CPU RAM, moving it to GPU only when
that component's forward runs.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig
from diffusers.models.controlnet_flux import FluxControlNetModel, FluxMultiControlNetModel
from transformers import BitsAndBytesConfig as TransformersBitsAndBytesConfig
from transformers import T5EncoderModel

from lego_gen.third_party.regional_flux.pipeline_flux_controlnet_regional import (
    RegionalFluxAttnProcessor2_0,
    RegionalFluxControlNetPipeline,
)
from lego_gen.third_party.regional_flux.transformer_flux import (
    FluxTransformer2DModel as PatchedFluxTransformer2DModel,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = "black-forest-labs/FLUX.1-dev"
DEFAULT_CONTROLNET_REPO = "Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro"

# control_mode indices per the Union-Pro model card
# (https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro): canny=0, depth=2.
CONTROL_MODE = {"canny": 0, "depth": 2}

_depth_estimator = None


def load_pipeline(
    lora_path: str,
    controlnet_type: str = "depth",
    quantize: bool = True,
    model_path: str = DEFAULT_MODEL_PATH,
    controlnet_repo: str = DEFAULT_CONTROLNET_REPO,
    compute_dtype: torch.dtype = torch.bfloat16,
    max_memory: Optional[Dict] = None,
) -> RegionalFluxControlNetPipeline:
    """Builds the full Flux + ControlNet + LoRA + regional-attention pipeline.

    Args:
        lora_path: local path to a LoRA `.safetensors` file (or a HF repo id).
            Never hardcoded - always passed through from the caller.
        controlnet_type: "depth" or "canny" - just picks the control_mode fed into
            the (single, swappable) Union-Pro ControlNet at generation time; doesn't
            affect loading. Kept here for signature symmetry / future use.
        quantize: if True, loads the transformer and T5 text encoder in NF4 via
            bitsandbytes. Required to fit an 8GB-class GPU.
        max_memory: optional accelerate `max_memory` dict (e.g. {0: "7GiB", "cpu": "24GiB"})
            forwarded to the pipeline's `device_map="auto"` dispatch, to leave headroom
            for activations. Auto-computed by accelerate if omitted.
    """
    if controlnet_type not in CONTROL_MODE:
        raise ValueError(f"controlnet_type must be one of {list(CONTROL_MODE)}, got {controlnet_type!r}")

    diffusers_quant_config = None
    transformers_quant_config = None
    if quantize:
        diffusers_quant_config = DiffusersBitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype
        )
        transformers_quant_config = TransformersBitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute_dtype
        )

    logger.info("loading Flux transformer (quantize=%s) from %s", quantize, model_path)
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

    logger.info("loading ControlNet from %s", controlnet_repo)
    controlnet_single = FluxControlNetModel.from_pretrained(controlnet_repo, torch_dtype=compute_dtype)
    controlnet = FluxMultiControlNetModel([controlnet_single])

    pipe_kwargs = dict(transformer=transformer, controlnet=controlnet, torch_dtype=compute_dtype)
    if quantize:
        # device_map dispatch is only meaningful/safe in the quantized path - see below.
        pipe_kwargs["device_map"] = "balanced"
    if text_encoder_2 is not None:
        pipe_kwargs["text_encoder_2"] = text_encoder_2
    if max_memory is not None:
        pipe_kwargs["max_memory"] = max_memory

    logger.info("assembling RegionalFluxControlNetPipeline from %s", model_path)
    pipe = RegionalFluxControlNetPipeline.from_pretrained(model_path, **pipe_kwargs)

    logger.info("loading LoRA weights from %s", lora_path)
    pipe.load_lora_weights(lora_path)

    _patch_regional_attention(pipe)

    # The vendored regional pipeline's __call__ hardcodes `device = self.transformer.device`
    # everywhere (text encoding, latents, control-image prep - see
    # pipeline_flux_controlnet_regional.py) rather than resolving each component's own
    # execution device like upstream diffusers does. That's only safe if every component
    # actually lives on that device.
    if quantize:
        # `device_map="balanced"` only dispatches components the pipeline loads itself,
        # not ones we pass in pre-built as overrides (transformer, controlnet,
        # text_encoder_2) - those stay exactly where their own `from_pretrained` call put
        # them. The quantized transformer and T5 text_encoder_2 happen to land on cuda
        # already (bnb quantization forces immediate real device placement), but the
        # unquantized ControlNet defaults to cpu, and "balanced" can also strand the small
        # CLIP text_encoder on cpu. Pin both explicitly rather than trusting device_map to
        # have placed them - they're small/mid-sized enough that this doesn't meaningfully
        # change the VRAM budget the quantized transformer/T5 need.
        if pipe.text_encoder.device != transformer.device:
            pipe.text_encoder.to(transformer.device)
        if pipe.controlnet.device != transformer.device:
            pipe.controlnet.to(transformer.device)
    else:
        # No quantization forcing anything onto cuda, and no device_map dispatch was
        # requested (it would only touch text_encoder/text_encoder_2/vae anyway, not the
        # pre-built transformer/controlnet overrides) - unify every component onto a single
        # GPU explicitly. Only reachable via --no-quantize, i.e. the caller already
        # confirmed there's enough VRAM for full precision.
        pipe.to("cuda")

    return pipe


def _patch_regional_attention(pipe: RegionalFluxControlNetPipeline) -> None:
    """Swaps every transformer-block attention processor for the regional one.

    Non-transformer-block processors (e.g. the single/joint block variants outside
    `transformer_blocks`) are left untouched, matching `infer_flux_regional.py`.
    """
    attn_procs = {}
    for name in pipe.transformer.attn_processors.keys():
        if "transformer_blocks" in name and name.endswith("attn.processor"):
            attn_procs[name] = RegionalFluxAttnProcessor2_0()
        else:
            attn_procs[name] = pipe.transformer.attn_processors[name]
    pipe.transformer.set_attn_processor(attn_procs)
    logger.info("patched %d attention processors for regional prompting", len(attn_procs))


def swap_lora(pipe: RegionalFluxControlNetPipeline, lora_path: str) -> None:
    """Hot-swaps the loaded LoRA without rebuilding the whole pipeline."""
    pipe.unload_lora_weights()
    pipe.load_lora_weights(lora_path)


def preprocess_control_image(image: Image.Image, controlnet_type: str, device: str = "cuda") -> Image.Image:
    """Builds the ControlNet conditioning image for the given structure-preservation mode."""
    if controlnet_type == "canny":
        arr = np.array(image.convert("RGB"))
        edges = cv2.Canny(arr, 100, 200)
        edges_rgb = np.stack([edges] * 3, axis=-1)
        return Image.fromarray(edges_rgb)

    if controlnet_type == "depth":
        global _depth_estimator
        if _depth_estimator is None:
            import transformers as _tf

            _depth_estimator = _tf.pipeline(
                "depth-estimation",
                model="depth-anything/Depth-Anything-V2-Small-hf",
                device=0 if device == "cuda" else -1,
            )
        depth = _depth_estimator(image)["depth"]
        return depth.convert("RGB")

    raise ValueError(f"controlnet_type must be one of {list(CONTROL_MODE)}, got {controlnet_type!r}")


def generate(
    pipe: RegionalFluxControlNetPipeline,
    base_prompt: str,
    background_prompt: str,
    region_prompts: Dict[str, str],
    region_masks: Dict[str, torch.Tensor],
    background_mask: torch.Tensor,
    control_image: Image.Image,
    controlnet_type: str,
    image: Optional[Image.Image] = None,
    strength: float = 0.45,
    width: int = 768,
    height: int = 768,
    num_inference_steps: int = 28,
    guidance_scale: float = 3.5,
    seed: Optional[int] = None,
    mask_inject_steps: int = 10,
    base_ratio: float = 0.3,
    double_inject_blocks_interval: int = 1,
    single_inject_blocks_interval: int = 1,
    controlnet_conditioning_scale: float = 0.6,
) -> Image.Image:
    """Runs the single regional-prompted, ControlNet-conditioned Flux generation pass.

    `region_masks` / `region_prompts` must share the same keys (concepts). Order is
    preserved via dict iteration order - the background prompt/mask is appended last,
    matching the reference implementation's convention.

    `image` / `strength`: the original photo, used for img2img conditioning - it's
    VAE-encoded and noised to a timestep determined by `strength` (mirrors
    `FluxImg2ImgPipeline`), and generation resumes denoising from there instead of from
    pure random noise. This is what actually anchors color/composition/orientation to
    the source photo; ControlNet's depth/canny map alone only constrains a lossy
    structural abstraction, not appearance, which is why omitting `image` previously
    let generation drift arbitrarily far from the input. Lower `strength` (e.g. 0.3)
    hews closer to the original at the cost of less "LEGO-ness"; higher (e.g. 0.6+)
    allows more restyling freedom at the cost of drifting further from the original.
    If `image` is omitted, falls back to the old pure-noise behavior.

    NOTE on `num_inference_steps`: community reports on this technique note that too
    few steps can cause regions to bleed into each other rather than stay visually
    distinct - 24-32 is a reasonable starting range; tune per scene complexity.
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
        "generating: %dx%d, steps=%d, guidance=%.2f, mask_inject_steps=%d, base_ratio=%.2f, "
        "controlnet=%s (scale=%.2f), img2img_strength=%s, regions=%d",
        width,
        height,
        num_inference_steps,
        guidance_scale,
        mask_inject_steps,
        base_ratio,
        controlnet_type,
        controlnet_conditioning_scale,
        strength if image is not None else None,
        len(regional_prompts) - 1,
    )

    result = pipe(
        prompt=base_prompt,
        image=image,
        strength=strength,
        num_samples=1,
        width=width,
        height=height,
        mask_inject_steps=mask_inject_steps,
        control_image=[control_image],
        control_mode=[CONTROL_MODE[controlnet_type]],
        controlnet_conditioning_scale=[controlnet_conditioning_scale],
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        generator=generator,
        joint_attention_kwargs=joint_attention_kwargs,
    )
    return result.images[0]
