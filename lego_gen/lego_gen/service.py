"""Minimal FastAPI service wrapping `lego_gen.pipeline.run_pipeline`.

Run with:

    uvicorn lego_gen.service:app --host 0.0.0.0 --port 8000

The Flux/ControlNet/LoRA pipeline is expensive to load (NF4 quantization + multi-GB
downloads-then-dispatch), so it's built lazily on first request and cached across
requests. Changing only `lora_path` between requests hot-swaps the LoRA instead of
rebuilding the whole pipeline; changing `controlnet_type` or `quantize` forces a
full rebuild.
"""

from __future__ import annotations

import io
import json
import logging
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from PIL import Image

from lego_gen import auto_tag, regional_generate
from lego_gen.pipeline import run_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Image-to-LEGO regional generation service")

DEFAULT_LORA_PATH = "/home/anwar/legoLLM/lego_gen/model/lego_struct_v1_000001500.safetensors"

_cache = {"pipe": None, "lora_path": None, "controlnet_type": None, "quantize": None}


def _get_pipeline(lora_path: str, controlnet_type: str, quantize: bool):
    same_shape = (
        _cache["pipe"] is not None
        and _cache["controlnet_type"] == controlnet_type
        and _cache["quantize"] == quantize
    )
    if same_shape:
        if _cache["lora_path"] != lora_path:
            logger.info("service: hot-swapping LoRA %s -> %s", _cache["lora_path"], lora_path)
            regional_generate.swap_lora(_cache["pipe"], lora_path)
            _cache["lora_path"] = lora_path
        return _cache["pipe"]

    logger.info("service: (re)building pipeline (controlnet=%s, quantize=%s)", controlnet_type, quantize)
    pipe = regional_generate.load_pipeline(lora_path, controlnet_type=controlnet_type, quantize=quantize)
    _cache.update({"pipe": pipe, "lora_path": lora_path, "controlnet_type": controlnet_type, "quantize": quantize})
    return pipe


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "pipeline_loaded": _cache["pipe"] is not None}


@app.post("/generate")
async def generate_endpoint(
    image: UploadFile = File(...),
    lora_path: str = Form(DEFAULT_LORA_PATH, description="server-side path to a LoRA .safetensors, or a HF repo id"),
    controlnet_type: str = Form("depth"),
    base_prompt: Optional[str] = Form(None),
    background_prompt: Optional[str] = Form(None),
    concept_prompts: Optional[str] = Form(
        None, description="JSON object {concept: prompt} - keys should match RAM++'s own tag names"
    ),
    max_tags: int = Form(12, description="cap on RAM++ auto-detected tags fed into SAM3/regional generation"),
    tagger_checkpoint: str = Form(auto_tag.DEFAULT_TAGGER_CHECKPOINT),
    confidence_threshold: float = Form(0.5),
    feather_sigma: float = Form(4.0),
    quantize: bool = Form(True),
    max_dim: int = Form(768),
    width: Optional[int] = Form(None),
    height: Optional[int] = Form(None),
    num_inference_steps: int = Form(28),
    guidance_scale: float = Form(3.5),
    seed: Optional[int] = Form(None),
    mask_inject_steps: int = Form(10),
    base_ratio: float = Form(0.3),
    controlnet_conditioning_scale: float = Form(0.6),
) -> StreamingResponse:
    if controlnet_type not in regional_generate.CONTROL_MODE:
        raise HTTPException(400, f"controlnet_type must be one of {list(regional_generate.CONTROL_MODE)}")

    parsed_concept_prompts = None
    if concept_prompts:
        try:
            parsed_concept_prompts = json.loads(concept_prompts)
        except json.JSONDecodeError as exc:
            raise HTTPException(400, f"concept_prompts must be valid JSON: {exc}") from exc

    image_bytes = await image.read()
    try:
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(400, f"could not read uploaded image: {exc}") from exc

    pipe = _get_pipeline(lora_path, controlnet_type, quantize)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "input.png"
        pil_image.save(tmp_path)

        try:
            result = run_pipeline(
                image_path=str(tmp_path),
                lora_path=lora_path,
                controlnet_type=controlnet_type,
                base_prompt=base_prompt,
                concept_prompts=parsed_concept_prompts,
                background_prompt=background_prompt,
                max_tags=max_tags,
                tagger_checkpoint=tagger_checkpoint,
                confidence_threshold=confidence_threshold,
                feather_sigma=feather_sigma,
                quantize=quantize,
                max_dim=max_dim,
                pipe=pipe,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                mask_inject_steps=mask_inject_steps,
                base_ratio=base_ratio,
                controlnet_conditioning_scale=controlnet_conditioning_scale,
            )
        except RuntimeError as exc:
            # e.g. "RAM++ detected no tags" or "none of the RAM++-detected concepts matched anything"
            raise HTTPException(422, str(exc)) from exc

    buf = io.BytesIO()
    result.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")
