"""Minimal FastAPI service wrapping `lego_gen.kontext_pipeline.run_pipeline`.

Mirrors `service.py` (the flux1-dev + LoRA service) but for flux1-kontext-dev. This
is a **separate** service/process from `service.py`, not an added route on it, and
that's a hard requirement, not a style choice: `service.py` runs in the `sam3` conda
env, pinned to `diffusers==0.31.0` for the vendored flux1-dev regional-attention code
(see `requirements.txt`); `FluxKontextPipeline` doesn't exist before
`diffusers==0.35`. A single process can only have one `diffusers` version imported,
so Kontext needs its own process, launched from `.venv-kontext` - see the README's
".venv-kontext" setup section.

Run with (from `.venv-kontext`, a different port than `service.py`'s default 8000 so
both can run side by side):

    source .venv-kontext/bin/activate
    uvicorn lego_gen.kontext_service:app --host 0.0.0.0 --port 8001

The Kontext pipeline is expensive to load (NF4 quantization + a ~24GB local
checkpoint + gated HF downloads for everything else), so it's built lazily on first
request and cached across requests, same as `service.py`.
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

from lego_gen import auto_tag, kontext_regional_generate
from lego_gen.kontext_pipeline import DEFAULT_LORA_PATH, run_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="Image-to-LEGO regional FLUX.1 Kontext [dev] generation service")

_cache = {"pipe": None, "lora_path": None, "quantize": None}


def _get_pipeline(lora_path: Optional[str], quantize: bool):
    """Mirrors `service.py`'s `_get_pipeline` (flux1-dev): `quantize` changes are a
    full rebuild (shape-affecting - NF4 vs. full precision), `lora_path` changes
    hot-swap via `kontext_regional_generate.swap_lora` without rebuilding, and
    `lora_path=None` is a valid, supported "no LoRA" swap target (unlike flux1-dev's
    always-required LoRA) - see that function's docstring.

    Previously this endpoint never passed `lora_path` to `load_pipeline` *or*
    `swap_lora` at all, so the cached pipe never had any LoRA loaded regardless of
    what was requested - fixed here.
    """
    same_shape = _cache["pipe"] is not None and _cache["quantize"] == quantize
    if same_shape:
        if _cache["lora_path"] != lora_path:
            logger.info("service: hot-swapping LoRA %s -> %s", _cache["lora_path"], lora_path)
            kontext_regional_generate.swap_lora(_cache["pipe"], lora_path)
            _cache["lora_path"] = lora_path
        return _cache["pipe"]

    logger.info("service: (re)building Kontext pipeline (quantize=%s, lora_path=%s)", quantize, lora_path)
    pipe = kontext_regional_generate.load_pipeline(quantize=quantize, lora_path=lora_path)
    _cache.update({"pipe": pipe, "lora_path": lora_path, "quantize": quantize})
    return pipe


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "pipeline_loaded": _cache["pipe"] is not None}


@app.post("/generate")
async def generate_endpoint(
    image: UploadFile = File(...),
    lora_path: str = Form(
        DEFAULT_LORA_PATH,
        description="server-side path to a Kontext-compatible style LoRA .safetensors, or a HF "
        "repo id - defaults to this project's Leg0W0rld LoRA. Pass an empty string to run plain, "
        "un-fine-tuned Kontext instead.",
    ),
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
) -> StreamingResponse:
    # empty string is this endpoint's opt-out into plain, un-fine-tuned Kontext -
    # mirrors kontext_pipeline.py's CLI (`--lora ''`) - normalize before it reaches
    # `_get_pipeline`/`run_pipeline`, whose `lora_path` contract is "None means no LoRA".
    resolved_lora_path = lora_path or None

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

    pipe = _get_pipeline(resolved_lora_path, quantize)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "input.png"
        pil_image.save(tmp_path)

        try:
            result = run_pipeline(
                image_path=str(tmp_path),
                base_prompt=base_prompt,
                concept_prompts=parsed_concept_prompts,
                background_prompt=background_prompt,
                max_tags=max_tags,
                tagger_checkpoint=tagger_checkpoint,
                confidence_threshold=confidence_threshold,
                feather_sigma=feather_sigma,
                quantize=quantize,
                lora_path=resolved_lora_path,
                max_dim=max_dim,
                pipe=pipe,
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=seed,
                mask_inject_steps=mask_inject_steps,
                base_ratio=base_ratio,
            )
        except RuntimeError as exc:
            raise HTTPException(422, str(exc)) from exc

    buf = io.BytesIO()
    result.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")
