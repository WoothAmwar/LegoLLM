"""LEGO-ification prompt construction for FLUX.1 Kontext [dev].

Kontext is an instruction-following image *editor*, not a keyword/tag-conditioned
txt2img model like flux1-dev - it responds far better to a clear, imperative editing
instruction ("turn X into Y, keep Z the same") than to the comma-separated
descriptor-tag style `prompts.py` uses for the flux1-dev+LoRA pipeline. Unlike
flux1-dev's `lego_struct_v1` LoRA (see `prompts.LORA_TRIGGER_WORD`), plain Kontext
needs no trigger word - its LEGO look comes entirely from the instruction text. If a
Kontext-specific style LoRA *is* loaded (see `kontext_regional_generate.py`'s
`lora_path`), that LoRA may have its own required trigger phrase instead - see
`LEG0WORLD_TRIGGER_PROMPT` below for the one Leg0W0rld LoRA needs.

Mirrors `prompts.py`'s shape (`build_prompts(concepts, ...) -> (base, background,
{concept: prompt})`, `load_concept_prompts`) so `kontext_pipeline.py` is a drop-in
parallel of `pipeline.py`.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple

# Leg0W0rld (https://civitai.com/models/1843646/leg0w0rld-kontext-lora) is a Kontext
# LoRA fine-tuned specifically for "real photo -> LEGO miniature diorama" (baseplates,
# studs, bricks, tiles, minifigures), trained on 38 curated before/after image pairs.
# Per its model card, this exact phrase is the documented trigger - the LoRA was
# trained to respond to it specifically, not just any LEGO-themed wording.
LEG0WORLD_TRIGGER_PROMPT = "Convert the picture into a Leg0W0rld miniature, entirely made out of Lego bricks and blocks"

DEFAULT_BASE_PROMPT = (
    "Turn this photo into a photorealistic LEGO diorama: rebuild every object and "
    "surface entirely out of LEGO bricks, with visible plastic studs and brick seams "
    "throughout and uniform brick scale, while keeping the same camera angle, "
    "composition, and lighting as the original photo."
)

DEFAULT_BACKGROUND_PROMPT = DEFAULT_BASE_PROMPT

DEFAULT_CONCEPT_PROMPT_TEMPLATE = (
    "Rebuild the {concept} in this photo entirely out of LEGO bricks - visible "
    "studs, plastic sheen, brick seams, matching the scale and lighting of the rest "
    "of the LEGO scene - while keeping its pose, position, and the rest of the photo "
    "unchanged."
)


def load_concept_prompts(path: str) -> Dict[str, str]:
    """Loads a {concept: prompt} JSON file, e.g. `configs/concept_prompts.example.json`."""
    with open(path, "r") as f:
        return json.load(f)


def build_prompts(
    concepts: List[str],
    base_prompt: Optional[str] = None,
    background_prompt: Optional[str] = None,
    concept_prompts: Optional[Dict[str, str]] = None,
) -> Tuple[str, str, Dict[str, str]]:
    """Builds the base instruction, background instruction, and per-concept regional
    editing instructions.

    Args:
        concepts: concept names that actually matched during segmentation (i.e. the
            keys of `segmentation.segment_concepts`'s return value).
        base_prompt: overall editing instruction applied to the whole image. Falls
            back to `DEFAULT_BASE_PROMPT`.
        background_prompt: instruction for whatever isn't covered by any concept
            mask. Falls back to `base_prompt` (or its default) if not given.
        concept_prompts: optional {concept: instruction} overrides. Concepts not
            present here fall back to `DEFAULT_CONCEPT_PROMPT_TEMPLATE`.

    Returns:
        (base_prompt, background_prompt, {concept: regional_prompt})
    """
    resolved_base = base_prompt or DEFAULT_BASE_PROMPT
    resolved_background = background_prompt or base_prompt or DEFAULT_BASE_PROMPT
    overrides = concept_prompts or {}

    regional_prompts = {}
    for concept in concepts:
        regional_prompts[concept] = overrides.get(concept, DEFAULT_CONCEPT_PROMPT_TEMPLATE.format(concept=concept))

    return resolved_base, resolved_background, regional_prompts
