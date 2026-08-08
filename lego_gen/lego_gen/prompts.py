"""LEGO-ification prompt construction.

Produces the base (whole-image style/lighting) prompt and per-concept regional
prompts fed into the regional Flux generation pass. Per-concept text is fully
overridable via a plain dict (or a JSON file with the same shape), so callers can
tune wording without touching this module.
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Tuple


# The lego_struct_v1 LoRA (see model/lego_struct_v1_000001500.safetensors) was trained
# with every single caption in its dataset containing this exact token - confirmed via
# the checkpoint's own embedded ai-toolkit metadata: ss_tag_frequency =
# {"1_lego_struct": {"lego_struct": 1}} (dataset folder "1_lego_struct", token
# "lego_struct" appearing once per caption). Without this token present, the LoRA's
# trained "reskin as LEGO while preserving structure" behavior does not reliably
# trigger, and generation drifts away from the ControlNet-conditioned structure (wrong
# color/orientation/setting) as the base FLUX model's own priors take over instead.
LORA_TRIGGER_WORD = "lego_struct"

DEFAULT_BASE_PROMPT = (
    "a photorealistic scene entirely built from LEGO bricks, miniature diorama, "
    "consistent studio lighting, sharp focus, visible plastic studs and brick seams "
    "throughout, uniform brick scale"
)

DEFAULT_BACKGROUND_PROMPT = DEFAULT_BASE_PROMPT

DEFAULT_CONCEPT_PROMPT_TEMPLATE = (
    "{concept}, built entirely out of LEGO bricks, visible studs, plastic sheen, "
    "brick seams, matching the scale and lighting of the rest of the LEGO scene"
)


def _with_trigger(prompt: str) -> str:
    """Prepends `LORA_TRIGGER_WORD` unless the prompt already starts with it (case-insensitive)."""
    stripped = prompt.strip()
    if stripped.lower().startswith(LORA_TRIGGER_WORD):
        return stripped
    return f"{LORA_TRIGGER_WORD}, {stripped}"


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
    """Builds the base prompt, background prompt, and per-concept regional prompts.

    Args:
        concepts: concept names that actually matched during segmentation (i.e. the
            keys of `segmentation.segment_concepts`'s return value, not the originally
            requested list - skip concepts with no instances upstream first).
        base_prompt: overall style/lighting prompt applied to the whole image. Falls
            back to `DEFAULT_BASE_PROMPT`.
        background_prompt: prompt for whatever isn't covered by any concept mask.
            Falls back to `base_prompt` (or its default) if not given.
        concept_prompts: optional {concept: prompt} overrides. Concepts not present
            here fall back to `DEFAULT_CONCEPT_PROMPT_TEMPLATE`.

    Returns:
        (base_prompt, background_prompt, {concept: regional_prompt})
    """
    resolved_base = _with_trigger(base_prompt or DEFAULT_BASE_PROMPT)
    resolved_background = _with_trigger(background_prompt or base_prompt or DEFAULT_BASE_PROMPT)
    overrides = concept_prompts or {}

    regional_prompts = {}
    for concept in concepts:
        regional_prompts[concept] = _with_trigger(
            overrides.get(concept, DEFAULT_CONCEPT_PROMPT_TEMPLATE.format(concept=concept))
        )

    return resolved_base, resolved_background, regional_prompts
