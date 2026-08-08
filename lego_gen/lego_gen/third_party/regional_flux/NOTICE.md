# Provenance

The three files in this directory are vendored, unmodified, from:

    https://github.com/instantX-research/Regional-Prompting-FLUX
    (cloned 2026-07-26, HEAD at time of cloning)

- `pipeline_flux_regional.py`
- `pipeline_flux_controlnet_regional.py`
- `transformer_flux.py`

Each file carries its own in-file copyright/license header (Apache License 2.0,
Copyright 2024 Black Forest Labs / The HuggingFace Team / The InstantX Team),
since these files are themselves forks of `diffusers` source files. The
upstream repository does not declare a separate top-level LICENSE file; the
in-file headers are the operative license terms for these three files.

`transformer_flux.py` is a modified fork of `diffusers`' `FluxTransformer2DModel`
(as of `diffusers==0.31.0`) whose `forward()` additionally accepts
`encoder_hidden_states_base`, `base_ratio`, and a `joint_attention_kwargs` dict
carrying a regional attention mask + block-injection intervals. It is loaded
explicitly by `lego_gen.regional_generate` (via `FluxTransformer2DModel.from_pretrained(
..., subfolder="transformer")` on this class) rather than by monkeypatching or
overwriting the installed `diffusers` package, so no changes are made to the
installed library.

Do not edit these three files in place; if a change is needed, prefer patching
around them from `lego_gen/regional_generate.py` so upstream diffs stay easy to
track.

One mechanical edit was made to `transformer_flux.py`: its package-relative imports
(`from ...configuration_utils import ...`, valid when the file lived inside
`diffusers/src/diffusers/models/transformers/`) were rewritten to absolute
`diffusers.xxx` imports, since it lives outside the diffusers package tree here.
No behavioral change - purely a relocation fix.

## `pipeline_flux_kontext_regional.py` - not vendored, original code

Unlike the three files above, `pipeline_flux_kontext_regional.py` is **not**
vendored from instantX-research/Regional-Prompting-FLUX - it's original code
written for this project (added 2026-08-01) that applies the same regional-
attention technique to `diffusers`' `FluxKontextPipeline` for the
`flux1-kontext-dev` model (see `lego_gen/kontext_pipeline.py` /
`requirements-kontext.txt`). It subclasses `diffusers.FluxKontextPipeline`
directly (from the newer, separately-installed `diffusers==0.35.2` in
`.venv-kontext` - see README) and reuses `transformer_flux.py` from this
directory completely unmodified. See that file's own module docstring for the
full rationale.
