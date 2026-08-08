# Image-to-LEGO Regional Generation Pipeline

Given just a photo, this pipeline:

1. Auto-tags everything in the image with **RAM++** (Recognize Anything Plus) -
   no manual concept list required.
2. Segments the image into per-tag masks with **SAM3**, using RAM++'s tags as the
   text prompts. Tags that don't correspond to a segmentable object (e.g. scene- or
   attribute-level tags) simply produce zero SAM3 matches and are dropped - see
   `segmentation.segment_concepts`.
3. Processes those masks (merge instances, feather edges, build a background mask,
   resize to the Flux latent grid).
4. Builds a base "everything is LEGO" prompt plus a LEGO-flavored prompt per region.
5. Runs a **single** regional-prompted **Flux.1-dev** diffusion pass - ControlNet
   (depth or canny) keeps the original composition/structure, your LoRA gives it the
   trained LEGO look, and a training-free regional attention patch
   ([Regional-Prompting-FLUX](https://github.com/instantX-research/Regional-Prompting-FLUX))
   lets each region get its own prompt inside that one pass - no per-region generate-
   then-paste.

Optionally, a second stage turns the individual LEGO-styled objects in that image
into textured 3D meshes (Hunyuan3D-2.1) - see "Image-to-3D-LEGO (optional second
stage)" below.

## Hardware reality check

This was built against an **8GB RTX 4060 Laptop GPU**. Flux.1-dev + ControlNet +
LoRA + multi-region text conditioning does not fit in 8GB at full precision, so by
default the pipeline:

- Loads the Flux transformer and T5 text encoder in **NF4** (bitsandbytes).
- Uses `device_map="auto"` so whatever doesn't fit (typically the ControlNet) spills
  to CPU RAM and is paged onto the GPU only when needed.
- Defaults generation resolution to the input image's own aspect ratio, capped at
  768px on the longer side (`--max-dim`, never upscales).

Expect **multiple minutes per image** on this class of hardware. If you're on a
bigger GPU (24GB+), pass `--no-quantize` (CLI) or `quantize=False` (Python/service)
for full-precision, faster generation.

This exact stack (NF4-quantized Flux + a training-free regional attention patch +
ControlNet + a custom LoRA, all at once) is not something the upstream projects test
in combination - if you hit an OOM or a shape/dtype error, the first things to try
are: fewer concepts per image (shorter combined T5 sequence), a lower `--max-dim`,
or `--no-quantize` on a bigger GPU.

## Setup

```bash
conda activate sam3   # already has torch/torchvision/sam3 installed
pip install -r requirements.txt

# RAM++ auto-tagging (not installed in the sam3 env by default):
pip install fairscale==0.4.4
pip install -e /home/anwar/legoLLM/recognize-anything --no-deps
```

You need a Hugging Face account with access to the gated
[`black-forest-labs/FLUX.1-dev`](https://huggingface.co/black-forest-labs/FLUX.1-dev)
repo, and to be logged in (`huggingface-cli login`) so `diffusers`/`transformers` can
download it (along with `Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro` and the SAM3
checkpoint, which are not gated). RAM++'s own checkpoint
(`ram_plus_swin_large_14m.pth`) is expected at
`/home/anwar/legoLLM/recognize-anything/pretrained/` (`auto_tag.DEFAULT_TAGGER_CHECKPOINT`).

## CLI usage

```bash
python -m lego_gen.pipeline \
    --image path/to/photo.jpg \
    --lora /home/anwar/legoLLM/lego_gen/model/lego_struct_v1_000001500.safetensors \
    --controlnet depth \
    --concept-prompts configs/concept_prompts.example.json \
    --steps 28 \
    --out lego_output.png
```

Concepts are no longer hand-typed - RAM++ tags the whole photo and every tag SAM3 can
segment becomes its own LEGO-ified region automatically.

Key flags (all optional besides `--image`, `--lora`):

| Flag | Default | Notes |
|---|---|---|
| `--controlnet` | `depth` | `depth` or `canny` (same Union-Pro ControlNet, different `control_mode`) |
| `--max-tags` | 12 | Caps how many RAM++ tags get segmented/regionally prompted - each one lengthens the combined T5 sequence and adds SAM3 + regional-attention compute, so lower this first on a busy scene |
| `--concept-prompts` | none | JSON file of `{concept: prompt}` overrides, keyed by RAM++'s own tag names (e.g. `"dog"`, `"couch"`) - see `configs/concept_prompts.example.json` |
| `--steps` | 28 | Too few steps can make regions bleed into each other - raise this before anything else if regions look merged |
| `--base-ratio` | 0.3 | How much the whole-image base prompt blends back in, for cross-region lighting/style consistency |
| `--mask-inject-steps` | 10 | How many of the early denoising steps use regional (vs. global) conditioning |
| `--max-dim` | 768 | Longer-side resolution cap; aspect ratio is preserved from the input image |
| `--no-quantize` | off | Skip NF4 quantization (needs a much bigger GPU) |

## FastAPI service

```bash
uvicorn lego_gen.service:app --host 0.0.0.0 --port 8000
```

Then:

```bash
curl -X POST http://localhost:8000/generate \
    -F "image=@photo.jpg" \
    -F "lora_path=/home/anwar/legoLLM/lego_gen/model/lego_struct_v1_000001500.safetensors" \
    -F "controlnet_type=depth" \
    -o lego_output.png
```

The pipeline is loaded lazily on first request and cached afterward. Changing only
`lora_path` between requests hot-swaps the LoRA; changing `controlnet_type` or
`quantize` forces a full pipeline rebuild (expensive - avoid flip-flopping these in
a request loop). `GET /health` reports whether a pipeline is currently loaded.

## Project layout

```
lego_gen/
  model/                          # your LoRA .safetensors (and flux1-kontext-dev.safetensors) live here
  lego_gen/
    auto_tag.py                     # RAM++ -> whole-image auto-detected concept list
    segmentation.py                # SAM3 -> per-concept instance masks
    mask_utils.py                   # union / feather / background mask / latent-grid resize
    prompts.py                      # base + per-concept LEGO prompt construction (flux1-dev)
    regional_generate.py            # quantized Flux + ControlNet + LoRA + regional attention patch
    pipeline.py                     # run_pipeline() orchestrator + CLI (flux1-dev)
    service.py                       # FastAPI wrapper (flux1-dev, port 8000)
    kontext_prompts.py              # base + per-concept LEGO *instruction* construction (Kontext)
    kontext_regional_generate.py    # quantized Kontext + regional attention patch (no LoRA/ControlNet)
    kontext_pipeline.py             # run_pipeline() orchestrator + CLI (Kontext)
    kontext_service.py              # FastAPI wrapper (Kontext, port 8001 - separate process, see below)
    third_party/regional_flux/      # vendored from instantX-research/Regional-Prompting-FLUX (see NOTICE.md),
                                     # plus pipeline_flux_kontext_regional.py (original code, not vendored)
    object_cutout.py                # crops per-instance RGBA cutouts out of a LEGO-styled image (image-to-3D stage 1)
    pipeline_3d.py                   # run_pipeline_3d() orchestrator + CLI: 2D pipeline -> object cutouts -> manifest.json
  configs/concept_prompts.example.json
  requirements.txt                  # sam3 conda env pins (diffusers==0.31.0, for flux1-dev)
  requirements-kontext.txt          # .venv-kontext pins (diffusers==0.35.2, for Kontext)
  test_pipeline.py                  # end-to-end smoke test (flux1-dev)
  test_kontext_pipeline.py          # end-to-end smoke test (Kontext)
  kontext_edit.py                   # standalone script: image + text -> edit, no LEGO pipeline
```

## Testing

```bash
python test_pipeline.py --image path/to/sample.jpg \
    --lora /home/anwar/legoLLM/lego_gen/model/lego_struct_v1_000001500.safetensors
```

Runs the full pipeline at reduced steps as a quick smoke test - see
`test_pipeline.py` for details.

## flux1-kontext-dev

`model/flux1-kontext-dev.safetensors` is a separate model from flux1-dev:
[FLUX.1 Kontext [dev]](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)
is BFL's 12B instruction-following image *editor* - you give it a photo and a plain-
language editing instruction ("turn the car red", "make it snow"), and it edits that
photo directly, rather than generating a fresh image from a text description. It
needs no LoRA to change an image's look/content - that's the whole point of the
model - and its own image-context conditioning (see below) already does what
ControlNet + img2img strength do for flux1-dev.

### Why a separate environment (`.venv-kontext`)

`diffusers` only added `FluxKontextPipeline` in `0.35`, but this project's `sam3`
conda env is pinned to `diffusers==0.31.0` specifically because the vendored
flux1-dev regional-attention code (`third_party/regional_flux/`) imports `diffusers`
internals whose APIs shifted across versions (see `requirements.txt`'s own comment).
Upgrading `diffusers` in `sam3` in place would risk breaking the existing flux1-dev
pipeline. Instead, Kontext gets its own venv, layered *on top of* the `sam3` conda
env's Python so the large/CUDA-specific/already-installed pieces (torch, torchvision,
`sam3`, RAM++) are inherited rather than reinstalled, while `diffusers` /
`transformers` / `peft` / `accelerate` / `bitsandbytes` are shadowed with newer
versions local to the venv only - the `sam3` env itself is never touched:

```bash
/home/anwar/miniconda3/envs/sam3/bin/python -m venv --system-site-packages \
    /home/anwar/legoLLM/lego_gen/.venv-kontext
source /home/anwar/legoLLM/lego_gen/.venv-kontext/bin/activate
pip install -r requirements-kontext.txt
```

All Kontext-related commands below assume this venv is active (`source
.venv-kontext/bin/activate`), run from the `lego_gen/` directory - not the `sam3`
conda env.

You also need access to the gated
[`black-forest-labs/FLUX.1-Kontext-dev`](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev)
repo and to be logged in (`huggingface-cli login`), same as `FLUX.1-dev` elsewhere in
this project - it supplies the VAE/CLIP/T5/tokenizers/scheduler, and, **by default**,
the 12B transformer too, from its `transformer/` subfolder rather than the local
`model/flux1-kontext-dev.safetensors`.

That's a deliberate default, not an oversight: `model/flux1-kontext-dev.safetensors`
is one monolithic 23.8GB file, and loading it requires a single `mmap()` call
covering the whole thing. On a RAM-constrained box that fails outright with `Cannot
allocate memory` - the kernel's default `vm.overcommit_memory=0` heuristic checks the
request against `CommitLimit` (roughly `RAM/2 + swap`), and on this project's 16GB
dev box that's ~12.3GB, well under 23.8GB. The fix is normally
`sudo sysctl -w vm.overcommit_memory=1`, but that's a system-wide change some users
won't want to make just for one script. So instead, both `kontext_edit.py` and
`kontext_pipeline.py`/`kontext_regional_generate.py` default to loading the
transformer from `model_path`'s `transformer/` subfolder - diffusers' standard
*sharded* checkpoint format (three ~10GB files), loaded and NF4-quantized shard by
shard exactly like `regional_generate.load_pipeline` already does for flux1-dev, so
no single `mmap()` ever exceeds one ~10GB shard. The cost is an extra ~24GB download
the first time (the local file's bytes aren't reused), and `model/
flux1-kontext-dev.safetensors` / `model/ae.safetensors` (BFL's shared Flux VAE) sit
unused as a result - same situation as `model/flux1-dev-Q5_K_S.gguf` elsewhere in
this project.

If your machine *does* have enough RAM/overcommit headroom (or you've applied the
sysctl change) and would rather reuse the local file and skip that download, pass
`--transformer-path model/flux1-kontext-dev.safetensors` to either CLI, or
`transformer_path=...` to `load_pipeline()`/`run_pipeline()` directly.

### 1. Simple usage - the model as advertised

`kontext_edit.py` is a minimal standalone script: image + text instruction in, edited
image out, no LEGO pipeline, no masks. LoRA is optional (`--lora`, see below).

```bash
python kontext_edit.py \
    --image path/to/photo.jpg \
    --prompt "Turn the car into a red convertible, keep everything else the same" \
    --out edited.png
```

### 2. The LEGO-ification workflow, replicated for Kontext

`kontext_pipeline.py` replicates the exact same five-stage workflow as `pipeline.py`
(RAM++ auto-tagging -> SAM3 segmentation -> mask processing -> per-region LEGO
instructions -> one regional generation pass), just aimed at `flux1-kontext-dev`
instead of flux1-dev+LoRA. The regional-prompting technique
(`third_party/regional_flux/transformer_flux.py`'s patched attention) is reused
unchanged; only the pipeline driving it is new
(`third_party/regional_flux/pipeline_flux_kontext_regional.py`). One flux1-dev-only
step is dropped, because Kontext doesn't need it: **ControlNet + img2img strength**
(Kontext's own context-image conditioning - concatenating the unedited source image's
VAE tokens onto every denoising step - already anchors structure *and* appearance to
the input in one mechanism).

```bash
python -m lego_gen.kontext_pipeline \
    --image path/to/photo.jpg \
    --concept-prompts configs/concept_prompts.example.json \
    --steps 28 \
    --out lego_kontext_output.png
```

Flags mirror `pipeline.py`'s (see the table above) minus `--controlnet`, `--strength`,
and `--controlnet-conditioning-scale` - none apply here. `--lora` is still here, but
optional (see below) - plain Kontext follows LEGO-ification instructions without any
fine-tuning, unlike flux1-dev, which requires one.

### 3. Optional style LoRA (e.g. Leg0W0rld)

Plain Kontext has no learned concept of a strong, *consistent* "everything is LEGO"
material/style - it's an instruction-following editor, not fine-tuned for this look,
so results can be inconsistent (missing studs, smooth surfaces, patchy coverage). A
Kontext-specific style LoRA closes that gap the same way `lego_struct_v1` does for
flux1-dev.
[Leg0W0rld](https://civitai.com/models/1843646/leg0w0rld-kontext-lora) is one such
LoRA (real photo -> LEGO miniature diorama, trained on 38 curated before/after image
pairs) - already in diffusers-native PEFT format (`transformer.*.lora_A/B.weight`,
rank 16, trained with [ai-toolkit](https://github.com/ostris/ai-toolkit)), so it loads
directly via `pipe.load_lora_weights()`, no conversion needed. Licensed under the
FLUX.1 [dev] Non-Commercial License.

Both `kontext_edit.py` and `kontext_pipeline.py` take `--lora path/to/lora.safetensors`
(e.g. `model/Leg0W0rld.safetensors`, wherever you've placed the downloaded file).
Per its model card, Leg0W0rld requires this specific trigger phrase - both scripts
default to it automatically when `--lora` is given and you haven't supplied your own
`--prompt` / `--base-prompt` / `--background-prompt`
(`kontext_prompts.LEG0WORLD_TRIGGER_PROMPT`):

> Convert the picture into a Leg0W0rld miniature, entirely made out of Lego bricks and blocks

```bash
# simple one-shot
python kontext_edit.py \
    --image path/to/photo.jpg \
    --lora model/Leg0W0rld.safetensors \
    --out lego_edit.png

# full regional LEGO pipeline
python -m lego_gen.kontext_pipeline \
    --image path/to/photo.jpg \
    --lora model/Leg0W0rld.safetensors \
    --steps 28 \
    --out lego_kontext_output.png
```

Model-card notes worth knowing when tuning prompts for this LoRA: it works best on
images with shallow depth of field / tilt-shift-style framing (its training data was
mostly miniature-style photos); including a human descriptor ("a man", "a woman")
tends to produce LEGO minifigures, omitting one tends to produce brick sculptures of
people instead; and its suggested enhancer phrases - "visible Lego studs",
"tilt-shift lens", "miniature lighting", "plastic Lego texture", "blocky
vegetation" - can be appended to `--base-prompt`/`--concept-prompts` overrides to push
the effect further.

Worth trying `kontext_edit.py` (the plain one-shot script) with this LoRA *before*
the full regional pipeline: Leg0W0rld's own documented usage is a single global
prompt with no masks, and its model card's own showcase examples appear to be exactly
that - one prompt, whole-scene coverage, no region-by-region prompting. The regional
pipeline's masking machinery (`mask_inject_steps`, per-concept masks, RAM++ tag
coverage) exists specifically to compensate for *plain* Kontext's weak, inconsistent
LEGO styling; with a LoRA supplying a strong, reliable style directly, that extra
machinery may turn out to be unnecessary overhead rather than a help - and its own
failure modes (RAM++ missing a concept, `mask_inject_steps` truncating regional
influence partway through) are orthogonal problems the LoRA doesn't fix. Compare both
before assuming the more complex pipeline is the better result.

FastAPI service (separate process/port from `service.py` - see
`kontext_service.py`'s module docstring for why they can't share a process):

```bash
uvicorn lego_gen.kontext_service:app --host 0.0.0.0 --port 8001
```

```bash
curl -X POST http://localhost:8001/generate \
    -F "image=@photo.jpg" \
    -o lego_kontext_output.png
```

Like the CLI, `lora_path` defaults to this project's Leg0W0rld LoRA
(`kontext_pipeline.DEFAULT_LORA_PATH`) - pass `-F "lora_path="` (empty) for plain,
un-fine-tuned Kontext, or `-F "lora_path=/path/to/other.safetensors"` for a different
one. Changing `lora_path` between requests hot-swaps it on the cached pipeline
(`kontext_regional_generate.swap_lora`, including swapping to no LoRA); only
`quantize` changes force a full pipeline rebuild.

Smoke test:

```bash
python test_kontext_pipeline.py --image path/to/sample.jpg
```

## Image-to-3D-LEGO (optional second stage)

Turns the individual LEGO-styled objects in the 2D output above into textured 3D
meshes - one `.glb` per object - via
[Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1), run fully
locally. This is a separate, optional pipeline stage living outside `lego_gen/`:

1. **`pipeline_3d.py`** (this directory, same `sam3`/`.venv-kontext` environments as
   above) runs the same 2D pipeline as `pipeline.py`/`kontext_pipeline.py`, then
   reuses the *per-instance* SAM3 masks (before they get unioned into per-concept
   regions) to crop a tightly-cropped RGBA cutout of each individual object out of
   the LEGO-styled result - see `object_cutout.py`. Two dogs in the photo become two
   separate cutouts, not one merged "dog" region.
2. **[`../lego3d/`](../lego3d/)** (its own environment - see why below) turns each
   cutout into a textured 3D mesh via Hunyuan3D-2.1's shape-generation and
   texture-painting pipelines.

```bash
python -m lego_gen.pipeline_3d \
    --image path/to/photo.jpg \
    --out-dir workdir/
```

(run from `.venv-kontext` - `--backend` defaults to `kontext`, which itself defaults
to this project's Leg0W0rld style LoRA, `kontext_pipeline.DEFAULT_LORA_PATH`, so this
already runs flux1-kontext-dev + Leg0W0rld with no extra flags. Pass `--lora ''` to
run plain, un-fine-tuned Kontext instead, or `--backend flux --lora
model/lego_struct_v1_000001500.safetensors` (run from the `sam3` conda env instead)
for the flux1-dev + ControlNet path.)

Writes `workdir/scene.png`, `workdir/objects/<concept>_<i>.png`, and
`workdir/manifest.json`.

Hunyuan3D-2.1 needs its own environment: it pins an older `diffusers`/
`transformers`/`accelerate` than either `sam3` or `.venv-kontext`, plus a from-source
CUDA extension, so it cannot share either. See
[`../lego3d/README.md`](../lego3d/README.md) for setup, the shape/texture VRAM
budget (sequenced to fit a single 24GB GPU), and quality knobs.

For the full pipeline in one command (spans both environments):

```bash
../run_lego3d_pipeline.sh --image path/to/photo.jpg --out-dir workdir/
```
