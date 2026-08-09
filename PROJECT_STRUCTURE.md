# legoLLM — Project Structure

What this project does: takes a photo of a room, turns it into a LEGO-styled scene
image, then turns each object in that scene into its own textured 3D LEGO mesh
(`.glb`). Three pipeline stages, each in its own Python environment because their
dependency stacks (torch/diffusers versions especially) are mutually incompatible:

```
photo.jpg
   |
   v
[stage 1: lego_gen]   RAM++ tags objects -> SAM3 segments them -> FLUX.1 Kontext
                       (+ Leg0W0rld LoRA) LEGO-ifies the whole scene -> per-object
                       RGBA cutouts are cropped from the result
   |
   v  scene.png, objects/*.png, manifest.json
   |
[stage 1.5: lego_inpaint]   fixes segmentation artifacts in the cutouts (fragmented
                             masks, occlusion holes, background-color fringe) before
                             they reach shape generation
   |
   v  objects/*.png (overwritten in place, same paths)
   |
[stage 2: lego3d]     Hunyuan3D-2.1 turns each cutout into an untextured mesh
                       (shape-gen), then a textured one (paint-gen)
   |
   v
meshes/<object>.glb  (+ meshes/untextured/<object>.glb)
```

Run the whole thing with `run_lego3d_pipeline.sh` (repo root). See its own
`--help` / header comment for flags; the short version:

```bash
./run_lego3d_pipeline.sh --image photo.jpg --out-dir workdir/
```

## Top-level layout

```
legoLLM/
├── run_lego3d_pipeline.sh   orchestrates all 3 stages, one command
├── lego_gen/                stage 1 - photo -> LEGO scene -> object cutouts
├── lego_inpaint/             stage 1.5 - cutout cleanup (gap-fill, defringe)
├── lego3d/                  stage 2 - cutouts -> textured 3D meshes (Hunyuan3D-2.1)
├── Hunyuan3D-2.1/            vendored upstream checkout that lego3d drives + patches
├── recognize-anything/       vendored RAM++ checkout (auto-tagging, used by lego_gen)
├── sam3/                     vendored SAM3 checkout (segmentation, used by lego_gen)
└── workdir*/                 example pipeline output directories (scene.png,
                               objects/, manifest.json, meshes/)
```

Each of `lego_gen/`, `lego_inpaint/`, `lego3d/` has its own venv
(`.venv-kontext`, `.venv-inpaint`, `.venv-hunyuan3d` respectively) plus a
`setup.sh` that builds it from scratch. `lego_gen`'s non-Kontext backend instead
uses a `sam3` conda env (see "Environments" below).

---

## Stage 1 — `lego_gen/`

Photo in, LEGO-styled scene image + per-object RGBA cutouts out.

```
lego_gen/
├── setup.sh                  n/a here - uses .venv-kontext (pip) or the sam3 conda env
├── model/                    LoRA weights (Leg0W0rld.safetensors is the default
│                              style LoRA for the Kontext backend) + large base
│                              checkpoints for the alternate flux1-dev backend
├── configs/
│   └── concept_prompts.example.json   per-concept prompt override example
└── lego_gen/
    ├── pipeline_3d.py         ENTRY POINT for this stage. Orchestrates: run the 2D
    │                          pipeline -> resegment the *generated* image for
    │                          tighter cutout masks -> crop per-object cutouts ->
    │                          write scene.png/objects/*.png/manifest.json
    ├── auto_tag.py             RAM++ whole-image tagging -> free-text concept list
    │                          (no hand-typed --concepts needed)
    ├── segmentation.py         SAM3: concept list -> per-concept instance masks
    ├── mask_utils.py           mask post-processing (union, feather, resize to the
    │                          packed latent grid for regional attention)
    ├── object_cutout.py        crops one RGBA cutout per (concept, instance) from
    │                          the generated scene image, using instance masks;
    │                          writes objects/*.png + manifest.json + scene.png
    │
    ├── kontext_pipeline.py     DEFAULT backend: RAM++ -> SAM3 -> mask processing ->
    │                          prompts -> single regional FLUX.1 Kontext [dev] edit
    ├── kontext_prompts.py       Kontext instruction-style prompt construction
    ├── kontext_regional_generate.py   loads/runs the quantized regional-attention
    │                          Kontext pipeline (third_party/regional_flux)
    ├── kontext_service.py       FastAPI service wrapping kontext_pipeline (port 8001)
    │
    ├── pipeline.py              ALTERNATE backend: flux1-dev + ControlNet + LoRA
    │                          (--backend flux) - same stage-for-stage shape as the
    │                          Kontext backend, older/more manual style
    ├── prompts.py                flux1-dev tag-style prompt construction
    ├── regional_generate.py      loads/runs the quantized regional-attention
    │                          flux1-dev + ControlNet pipeline
    ├── service.py                 FastAPI service wrapping pipeline.py (port 8000)
    │
    └── third_party/
        └── regional_flux/       vendored regional-attention Flux pipeline code
                                 both backends build on
```

**Why two backends?** Kontext (default) is an instruction-following image *editor* -
better structural fidelity, no ControlNet/img2img-strength needed, its own LoRA
(Leg0W0rld) for a stronger/more consistent LEGO look. flux1-dev is the older
tag-conditioned txt2img + ControlNet + LoRA (`lego_struct_v1`) approach, kept as a
fallback (`--backend flux`).

**Key fix this session** (`pipeline_3d.py`'s `resegment_generated=True`, default
on): object cutouts are cropped using instance masks re-run against the *generated*
LEGO image, not the pre-generation photo. Kontext's editing is structure-preserving
but not pixel-exact, so a mask computed before generation can be misaligned with
where things actually ended up - this was producing cutouts that included chunks of
neighboring objects (e.g. a "carpet" cutout containing part of an ottoman).

---

## Stage 1.5 — `lego_inpaint/`

Cleans up stage 1's object cutouts before they reach shape generation. Standalone
addition this session, in its own venv (`.venv-inpaint`) because its inpainting
backends pull in their own torch.

```
lego_inpaint/
├── setup.sh                  builds .venv-inpaint (conda-provisioned python 3.9-3.12
│                              - this box's system python3 is 3.14, too new for
│                              several wheels; falls back to conda same as lego3d's
│                              setup.sh does for its own reasons)
└── lego_inpaint/
    └── complete_cutouts.py    ENTRY POINT. For each objects/*.png cutout:
                               1. border color decontamination (removes background-
                                  color bleed at the mask's own edge)
                               2. gap-bridging: closes gaps between disconnected
                                  mask fragments (fill_mode="close", default) or
                                  fills fully-enclosed holes only (fill_mode="holes")
                                  or bridges unconditionally (fill_mode="hull")
                               3. halo cleanup (recolors the ring the final alpha
                                  dilation exposes)
                               4. inpaints the bridged gap with a generative model
                                  (inpaint_backend="sd" default, "lama" alternate)
                               Overwrites objects/<name>.png in place; backs up
                               originals to objects_raw/. manifest.json paths are
                               untouched, so lego3d/run_batch.py needs no changes.
```

Full rationale, tunable parameters, and the specific failure modes each fix
addresses are documented in `complete_cutouts.py`'s module docstring - it's long
and is the actual source of truth, not this file.

**Status as of this session's end: partially resolved, not fully.** The core
problems this stage exists to fix are real and confirmed (fragmented masks,
occlusion holes, edge color fringe) and three of the four fix layers are verified
working:
- Gap-bridging (`fill_mode="close"`): verified - merges disconnected fragments
  into one silhouette while preserving genuine concavities (leg gaps, cushion
  gaps) that an earlier convex-hull approach incorrectly paved over.
- Border/halo color decontamination: verified - removed a visible orange
  floor-color fringe at cutout edges and seams.
- Inpaint fill *quality*: **still degraded**, actively being iterated on. LaMa's
  fill was measurably desaturated on large gaps (documented LaMa limitation -
  no learned object-structure prior). Switched to Stable Diffusion inpainting,
  which helped (saturation went from ~59% to ~89% of the real object's own
  saturation after matting the background to the object's own average color
  instead of flat neutral gray, verified numerically via HSV comparison - see
  `complete_cutouts.py`'s "Inpaint backend" docstring section for the full
  chain of diagnosis) - but is not yet at parity with real fabric, and residual
  artifacts (an odd blob in at least one tested case) haven't been root-caused.
  **Do not treat this stage as done** - re-verify quantitatively (compare HSV
  saturation/value between real and filled regions, not just visual inspection
  at thumbnail size, which has already produced a false "looks fine" read once
  this session) before relying on its output.

---

## Stage 2 — `lego3d/`

Object cutouts in, textured 3D `.glb` meshes out, via Hunyuan3D-2.1.

```
lego3d/
├── setup.sh                  builds .venv-hunyuan3d (python 3.10 - conda-provisioned
│                              if no usable system one), clones/patches
│                              Hunyuan3D-2.1, builds its CUDA extensions
│                              (custom_rasterizer, mesh_inpaint_processor),
│                              downloads RealESRGAN weights
├── requirements.txt
├── vendor/
│   └── bpy_stub/              no-op `bpy` stub - lets Hunyuan3D-2.1's
│                              mesh_utils.py `import bpy` succeed without a real
│                              Blender install (bpy==4.0 was never published on
│                              PyPI for any Python version)
└── lego3d/
    ├── env.py                 resolves the vendored Hunyuan3D-2.1 checkout
    │                          (HUNYUAN3D_ROOT env var, defaults to
    │                          /home/anwar/legoLLM/Hunyuan3D-2.1) and puts its
    │                          hy3dshape/hy3dpaint packages on sys.path
    ├── shape_gen.py             loads/runs Hunyuan3D-2.1's shape (untextured mesh)
    │                          pipeline - ~10GB VRAM
    ├── paint_gen.py             loads/runs Hunyuan3D-2.1's texture (multiview
    │                          diffusion paint) pipeline - ~21GB VRAM; freed/loaded
    │                          sequentially with shape_gen so both fit a single
    │                          24GB A10G
    ├── mesh_export.py           .obj (+ texture maps) -> self-contained .glb with a
    │                          correct glTF PBR material - custom converter,
    │                          replaces upstream's Blender-shell-out step
    └── run_batch.py             ENTRY POINT. Reads a stage-1(.5) work dir's
                               manifest.json, runs shape-gen for every object (then
                               frees it), then paint-gen for every object - never
                               holding both pipelines' VRAM at once
```

**Key fix this session** (`Hunyuan3D-2.1/hy3dpaint/textureGenPipeline.py`, patched
by `lego3d/setup.sh`): the paint pipeline's text prompt was hardcoded to the
generic `"high quality"`, ignoring this project's LEGO-brick style entirely even
though the prompt does reach the paint UNet. Changed to a LEGO-plastic style
prompt (same style language reused for `lego_inpaint`'s SD inpaint prompt).

## `Hunyuan3D-2.1/` (vendored, patched)

Upstream Tencent-Hunyuan/Hunyuan3D-2.1 checkout, cloned and patched by
`lego3d/setup.sh` (idempotent `sed` patches applied right after clone - re-running
setup.sh is safe and reproduces the same patched state from a fresh clone). Patches
applied, all documented inline in `setup.sh`:
- `hy3dpaint/textureGenPipeline.py`: LEGO-style paint prompt (see above).
- `hy3dpaint/utils/multiview_utils.py`: `enable_vae_slicing()` on the paint
  pipeline - avoids a VAE-decode OOM on a 24GB A10G by decoding views
  sequentially instead of batched (mathematically identical output).
- `basicsr/data/degradations.py` (a RealESRGAN dependency, not Hunyuan3D itself):
  fixes an import of a private torchvision module removed in torchvision 0.17+.

Two relevant subpackages: `hy3dshape/` (shape-gen) and `hy3dpaint/` (paint-gen) -
both put on `sys.path` by `lego3d/lego3d/env.py`, not imported as installed
packages.

## `recognize-anything/` (vendored)

Upstream RAM++ (Recognize Anything Plus) checkout. Used by
`lego_gen/lego_gen/auto_tag.py` for whole-image auto-tagging - the free-text
concept list that drives SAM3 segmentation, so no hand-typed `--concepts` list is
needed. Checkpoint: `recognize-anything/pretrained/ram_plus_swin_large_14m.pth`.

## `sam3/` (vendored)

Upstream SAM3 checkout. Used by `lego_gen/lego_gen/segmentation.py` for
per-concept instance segmentation. Runs in the `sam3` conda env (see
"Environments" below) for the flux1-dev backend path, or inside `.venv-kontext`
for the default Kontext backend.

---

## Environments

| Path | Built by | Used by | Why isolated |
|---|---|---|---|
| `sam3` conda env | (pre-existing, not this repo's setup.sh) | `lego_gen` with `--backend flux`; SAM3 itself | Original/base environment this project started in |
| `lego_gen/.venv-kontext` | manual/README steps | `lego_gen` with `--backend kontext` (default) | Needs `diffusers>=0.35` (for `FluxKontextPipeline`); `sam3` env pins `diffusers==0.31.0` for vendored regional-attention code - both can't coexist in one env |
| `lego_inpaint/.venv-inpaint` | `lego_inpaint/setup.sh` | `lego_inpaint` | Pulls its own torch (LaMa and/or Stable Diffusion inpainting), independent of the other two stages' pinned stacks |
| `lego3d/.venv-hunyuan3d` | `lego3d/setup.sh` | `lego3d` | Hunyuan3D-2.1 pins its own (older) torch/diffusers/transformers/accelerate, incompatible with both `lego_gen` environments |

A single GPU is shared sequentially across all three stages (`run_lego3d_pipeline.sh`
runs them one after another, never concurrently) - VRAM budgets per stage: Kontext
generation, then `lego_inpaint`'s inpainting (LaMa: negligible/CPU-capable; SD:
moderate, needs GPU to be practical), then Hunyuan3D-2.1 shape-gen (~10GB) followed
by paint-gen (~21GB, shape-gen already freed by then).

---

## Output directory shape (a `workdir/`)

Produced incrementally by stages 1 -> 1.5 -> 2, same directory throughout:

```
workdir/
├── scene.png              the full LEGO-styled scene image (stage 1)
├── manifest.json           per-object cutout metadata: name, concept, instance
│                          index, bbox, file path (stage 1, read by every later stage)
├── objects/
│   └── <name>.png          RGBA cutout per object, e.g. couch_0.png (stage 1,
│                          overwritten in place by stage 1.5)
├── objects_raw/
│   └── <name>.png          pre-inpaint backup of any cutout stage 1.5 modified
└── meshes/
    ├── untextured/
    │   └── <name>.glb       full-detail shape-gen output, pre-paint (stage 2)
    ├── <name>.obj/.mtl/.jpg (+ _metallic.jpg/_roughness.jpg)   intermediate
    │                       textured mesh + baked PBR maps (stage 2)
    └── <name>.glb            final textured mesh, self-contained glTF (stage 2)
```

`<name>` is `f"{concept}_{instance_index}"`, e.g. `couch_0`, `lamp_1` - matches
across `objects/`, `objects_raw/`, and every file under `meshes/`.

---

## Known open issues (as of this session's end)

1. **`lego_inpaint`'s SD inpaint fill quality** - see stage 1.5 section above.
   Actively being iterated on; latest change (matte to the object's own average
   color instead of flat gray) measurably helped but hasn't been confirmed at
   parity with real fabric, and at least one unexplained visual artifact remains.
2. **No true LEGO brick geometry** - Hunyuan3D-2.1's shape-gen produces smooth,
   continuous-surface meshes (Marching Cubes/FlexiCubes from a neural implicit
   field); nothing in this pipeline currently gives outputs actual discrete brick/
   stud geometry. Prompting (the paint-prompt fix above) can only affect *texture*,
   not geometry. A real fix would be a post-process voxelize-to-bricks stage
   (`brickalize`, a pure-Python option consistent with this project's existing
   no-`bpy` constraint, was prototyped and validated as technically sound - not
   wired into the pipeline).
3. **`fill_mode="close"`'s `close_radius_px` default (30)** was tuned against one
   couch cutout on a 499x248 crop; not verified to generalize to other object
   sizes/shapes without adjustment (`--inpaint-args "--close-radius-px N"` on
   `run_lego3d_pipeline.sh` to override per-run).
