# Getting Started: Image-to-LEGO Pipeline

This is the concrete, start-to-finish checklist for running `lego_gen` on this
machine. Background/design rationale lives in `README.md` — this file is just
"what do I actually type."

## 0. What's already done (verified on this machine)

- `conda env sam3` already has torch (2.10.0+cu128, CUDA available), diffusers
  (0.32.0), transformers (4.51.3), peft (0.13.2), accelerate (1.14.0),
  bitsandbytes (0.50.0), sam3, fastapi, and uvicorn installed.
- You're logged into Hugging Face (`WoothAmwar`), and you already have gated
  access to `black-forest-labs/FLUX.1-dev` (confirmed — some of its config
  files are already in your HF cache).
- GPU: RTX 4060 Laptop, ~8.6GB VRAM — matches the README's target hardware.
- Disk: ~927GB free — plenty of room for the ~40GB of model weights this will
  download.
- All `lego_gen` Python modules import cleanly in this environment already
  (checked directly) — the code itself needs no fixes.

## 1. About the `model/` folder — read this first

You decided to use the standard Hugging Face downloads rather than the local
files, so here's what each file in `lego_gen/model/` actually does:

| File | Used by the pipeline? | Notes |
|---|---|---|
| `lego_struct_v1_000001500.safetensors` | **Yes** | Your trained LEGO LoRA — pass it as `--lora`. This is the only file in this folder the code touches. |
| `ae.safetensors` | No | A FLUX VAE checkpoint. The code downloads its own copy of the VAE as part of the `black-forest-labs/FLUX.1-dev` repo instead. Harmless to leave here unused. |
| `flux-canny-controlnet-v3.safetensors` | No | A dedicated canny-only ControlNet. The code instead downloads `Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro`, which supports **both** depth and canny modes through one model. |
| `flux1-dev-Q5_K_S.gguf` | No | A GGUF-quantized FLUX.1-dev transformer (e.g. for ComfyUI). The code downloads the full-precision transformer from Hugging Face and quantizes it to NF4 itself at load time — a different quantization path than GGUF. |

**Net effect:** the first real run will download roughly 40GB from Hugging
Face (FLUX.1-dev transformer + T5 text encoder + VAE, plus the ControlNet),
even though you already have similar-purpose files locally. That's expected
given the choice you made — it's the lower-risk, README-documented path.

## 2. Activate the environment

```bash
conda activate sam3
cd /home/anwar/legoLLM/lego_gen
```

**Do not run `pip install -r requirements.txt` blindly.** It pins
`diffusers==0.31.0` / `transformers==4.46.3` for a different, older
verification pass, but your env already has newer versions (0.32.0 / 4.51.3)
that have been confirmed to import and wire together correctly here. Running
that install would *downgrade* packages your `sam3` env may also depend on,
for no benefit. Only fall back to the pinned versions if you hit an actual
runtime error that looks version-related.

## 3. Confirm Hugging Face access (already satisfied, skip unless it errors)

```bash
hf auth whoami   # should print WoothAmwar
```

If this ever shows logged out, run `hf auth login` and paste a token from
https://huggingface.co/settings/tokens, and make sure you've clicked "Agree"
on https://huggingface.co/black-forest-labs/FLUX.1-dev.

## 4. Install RAM++ auto-tagging (one-time)

Concepts are no longer hand-typed — RAM++ tags the whole photo automatically
and every tag SAM3 can segment becomes its own region. This isn't installed
in the `sam3` env by default:

```bash
pip install fairscale==0.4.4
pip install -e /home/anwar/legoLLM/recognize-anything --no-deps
```

(`--no-deps` because `recognize-anything`'s own `requirements.txt` pins an
old `timm==0.4.12` / unpinned `transformers` that would fight the versions
already confirmed working in this env — `timm` 1.0.28 and `transformers`
4.51.3 already satisfy what `ram`'s code actually imports.) The RAM++
checkpoint (`ram_plus_swin_large_14m.pth`) is already present at
`/home/anwar/legoLLM/recognize-anything/pretrained/`.

## 5. Run the smoke test first

This runs the full pipeline at reduced steps/resolution as a fast sanity
check, and is what triggers the first (large, ~40GB, one-time) model
download. Do this before your first real generation:

```bash
python test_pipeline.py \
    --image /home/anwar/legoLLM/sam3/assets/images/truck.jpg \
    --lora /home/anwar/legoLLM/lego_gen/model/lego_struct_v1_000001500.safetensors
```

Expect this first run to take a long time (large download + first-time model
load + generation). Subsequent runs skip the download (cached in
`~/.cache/huggingface`) and just pay the load + generation time.

On success you'll see:

```
OK - generated <W>x<H> image, saved to test_output.png
```

Open `test_output.png` and sanity-check it before moving on.

## 6. Run a real generation on your own photo

```bash
python -m lego_gen.pipeline \
    --image /path/to/your/photo.jpg \
    --lora /home/anwar/legoLLM/lego_gen/model/lego_struct_v1_000001500.safetensors \
    --controlnet depth \
    --concept-prompts configs/concept_prompts.example.json \
    --steps 28 \
    --out lego_output.png
```

Notes:
- RAM++ tags everything it recognizes in your photo; anything it names that
  SAM3 can't actually segment (attribute/scene-level tags, mostly) gets
  logged and skipped, not fatal — unless *nothing* matches.
- `--max-tags` (default 12) caps how many tags get segmented/regionally
  prompted — lower it first if a busy scene OOMs.
- `--concept-prompts` is optional; copy
  `configs/concept_prompts.example.json` and edit the wording, keyed by
  RAM++'s own tag names (e.g. `"dog"`, `"couch"`), if the defaults look wrong
  for your scene.
- If regions look like they're bleeding into each other, raise `--steps`
  before anything else.
- Expect multiple minutes per image on this GPU — this is normal for
  NF4-quantized Flux + ControlNet + LoRA + regional attention on 8GB VRAM.

## 7. (Optional) Run it as a service

```bash
uvicorn lego_gen.service:app --host 0.0.0.0 --port 8000
```

```bash
curl -X POST http://localhost:8000/generate \
    -F "image=@photo.jpg" \
    -F "lora_path=/home/anwar/legoLLM/lego_gen/model/lego_struct_v1_000001500.safetensors" \
    -F "controlnet_type=depth" \
    -o lego_output.png
```

The pipeline loads lazily on first request and stays cached. Swapping only
`lora_path` between requests is cheap (hot-swap); changing `controlnet_type`
or `quantize` forces a full, expensive pipeline rebuild — avoid flip-flopping
those in a request loop. `GET /health` tells you if a pipeline is currently
loaded.

## Troubleshooting quick-reference

| Symptom | Try |
|---|---|
| OOM / CUDA out of memory | Lower `--max-tags`, lower `--max-dim`, confirm `--no-quantize` is **not** set |
| Regions bleeding into each other | Raise `--steps` (try 32+) |
| Cross-region lighting/style inconsistent | Raise `--base-ratio` (default 0.3) |
| A RAM++ tag never matches anything in SAM3 | Expected for attribute/scene-level tags (e.g. "indoor", "wood") - check `--confidence-threshold` (default 0.5) isn't too strict if an actual object is being skipped |
| `ModuleNotFoundError: No module named 'ram'` or `'fairscale'` | Redo step 4 (`pip install fairscale==0.4.4 && pip install -e /home/anwar/legoLLM/recognize-anything --no-deps`) |
| Shape/dtype errors deep in generation | This exact combo (NF4 Flux + regional attention + ControlNet + LoRA) isn't tested upstream in combination — see README's "Hardware reality check" section |
