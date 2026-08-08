#!/usr/bin/env bash
# End-to-end: photo -> LEGO-styled scene -> per-object textured 3D LEGO meshes.
#
# Chains the two environments this project's image-to-3D pipeline necessarily spans
# (see lego3d/README.md's "Why this is a separate project/environment"):
#   stage 1: lego_gen.pipeline_3d   (sam3 conda env, or lego_gen/.venv-kontext)
#   stage 2: lego3d.run_batch        (lego3d/.venv-hunyuan3d)
#
# Defaults to --backend kontext, which itself defaults to this project's Leg0W0rld
# style LoRA (kontext_pipeline.DEFAULT_LORA_PATH) - so the plain form below already
# runs flux1-kontext-dev + Leg0W0rld, not flux1-dev, with no extra flags needed:
#
# Usage:
#   ./run_lego3d_pipeline.sh --image photo.jpg --out-dir workdir/
#
#   ./run_lego3d_pipeline.sh --image photo.jpg --out-dir workdir/ \
#       --stage1-args "--max-dim 1024" \
#       --stage2-args "--octree-resolution 512"
#
#   # explicit flux1-dev + ControlNet + LoRA path instead:
#   ./run_lego3d_pipeline.sh --image photo.jpg --out-dir workdir/ --backend flux \
#       --stage1-args "--lora lego_gen/model/lego_struct_v1_000001500.safetensors"
#
# --stage1-args / --stage2-args are passed through verbatim (via simple word-
# splitting - values containing spaces aren't supported; use a --concept-prompts
# JSON file for anything more elaborate than short flag values) to each stage's own
# CLI. See:
#   /home/anwar/miniconda3/envs/sam3/bin/python -m lego_gen.pipeline_3d --help
#   lego3d/.venv-hunyuan3d/bin/python -m lego3d.run_batch --help
# for the full flag lists (quality knobs, --backend flux specifics, etc).

set -euo pipefail

usage() {
    sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

IMAGE=""
OUT_DIR=""
BACKEND="kontext"
STAGE1_ARGS=""
STAGE2_ARGS=""

while [ $# -gt 0 ]; do
    case "$1" in
        --image) IMAGE="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --backend) BACKEND="$2"; shift 2 ;;
        --stage1-args) STAGE1_ARGS="$2"; shift 2 ;;
        --stage2-args) STAGE2_ARGS="$2"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

if [ -z "$IMAGE" ] || [ -z "$OUT_DIR" ]; then
    echo "error: --image and --out-dir are required" >&2
    usage
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_ABS="$(cd "$(dirname "$IMAGE")" && pwd)/$(basename "$IMAGE")"
mkdir -p "$OUT_DIR"
OUT_DIR_ABS="$(cd "$OUT_DIR" && pwd)"
MESHES_DIR="$OUT_DIR_ABS/meshes"

if [ "$BACKEND" = "kontext" ]; then
    STAGE1_PYTHON="$REPO_ROOT/lego_gen/.venv-kontext/bin/python"
else
    # Overridable via $SAM3_PYTHON - the sam3 conda env's absolute interpreter path
    # depends on where conda/miniconda was installed and under which user, which can
    # differ between machines (e.g. this dev box vs. an EC2 instance).
    STAGE1_PYTHON="${SAM3_PYTHON:-/home/anwar/miniconda3/envs/sam3/bin/python}"
fi
STAGE2_PYTHON="$REPO_ROOT/lego3d/.venv-hunyuan3d/bin/python"

for exe in "$STAGE1_PYTHON" "$STAGE2_PYTHON"; do
    if [ ! -x "$exe" ]; then
        echo "error: expected python at $exe, not found - see lego_gen/README.md / lego3d/README.md setup steps" >&2
        exit 1
    fi
done

echo "== stage 1/2: 2D LEGO-ification + object cutouts (backend=$BACKEND) =="
# shellcheck disable=SC2086
(cd "$REPO_ROOT/lego_gen" && "$STAGE1_PYTHON" -m lego_gen.pipeline_3d \
    --image "$IMAGE_ABS" --out-dir "$OUT_DIR_ABS" --backend "$BACKEND" $STAGE1_ARGS)

echo "== stage 2/2: shape + texture generation (Hunyuan3D-2.1) =="
# shellcheck disable=SC2086
(cd "$REPO_ROOT/lego3d" && "$STAGE2_PYTHON" -m lego3d.run_batch \
    --work-dir "$OUT_DIR_ABS" --out-dir "$MESHES_DIR" $STAGE2_ARGS)

echo
echo "== done =="
echo "LEGO scene image: $OUT_DIR_ABS/scene.png"
echo "Object cutouts:   $OUT_DIR_ABS/objects/"
echo "Textured meshes:  $MESHES_DIR/*.glb"
