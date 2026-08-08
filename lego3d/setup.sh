#!/usr/bin/env bash
# One-time environment setup for the image-to-3D-LEGO stage (Hunyuan3D-2.1).
#
# Builds a venv at lego3d/.venv-hunyuan3d, independent of this project's other two
# environments (`sam3` conda env, `.venv-kontext`) - Hunyuan3D-2.1 pins its own torch
# (2.5.1+cu124) and older diffusers/transformers/accelerate that would conflict with
# either. See README.md for the full rationale.
#
# Usage:
#   cd /home/anwar/legoLLM/lego3d
#   bash setup.sh
#
# Assumes: Linux, an NVIDIA driver already present (`nvidia-smi` works), and either a
# system `python3.10` or a working `conda`/`miniconda` install (used to provision one
# without needing apt/sudo - see find_python310 below; this matters on boxes without
# passwordless sudo, e.g. this project's WSL2 dev machine). Does NOT require a
# system-wide CUDA toolkit/nvcc either: `custom_rasterizer`'s CUDA extension is built
# using nvcc from conda's `nvidia` channel instead (see ensure_nvcc below - `conda
# install` needs no sudo/apt, unlike a system package manager's cuda-toolkit meta-
# package). Note this specifically requires *conda*, not just a pip-installable
# stand-in: pip's `nvidia-cuda-nvcc-cu12` wheel (tried first, empirically) turned out
# to ship only `ptxas` + headers, never an actual `nvcc` compiler driver binary, on
# every version checked - conda's `nvidia::cuda-nvcc` does ship the real thing. Boxes
# that already have both python3.10 and nvcc on PATH (e.g. the AWS Deep Learning AMI)
# skip straight past both fallbacks.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HUNYUAN_ROOT="${HUNYUAN3D_ROOT:-/home/anwar/legoLLM/Hunyuan3D-2.1}"
VENV_DIR="$SCRIPT_DIR/.venv-hunyuan3d"
# Reused for two unrelated purposes when the system lacks them: (1) a source of a
# python3.10 interpreter to build $VENV_DIR from (find_python310), and (2) a host for
# the CUDA 12.4 nvcc/headers used only transiently, via PATH/CUDA_HOME, to compile
# custom_rasterizer (ensure_nvcc) - never activated as the actual project
# environment, which stays $VENV_DIR throughout.
CUDA_CONDA_ENV="hunyuan3d-py310"
# Must match the torch cu124 build's CUDA version (torch==2.5.1+cu124 below).
# cuda-cudart/-dev and cuda-cccl are pinned alongside cuda-version explicitly in one
# `conda install` call - letting the solver pick cuda-cudart's version independently
# (i.e. omitting cuda-version) was observed to silently pull a newer CUDA 13.x
# runtime/headers alongside a 12.4 nvcc, an ABI-mismatched combination.
CUDA_TOOLKIT_VERSION="12.4"
CUDA_NVCC_VERSION="12.4.131"
CUDA_CUDART_VERSION="12.4.127"

find_conda() {
    if command -v conda >/dev/null 2>&1; then
        command -v conda
        return 0
    fi
    for candidate in "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" "/opt/conda/bin/conda"; do
        if [ -x "$candidate" ]; then
            echo "$candidate"
            return 0
        fi
    done
    return 1
}

python310_has_pip_support() {
    # A python3.10 binary existing on PATH doesn't guarantee `python3.10 -m venv`
    # produces a venv with pip in it - on distros that split ensurepip into a
    # separate package (Debian/Ubuntu's python3.10-venv, sometimes RPM-based distros
    # too), `-m venv` silently succeeds but the resulting venv has no pip binary at
    # all, so this must be checked explicitly rather than assumed from `command -v`
    # alone. Deliberately distro-agnostic (no apt/yum/dnf calls) since this script
    # runs across Ubuntu, Amazon Linux, and Deep Learning AMIs interchangeably.
    "$1" -m ensurepip --version >/dev/null 2>&1
}

find_python310() {
    if command -v python3.10 >/dev/null 2>&1 && python310_has_pip_support "$(command -v python3.10)"; then
        command -v python3.10
        return 0
    fi

    if command -v python3.10 >/dev/null 2>&1; then
        echo "system python3.10 found but missing ensurepip/pip support - provisioning one via conda instead (no sudo/apt needed)" >&2
    else
        echo "no system python3.10 - provisioning one via conda (no sudo/apt needed)" >&2
    fi
    local conda_bin
    if ! conda_bin="$(find_conda)"; then
        echo "ERROR: no python3.10 on PATH and no conda found to provision one." >&2
        echo "Install python3.10 (e.g. 'sudo apt install python3.10 python3.10-venv')" >&2
        echo "or install miniconda first, then re-run this script." >&2
        exit 1
    fi
    local conda_root
    conda_root="$(dirname "$(dirname "$conda_bin")")"
    local env_python="$conda_root/envs/$CUDA_CONDA_ENV/bin/python3.10"
    if [ ! -x "$env_python" ]; then
        "$conda_bin" create -y -n "$CUDA_CONDA_ENV" python=3.10 >&2
    fi
    echo "$env_python"
}

ensure_nvcc() {
    # Exports CUDA_HOME/PATH/LD_LIBRARY_PATH so torch.utils.cpp_extension finds a
    # working nvcc + CUDA headers/runtime for custom_rasterizer's CUDAExtension
    # build. Safe to call even when a system CUDA toolkit is already present (no-op).
    if command -v nvcc >/dev/null 2>&1; then
        echo "using system nvcc: $(command -v nvcc)"
        return 0
    fi
    echo "no system nvcc - provisioning CUDA $CUDA_TOOLKIT_VERSION via conda's nvidia channel " \
         "into the '$CUDA_CONDA_ENV' conda env (no sudo/apt needed)"
    local conda_bin conda_root env_prefix
    if ! conda_bin="$(find_conda)"; then
        echo "ERROR: no system nvcc and no conda found to provision one." >&2
        echo "Install a CUDA $CUDA_TOOLKIT_VERSION toolkit (nvcc on PATH) or install miniconda first." >&2
        exit 1
    fi
    conda_root="$(dirname "$(dirname "$conda_bin")")"
    env_prefix="$conda_root/envs/$CUDA_CONDA_ENV"
    if [ ! -d "$env_prefix" ]; then
        "$conda_bin" create -y -n "$CUDA_CONDA_ENV" python=3.10
    fi
    # libcublas-dev/libcusparse-dev/libcusolver-dev/libcurand-dev/libcufft-dev are
    # intentionally unpinned: ATen's own CUDA headers (ATen/cuda/CUDAContextLight.h,
    # pulled in transitively by custom_rasterizer's rasterizer.h) #include cusparse.h
    # (and, depending on what else ends up built, potentially cublas/cusolver/
    # curand/cufft headers too) unconditionally, so all five are needed regardless of
    # whether custom_rasterizer's own .cu/.cpp source reference them directly. These
    # math libraries version independently of the core CUDA toolkit (e.g. cuSPARSE
    # 12.3.1.x, cuRAND 10.3.5.x ship as part of the CUDA 12.4 line) - the already-
    # pinned cuda-version=12.4 above constrains the solver to the correct ones for
    # each without needing to hand-pin every individual version here too.
    "$conda_bin" install -n "$CUDA_CONDA_ENV" -c nvidia -y \
        "cuda-version=$CUDA_TOOLKIT_VERSION" \
        "cuda-nvcc=$CUDA_NVCC_VERSION" \
        "cuda-cudart-dev=$CUDA_CUDART_VERSION" \
        "cuda-cudart=$CUDA_CUDART_VERSION" \
        "cuda-cccl=$CUDA_TOOLKIT_VERSION.*" \
        libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev libcufft-dev

    if [ ! -x "$env_prefix/bin/nvcc" ]; then
        echo "ERROR: expected nvcc at $env_prefix/bin/nvcc after conda install - package layout" \
             "may have changed." >&2
        exit 1
    fi

    # torch.utils.cpp_extension's library_paths() falls back from lib64/ to lib/ if
    # lib64/ doesn't exist (see its own source) - this conda env's layout only has
    # lib/, so CUDA_HOME can point directly at the env prefix with no extra staging.
    #
    # PATH: append, do NOT prepend - $VENV_DIR/bin is already on PATH (from `source
    # activate` above) so `python`/`pip` resolve to the project venv (with torch
    # etc. installed); the conda env's bin/ only needs to be reachable so `nvcc`
    # itself resolves, not take over `python`/`pip` resolution. Prepending here was
    # tried first and broke the very next step - `pip install -e .` silently ran
    # against the bare conda env's own pip (no torch installed there at all)
    # instead of the venv's, failing with "No module named 'torch'" as if
    # --no-build-isolation had never been added.
    export CUDA_HOME="$env_prefix"
    export PATH="$PATH:$env_prefix/bin"
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$env_prefix/lib"
    echo "using conda-provisioned nvcc: CUDA_HOME=$CUDA_HOME"
    nvcc --version
}

if [ ! -d "$HUNYUAN_ROOT" ]; then
    echo "== cloning Hunyuan3D-2.1 to $HUNYUAN_ROOT =="
    git clone https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git "$HUNYUAN_ROOT"
fi

if [ ! -d "$VENV_DIR" ]; then
    PY310="$(find_python310)"
    echo "== creating venv at $VENV_DIR (using $PY310) =="
    "$PY310" -m venv "$VENV_DIR"
fi
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"
pip install --upgrade pip wheel

echo "== installing torch (cu124) =="
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124

echo "== installing Hunyuan3D-2.1's own requirements =="
# Strip two things from the upstream file:
#   - Tencent-mirror --extra-index-url lines: unreachable/slow from outside China and
#     unnecessary (everything here is on PyPI proper); pip would otherwise still
#     query them as a supplementary index for every package.
#   - bpy==4.0: never actually published on PyPI for any Python version (oldest real
#     release is 4.2.0, cp311-only) - see lego3d/README.md's "bpy stub" note and
#     lego3d/lego3d/mesh_export.py's module docstring for the real fix (a no-op bpy
#     import stub + this project's own glTF-correct .obj -> .glb converter, since the
#     only thing that needed real bpy was upstream's Blender-based version of that
#     same conversion).
grep -v -- '--extra-index-url' "$HUNYUAN_ROOT/requirements.txt" \
    | grep -v -- '^bpy==' \
    > "$SCRIPT_DIR/.requirements-filtered.txt"
pip install -r "$SCRIPT_DIR/.requirements-filtered.txt"

echo "== installing bpy import stub (see mesh_export.py's module docstring) =="
pip install -e "$SCRIPT_DIR/vendor/bpy_stub"

echo "== building custom_rasterizer (CUDA extension) =="
ensure_nvcc
# --no-build-isolation: its setup.py does `import torch` directly (to call
# torch.utils.cpp_extension.CUDAExtension) but declares no build-system
# requirement on torch, so pip's default isolated build env (only setuptools/wheel)
# fails with "No module named 'torch'" - build against this venv's already-installed
# torch instead.
(cd "$HUNYUAN_ROOT/hy3dpaint/custom_rasterizer" && pip install -e . --no-build-isolation)

echo "== compiling DifferentiableRenderer's mesh painter =="
# Deliberately not `bash compile_mesh_painter.sh` as upstream ships it: that script
# hardcodes `python3-config --extension-suffix` to name the compiled .so, but a plain
# `python -m venv` doesn't provide a `python3-config` executable at all (that's a
# distutils/sysconfig companion tool tied to a full Python install, not something venv
# creates) - it silently fell through to whatever `python3-config` was first on PATH
# outside the venv (this dev box's conda *base* env, Python 3.14), producing a
# `mesh_inpaint_processor.cpython-314-*.so` while actually running Python 3.10. That
# import then fails ABI-mismatched, silently caught by MeshRender.py's bare
# try/except (prints "InPaint Function CAN NOT BE Imported!!!" but doesn't error) -
# texture painting's inpaint step (`ViewProcessor.texture_inpaint`, which needs
# `meshVerticeInpaint` from this exact module) would then be broken with no hard
# failure to catch it. Getting the extension suffix from this venv's own `python`
# instead (sysconfig, the same thing `python3-config` shells out to) guarantees it
# matches whatever Python is actually running this pipeline.
(
    cd "$HUNYUAN_ROOT/hy3dpaint/DifferentiableRenderer"
    ext_suffix="$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
    # shellcheck disable=SC2046
    c++ -O3 -Wall -shared -std=c++11 -fPIC $(python -m pybind11 --includes) \
        mesh_inpaint_processor.cpp -o "mesh_inpaint_processor${ext_suffix}"
)

echo "== patching basicsr for torchvision>=0.17 compatibility =="
# basicsr (a realesrgan/Real-ESRGAN dependency, last released in 2022) imports the
# private torchvision.transforms.functional_tensor module, which torchvision removed
# in 0.17 (this project pins torchvision==0.20.1) - rgb_to_grayscale moved to the
# public torchvision.transforms.functional module, so redirect the import there.
# Without this, paint_gen.load_paint_pipeline() fails at import time with
# "ModuleNotFoundError: No module named 'torchvision.transforms.functional_tensor'".
basicsr_degradations="$VENV_DIR/lib/python3.10/site-packages/basicsr/data/degradations.py"
if [ -f "$basicsr_degradations" ]; then
    sed -i \
        's/from torchvision\.transforms\.functional_tensor import rgb_to_grayscale/from torchvision.transforms.functional import rgb_to_grayscale/' \
        "$basicsr_degradations"
fi

echo "== patching multiview VAE decode to slice instead of batch (avoids OOM) =="
# The paint pipeline's VAE decode step (hy3dpaint/utils/multiview_utils.py) batches
# all views + PBR channels into one decode() call - on a 24GB A10G (~22GB usable)
# this OOMs partway through a batch (observed: "Tried to allocate 2.25 GiB ... 2.23
# GiB free" during vae.decode's group_norm), even with the shape pipeline already
# freed and PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True set. enable_vae_slicing()
# makes the VAE decode each item in the batch sequentially instead - mathematically
# identical output, just a lower peak memory spike.
multiview_utils="$HUNYUAN_ROOT/hy3dpaint/utils/multiview_utils.py"
if [ -f "$multiview_utils" ] && ! grep -q "enable_vae_slicing" "$multiview_utils"; then
    sed -i \
        's/self\.pipeline = pipeline\.to(self\.device)/self.pipeline = pipeline.to(self.device)\n        self.pipeline.enable_vae_slicing()/' \
        "$multiview_utils"
fi

echo "== patching multiview paint prompt for LEGO brick style =="
# Upstream hardcodes textureGenPipeline.py's text prompt to the generic "high
# quality", ignoring this project's LEGO-diorama style entirely - the multiview
# UNet's image conditioning alone tends to normalize the painted texture back
# toward realistic materials for the object's category (e.g. a real fabric couch
# instead of a plastic-brick one), even though the input image is already a
# LEGO-styled cutout. The text prompt does actually reach the UNet (see
# multiview_utils.py's prompt=prompt -> self.pipeline(..., prompt=prompt,
# guidance_scale=3.0, ...)), it's just never used for anything upstream - this is
# the cheapest available lever to push back toward LEGO style without any training.
texture_gen_pipeline="$HUNYUAN_ROOT/hy3dpaint/textureGenPipeline.py"
if [ -f "$texture_gen_pipeline" ] && grep -q 'image_caption = "high quality"' "$texture_gen_pipeline"; then
    sed -i \
        's/image_caption = "high quality"/image_caption = "LEGO brick toy, glossy plastic brick studs texture, ABS plastic material, vibrant toy colors"/' \
        "$texture_gen_pipeline"
fi

echo "== downloading RealESRGAN weights =="
mkdir -p "$HUNYUAN_ROOT/hy3dpaint/ckpt"
if [ ! -f "$HUNYUAN_ROOT/hy3dpaint/ckpt/RealESRGAN_x4plus.pth" ]; then
    wget -q --show-progress \
        https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
        -P "$HUNYUAN_ROOT/hy3dpaint/ckpt"
fi

echo "== sanity check: importing lego3d.shape_gen / lego3d.paint_gen =="
(cd "$SCRIPT_DIR" && python -c "from lego3d import shape_gen, paint_gen; print('import OK')")

echo "== sanity check: custom_rasterizer + mesh inpaint extensions actually load =="
# Narrower than the import above: hy3dpaint/DifferentiableRenderer/MeshRender.py
# wraps its mesh_inpaint_processor import in a bare try/except that only prints a
# warning on failure rather than raising (see the "compiling DifferentiableRenderer's
# mesh painter" step above for how that bit this project once already) - so
# `paint_gen` importing cleanly does NOT by itself prove this extension actually
# loaded. Check both compiled extensions directly and fail loudly if either didn't.
(cd "$HUNYUAN_ROOT/hy3dpaint/DifferentiableRenderer" && python -c "
from mesh_inpaint_processor import meshVerticeInpaint
print('mesh_inpaint_processor: OK')
")
python -c "
import torch  # custom_rasterizer_kernel links against torch's libc10.so - it must
               # already be resident in the process (i.e. imported first) or the
               # dynamic loader can't resolve it, same as every real caller here
               # (lego3d.shape_gen/paint_gen) already does.
import custom_rasterizer_kernel
print('custom_rasterizer_kernel: OK')
"

echo
echo "== done =="
echo "Shape generation (tencent/Hunyuan3D-2.1) and texture painting"
echo "(hunyuan3d-paintpbr-v2-1) both download from Hugging Face on first use -"
echo "run 'huggingface-cli login' first if you hit a 401/403."
echo
echo "Re-activate later with:"
echo "  source $VENV_DIR/bin/activate"
