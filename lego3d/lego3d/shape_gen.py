"""Loads Hunyuan3D-2.1's shape-generation (untextured mesh) pipeline and runs it on
one object cutout at a time.

VRAM: ~10GB per the upstream README (Tencent-Hunyuan/Hunyuan3D-2.1) - comfortable on
its own, but must be freed (`free_shape_pipeline`) before `paint_gen.py`'s pipeline
(~21GB) loads, to stay under a single A10G's 24GB. See `run_batch.py`'s module
docstring for the full sequencing rationale.
"""

from __future__ import annotations

import gc
import logging
from typing import Optional

import torch
from PIL import Image

from lego3d import env

env.setup_paths()

from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline  # noqa: E402
from hy3dshape.postprocessors import DegenerateFaceRemover, FloaterRemover  # noqa: E402
from hy3dshape.rembg import BackgroundRemover  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = "tencent/Hunyuan3D-2.1"

_background_remover: Optional[BackgroundRemover] = None


def load_shape_pipeline(model_path: str = DEFAULT_MODEL_PATH) -> Hunyuan3DDiTFlowMatchingPipeline:
    """Downloads (first call only, cached in `~/.cache/huggingface`) and loads the
    shape-generation DiT + VAE. Requires HF access to the gated
    `tencent/Hunyuan3D-2.1` repo (`huggingface-cli login`, same as this project's
    FLUX.1 models)."""
    logger.info("shape_gen: loading Hunyuan3D shape pipeline from %s", model_path)
    return Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_path)


def prepare_image(image: Image.Image) -> Image.Image:
    """Ensures `image` is RGBA with a transparent background - the input contract
    `hy3dshape.preprocessors.ImageProcessorV2` expects (it recenters/pads the object
    around its alpha channel before resizing to the model's input resolution).

    Cutouts from `lego_gen.object_cutout.cutout_instances` are already RGBA with the
    background made transparent from the SAM3 mask, so this is normally a no-op. The
    fallback path (generic `rembg` background removal, same one upstream's own
    `demo.py` uses) only exists for ad-hoc RGB inputs that didn't go through this
    project's own masking - it will be lower-fidelity than the SAM3-derived alpha.
    """
    if image.mode == "RGBA":
        return image
    global _background_remover
    if _background_remover is None:
        _background_remover = BackgroundRemover()
    logger.warning("shape_gen.prepare_image: no alpha channel on input - falling back to generic rembg")
    return _background_remover(image.convert("RGB"))


def generate_shape(
    pipe: Hunyuan3DDiTFlowMatchingPipeline,
    image: Image.Image,
    num_inference_steps: int = 50,
    guidance_scale: float = 5.0,
    octree_resolution: int = 384,
    num_chunks: int = 8000,
    mc_algo: Optional[str] = None,
    seed: Optional[int] = None,
    remove_floaters: bool = True,
    remove_degenerate_faces: bool = True,
):
    """Runs shape generation on one RGBA object cutout, returning an untextured
    `trimesh.Trimesh` (call `.export(path)` on it, e.g. to `.glb`).

    Args:
        image: RGBA cutout - see `prepare_image`.
        num_inference_steps / guidance_scale: diffusion sampling quality knobs -
            upstream's own defaults (50 / 5.0) are already tuned; raising
            `num_inference_steps` further (e.g. 75-100) gives marginal gains at
            roughly proportional extra time.
        octree_resolution: marching-cubes grid resolution - the main lever on raw
            geometric fidelity (LEGO stud/brick-seam detail carried in the *mesh*
            rather than the texture). Higher costs more VRAM/time; 384 is upstream's
            own tested default - try 512 if VRAM allows.
        num_chunks: implicit-function query batch size (memory/speed tradeoff, not a
            quality knob) - lower this first, not `octree_resolution`, if this step
            OOMs.
        mc_algo: `None` (default, use the pipeline's own default extractor), `"mc"`
            (marching cubes), or `"dmc"` (differentiable marching cubes) - see
            `hy3dshape.models.autoencoders.surface_extractors.SurfaceExtractors`.
        remove_floaters / remove_degenerate_faces: cheap mesh cleanup
            (`hy3dshape.postprocessors`) that discards disconnected debris/degenerate
            triangles without reducing real geometric detail - unlike `FaceReducer`,
            deliberately not applied here: `paint_gen.paint_mesh`'s `use_remesh=True`
            path already hard-decimates to 40k faces internally before texturing, so
            reducing faces twice here would only lose detail for no benefit.
    """
    generator = torch.Generator("cuda")
    if seed is not None:
        generator = generator.manual_seed(seed)

    mesh = pipe(
        image=image,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        octree_resolution=octree_resolution,
        num_chunks=num_chunks,
        mc_algo=mc_algo,
        generator=generator,
    )[0]

    if remove_floaters:
        mesh = FloaterRemover()(mesh)
    if remove_degenerate_faces:
        mesh = DegenerateFaceRemover()(mesh)
    return mesh


def free_shape_pipeline(pipe: Hunyuan3DDiTFlowMatchingPipeline) -> None:
    """Releases the shape pipeline from GPU memory - call before
    `paint_gen.load_paint_pipeline` (see module docstring)."""
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
