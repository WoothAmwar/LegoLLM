"""Loads Hunyuan3D-2.1's texture-synthesis (multiview diffusion paint) pipeline and
runs it against an already-generated untextured mesh.

VRAM: ~21GB per the upstream README (Tencent-Hunyuan/Hunyuan3D-2.1) - must run with
the shape pipeline already freed (`shape_gen.free_shape_pipeline`) to fit a single
A10G's 24GB. See `run_batch.py`'s module docstring for the full sequencing
rationale.
"""

from __future__ import annotations

import gc
import logging
from typing import Union

import torch
from PIL import Image

from lego3d import env, mesh_export

env.setup_paths()

from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline  # noqa: E402

logger = logging.getLogger(__name__)


def load_paint_pipeline(max_num_view: int = 9, resolution: int = 768) -> Hunyuan3DPaintPipeline:
    """Builds the paint pipeline (downloads `hunyuan3d-paintpbr-v2-1` + DINOv2 +
    RealESRGAN-dependent weights on first call, cached afterward).

    Args:
        max_num_view: number of camera views sampled for multiview texture synthesis
            (upstream supports 6-9) - more views cover more of the mesh's surface
            directly instead of through inpainting, at roughly linear extra VRAM/time
            cost. Defaults to the upstream maximum for quality.
        resolution: per-view diffusion resolution (upstream supports 512 or 768) -
            768 resolves finer texture detail (LEGO stud highlights, brick-seam
            shading) at higher VRAM cost; drop to 512 first if this stage OOMs.
    """
    conf = Hunyuan3DPaintConfig(max_num_view, resolution)
    # Upstream's own Hunyuan3DPaintConfig defaults these to paths relative to the
    # process cwd (see textureGenPipeline.py) - override with absolute paths so this
    # works regardless of where run_batch.py is invoked from.
    conf.realesrgan_ckpt_path = str(env.REALESRGAN_CKPT_PATH)
    conf.multiview_cfg_path = str(env.MULTIVIEW_CFG_PATH)
    logger.info("paint_gen: loading Hunyuan3D paint pipeline (max_num_view=%d, resolution=%d)", max_num_view, resolution)
    return Hunyuan3DPaintPipeline(conf)


def paint_mesh(
    pipe: Hunyuan3DPaintPipeline,
    mesh_path: str,
    image: Union[str, Image.Image],
    output_mesh_path: str,
    use_remesh: bool = True,
) -> str:
    """Textures `mesh_path` (an untextured `.glb`/`.obj` from
    `shape_gen.generate_shape`) using `image` (the same object cutout used for shape
    generation) as the multiview style reference. Writes a `.obj` (+ baked PBR
    texture maps) and a `.glb` next to `output_mesh_path`.

    `output_mesh_path` must end in `.obj`. The `.glb` is produced by
    `mesh_export.obj_to_glb` (this project's own glTF-correct PBR converter), not
    upstream's Blender-based `convert_obj_to_glb` - see `mesh_export.py`'s module
    docstring for why (`bpy==4.0` was never published on PyPI for any Python
    version), and note this is called with `save_glb=False` accordingly.

    `use_remesh=True` (upstream's own default, and the only combination they
    validate) hard-decimates the mesh to 40k faces before UV-unwrapping and baking
    (`hy3dpaint.utils.simplify_mesh_utils.remesh_mesh` - target face count isn't
    exposed as a parameter upstream). That caps the *textured* output's raw
    geometric detail regardless of how high `octree_resolution` was during shape
    generation; fine stud-level detail ends up carried by the baked texture/normal
    maps instead of extra geometry - the untextured mesh from `shape_gen.py` (kept by
    default in `run_batch.py`'s `untextured/` output dir) retains the full
    resolution. `use_remesh=False` skips that decimation and feeds the full-detail
    shape-gen mesh straight into UV-wrapping/baking instead - untested upstream,
    likely much slower, and may fail outright on a very high-poly mesh.
    """
    if not output_mesh_path.endswith(".obj"):
        raise ValueError(f"output_mesh_path must end in '.obj', got {output_mesh_path!r}")

    returned_obj_path = pipe(
        mesh_path=mesh_path,
        image_path=image,
        output_mesh_path=output_mesh_path,
        use_remesh=use_remesh,
        save_glb=False,
    )
    glb_path = output_mesh_path.replace(".obj", ".glb")
    return mesh_export.obj_to_glb(returned_obj_path, glb_path)


def free_paint_pipeline(pipe: Hunyuan3DPaintPipeline) -> None:
    """Releases the paint pipeline from GPU memory."""
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
