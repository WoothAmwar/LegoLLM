"""CLI: turns a `lego_gen.pipeline_3d` output directory (`scene.png`, `objects/*.png`,
`manifest.json`) into one textured `.glb` per object, via Hunyuan3D-2.1.

Runs shape generation for every object first (~10GB VRAM), frees that pipeline, then
runs texture painting for every object (~21GB VRAM), and frees that too - never
holding both pipelines at once (~29GB combined per the upstream README, which
doesn't fit a single g5.4xlarge's 24GB A10G). This mirrors this project's existing
convention of freeing one GPU-resident model before loading the next (see
`lego_gen/segmentation.py`'s `free_processor` / `lego_gen/auto_tag.py`'s
`free_tagger`), just applied across the shape/paint boundary instead of the
tagger/segmenter boundary.

Usage:

    python -m lego3d.run_batch --work-dir workdir/ --out-dir workdir/meshes

Must be run from this project's own venv (`lego3d/.venv-hunyuan3d`, see
`README.md`) - Hunyuan3D-2.1 pins an older diffusers/transformers/accelerate than
lego_gen's `sam3` or `.venv-kontext` environments, so it cannot share either.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path
from typing import List, Optional

from PIL import Image

from lego3d import paint_gen, shape_gen

logger = logging.getLogger(__name__)


def run_batch(
    work_dir: str,
    out_dir: str,
    octree_resolution: int = 384,
    shape_steps: int = 50,
    shape_guidance_scale: float = 5.0,
    num_chunks: int = 8000,
    mc_algo: Optional[str] = None,
    seed: Optional[int] = None,
    max_num_view: int = 9,
    paint_resolution: int = 768,
    use_remesh: bool = True,
    keep_untextured: bool = True,
) -> List[Path]:
    """See module docstring for the two-stage VRAM sequencing this follows."""
    work_path = Path(work_dir)
    manifest_path = work_path / "manifest.json"
    with open(manifest_path) as f:
        manifest = json.load(f)
    if not manifest:
        raise RuntimeError(f"{manifest_path} is empty - nothing to generate 3D meshes for")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    untextured_dir = out_path / "untextured"
    untextured_dir.mkdir(parents=True, exist_ok=True)

    logger.info("run_batch: stage 1/2 - shape generation for %d object(s)", len(manifest))
    shape_pipe = shape_gen.load_shape_pipeline()
    untextured_paths = {}
    t0 = time.time()
    for entry in manifest:
        name = entry["name"]
        image_path = work_path / entry["file"]
        logger.info("run_batch: [shape] %s (%s)", name, image_path)
        image = shape_gen.prepare_image(Image.open(image_path))
        mesh = shape_gen.generate_shape(
            shape_pipe,
            image,
            num_inference_steps=shape_steps,
            guidance_scale=shape_guidance_scale,
            octree_resolution=octree_resolution,
            num_chunks=num_chunks,
            mc_algo=mc_algo,
            seed=seed,
        )
        mesh_path = untextured_dir / f"{name}.glb"
        mesh.export(str(mesh_path))
        untextured_paths[name] = mesh_path
        logger.info("run_batch: [shape] %s -> %s", name, mesh_path)
    shape_gen.free_shape_pipeline(shape_pipe)
    logger.info("run_batch: stage 1/2 done in %.1fs", time.time() - t0)

    logger.info("run_batch: stage 2/2 - texture painting for %d object(s)", len(manifest))
    paint_pipe = paint_gen.load_paint_pipeline(max_num_view=max_num_view, resolution=paint_resolution)
    textured_paths: List[Path] = []
    t0 = time.time()
    for entry in manifest:
        name = entry["name"]
        image_path = work_path / entry["file"]
        mesh_path = untextured_paths[name]
        output_obj_path = out_path / f"{name}.obj"
        logger.info("run_batch: [paint] %s (%s)", name, mesh_path)
        glb_path = paint_gen.paint_mesh(
            paint_pipe,
            mesh_path=str(mesh_path),
            image=str(image_path),
            output_mesh_path=str(output_obj_path),
            use_remesh=use_remesh,
        )
        textured_paths.append(Path(glb_path))
        logger.info("run_batch: [paint] %s -> %s", name, glb_path)
    paint_gen.free_paint_pipeline(paint_pipe)
    logger.info("run_batch: stage 2/2 done in %.1fs", time.time() - t0)

    if not keep_untextured:
        shutil.rmtree(untextured_dir, ignore_errors=True)

    logger.info("run_batch: wrote %d textured mesh(es) to %s", len(textured_paths), out_path)
    return textured_paths


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="lego_gen.pipeline_3d output directory -> textured .glb per object (Hunyuan3D-2.1)"
    )
    parser.add_argument("--work-dir", required=True, help="pipeline_3d.py output dir (manifest.json, objects/)")
    parser.add_argument(
        "--out-dir", required=True, help="where to write <name>.glb/.obj (+ textures, untextured/<name>.glb)"
    )
    parser.add_argument(
        "--octree-resolution",
        type=int,
        default=384,
        help="marching-cubes grid resolution - main lever on raw mesh detail, try 512 if VRAM allows",
    )
    parser.add_argument("--shape-steps", type=int, default=50, dest="shape_steps")
    parser.add_argument("--shape-guidance", type=float, default=5.0, dest="shape_guidance_scale")
    parser.add_argument(
        "--num-chunks", type=int, default=8000, help="lower this first (not --octree-resolution) if shape gen OOMs"
    )
    parser.add_argument("--mc-algo", default=None, choices=[None, "mc", "dmc"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-num-view", type=int, default=9, choices=[6, 7, 8, 9])
    parser.add_argument("--paint-resolution", type=int, default=768, choices=[512, 768])
    parser.add_argument(
        "--no-remesh",
        action="store_true",
        help="skip the paint pipeline's internal 40k-face decimation - untested upstream, see "
        "paint_gen.paint_mesh's docstring",
    )
    parser.add_argument(
        "--discard-untextured", action="store_true", help="don't keep the intermediate full-detail untextured meshes"
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    run_batch(
        work_dir=args.work_dir,
        out_dir=args.out_dir,
        octree_resolution=args.octree_resolution,
        shape_steps=args.shape_steps,
        shape_guidance_scale=args.shape_guidance_scale,
        num_chunks=args.num_chunks,
        mc_algo=args.mc_algo,
        seed=args.seed,
        max_num_view=args.max_num_view,
        paint_resolution=args.paint_resolution,
        use_remesh=not args.no_remesh,
        keep_untextured=not args.discard_untextured,
    )


if __name__ == "__main__":
    main()
