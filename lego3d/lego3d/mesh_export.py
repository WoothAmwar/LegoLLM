"""Converts a Hunyuan3D-2.1 textured `.obj` (+ separate diffuse/metallic/roughness/
normal texture maps, per `hy3dpaint.DifferentiableRenderer.mesh_utils.save_obj_mesh`'s
naming convention) into a single self-contained `.glb` with a correct glTF
metallicRoughness PBR material - without a real Blender/`bpy` install.

Upstream's own `.obj` -> `.glb` step
(`DifferentiableRenderer.mesh_utils.convert_obj_to_glb`) shells out to Blender's
importer/exporter, but `bpy==4.0` (that module's pin) was never actually published
for any Python version on PyPI at all (see `lego3d/README.md`'s "bpy stub" note).
`paint_gen.py` installs a no-op `bpy` import stub (`vendor/bpy_stub/`) just so
`DifferentiableRenderer.mesh_utils` (which does `import bpy` unconditionally at
module load, even though the only thing that needs it is the one function this
module replaces) can be imported at all, and never actually calls
`convert_obj_to_glb` - this module is what produces the real `.glb` instead.

glTF's `pbrMetallicRoughness.metallicRoughnessTexture` packs roughness into the G
channel and metallicness into the B channel of one *combined* texture (R/A unused) -
not two separate textures the way the intermediate `.obj`'s `.mtl` describes them
(`map_Pm`/`map_Pr`, a Blender-specific, non-standard MTL extension that a generic
OBJ/MTL loader - trimesh's included - doesn't understand either, and would silently
drop). `_pack_metallic_roughness` below does that packing explicitly, so this ends
up more correct than a naive non-Blender `.obj`->`.glb` conversion would be, not
just a same-fidelity substitute for one.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import trimesh
from PIL import Image

logger = logging.getLogger(__name__)


def _load_gray(path: Path) -> Optional[np.ndarray]:
    if not path.exists():
        return None
    return np.array(Image.open(path).convert("L"))


def _pack_metallic_roughness(metallic_path: Path, roughness_path: Path, size_hw: Tuple[int, int]) -> Optional[Image.Image]:
    """Builds glTF's combined (R=unused/255, G=roughness, B=metallic) texture.

    Returns None if neither map exists (e.g. a non-PBR mesh) - callers should treat
    that as "no metallic/roughness texture", not an error.
    """
    metallic = _load_gray(metallic_path)
    roughness = _load_gray(roughness_path)
    if metallic is None and roughness is None:
        return None

    h, w = size_hw
    r = np.full((h, w), 255, dtype=np.uint8)
    g = roughness if roughness is not None else np.full((h, w), 255, dtype=np.uint8)
    b = metallic if metallic is not None else np.zeros((h, w), dtype=np.uint8)
    if g.shape != (h, w):
        g = np.array(Image.fromarray(g).resize((w, h)))
    if b.shape != (h, w):
        b = np.array(Image.fromarray(b).resize((w, h)))
    return Image.fromarray(np.dstack([r, g, b]), mode="RGB")


def obj_to_glb(obj_path: str, glb_path: str) -> str:
    """Loads `obj_path` (geometry/UVs only - its `.mtl`'s PBR extensions are ignored,
    see module docstring) plus the sibling `<base>.jpg` / `<base>_metallic.jpg` /
    `<base>_roughness.jpg` / `<base>_normal.jpg` textures written alongside it
    (`hy3dpaint.DifferentiableRenderer.mesh_utils.save_obj_mesh`'s naming
    convention), and exports a single `.glb` with a proper glTF PBR
    metallicRoughness material.

    Returns `glb_path`.
    """
    obj_path = Path(obj_path)
    base = obj_path.with_suffix("")

    mesh = trimesh.load(str(obj_path), process=False, force="mesh")
    uv = getattr(mesh.visual, "uv", None)
    if uv is None:
        raise ValueError(f"{obj_path} has no UV coordinates - cannot build a textured material")

    diffuse_path = Path(f"{base}.jpg")
    if not diffuse_path.exists():
        raise FileNotFoundError(f"expected diffuse texture at {diffuse_path}")
    diffuse = Image.open(diffuse_path).convert("RGB")

    metallic_roughness = _pack_metallic_roughness(
        Path(f"{base}_metallic.jpg"), Path(f"{base}_roughness.jpg"), diffuse.size[::-1]
    )
    normal_path = Path(f"{base}_normal.jpg")
    normal = Image.open(normal_path).convert("RGB") if normal_path.exists() else None

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=diffuse,
        metallicRoughnessTexture=metallic_roughness,
        normalTexture=normal,
        metallicFactor=1.0 if metallic_roughness is not None else 0.0,
        roughnessFactor=1.0 if metallic_roughness is not None else 0.5,
    )
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)

    mesh.export(str(glb_path))
    logger.info(
        "mesh_export: wrote %s (diffuse=%s, metallic_roughness=%s, normal=%s)",
        glb_path,
        diffuse_path.name,
        metallic_roughness is not None,
        normal is not None,
    )
    return str(glb_path)
