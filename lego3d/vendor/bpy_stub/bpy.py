"""Import-only stand-in for Blender's `bpy` module.

Hunyuan3D-2.1's `requirements.txt` pins `bpy==4.0`, a version that was never
actually published for any Python interpreter on PyPI - bpy's oldest real PyPI
release is 4.2.0, and it's cp311+ only (no cp310 build at all, ever) - see
lego3d/README.md's "bpy stub" note for how this was confirmed.

The only thing in this project's actual code path that needs real bpy is
`hy3dpaint/DifferentiableRenderer/mesh_utils.py`'s `convert_obj_to_glb` (shells out
to Blender's OBJ importer + glTF exporter for the final `.obj` -> `.glb` step,
including two Blender-specific non-standard MTL extensions, `map_Pm`/`map_Pr`, for
metallic/roughness). But `import bpy` happens unconditionally at that module's top
level, so even code that never calls `convert_obj_to_glb` fails just importing
`textureGenPipeline.py` without *some* `bpy` module present.

`lego3d.paint_gen.paint_mesh` never calls `convert_obj_to_glb` - it does its own
glTF-correct `.obj` -> `.glb` conversion instead (`lego3d.mesh_export`, which
correctly packs the metallic/roughness maps into glTF's combined
`metallicRoughnessTexture`, something a real Blender round-trip would do via its
importer understanding those non-standard MTL keys, and a naive non-Blender
converter would otherwise silently drop). So this stub only needs to make `import
bpy` succeed, not actually do anything - any real attribute access below means some
other, unexpected code path needs genuine Blender functionality.
"""


def __getattr__(name):
    raise RuntimeError(
        f"bpy.{name}: this is lego3d's import-only bpy stub (no real Blender installed, see this "
        "module's docstring) - lego3d.paint_gen.paint_mesh does not use convert_obj_to_glb, so "
        "reaching this means something unexpectedly needs real bpy functionality"
    )
