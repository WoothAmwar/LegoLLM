"""Resolves the vendored Hunyuan3D-2.1 checkout and puts its two sub-packages
(`hy3dshape`, `hy3dpaint`) on `sys.path`.

Mirrors the upstream repo's own `demo.py` (`sys.path.insert(0, './hy3dshape')` /
`'./hy3dpaint'`), except with absolute paths so it works regardless of the caller's
current working directory - `shape_gen.py`/`paint_gen.py` import from `hy3dshape`/
`hy3dpaint` as top-level packages (that's how upstream ships them; `hy3dpaint`'s own
internal modules import each other the same way, e.g. `from DifferentiableRenderer
...`, `from utils ...`, not `hy3dpaint.DifferentiableRenderer`), so this must run
before any of those imports.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HUNYUAN_ROOT = Path(os.environ.get("HUNYUAN3D_ROOT", "/home/anwar/legoLLM/Hunyuan3D-2.1")).resolve()

_HY3DSHAPE_DIR = HUNYUAN_ROOT / "hy3dshape"
_HY3DPAINT_DIR = HUNYUAN_ROOT / "hy3dpaint"

# hunyuan-paint-pbr.yaml and the RealESRGAN checkpoint are loaded via plain paths
# inside Hunyuan3DPaintConfig (not resolved relative to __file__ the way the custom
# multiview diffusion pipeline is - see paint_gen.py) - absolute paths here make
# loading them independent of the caller's cwd too.
MULTIVIEW_CFG_PATH = _HY3DPAINT_DIR / "cfgs" / "hunyuan-paint-pbr.yaml"
REALESRGAN_CKPT_PATH = _HY3DPAINT_DIR / "ckpt" / "RealESRGAN_x4plus.pth"

_paths_ready = False


def setup_paths() -> None:
    """Idempotently inserts `hy3dshape/` and `hy3dpaint/` onto `sys.path`."""
    global _paths_ready
    if _paths_ready:
        return
    if not HUNYUAN_ROOT.is_dir():
        raise FileNotFoundError(
            f"Hunyuan3D-2.1 checkout not found at {HUNYUAN_ROOT} - clone it there (see "
            "lego3d/README.md's setup instructions), or set the HUNYUAN3D_ROOT environment "
            "variable to point at your checkout."
        )
    for p in (str(_HY3DSHAPE_DIR), str(_HY3DPAINT_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    _paths_ready = True
