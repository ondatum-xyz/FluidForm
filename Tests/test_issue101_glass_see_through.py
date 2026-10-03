#!/usr/bin/env python3
"""
test_issue101_glass_see_through.py — Issue #101: Direct mode sees through glass
==========================================================================
The Direct tier (render_raytrace_motion, also the RT camera-motion preview)
shaded glass's transmitted light as the environment, so whatever was
behind a glass surface (the heat exchanger's lattice behind its fluid and
wall glass) was replaced by the background colour. The ray now continues,
refracted, through up to MOTION_GLASS_SEGMENTS surfaces.

1  A red box behind a clear glass slab: the pixels looking through the
   slab at the box come out red (they were the background's colour), and
   those through the slab beside the box don't
2  Scene._motion_glass follows the materials: False without glass, True
   after sync_materials() makes an object glass (the kernel's `glass`
   instance, so scenes without glass compile no loop)
3  Without glass the frame matches the old shading of an opaque scene:
   the box alone, rendered with and without the glass instance, is equal

Run:
    python Tests/run_tests.py issue101_glass_see_through
    python Tests/test_issue101_glass_see_through.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.GeometryObject import Material
from fluidform.Primitives import Box
from fluidform.SceneRenderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0
W, H = 160, 120


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def _mat(color, alpha=1.0, ior=1.45):
    return Material(color=ti.Vector(list(color)), alpha=alpha, metallic=0.0, roughness=0.5 if alpha >= 0.99 else 0.0,
                    ior=ior)


# A red box behind (further along -z than) a thin, wide, clear glass slab.
RED = Box(center=ti.Vector([-3.0, 0.0, -6.0]), bounds=ti.Vector([2.0, 2.0, 2.0]))
RED.material = _mat((0.9, 0.05, 0.05))
SLAB = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([8.0, 4.0, 0.3]))
SLAB.material = _mat((0.95, 0.95, 0.95), alpha=0.2, ior=1.05)
SCENE = Scene(name="test_issue101", res=(W, H), headless=True, objects=[RED, SLAB],
              background_color=[0.2, 0.6, 0.2], use_gradient=False)
CAM, TGT = ti.Vector([-1.5, 0.0, 14.0]), ti.Vector([-1.5, 0.0, 0.0])


def _frame(glass):
    SCENE.render_raster(CAM, TGT, 1)  # BVH, uniforms
    SCENE.render_raytrace_motion(CAM, TGT, 1, glass)
    SCENE._rt_tonemap()
    return SCENE.pixels_accum.to_numpy()


def _pixel(p):
    """Pixel (i, j) a world point projects to (as _primary_ray_dir)."""
    cam, tgt = np.array([-1.5, 0.0, 14.0]), np.array([-1.5, 0.0, 0.0])
    fwd = (tgt - cam) / np.linalg.norm(tgt - cam)
    right = np.cross(fwd, [0.0, 1.0, 0.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    v = np.array(p) - cam
    z = v @ fwd
    return int(round(v @ right / z * 1.5 * H + 0.5 * W)), int(round(v @ up / z * 1.5 * H + 0.5 * H))


def test_see_through():
    print("\n1  Through glass, the box behind it")
    _assert(SCENE._motion_glass, "the scene has glass")
    px = _frame(True)
    i, j = _pixel((-3.0, 0.0, -4.0))     # the box's face, through the slab
    k, l = _pixel((4.0, 0.0, 0.0))       # the slab, nothing behind it
    box, beside = px[i, j], px[k, l]
    _assert(box[0] > 2.0 * box[1] and box[0] > 0.3, "through the slab, the box is red", f"{box}")
    _assert(beside[1] > beside[0], "beside it, the (green) background", f"{beside}")
    old = _frame(False)
    _assert(not (old[i, j][0] > 2.0 * old[i, j][1]), "(without the glass instance it was the background tint)",
            f"{old[i, j]}")


def test_flag_follows_materials():
    print("\n2  _motion_glass follows the materials")
    SLAB.material = _mat((0.95, 0.95, 0.95))
    SCENE.sync_materials()
    _assert(not SCENE._motion_glass, "no glass: False")
    SLAB.material = _mat((0.95, 0.95, 0.95), alpha=0.2, ior=1.05)
    SCENE.sync_materials()
    _assert(SCENE._motion_glass, "made glass again: True")


def test_opaque_unchanged():
    print("\n3  No glass: both instances agree")
    SLAB.material = _mat((0.6, 0.6, 0.6))
    SCENE.sync_materials()
    a, b = _frame(False), _frame(True)
    _assert(float(np.abs(a - b).max()) < 1e-5, "same frame", f"max diff {float(np.abs(a - b).max())}")
    SLAB.material = _mat((0.95, 0.95, 0.95), alpha=0.2, ior=1.05)
    SCENE.sync_materials()


def main() -> int:
    test_see_through()
    test_flag_follows_materials()
    test_opaque_unchanged()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failed'}")
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(main())
