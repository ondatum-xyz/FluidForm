#!/usr/bin/env python3
"""Glass transmits: a red box behind a glass slab is seen through it (#101).

Rendered with the WGSL path tracer (``Scene.render_image(backend="wgsl")``). The
Direct tier this suite used to pin (glass stops at its first surface) is gone
with Taichi's renderer; the glass model itself is also checked against Fresnel
and ior 1 in ``sdf_ir_wgsl_scene`` M9.

  G1  behind the glass the box's red shows; with the box removed it is the
      background (green) instead
  G2  the same slab made opaque hides the box: it is the glass that lets the
      box through, not a hole in the slab

Run with pytest or ``python Tests/run_tests.py issue101_glass_see_through``.
The historical filename is retained for the #101 regression suite.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, random_seed=101)

from fluidform.geometry_object import Material
from fluidform.primitives import Box
from fluidform.scene_renderer import Scene

W, H = 160, 120


def _wgpu():
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


def _mat(color, alpha=1.0, ior=1.45):
    return Material(color=ti.Vector(list(color)), alpha=alpha, metallic=0.0,
                    roughness=0.5 if alpha >= 0.99 else 0.0, ior=ior)


RED = Box(center=ti.Vector([-3.0, 0.0, -6.0]), bounds=ti.Vector([2.0, 2.0, 2.0]))
RED.material = _mat((0.9, 0.05, 0.05))
SLAB = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([8.0, 4.0, 0.3]))
SCENE = Scene(name="test_issue101", res=(W, H), headless=True, objects=[RED, SLAB],
              background_color=[0.2, 0.6, 0.2], use_gradient=False)
CAM = ((-1.5, 0.0, 14.0), (-1.5, 0.0, 0.0))


def _glass():
    RED.enabled = SLAB.enabled = True
    SLAB.material = _mat((0.95, 0.95, 0.95), alpha=0.2, ior=1.05)
    SCENE.sync_objects_to_gpu()


def _ray_traced(seed=0):
    return SCENE.render_image(samples=64, seed=seed, bounces=8, camera=CAM, backend="wgsl")


def _behind_box(frame):
    # The box's front face projects to the middle of the frame. Average the
    # interior to tolerate the noise and stochastic Fresnel decisions.
    return frame[56:64, 63:68].mean(axis=(0, 1))


def _is_red(color):
    return color[0] > 2.0 * color[1] and color[0] > 0.3


def test_ray_traced_glass_is_transparent():
    if not _wgpu():
        print("SKIP wgpu unavailable")
        return
    _glass()
    through_glass = _behind_box(_ray_traced())
    assert _is_red(through_glass), through_glass
    RED.enabled = False
    SCENE.sync_objects_to_gpu()
    without_box = _behind_box(_ray_traced())
    assert not _is_red(without_box), without_box
    _glass()


def test_opaque_slab_hides_the_box():
    if not _wgpu():
        print("SKIP wgpu unavailable")
        return
    _glass()
    SLAB.material = _mat((0.95, 0.95, 0.95))
    SCENE.sync_objects_to_gpu()
    behind_opaque = _behind_box(_ray_traced())
    _glass()
    assert not _is_red(behind_opaque), behind_opaque


def main():
    for check in (test_ray_traced_glass_is_transparent, test_opaque_slab_hides_the_box):
        check()
        print(f"PASS {check.__name__}")
    print("All passed")


if __name__ == "__main__":
    main()
