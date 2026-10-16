#!/usr/bin/env python3
"""Direct glass stops at its first surface; Ray Traced glass transmits.

Run with pytest or ``python Tests/run_tests.py issue101_glass_see_through``.
The historical filename is retained for the #101 regression suite.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, random_seed=101)

from fluidform.geometry_object import Material
from fluidform.primitives import Box
from fluidform.scene_renderer import Scene

W, H = 160, 120


def _mat(color, alpha=1.0, ior=1.45):
    return Material(color=ti.Vector(list(color)), alpha=alpha, metallic=0.0,
                    roughness=0.5 if alpha >= 0.99 else 0.0, ior=ior)


RED = Box(center=ti.Vector([-3.0, 0.0, -6.0]), bounds=ti.Vector([2.0, 2.0, 2.0]))
RED.material = _mat((0.9, 0.05, 0.05))
SLAB = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([8.0, 4.0, 0.3]))
SCENE = Scene(name="test_issue101", res=(W, H), headless=True, objects=[RED, SLAB],
              background_color=[0.2, 0.6, 0.2], use_gradient=False)
CAM, TGT = ti.Vector([-1.5, 0.0, 14.0]), ti.Vector([-1.5, 0.0, 0.0])


def _glass():
    RED.enabled = SLAB.enabled = True
    SLAB.material = _mat((0.95, 0.95, 0.95), alpha=0.2, ior=1.05)
    SCENE.sync_objects_to_gpu()


def _direct():
    SCENE.render_raster(CAM, TGT, 1)
    return SCENE.pixels_accum.to_numpy()


def _ray_traced():
    # render_raster synchronises the BVH and uniforms, then discard its sample.
    _direct()
    SCENE._rt_clear()
    for sample in range(32):
        SCENE.render_raytrace_sample(CAM, TGT, sample, 1, 8)
    SCENE._rt_tonemap()
    return SCENE.pixels_accum.to_numpy()


def _behind_box(frame):
    # The box's front face projects to (65, 60). Average the interior to
    # tolerate jitter and stochastic Fresnel decisions in Ray Traced mode.
    return frame[63:68, 58:63].mean(axis=(0, 1))


def _is_red(color):
    return color[0] > 2.0 * color[1] and color[0] > 0.3


def test_direct_glass_is_opaque():
    _glass()
    with_box = _direct()
    assert not _is_red(_behind_box(with_box)), _behind_box(with_box)
    RED.enabled = False
    SCENE.sync_objects_to_gpu()
    without_box = _direct()
    # Hidden geometry contributes no colour in Direct, including off-centre
    # rays looking through the slab. This is stronger than a colour threshold.
    np.testing.assert_allclose(with_box, without_box, rtol=0.0, atol=1e-6)
    _glass()


def test_ray_traced_glass_is_transparent():
    _glass()
    through_glass = _behind_box(_ray_traced())
    assert _is_red(through_glass), through_glass
    RED.enabled = False
    SCENE.sync_objects_to_gpu()
    without_box = _behind_box(_ray_traced())
    assert not _is_red(without_box), without_box
    _glass()


def test_single_direct_kernel_with_or_without_glass():
    _glass()
    _direct()
    primal = SCENE.render_raytrace_motion._primal
    kernels = set(primal.compiled_kernels)
    assert len(kernels) == 1, kernels
    # Both upload paths must leave the Direct kernel instance unchanged.
    SLAB.material = _mat((0.6, 0.6, 0.6))
    SCENE.sync_materials()
    _direct()
    assert set(primal.compiled_kernels) == kernels
    SLAB.enabled = False
    SCENE.sync_objects_to_gpu()
    _direct()
    assert set(primal.compiled_kernels) == kernels
    _glass()
    _direct()
    assert set(primal.compiled_kernels) == kernels
    assert not hasattr(SCENE, "_motion_glass")


def main():
    for check in (test_direct_glass_is_opaque, test_ray_traced_glass_is_transparent,
                  test_single_direct_kernel_with_or_without_glass):
        check()
        print(f"PASS {check.__name__}")
    print("All passed")


if __name__ == "__main__":
    main()
