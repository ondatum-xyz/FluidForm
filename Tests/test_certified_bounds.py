"""Bounds certificates (``set_sdf_bounds``) are validated, invalidated by edits, and used for the scene box.

The ray-aware first-hit checks (the Taichi BVH half) retired with Taichi's renderer (plan step 4), and
the BVH point-query checks with the GPU BVH and the direct_sdf wrapper they used (plan step 5); the
WGSL scene's own bounds are checked in ``sdf_ir_wgsl_scene`` M1.

Run this module in its own process: Taichi fields persist until exit.
"""
import os
from pathlib import Path
import tempfile

import numpy as np
import pytest
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False,
        offline_cache_file_path=os.environ.get(
            "TI_OFFLINE_CACHE_FILE_PATH",
            str(Path(tempfile.gettempdir()) / "fluidform-certified-bounds-tests")))

from fluidform.primitives import Sphere
from fluidform.scene_renderer import Scene


def make_scene(objects):
    return Scene(objects=objects, res=(8, 8), headless=True,
                 build_volume=None, sdf_cache=False)


def test_invalidated_certificate_falls_back_to_the_shape():
    # A certificate dropped by a move must not keep the old box: the scene box
    # follows the sphere to its new place.
    obj = Sphere(center=[50., 0., 0.], radius=1.)
    obj.set_sdf_bounds((49., -1., -1.), (51., 1., 1.))
    obj.center[0] = 0.
    assert obj.sdf_bounds_hint() is None
    scene = make_scene([obj, Sphere(center=[0., 0., 10.], radius=1.)])
    lo, hi, unbounded = scene._object_leaf_aabb(obj)
    assert not unbounded
    np.testing.assert_allclose(lo, [-1., -1., -1.], atol=1e-5)
    np.testing.assert_allclose(hi, [1., 1., 1.], atol=1e-5)
    s_lo, s_hi = scene.scene_aabb
    assert s_hi[0] < 2.


def test_certificate_wins_over_the_shape_box():
    obj = Sphere(center=[0., 0., 0.], radius=1.)
    obj.set_sdf_bounds((-2., -2., -2.), (2., 2., 2.))
    lo, hi, unbounded = make_scene([obj])._object_leaf_aabb(obj)
    assert not unbounded
    np.testing.assert_allclose(lo, [-2., -2., -2.])
    np.testing.assert_allclose(hi, [2., 2., 2.])


def test_placement_orientation_and_boolean_edits_invalidate_certificate():
    obj = Sphere(center=[0., 0., 0.], radius=1.)
    obj.set_sdf_bounds((-1., -1., -1.), (1., 1., 1.))
    obj.center[0] = 3.
    assert obj.sdf_bounds_hint() is None
    obj.set_sdf_bounds((2., -1., -1.), (4., 1., 1.))
    obj.orientation[0] = .25
    assert obj.sdf_bounds_hint() is None
    obj.orientation = ti.Vector([0., 0., 0., 1.])
    obj.set_sdf_bounds((2., -1., -1.), (4., 1., 1.))
    obj.union(Sphere(center=[12., 0., 0.], radius=1.), k=2.)
    assert obj.sdf_bounds_hint(include_ir=False) is None
    # Without the certificate the IR's proven box stands in, and it holds the union.
    lo, hi = obj.sdf_bounds_hint()
    assert lo[0] <= 2. and hi[0] >= 13.   # spheres at x=3 and x=12, radius 1


@pytest.mark.parametrize("lo,hi", [
    ((0., 0., 0.), (0., 1., 1.)),
    ((0., 0.), (1., 1.)),
    ((0., 0., 0.), (float("nan"), 1., 1.)),
    ((0., 0., 0.), (float("inf"), 1., 1.)),
])
def test_malformed_certificate_is_rejected(lo, hi):
    with pytest.raises(ValueError):
        Sphere(center=[0., 0., 0.], radius=1.).set_sdf_bounds(lo, hi)


def test_certified_smooth_union_includes_blend_outside_operand_boxes():
    left = Sphere(center=[-.8, 0., 0.], radius=1.)
    right = Sphere(center=[.8, 0., 0.], radius=1.)
    blended = left.union(right, k=2.)
    # Exact sphere fields: k/4=.5 is a conservative smooth-min expansion.
    blended.set_sdf_bounds((-2.3, -1.5, -1.5), (2.3, 1.5, 1.5))
    p = np.asarray([[0., 1.1, 0.], [0., 1.6, 0.]], np.float64)
    out = blended.evaluate(p)
    assert out[0] < 0.  # blend is solid beyond both spheres' y=1 boxes
    assert out[1] > 0.
    scene = make_scene([blended])
    lo, hi, unbounded = scene._object_leaf_aabb(blended)
    assert not unbounded
    assert np.all(p[0] >= lo) and np.all(p[0] <= hi)
