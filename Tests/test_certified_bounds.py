"""Bounds certificates preserve point queries and first hits after edits.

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

from fluidform.geometry_object import GeometryObject
from fluidform.primitives import Sphere
from fluidform.scene_renderer import Scene


class WrappedField(GeometryObject):
    direct_sdf = True

    def __init__(self, sdf, lo, hi):
        super().__init__()
        self.SDF = sdf
        self.grid_min = tuple(lo)
        self.grid_max = tuple(hi)
        self.set_sdf_bounds(lo, hi)


def replaced_field():
    # The grid describes the old field, not the new field at the origin.
    obj = WrappedField(Sphere(center=[50., 0., 0.], radius=1.).SDF,
                       (49., -1., -1.), (51., 1., 1.))
    obj.SDF = Sphere(center=[0., 0., 0.], radius=1.).SDF
    assert obj.sdf_bounds_hint() is None
    return obj


def make_scene(objects):
    scene = Scene(objects=objects, res=(8, 8), headless=True,
                  build_volume=None, sdf_cache=False)
    scene._build_bvh()
    return scene


@ti.kernel
def queries(scene: ti.template(), out: ti.types.ndarray()):
    # A real enclosing loop permits serial ray marching inside helpers.
    for i in range(1):
        ro = ti.Vector([0., 0., -10.])
        rd = ti.Vector([0., 0., 1.])
        d, oid = scene.scene_sdf_with_id(ro, 1, 0.)
        out[0, 0], out[0, 1] = d, oid
        d, oid = scene.scene_sdf_with_id_bvh(ro, 1, 0.)
        out[1, 0], out[1, 1] = d, oid
        no_list, no_count = scene._no_ray_list()
        d, oid = scene.scene_sdf_ray_bvh(
            ro, ro, scene._ray_inv_dir(rd), 0., 1, 0.,
            -1, -1, no_list, no_count, False)
        out[2, 0], out[2, 1] = d, oid


@ti.kernel
def primary(scene: ti.template(), out: ti.types.ndarray()):
    for i in range(1):
        ro = ti.Vector([0., 0., -10.])
        rd = ti.Vector([0., 0., 1.])
        lo, hi = scene.get_scene_bounds(0, ti.Vector([0., 0., 0.]),
                                       ti.Vector([0., 0., 0.]))
        enter, exit = scene._scene_trace_interval(ro, rd, lo, hi)
        oid, depth, d_hit = scene._trace_primary_hit(
            ro, rd, lo, hi, 1, 1, 0, -1, -1, scene._sdf_cache_pref)
        out[0], out[1], out[2], out[3] = oid, depth, enter, exit


@ti.kernel
def sample(obj: ti.template(), p: ti.types.ndarray(), out: ti.types.ndarray()):
    for i in range(p.shape[0]):
        out[i] = obj.SDF(ti.Vector([p[i, 0], p[i, 1], p[i, 2]]))


def test_invalidated_certificate_never_point_or_ray_prunes_stale_grid():
    obj = replaced_field()
    scene = make_scene([obj, Sphere(center=[0., 0., 10.], radius=1.)])
    assert scene._object_leaf_aabb(obj)[2]
    out = np.empty((3, 2), np.float32)
    queries(scene, out)
    # The competing sphere is 19 units away and visited before the stale
    # box at x=50; previously it made both BVH paths omit the nearer field.
    np.testing.assert_allclose(out[:, 0], [9., 9., 9.], atol=1e-5)
    np.testing.assert_array_equal(out[:, 1], [0., 0., 0.])
    hit = np.empty(4, np.float32)
    primary(scene, hit)
    assert hit[0] == 0
    assert hit[1] == pytest.approx(9., abs=.003)


def test_unbounded_primary_hits_surface_outside_finite_root_box():
    obj = replaced_field()
    scene = make_scene([obj])
    # Even get_scene_bounds' extra 20-unit margin excludes x=0. The ray
    # must start at its origin while finite bounds stay useful for overlays.
    root = scene.temp_nodes[scene.root_idx[None]]
    assert root["min"][0] - 20. > 0.
    out = np.empty(4, np.float32)
    primary(scene, out)
    assert out[0] == 0
    assert out[1] == pytest.approx(9., abs=.003)
    np.testing.assert_allclose(out[2:], [0., 5000.], atol=1e-5)


def test_visibility_hits_surface_outside_finite_root_box():
    obj = replaced_field()
    scene = make_scene([obj])
    scene.sync_uniforms()
    u = scene.uniforms[None]
    scene.render_visibility(
        ti.Vector([0., 0., -10.]), ti.Vector([0., 0., 0.]),
        scene.oob_mode, u.has_bv, u.bv_center, u.bv_bounds, 1, 0, 1)
    assert scene.vis_id[4, 4] == 0
    assert scene.vis_depth[4, 4] == pytest.approx(9., abs=.003)


def test_bounded_primary_retains_scene_entry_optimization():
    obj = WrappedField(Sphere(center=[0., 0., 50.], radius=1.).SDF,
                       (-1., -1., 49.), (1., 1., 51.))
    scene = make_scene([obj])
    out = np.empty(4, np.float32)
    primary(scene, out)
    assert out[0] == 0
    assert out[1] == pytest.approx(59., abs=.003)
    assert out[2] == pytest.approx(39., abs=1e-5)
    assert out[3] == pytest.approx(81., abs=1e-5)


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
    assert obj.sdf_bounds_hint() is None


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
    obj = WrappedField(blended.SDF, (-2.3, -1.5, -1.5), (2.3, 1.5, 1.5))
    p = np.asarray([[0., 1.1, 0.], [0., 1.6, 0.]], np.float32)
    out = np.empty(2, np.float32)
    sample(obj, p, out)
    assert out[0] < 0.  # blend is solid beyond both spheres' y=1 boxes
    assert out[1] > 0.
    scene = make_scene([obj])
    lo, hi, unbounded = scene._object_leaf_aabb(obj)
    assert not unbounded
    assert np.all(p[0] >= lo) and np.all(p[0] <= hi)


@ti.func
def scaled_sphere_field(p):
    return ((p - ti.Vector([0., 0., 0.])).norm() - 1.) * .1


@ti.kernel
def scaled_point_queries(scene: ti.template(), out: ti.types.ndarray()):
    for i in range(1):
        p = ti.Vector([3., 0., 0.])
        d, oid = scene.scene_sdf_with_id(p, 1, 0.)
        out[0, 0], out[0, 1] = d, oid
        d, oid = scene.scene_sdf_with_id_bvh(p, 1, 0.)
        out[1, 0], out[1, 1] = d, oid


@ti.kernel
def scaled_ray_hits(scene: ti.template(), linear: ti.template(), out: ti.types.ndarray()):
    for i in range(1):
        ro = ti.Vector([3., 0., 0.])
        rd = ti.Vector([-1., 0., 0.])
        inv = scene._ray_inv_dir(rd)
        no_list, no_count = scene._no_ray_list()
        t, hit = 0., -1
        for step in range(512):
            p = ro + t * rd
            d, oid = 0., -1
            if ti.static(linear):
                d, oid = scene.scene_sdf_with_id(p, 1, 0.)
            else:
                d, oid = scene.scene_sdf_ray_bvh(
                    p, ro, inv, t, 1, 0., -1, -1,
                    no_list, no_count, False)
            if ti.abs(d) < .0001 and oid >= 0:
                hit = oid
                break
            t += ti.max(ti.abs(d), .00001)
            if t > 20.:
                break
        out[0], out[1] = hit, t


def test_zero_set_certificate_does_not_imply_point_distance_lower_bound():
    from fluidform.scene_renderer import BVH_FLAG_POINT_UNSAFE, BVH_FLAG_UNBOUNDED
    scaled = WrappedField(scaled_sphere_field, (-1., -1., -1.), (1., 1., 1.))
    # Its box distance is 2 at the query, while its positive field is .2.
    # The competing sphere has box distance=field=1 and is visited first.
    scene = make_scene([scaled, Sphere(center=[3., 2., 0.], radius=1.)])
    assert not scene._object_leaf_aabb(scaled)[2]
    root = scene.root_idx[None]
    scaled_leaf = scene._bvh_leaf_of_obj[0]
    analytic_leaf = scene._bvh_leaf_of_obj[1]
    assert scene.bvh_nodes[root].flags & BVH_FLAG_POINT_UNSAFE
    assert scene.bvh_nodes[scaled_leaf].flags & BVH_FLAG_POINT_UNSAFE
    assert not scene.bvh_nodes[analytic_leaf].flags & BVH_FLAG_POINT_UNSAFE
    assert not scene.bvh_nodes[root].flags & BVH_FLAG_UNBOUNDED
    out = np.empty((2, 2), np.float32)
    scaled_point_queries(scene, out)
    np.testing.assert_allclose(out[:, 0], [.2, .2], atol=1e-6)
    np.testing.assert_array_equal(out[:, 1], [0., 0.])
    # Ray acceleration may replace positive field values before box entry;
    # compare the physical first hit and depth, rather than those values.
    hits = []
    for linear in (True, False):
        result = np.empty(2, np.float32)
        scaled_ray_hits(scene, linear, result)
        hits.append(result)
    np.testing.assert_array_equal(np.asarray(hits)[:, 0], [0., 0.])
    np.testing.assert_allclose(np.asarray(hits)[:, 1], [2., 2.], atol=.002)


def test_point_unsafe_flag_propagates_from_certified_csg_operand():
    from fluidform.scene_renderer import BVH_FLAG_POINT_UNSAFE, BVH_FLAG_UNBOUNDED
    scaled = WrappedField(scaled_sphere_field, (-1., -1., -1.), (1., 1., 1.))
    composed = Sphere(center=[20., 0., 0.], radius=1.).union(scaled)
    scene = make_scene([composed, Sphere(center=[30., 0., 0.], radius=1.)])
    root = scene.root_idx[None]
    leaf = scene._bvh_leaf_of_obj[0]
    assert scene.bvh_nodes[leaf].flags & BVH_FLAG_POINT_UNSAFE
    assert scene.bvh_nodes[root].flags & BVH_FLAG_POINT_UNSAFE
    assert not scene.bvh_nodes[root].flags & BVH_FLAG_UNBOUNDED
