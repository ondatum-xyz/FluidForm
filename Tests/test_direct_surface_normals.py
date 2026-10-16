"""Exact regression coverage for the shared Direct trace/normal state machine.

Run in an isolated CPU process:
    python -m pytest Tests/test_direct_surface_normals.py -q
"""
import ast
import sys
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.geometry_object import GeometryObject
from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene

N = 6
_ro = ti.Vector.field(3, ti.f32, shape=N)
_rd = ti.Vector.field(3, ti.f32, shape=N)
_ids = ti.Vector.field(2, ti.i32, shape=N)
_td = ti.Vector.field(4, ti.f32, shape=N)
_actual = ti.Vector.field(3, ti.f32, shape=N)
_expected = ti.Vector.field(3, ti.f32, shape=N)
_forced_d = ti.Vector.field(3, ti.f32, shape=())
_forced_id = ti.Vector.field(2, ti.i32, shape=())


@ti.kernel
def _compare_surface(scene: ti.template()):
    mn, mx = scene.get_scene_bounds(0, ti.Vector([0.0, 0.0, 0.0]),
                                   ti.Vector([0.0, 0.0, 0.0]))
    for r in range(N):
        ro, rd = _ro[r], _rd[r]
        hit, t, d_hit, normal = scene._trace_primary_surface(
            ro, rd, mn, mx, 0, scene.has_analytic_layer[None],
            scene.use_sdf_cache[None], -1, -1, True, scene._sdf_cache_pref)
        old_hit, old_t, old_d = scene._trace_primary_hit(
            ro, rd, mn, mx, 0, scene.has_analytic_layer[None],
            scene.use_sdf_cache[None], -1, -1, scene._sdf_cache_pref)
        expected = ti.Vector([0.0, 0.0, 0.0])
        if hit >= 0:
            expected = scene.get_normal_forward_diff(ro + rd * t, hit, d_hit)
        _ids[r] = ti.Vector([hit, old_hit])
        _td[r] = ti.Vector([t, old_t, d_hit, old_d])
        _actual[r] = normal
        _expected[r] = expected


@ti.kernel
def _query_forced(scene: ti.template()):
    # The sample is outside the box, the supplied ray never reaches it,
    # and its tile list is empty. All three culls must be bypassed.
    p = ti.Vector([1.0005, 0.0, 0.0])
    ro = ti.Vector([0.0, 0.0, 3.0])
    inv = scene._ray_inv_dir(ti.Vector([0.0, 0.0, -1.0]))
    no_list, no_count = scene._no_ray_list()
    d_ray, id_ray = scene.scene_sdf_ray_bvh(
        p, ro, inv, 3.0, 0, 0.0, 0, 0, no_list, no_count, False, 0)
    d_linear, id_linear = scene.scene_sdf_with_id(p, 0, 0.0, 0)
    d_exact = scene.evaluate_single_sdf(0, p, 0.0)
    _forced_d[None] = ti.Vector([d_ray, d_linear, d_exact])
    _forced_id[None] = ti.Vector([id_ray, id_linear])


def _scene(obj, **kwargs):
    scene = Scene(name="direct_surface_normals", res=(64, 64),
                  objects=[obj], headless=True, **kwargs)
    scene._build_bvh()
    return scene


def _rays(origins, directions):
    origins = np.asarray(origins, dtype=np.float32)
    directions = np.asarray(directions, dtype=np.float32)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    assert origins.shape == directions.shape == (N, 3)
    _ro.from_numpy(origins)
    _rd.from_numpy(directions)


def _assert_surface(scene, min_hits=1, analytic_normal=True):
    _compare_surface(scene)
    ids, td = _ids.to_numpy(), _td.to_numpy()
    np.testing.assert_array_equal(ids[:, 0], ids[:, 1])
    np.testing.assert_allclose(td[:, 0], td[:, 1], rtol=0, atol=1e-6)
    np.testing.assert_allclose(td[:, 2], td[:, 3], rtol=0, atol=1e-6)
    mask = ids[:, 0] >= 0
    assert int(mask.sum()) >= min_hits
    actual, expected = _actual.to_numpy(), _expected.to_numpy()
    assert np.isfinite(actual).all()
    if analytic_normal:
        np.testing.assert_allclose(actual[mask], expected[mask], rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(np.linalg.norm(actual[mask], axis=1), 1.0,
                               rtol=0, atol=2e-5)
    return mask, td, actual


def test_surface_normal_matches_existing_stencil_including_grazing_rays():
    scene = _scene(Sphere(center=[0., 0., 0.], radius=1.0))
    _rays([[0, 0, 3]] * N,
          [[0, 0, -3], [0.4, 0, -3], [0.9, 0, -3],
           [1.059, 0, -3], [0, -0.9, -3], [2, 0, -3]])
    mask, _, _ = _assert_surface(scene, min_hits=5)
    assert mask[3], "near-tangent sphere ray must exercise normal samples"
    assert not mask[5], "a miss must retain the legacy hit result"


def test_surface_normal_respects_slice_plane():
    scene = _scene(Box(center=[0., 0., 0.], bounds=[2.0, 2.0, 2.0]))
    scene.slices[0].data = ti.Vector([0.0, 0.0, 1.0, 0.0])
    scene.slices[0].state = 1
    _rays([[0, 0, 3]] * N, [[0, 0, -1]] * N)
    _, td, normals = _assert_surface(scene, min_hits=N)
    np.testing.assert_allclose(td[:, 0], 3.0, rtol=0, atol=0.001)
    np.testing.assert_allclose(normals, [[0, 0, 1]] * N, rtol=0, atol=1e-5)


def _assert_forced_reference(scene):
    # Mark the uploaded object as a reference directly: this isolates the
    # query contract without requiring unrelated gizmo/reference geometry.
    scene.obj_buffer[0].is_ref = 1
    scene.tile_count[0, 0] = 0
    _query_forced(scene)
    distances = np.asarray(_forced_d[None])
    np.testing.assert_allclose(distances[:2], distances[2], rtol=0, atol=1e-7)
    assert 0.0004 < distances[2] < 0.0006
    np.testing.assert_array_equal(np.asarray(_forced_id[None]), [0, 0])


def test_forced_reference_bypasses_box_ray_and_empty_tile_culling():
    scene = _scene(Box(center=[0., 0., 0.], bounds=[1.0, 1.0, 1.0]))
    _assert_forced_reference(scene)


def test_forced_reference_works_without_bvh():
    scene = _scene(Box(center=[0., 0., 0.], bounds=[1.0, 1.0, 1.0]))
    # This kernel first specializes after setting the Python compile gate.
    scene.num_bvh_nodes = 0
    _assert_forced_reference(scene)


@ti.data_oriented
class _SyntheticGridScene(Scene):
    @ti.func
    def sample_sdf_grid(self, p):
        # Exercise grid-only hit/id-resolution semantics without a large
        # voxel bake. A small offset makes retaining grid d_hit observable.
        return (p - ti.Vector([0.0, 0.0, 0.0002])).norm() - 1.0


def test_grid_only_hit_takes_its_normal_from_the_grid():
    scene = _SyntheticGridScene(name="direct_grid_normal", res=(64, 64),
                                objects=[Sphere(center=[0., 0., 0.], radius=1.0)], headless=True,
                                sdf_cache=True)
    scene._build_bvh()
    scene.use_sdf_cache[None] = 1
    scene.has_analytic_layer[None] = 0
    _rays([[0, 0, 3]] * N, [[0, 0, -1]] * N)
    _, td, normals = _assert_surface(scene, min_hits=N, analytic_normal=False)
    np.testing.assert_allclose(td[:, 0], 1.9998, rtol=0, atol=1e-5)
    assert np.max(np.abs(td[:, 2])) < 1e-5
    # Issue #143: the taps sample the grid that was hit, not the analytic
    # object against the grid's d_hit. The mixed stencil read the 0.0002
    # offset between the two surfaces as a slope, tilting this head-on
    # normal by more than 0.1 in x (black faces and banding in Direct).
    np.testing.assert_allclose(normals, [[0, 0, 1]] * N, rtol=0, atol=1e-3)


@ti.data_oriented
class _SlowSphere(GeometryObject):
    direct_sdf = True

    def __init__(self):
        super().__init__()
        # A deliberately loose, still conservative certificate prevents
        # ray-box entry from skipping the slow approach to the sphere.
        self.set_sdf_bounds([-3.0] * 3, [3.0] * 3)

    @ti.func
    def SDF(self, p):
        return 0.02 * (p.norm() - 1.0)


def test_last_budget_trip_has_room_for_all_three_normal_samples():
    scene = _scene(_SlowSphere())
    _rays([[0, 0, 3]] * N, [[0, 0, -1]] * N)
    _, td, _ = _assert_surface(scene, min_hits=N)
    # After exactly 128 positive steps, the existing half-pixel fallback
    # samples once more and accepts the hit. Its d remains above epsilon.
    expected_t = 2.0 - 1.995 * (0.98 ** 128)
    np.testing.assert_allclose(td[:, 0], expected_t, rtol=0, atol=2e-5)
    assert np.min(td[:, 2]) > 0.001


def test_direct_has_one_shared_sdf_call_site():
    path = Path(__file__).resolve().parents[1] / "fluidform" / "scene_renderer.py"
    tree = ast.parse(path.read_text())
    scene = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == "Scene")
    methods = {node.name: node for node in scene.body
               if isinstance(node, ast.FunctionDef)}
    helper = methods["_trace_primary_surface"]
    direct = methods["render_raytrace_motion"]
    calls = [node for node in ast.walk(helper) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute)
             and node.func.attr == "scene_sdf_ray_bvh"]
    assert len(calls) == 1
    assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                   and node.func.attr == "get_normal_forward_diff"
                   for node in ast.walk(direct))
