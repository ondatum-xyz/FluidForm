#!/usr/bin/env python3
"""
test_issue65_phase_c_cell_lists.py — Issue #65 Phase C regression tests.

Per-cell candidate lists (scene.cell_lists = True) accelerate
scene_sdf_with_id_bvh by culling per region (actual SDF proximity) rather
than per query (AABB overlap). The design is deliberately allowed to
UNDERestimate the true nearest-surface distance (costs extra march steps)
but must never OVERestimate it (that breaks the sphere-tracing invariant —
see the docstring on Scene.__init__'s cell-list setup in SceneRenderer.py).

These tests check exactly that one-sided inequality — d_cell <= d_true (up
to float tolerance) — across randomised query points and several scene
shapes (well-separated analytic primitives, overlapping loose-AABB objects
Phase C specifically targets, TPMS "always include" lattices, and CSG),
rather than exact agreement, which is not the contract.

Usage
-----
    python Tests/test_issue65_phase_c_cell_lists.py
    python -m pytest Tests/test_issue65_phase_c_cell_lists.py -v
"""
import sys
import os
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.primitives import Box, Sphere, Torus, Cylinder, Cone
from fluidform.infills import Gyroid
from fluidform.scene_renderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
WARN = "\033[33mWARN\033[0m"

_failures: list = []
_warnings: list = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _warn(name: str, detail: str = "") -> None:
    msg = f"{name}: {detail}" if detail else name
    print(f"  {WARN}  {msg}")
    _warnings.append(msg)


def _make_scene(objects: list) -> Scene:
    return Scene(
        name="test_issue65_phase_c",
        res=(64, 64),
        objects=objects,
        headless=True,
        cell_lists=True,
    )


_d_cell    = ti.field(dtype=ti.f32, shape=())
_id_cell   = ti.field(dtype=ti.i32, shape=())
_d_lin     = ti.field(dtype=ti.f32, shape=())
_id_lin    = ti.field(dtype=ti.i32, shape=())
_in_domain = ti.field(dtype=ti.i32, shape=())


@ti.kernel
def _query_kernel(scene: ti.template(), px: float, py: float, pz: float):
    p = ti.Vector([px, py, pz])
    d_c, id_c = scene.scene_sdf_with_id_bvh(p, 1, 0.0)
    d_l, id_l = scene.scene_sdf_with_id(p, 1, 0.0)
    _d_cell[None] = d_c
    _id_cell[None] = id_c
    _d_lin[None] = d_l
    _id_lin[None] = id_l
    dmin = scene.cell_domain_min[None]
    dmax = scene.cell_domain_max[None]
    inside = 1
    if (p.x < dmin.x or p.x > dmax.x or p.y < dmin.y or p.y > dmax.y
            or p.z < dmin.z or p.z > dmax.z):
        inside = 0
    _in_domain[None] = inside


def _query(scene, pt):
    _query_kernel(scene, *[float(c) for c in pt])
    return (float(_d_cell[None]), int(_id_cell[None]), float(_d_lin[None]),
            int(_id_lin[None]), bool(_in_domain[None]))


def _check_never_overestimates(scene, points, label, tol=1e-3):
    """Core Phase C acceptance criterion: for query points the cell-list
    fast path actually handles (inside the cell-grid domain), d_cell must
    never exceed d_true (linear scan, ground truth) by more than float
    tolerance.

    Points outside the domain fall straight through to the pre-existing,
    unmodified BVH traversal (see scene_sdf_with_id_bvh) — Phase C makes no
    changes there, so its own correctness contract only covers the in-domain
    case. (The BVH traversal has its own, separately tracked correctness
    issues for objects with loose AABBs — e.g. issue #66 — which this test
    deliberately does not re-litigate.)
    """
    worst = 0.0
    n_checked = 0
    n_in_domain = 0
    for pt in points:
        d_cell, _id_c, d_true, _id_l, in_domain = _query(scene, pt)
        n_checked += 1
        if not in_domain:
            continue
        n_in_domain += 1
        overshoot = d_cell - d_true
        worst = max(worst, overshoot)
    _assert(n_in_domain > 0, f"{label}: at least some sample points land inside the cell-grid domain",
            f"0 of {n_checked} points were in-domain — test doesn't exercise the fast path")
    _assert(worst <= tol, f"{label}: cell-list SDF never overestimates ground truth (in-domain points)",
            f"worst overshoot={worst:.6f} over {n_in_domain}/{n_checked} in-domain points (tol={tol})")


def _random_points(n, half_extent=6.0, seed=0):
    rng = random.Random(seed)
    return [(rng.uniform(-half_extent, half_extent),
              rng.uniform(-half_extent, half_extent),
              rng.uniform(-half_extent, half_extent)) for _ in range(n)]


def test_cell_lists_enabled_for_static_scene():
    """cell_lists=True actually turns the feature on for a plain static
    multi-primitive scene (no FluidSystem, non-degenerate AABB)."""
    print("\n[test_cell_lists_enabled_for_static_scene]")
    objects = [
        Sphere(radius=1.0, center=[-4, 0, 0]),
        Sphere(radius=1.0, center=[4, 0, 0]),
        Box(bounds=[1, 1, 1], center=[0, 4, 0]),
    ]
    scene = _make_scene(objects)
    _assert(bool(scene.use_cell_lists[None]) is True,
            "use_cell_lists is 1 after construction with cell_lists=True")


def test_never_overestimates_well_separated():
    """Baseline: well-separated analytic primitives, random query points
    spanning well inside and outside the scene AABB."""
    print("\n[test_never_overestimates_well_separated]")
    objects = [
        Sphere(radius=2.0, center=[-8, 0, 0]),
        Sphere(radius=2.0, center=[0, 8, 0]),
        Sphere(radius=2.0, center=[8, 0, 0]),
        Box(bounds=[3, 3, 3], center=[0, -8, 0]),
    ]
    scene = _make_scene(objects)
    points = _random_points(200, half_extent=12.0, seed=1) + [
        (-8, 0, 0), (0, 8, 0), (8, 0, 0), (0, -8, 0), (0, 0, 0), (20, 20, 20),
    ]
    _check_never_overestimates(scene, points, "well-separated primitives")


def test_never_overestimates_overlapping_loose_aabb():
    """Phase C's actual target: several objects whose bounding volumes
    overlap heavily relative to their real geometry (thin tori clustered
    together — same shape of problem as overlapping helices/splines cited
    in issue #65, without depending on grid-backed baking machinery)."""
    print("\n[test_never_overestimates_overlapping_loose_aabb]")
    objects = []
    rng = random.Random(42)
    for i in range(10):
        cx = rng.uniform(-2.0, 2.0)
        cy = rng.uniform(-2.0, 2.0)
        cz = rng.uniform(-2.0, 2.0)
        objects.append(Torus(center=[cx, cy, cz], tx=1.0, ty=0.15))
    scene = _make_scene(objects)
    points = _random_points(300, half_extent=4.0, seed=2)
    _check_never_overestimates(scene, points, "overlapping tori (loose-AABB analogue)")


def test_never_overestimates_with_csg():
    """CSG-composed objects are marked always-include (_cell_always_include)
    rather than trusting the smooth-blend Lipschitz constant — verify that
    still holds up under the one-sided inequality."""
    print("\n[test_never_overestimates_with_csg]")
    a = Box(bounds=[1.5, 1.5, 1.5], center=[0, 0, 0])
    b = Sphere(radius=1.0, center=[1.0, 1.0, 1.0])
    composed = a.union(b, k=0.3)
    objects = [composed, Sphere(radius=1.0, center=[5, 0, 0])]
    scene = _make_scene(objects)
    points = _random_points(200, half_extent=5.0, seed=3)
    _check_never_overestimates(scene, points, "CSG union (always-include)")


def test_never_overestimates_with_tpms():
    """TPMS lattices are always-include (genuinely space-filling) — confirm
    correctness holds, even though Phase C is not expected to speed these up
    (issue #65's own stated caveat: 'a lattice-dominated scene gains ~nothing')."""
    print("\n[test_never_overestimates_with_tpms]")
    # TPMS lattices are unbounded/space-filling on their own (no `bounds`
    # kwarg) — bound it via the canonical intersection-with-a-box pattern
    # (issue #66 calls this "the canonical lattice pattern"), which also
    # composes it into a single CSG-flagged object (always-include via the
    # csg_mode branch of _cell_always_include, same as the plain TPMS
    # type_id branch would give).
    container = Box(bounds=[1.5, 1.5, 1.5], center=[0, 0, 0])
    lattice = Gyroid(center=[0, 0, 0], period=2.0, thickness=0.3)
    bounded_lattice = container.intersection(lattice)
    objects = [
        bounded_lattice,
        Sphere(radius=1.0, center=[6, 0, 0]),
    ]
    scene = _make_scene(objects)
    points = _random_points(150, half_extent=6.0, seed=4)
    _check_never_overestimates(scene, points, "TPMS Gyroid (always-include)")


def test_disabled_for_scene_with_fluid():
    """A FluidSystem in the scene disables cell_lists automatically (no
    refit path exists for candidate membership, unlike the BVH's Phase 20
    fluid refit) — cell_lists=True should not silently misbehave."""
    print("\n[test_disabled_for_scene_with_fluid]")
    from fluidform.fluid_system import FluidSystem
    fluid = FluidSystem(max_particles=64, domain_size=(32, 32, 32), radius=0.5)
    objects = [Box(bounds=[1, 1, 1], center=[5, 0, 0]), fluid]
    scene = _make_scene(objects)
    _assert(bool(scene.use_cell_lists[None]) is False,
            "use_cell_lists stays 0 when scene contains a FluidSystem")


def test_disabled_after_removing_all_objects():
    """Regression guard: emptying a scene that had cell_lists on must reset
    the GPU flag, or a stale cell_domain/candidate table could be consulted
    against a since-cleared obj_buffer."""
    print("\n[test_disabled_after_removing_all_objects]")
    objects = [Box(bounds=[1, 1, 1], center=[0, 0, 0])]
    scene = _make_scene(objects)
    _assert(bool(scene.use_cell_lists[None]) is True, "cell_lists on for initial 1-object scene")
    scene.objects = []
    scene.replace_objects([])
    scene.sync_objects_to_gpu()
    scene._build_bvh()
    _assert(bool(scene.use_cell_lists[None]) is False,
            "use_cell_lists resets to 0 once the scene has no objects")


def test_candidate_lists_prune_far_objects():
    """Sanity check on the actual perf mechanism: a cell near one sphere
    should not carry a far, unrelated sphere as a candidate — otherwise
    Phase C provides no pruning at all and is dead weight."""
    print("\n[test_candidate_lists_prune_far_objects]")
    objects = [
        Sphere(radius=1.0, center=[-20, 0, 0]),
        Sphere(radius=1.0, center=[20, 0, 0]),
    ]
    scene = _make_scene(objects)

    D = scene.cell_lists_dim
    counts = scene.cell_count.to_numpy()
    total_cells = D * D * D
    nonzero = int((counts > 0).sum())
    mean_count = float(counts.mean())
    _assert(nonzero > 0, "at least some cells have nonzero candidate counts")
    # With two well-separated spheres, no cell should end up listing both as
    # candidates (average count should be well under the object count of 2
    # once empty exterior cells are excluded) if pruning is doing anything.
    occupied_mean = float(counts[counts > 0].mean()) if nonzero else 0.0
    _assert(occupied_mean <= 1.5,
            "occupied cells average close to 1 candidate, not both spheres",
            f"occupied_mean={occupied_mean:.3f} total_cells={total_cells}")


def main() -> int:
    print("=" * 60)
    print("test_issue65_phase_c_cell_lists.py — Phase C regression tests")
    print("=" * 60)

    test_cell_lists_enabled_for_static_scene()
    test_never_overestimates_well_separated()
    test_never_overestimates_overlapping_loose_aabb()
    test_never_overestimates_with_csg()
    test_never_overestimates_with_tpms()
    test_disabled_for_scene_with_fluid()
    test_disabled_after_removing_all_objects()
    test_candidate_lists_prune_far_objects()

    print()
    print("─" * 60)
    n_fail = len(_failures)
    n_warn = len(_warnings)
    print(f"Results: {n_fail} failures  |  {n_warn} warnings")
    if _failures:
        print("Failed:")
        for f in _failures:
            print(f"  • {f}")
    if _warnings:
        print("Warnings:")
        for w in _warnings:
            print(f"  • {w}")
    print("─" * 60)
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
