#!/usr/bin/env python3
"""
test_shadow_grid_fallback.py — Regression test for GitHub issue #37.

Bug: RT direct-light shadows (`calc_hard_shadow_q0`) and the public
`scene.ray_cast()` API (`_ray_cast_kernel`) sampled ONLY the SDF cache grid,
which is never baked in normal rendering (`sync_objects_to_gpu()` forces
`use_sdf_cache[None] = 0` on every sync; `_ensure_grid_clean()` only bakes
when that flag is 1). For scenes composed entirely of bakeable objects (plain
primitives — the common case), `has_analytic_layer[None]` is also 0, so
neither function ever fell back to the analytic BVH:

  d = self.sample_sdf_grid(p)          # all-zero grid -> d ~= 0 everywhere
  if self.has_analytic_layer[None]:    # 0 for all-bakeable scenes -> skipped
      ...
  if d < 0.001: ...                    # immediately true -> bogus hit/shadow

Net effect: every RT shadow ray reported "occluded at the first step"
(direct lighting silently zeroed on all-bakeable scenes), and
`scene.ray_cast()` false-hit at t ~= 0.005 on every call.

The fix mirrors the fallback pattern already used by render_visibility /
render_raytrace_sample / _trace_primary_hit:

  d = 1e10
  if use_grid == 1:
      d = self.sample_sdf_grid(p)
  if has_analytic == 1 or use_grid == 0:
      d_a, _ = self.scene_sdf_with_id_bvh(p, ...)
      d = ti.min(d, d_a)

This test builds an all-bakeable scene (Box + Sphere, no mesh/fluid/
reference/fine-period lattice) so `has_analytic_layer[None] == 0` and
`use_sdf_cache[None] == 0` — exactly the state that triggered the bug — and
checks:

  1. calc_hard_shadow_q0() (invoked via a small wrapper kernel with the same
     has_analytic/use_grid values render_raytrace_sample would pass) returns
     1.0 (unoccluded) for a ray with clear line of sight, and 0.0 (occluded)
     for a ray that passes through the Box.
  2. scene.ray_cast() aimed at the Sphere hits near its surface (not a
     t ~= 0.005 false hit at the ray origin).
  3. scene.ray_cast() aimed at empty space reports a miss.
  4. Behaviour is unchanged when the grid IS valid (use_grid == 1, baked via
     a voxel op through _require_grid): shadow test and ray_cast both still
     agree with the analytic-only results.

Usage
-----
    python Tests/test_shadow_grid_fallback.py
    python -m pytest Tests/test_shadow_grid_fallback.py -v
"""

# NOTE: deliberately no `from __future__ import annotations` here — PEP 563
# stringifies all annotations, including ti.template() on the wrapper kernel
# below, which breaks Taichi's kernel argument extraction (it inspects the
# live annotation object, not source text). See Docs/ROADMAP.md and
# Tests/test_scene_sdf.py for the same note.

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

# Headless CPU backend — fast, no display deps. First kernel call JIT-compiles
# and is slow; that's normal.
ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


# ---------------------------------------------------------------------------
# Scene under test
# ---------------------------------------------------------------------------
# Box occupies y in [3, 7], x/z in [-2, 2] — directly overhead of the origin.
# Sphere sits far off to the side so it never occludes the shadow rays below.
BOX_CENTER    = (0.0, 5.0, 0.0)
BOX_BOUNDS    = (2.0, 2.0, 2.0)
SPHERE_CENTER = (20.0, 20.0, 20.0)
SPHERE_RADIUS = 1.0


def _make_scene() -> Scene:
    box    = Box(bounds=list(BOX_BOUNDS), center=list(BOX_CENTER))
    sphere = Sphere(radius=SPHERE_RADIUS, center=list(SPHERE_CENTER))
    return Scene(
        name="test_shadow_grid_fallback",
        res=(64, 64),           # tiny — we never render pixels in this suite
        objects=[box, sphere],
        headless=True,
    )


# ---------------------------------------------------------------------------
# Wrapper kernel — lets Python test code call the @ti.func directly
# ---------------------------------------------------------------------------

_shadow_result = ti.field(dtype=ti.f32, shape=())


@ti.kernel
def _shadow_kernel(scene: ti.template(),
                    ro_x: float, ro_y: float, ro_z: float,
                    rd_x: float, rd_y: float, rd_z: float,
                    t_min: float, t_max: float, show_refs: int,
                    has_analytic: int, use_grid: int):
    ro = ti.Vector([ro_x, ro_y, ro_z])
    rd = ti.Vector([rd_x, rd_y, rd_z]).normalized()
    # calc_hard_shadow_q0's internal `for i in range(12): ... break` loop
    # must not be the outermost loop of the kernel — Taichi auto-parallelizes
    # (and disallows `break` in) a truly top-level range-for. Wrapping the
    # call in a trivial range(1) loop nests it, keeping it serial.
    for _dummy in range(1):
        _shadow_result[None] = scene.calc_hard_shadow_q0(
            ro, rd, t_min, t_max, show_refs, has_analytic, use_grid)


def _shadow(scene: Scene, ro, rd, t_min=0.02, t_max=50.0,
            has_analytic=None, use_grid=None) -> float:
    """Call calc_hard_shadow_q0 with the scene's *actual* current flag values
    (unless overridden) — i.e. exactly what render_raytrace_sample would hoist
    and pass in production."""
    ha = int(scene.has_analytic_layer[None]) if has_analytic is None else has_analytic
    ug = int(scene.use_sdf_cache[None])      if use_grid     is None else use_grid
    _shadow_kernel(scene, *[float(c) for c in ro], *[float(c) for c in rd],
                   float(t_min), float(t_max), 1, ha, ug)
    return float(_shadow_result[None])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_all_bakeable_scene_flags():
    """Sanity-check the precondition: Box+Sphere is all-bakeable, so the
    buggy code path (has_analytic == 0, use_grid == 0) is actually exercised."""
    print("\n[test_all_bakeable_scene_flags]")
    scene = _make_scene()
    ha = int(scene.has_analytic_layer[None])
    ug = int(scene.use_sdf_cache[None])
    _assert(ha == 0, "has_analytic_layer[None] == 0 for all-bakeable scene", f"got {ha}")
    _assert(ug == 0, "use_sdf_cache[None] == 0 (grid not forced on by sync)", f"got {ug}")


def test_shadow_unoccluded_returns_1():
    """A shadow ray with clear line of sight (no geometry in [t_min, t_max])
    must report fully lit (1.0). Pre-fix: sample_sdf_grid() on the unbaked
    all-zero grid returns ~0 at the very first step regardless of geometry,
    so this returned 0.0 (fully shadowed) — wrong."""
    print("\n[test_shadow_unoccluded_returns_1]")
    scene = _make_scene()
    # Ray from far outside both objects, aimed straight up into open sky.
    ro = (30.0, 0.0, 0.0)
    rd = (0.0, 1.0, 0.0)
    s = _shadow(scene, ro, rd)
    _assert(abs(s - 1.0) < 1e-4, "unoccluded ray -> shadow == 1.0", f"got {s:.4f}")


def test_shadow_occluded_by_box_returns_0():
    """A shadow ray that passes straight through the Box must report fully
    shadowed (0.0)."""
    print("\n[test_shadow_occluded_by_box_returns_0]")
    scene = _make_scene()
    # Ray from below the box, aimed straight up -> passes through
    # y in [3, 7] well within t_min=0.02..t_max=50.
    ro = (0.0, 0.0, 0.0)
    rd = (0.0, 1.0, 0.0)
    s = _shadow(scene, ro, rd)
    _assert(abs(s - 0.0) < 1e-4, "ray through Box -> shadow == 0.0", f"got {s:.4f}")


def test_shadow_matches_analytic_only_reference():
    """Cross-check: forcing has_analytic=1 (bypassing the grid entirely) on
    the same rays must agree with the production flag values above. If the
    grid-only path were still silently wrong, this comparison would diverge."""
    print("\n[test_shadow_matches_analytic_only_reference]")
    scene = _make_scene()

    ro_clear, rd_clear = (30.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    ro_occl,  rd_occl  = (0.0, 0.0, 0.0),  (0.0, 1.0, 0.0)

    s_clear_prod = _shadow(scene, ro_clear, rd_clear)                       # production flags
    s_clear_ref  = _shadow(scene, ro_clear, rd_clear, has_analytic=1, use_grid=0)  # forced analytic

    s_occl_prod = _shadow(scene, ro_occl, rd_occl)
    s_occl_ref  = _shadow(scene, ro_occl, rd_occl, has_analytic=1, use_grid=0)

    _assert(abs(s_clear_prod - s_clear_ref) < 1e-4,
            "production-flag shadow matches forced-analytic reference (clear ray)",
            f"prod={s_clear_prod:.4f} ref={s_clear_ref:.4f}")
    _assert(abs(s_occl_prod - s_occl_ref) < 1e-4,
            "production-flag shadow matches forced-analytic reference (occluded ray)",
            f"prod={s_occl_prod:.4f} ref={s_occl_ref:.4f}")


def test_shadow_unchanged_when_grid_is_valid():
    """Behaviour must be unchanged when the grid IS valid: baking it (as the
    voxel-op path does via _require_grid) and passing use_grid=1 must still
    produce the correct shadow result (grid alone, or grid min'd with
    analytic when has_analytic==1)."""
    print("\n[test_shadow_unchanged_when_grid_is_valid]")
    scene = _make_scene()
    scene._require_grid()          # forces use_sdf_cache[None] = 1 and bakes it
    _assert(int(scene.use_sdf_cache[None]) == 1, "grid forced on via _require_grid")

    ro_clear, rd_clear = (30.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    ro_occl,  rd_occl  = (0.0, 0.0, 0.0),  (0.0, 1.0, 0.0)

    # use_grid=1, has_analytic=0 (matches the scene's actual has_analytic_layer)
    s_clear = _shadow(scene, ro_clear, rd_clear)
    s_occl  = _shadow(scene, ro_occl, rd_occl)

    _assert(abs(s_clear - 1.0) < 0.05, "baked-grid unoccluded ray -> shadow ~= 1.0", f"got {s_clear:.4f}")
    _assert(abs(s_occl - 0.0) < 0.05, "baked-grid occluded ray -> shadow ~= 0.0", f"got {s_occl:.4f}")


def test_ray_cast_hits_sphere_near_surface():
    """scene.ray_cast() aimed directly at the Sphere must hit close to its
    surface, not report a t~=0.005 false hit at the ray origin (the bug:
    sample_sdf_grid() on the unbaked grid returns ~0 at the very first march
    step, so the OLD code hit_id assignment via the BVH fallback still ran —
    but the loop broke on step 0 at t~=0.005, before ever reaching the
    sphere)."""
    print("\n[test_ray_cast_hits_sphere_near_surface]")
    scene = _make_scene()
    # Shoot straight along +z from 15 units in front of the sphere.
    origin = (SPHERE_CENTER[0], SPHERE_CENTER[1], SPHERE_CENTER[2] - 15.0)
    direction = (0.0, 0.0, 1.0)   # points toward the sphere
    result = scene.ray_cast(origin, direction, max_dist=100.0)

    _assert(bool(result['hit']), "ray aimed at sphere hits something", f"result={result}")
    if result['hit']:
        expected_t = 15.0 - SPHERE_RADIUS   # distance from origin to near surface
        got_t = result['depth']
        _assert(abs(got_t - expected_t) < 0.2,
                "hit distance close to sphere's near surface (not t~=0.005 false hit)",
                f"got depth={got_t:.4f}, expected~={expected_t:.4f}")
        px, py, pz = result['point']
        dist_to_center = ((px - SPHERE_CENTER[0]) ** 2 +
                           (py - SPHERE_CENTER[1]) ** 2 +
                           (pz - SPHERE_CENTER[2]) ** 2) ** 0.5
        _assert(abs(dist_to_center - SPHERE_RADIUS) < 0.1,
                "hit point lies on the sphere's surface",
                f"got dist_to_center={dist_to_center:.4f}, expected~={SPHERE_RADIUS:.4f}")


def test_ray_cast_misses_empty_space():
    """scene.ray_cast() aimed at empty space (away from Box and Sphere) must
    report a miss, not a t~=0.005 false hit."""
    print("\n[test_ray_cast_misses_empty_space]")
    scene = _make_scene()
    origin    = (-100.0, -100.0, -100.0)
    direction = (-1.0, -1.0, -1.0)   # points further away from all geometry
    result = scene.ray_cast(origin, direction, max_dist=200.0)
    _assert(not bool(result['hit']), "ray aimed at empty space misses", f"result={result}")
    _assert(result['obj_id'] == -1, "miss reports obj_id == -1", f"got {result['obj_id']}")


def test_ray_cast_result_field_reused():
    """ray_cast() must reuse a pre-allocated field across calls instead of
    allocating a fresh ti.Vector.field on every call (perf fix)."""
    print("\n[test_ray_cast_result_field_reused]")
    scene = _make_scene()
    _assert(hasattr(scene, "_ray_cast_result"), "scene has a pre-allocated _ray_cast_result field")
    if hasattr(scene, "_ray_cast_result"):
        field_before = scene._ray_cast_result
        scene.ray_cast((0.0, -100.0, 0.0), (0.0, 1.0, 0.0), max_dist=10.0)
        scene.ray_cast((0.0, -100.0, 0.0), (0.0, 1.0, 0.0), max_dist=10.0)
        field_after = scene._ray_cast_result
        _assert(field_before is field_after,
                "same field object reused across multiple ray_cast() calls")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 60)
    print("test_shadow_grid_fallback.py — issue #37 regression suite")
    print("=" * 60)

    test_all_bakeable_scene_flags()
    test_shadow_unoccluded_returns_1()
    test_shadow_occluded_by_box_returns_0()
    test_shadow_matches_analytic_only_reference()
    test_shadow_unchanged_when_grid_is_valid()
    test_ray_cast_hits_sphere_near_surface()
    test_ray_cast_misses_empty_space()
    test_ray_cast_result_field_reused()

    print()
    print("─" * 60)
    n_fail = len(_failures)
    print(f"Results: {n_fail} failures")
    if _failures:
        print("Failed:")
        for f in _failures:
            print(f"  • {f}")
    print("─" * 60)
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
