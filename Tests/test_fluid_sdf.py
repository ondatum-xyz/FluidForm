#!/usr/bin/env python3
"""
test_fluid_sdf.py — Phase 11: Fluid Metaball SDF in Render Pipeline
=====================================================================
Tests that FluidSystem objects are wired into the analytic SDF evaluation
path: the scene registers it, metaball SDF correctness, and the scene box
(Scene.scene_aabb) tracking the particles.

Section H — Fluid SDF integration
----------------------------------
H1  the scene lists the FluidSystem and sets has_analytic_layer
H2  FluidSystem.SDF returns negative at a known particle centre
H3  the scene box encompasses spawned particles
H4  the scene box follows the particles after a physics step
H5  Primary rays (WGSL trace) return the fluid object id at pixels covered by particles

Run:
    python Tests/test_fluid_sdf.py
    python -m pytest Tests/test_fluid_sdf.py -v -s
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.fluid_system import FluidSystem
from fluidform.primitives import Box
from fluidform.scene_renderer import Scene, BuildVolume

OUT_DIR = Path(__file__).parent / "test_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _make_fluid_scene(cam_pos=(0, 10, 40), cam_target=(0, 5, 0)):
    """Headless scene with one FluidSystem and a floor box."""
    bv = BuildVolume(center=[0, 15, 0], size=[40, 30, 40])
    fluid = FluidSystem(max_particles=500, domain_size=(32, 32, 32), radius=0.5)
    floor = Box(center=ti.Vector([0.0, -1.0, 0.0]),
                bounds=ti.Vector([20.0, 1.0, 20.0]))
    scene = Scene(
        name="fluid_test",
        res=(160, 120),
        build_volume=bv,
        objects=[fluid, floor],
        headless=True,
        show_controls=False,
    )
    scene.camera.cam.position(*cam_pos)
    scene.camera.cam.lookat(*cam_target)
    return scene, fluid


# ─────────────────────────────────────────────────────────────────────────────
# Section H — Fluid SDF integration tests
# ─────────────────────────────────────────────────────────────────────────────

def test_h1_registered():
    """H1 — the scene lists the FluidSystem and sets has_analytic_layer."""
    print("\nH1  the scene registers the fluid")
    scene, fluid = _make_fluid_scene()
    _assert(scene.fluid_systems == [fluid], "scene.fluid_systems == [fluid]")
    # has_analytic_layer must be set because FluidSystem is non-bakeable
    _assert(bool(scene.has_analytic_layer[None]),
            "has_analytic_layer == 1 when FluidSystem present")


def test_h2_sdf_negative_at_particle_centre():
    """H2 — FluidSystem.SDF returns negative value at a particle's centre.

    We spawn one particle at a known world position, build the spatial hash,
    then sample the SDF at that exact position.  The expected value is
    approximately -radius (smooth_union with a distant background of 2.0
    will give a slightly shallower well; the key requirement is d < 0).
    """
    print("\nH2  FluidSystem.SDF negative inside particle")
    fluid = FluidSystem(max_particles=100, domain_size=(32, 32, 32), radius=0.5)

    # Spawn one particle at (5, 5, 5)
    centre = ti.Vector([5.0, 5.0, 5.0])
    fluid.spawn_cube(1, centre, 0.0)   # size=0 → particle lands exactly at centre
    # Build spatial hash so SDF can look up neighbours
    fluid.grid.build(fluid.pos, fluid.num_particles[None])

    # Wrap the @ti.func SDF in a kernel for Python-callable evaluation
    result = ti.field(dtype=ti.f32, shape=())

    @ti.kernel
    def _sample(px: ti.f32, py: ti.f32, pz: ti.f32):
        result[None] = fluid.SDF(ti.Vector([px, py, pz]))

    _sample(5.0, 5.0, 5.0)
    d_centre = float(result[None])
    _assert(d_centre < 0.0,
            "SDF at particle centre < 0  (inside metaball)",
            f"d = {d_centre:.4f}")

    # Also check a point clearly outside (100 mm away) returns positive
    _sample(100.0, 100.0, 100.0)
    d_outside = float(result[None])
    _assert(d_outside > 0.0,
            "SDF far from particles > 0  (outside metaball)",
            f"d = {d_outside:.4f}")


def _inside(pos, box, tol=1e-3):
    lo, hi = np.asarray(box[0]), np.asarray(box[1])
    return bool(np.all(pos >= lo - tol) and np.all(pos <= hi + tol))


def test_h3_scene_box_encompasses_particles():
    """H3 — the scene box covers all spawned particles."""
    print("\nH3  the scene box encompasses the particle cloud")
    scene, fluid = _make_fluid_scene()
    fluid.spawn_cube(50, ti.Vector([3.0, 7.0, -2.0]), 2.0)
    scene._update_bounds()
    n = fluid.count
    pos = fluid.positions[:n]
    _assert(_inside(pos, scene.scene_aabb), "All particle positions inside the scene box",
            f"box {scene.scene_aabb}")
    lo, hi = scene._compute_fluid_aabb(fluid)
    ext = np.asarray(hi) - np.asarray(lo)
    _assert(_inside(pos, (lo, hi)) and (ext > 0.1).all(),
            "the fluid's own box covers them and is non-degenerate", f"ext={ext}")


def test_h4_box_follows_physics_step():
    """H4 — the scene box follows the particles after physics steps."""
    print("\nH4  the scene box after fluid physics steps")
    scene, fluid = _make_fluid_scene()
    fluid.spawn_cube(20, ti.Vector([0.0, 25.0, 0.0]), 1.0)
    scene._update_bounds()
    top0 = float(scene._compute_fluid_aabb(fluid)[1][1])
    for _ in range(30):
        fluid.update(1.0 / 30.0)
    scene._bounds_dirty = True
    scene._update_bounds()
    pos = fluid.positions[:fluid.count]
    top1 = float(scene._compute_fluid_aabb(fluid)[1][1])
    _assert(top1 < top0 - 1.0, "the fluid's box fell with the particles", f"{top0:.2f} -> {top1:.2f}")
    _assert(_inside(pos, scene.scene_aabb), "the scene box still covers them")


def test_h5_visibility_pass_hits_fluid():
    """H5 — Primary rays (WGSL trace) return the fluid object id at pixels covered by particles.

    Particles are spawned directly in front of the camera so the centre pixel
    should hit the fluid object rather than the floor box.
    """
    print("\nH5  Primary rays identify the fluid object (WGSL trace)")
    # Camera at (0, 5, 20), looking at origin — particles at (0, 5, 0)
    scene, fluid = _make_fluid_scene(cam_pos=(0, 5, 20), cam_target=(0, 5, 0))

    # Spawn a dense cluster of particles right in front of the camera
    fluid.spawn_cube(200, ti.Vector([0.0, 5.0, 0.0]), 1.5)
    fluid.grid.build(fluid.pos, fluid.num_particles[None])

    # Sphere-trace the primary rays on the WGSL renderer (the scene's live particles
    # are the fluid's FluidSet node). Hit ids are scene object indices.
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise ImportError
    except Exception:
        print("  [SKIP] wgpu unavailable")
        return
    from fluidform.ir.from_scene import wgsl_inputs
    ws = wgsl_inputs(scene)[0]
    _, vis_ids, _ = ws.trace((0.0, 5.0, 20.0), (0.0, 5.0, 0.0), res=(160, 120), t_max=80.0)
    W, H = vis_ids.shape

    fluid_obj_idx = scene.objects.index(fluid)

    # Count pixels that hit the fluid object
    fluid_hits = int(np.sum(vis_ids == fluid_obj_idx))
    total_hits = int(np.sum(vis_ids >= 0))

    _assert(fluid_hits > 0,
            f"At least one pixel hits fluid (obj_id={fluid_obj_idx})",
            f"fluid_hits={fluid_hits}, total_hits={total_hits}")

    print(f"    fluid_hits={fluid_hits}  total_hits={total_hits}  "
          f"({100.0 * fluid_hits / max(W * H, 1):.1f}% of pixels)")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Phase 11 — Fluid Metaball SDF integration tests")
    print("=" * 60)

    test_h1_registered()
    test_h2_sdf_negative_at_particle_centre()
    test_h3_scene_box_encompasses_particles()
    test_h4_box_follows_physics_step()
    test_h5_visibility_pass_hits_fluid()

    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("All Phase 11 fluid SDF tests passed.")
        sys.exit(0)
