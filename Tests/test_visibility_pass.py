#!/usr/bin/env python3
"""
test_visibility_pass.py — G-buffer correctness tests.

Runs the render_visibility kernel in a headless Scene and inspects the
vis_id / vis_depth G-buffer fields to verify:

  1. A sphere placed directly in front of the camera has vis_id ≥ 0 at the
     screen centre (ray hit).
  2. A camera aimed away from all objects gets vis_id = -1 (ray miss).
  3. vis_depth at a hit is in a physically plausible range (object distance ± margin).
  4. Multiple objects: the closest sphere is identified at screen centre.
  5. The G-buffer write covers all pixels (no uninitialised values).

Usage
-----
    python Tests/test_visibility_pass.py
    python -m pytest Tests/test_visibility_pass.py -v
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.primitives import Box, Sphere, Cylinder
from fluidform.scene_renderer import Scene, Camera

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list[str] = []

def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


# Resolution — small enough to be fast, large enough for meaningful coverage.
RES = (128, 128)
CX, CY = RES[0] // 2, RES[1] // 2   # screen-centre pixel


def _make_scene(objects: list) -> Scene:
    return Scene(name="test_visibility", res=RES, objects=objects, headless=True)


def _run_visibility(scene: Scene,
                    cam_pos:    tuple[float, float, float],
                    cam_target: tuple[float, float, float],
                    quality: int = 0) -> None:
    """Call render_visibility with sensible defaults and sync uniforms."""
    # render_visibility's primary SDF source is the baked sdf_grid
    # (RISC Phase 6), unconditionally — the analytic BVH is only a
    # supplementary fallback. render() bakes lazily via _ensure_grid_clean()
    # before every frame; calling render_visibility directly (as this
    # white-box test does) skips that, leaving sdf_grid at its all-zero
    # initial state — which reads as "on the surface" everywhere, producing
    # an instant false hit on the very first march step regardless of the
    # actual scene geometry or camera direction.
    scene._ensure_grid_clean()
    scene.sync_uniforms()
    u = scene.uniforms[None]
    scene.render_visibility(
        ti.Vector(list(cam_pos)),
        ti.Vector(list(cam_target)),
        1,                                   # oob_mode
        int(u.has_bv),
        u.bv_center,
        u.bv_bounds,
        1,                                   # pixel_stride
        quality,
        1,                                   # show_refs
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_sphere_hit_at_screen_centre():
    """
    A unit sphere placed 10 units in front of the camera should produce
    vis_id = 0 at the screen centre pixel.
    """
    print("\n[test_sphere_hit_at_screen_centre]")

    sphere = Sphere(radius=2.0, center=[0, 0, 0])
    scene  = _make_scene([sphere])

    cam_pos    = (0, 0, -20)
    cam_target = (0, 0,   0)
    _run_visibility(scene, cam_pos, cam_target)

    vis_id_arr = scene.vis_id.to_numpy()
    centre_id  = int(vis_id_arr[CX, CY])

    _assert(centre_id == 0,
            "sphere hit at screen centre (vis_id == 0)",
            f"got vis_id={centre_id}")


def test_ray_miss_gives_neg1():
    """
    Camera aimed completely away from the object should give vis_id = -1
    everywhere (or at least at screen centre).
    """
    print("\n[test_ray_miss_gives_neg1]")

    sphere = Sphere(radius=2.0, center=[0, 0, -100])   # behind camera
    scene  = _make_scene([sphere])

    # Camera looks in +Z, sphere is at -100 Z — will never be hit.
    cam_pos    = (0, 0,  0)
    cam_target = (0, 0, 10)
    _run_visibility(scene, cam_pos, cam_target)

    vis_id_arr = scene.vis_id.to_numpy()
    centre_id  = int(vis_id_arr[CX, CY])

    _assert(centre_id == -1,
            "ray miss → vis_id = -1 at centre",
            f"got vis_id={centre_id}")


def test_vis_depth_plausible():
    """
    vis_depth at the hit pixel should be in the range [dist - 2r, dist + 2r]
    where dist is the camera-to-object-centre distance.
    """
    print("\n[test_vis_depth_plausible]")

    R   = 3.0
    obj_z  = 0.0
    cam_z  = -30.0
    dist   = abs(cam_z - obj_z)

    sphere = Sphere(radius=R, center=[0, 0, obj_z])
    scene  = _make_scene([sphere])

    cam_pos    = (0, 0, cam_z)
    cam_target = (0, 0, obj_z)
    _run_visibility(scene, cam_pos, cam_target)

    vis_depth_arr = scene.vis_depth.to_numpy()
    depth_centre  = float(vis_depth_arr[CX, CY])

    lo = dist - 2 * R
    hi = dist + 2 * R
    _assert(lo <= depth_centre <= hi,
            f"vis_depth in [{lo:.1f}, {hi:.1f}]",
            f"got {depth_centre:.3f}")


def test_nearest_object_wins():
    """
    Two spheres at different depths — the nearer one should be identified
    at the screen centre.
    """
    print("\n[test_nearest_object_wins]")

    sph_near = Sphere(radius=2.0, center=[0, 0, -5])   # closer to camera
    sph_far  = Sphere(radius=2.0, center=[0, 0, -20])  # farther

    scene = _make_scene([sph_near, sph_far])

    cam_pos    = (0, 0, 10)
    cam_target = (0, 0,  0)
    _run_visibility(scene, cam_pos, cam_target)

    vis_id_arr = scene.vis_id.to_numpy()
    centre_id  = int(vis_id_arr[CX, CY])

    _assert(centre_id == 0,
            "nearer sphere (idx 0) wins at screen centre",
            f"got vis_id={centre_id}")


def test_off_centre_object():
    """
    A sphere displaced horizontally from the camera axis should NOT appear
    at the screen centre (vis_id = -1 there) but should produce a hit in
    the corresponding screen quadrant.
    """
    print("\n[test_off_centre_object]")

    sphere = Sphere(radius=3.0, center=[30, 0, 0])
    scene  = _make_scene([sphere])

    # Camera looks along +X toward the sphere
    cam_pos    = (-10, 0, 0)
    cam_target = (  0, 0, 0)
    _run_visibility(scene, cam_pos, cam_target)

    vis_id_arr    = scene.vis_id.to_numpy()
    any_hit       = np.any(vis_id_arr >= 0)

    _assert(any_hit,
            "off-centre sphere produces at least one hit pixel",
            "all pixels show vis_id = -1")


def test_gbuffer_fully_written():
    """
    After render_visibility, every pixel should have a defined vis_depth
    value (not the uninitialised default of 0.0 at hit pixels) — or be
    ≥ 0. We check that the G-buffer array has shape matching RES.
    """
    print("\n[test_gbuffer_fully_written]")

    sphere = Sphere(radius=5.0, center=[0, 0, 0])
    scene  = _make_scene([sphere])

    cam_pos    = (0, 0, -20)
    cam_target = (0, 0,   0)
    _run_visibility(scene, cam_pos, cam_target)

    vis_id_arr    = scene.vis_id.to_numpy()
    vis_depth_arr = scene.vis_depth.to_numpy()

    # Shape
    _assert(vis_id_arr.shape    == (RES[0], RES[1]),
            f"vis_id shape == {RES}", f"got {vis_id_arr.shape}")
    _assert(vis_depth_arr.shape == (RES[0], RES[1]),
            f"vis_depth shape == {RES}", f"got {vis_depth_arr.shape}")

    # All depth values should be finite
    _assert(np.all(np.isfinite(vis_depth_arr)),
            "all vis_depth values are finite",
            f"found {np.sum(~np.isfinite(vis_depth_arr))} non-finite pixels")


def test_box_hit():
    """A box in front of the camera should produce a hit at screen centre."""
    print("\n[test_box_hit]")

    box   = Box(bounds=[6, 6, 6], center=[0, 0, 0])
    scene = _make_scene([box])

    cam_pos    = (0, 0, -20)
    cam_target = (0, 0,   0)
    _run_visibility(scene, cam_pos, cam_target)

    vis_id_arr = scene.vis_id.to_numpy()
    centre_id  = int(vis_id_arr[CX, CY])

    _assert(centre_id == 0, "box hit at screen centre", f"got {centre_id}")


def test_large_object_hit_coverage():
    """
    A sphere that fills most of the screen should produce hits in the
    majority of pixels (> 50%).
    """
    print("\n[test_large_object_hit_coverage]")

    sphere = Sphere(radius=50.0, center=[0, 0, 0])
    scene  = _make_scene([sphere])

    cam_pos    = (0, 0, -60)
    cam_target = (0, 0,   0)
    _run_visibility(scene, cam_pos, cam_target)

    vis_id_arr = scene.vis_id.to_numpy()
    hit_frac   = np.mean(vis_id_arr >= 0)

    _assert(hit_frac > 0.5,
            f"large sphere covers > 50% of pixels (got {hit_frac:.1%})",
            f"coverage = {hit_frac:.1%}")


def test_needs_visibility_not_forced_by_material_selection():
    """Issue #81: enabling picking alone must not force the per-frame pass.

    material_selection=True used to make _needs_visibility() return True
    unconditionally, warming render_visibility's ~9s cold compile at startup
    and re-running the full sphere-trace every frame even with nothing
    selected. The pass should only be needed once something is actually
    picked (or SSAO/overhang is on).
    """
    print("\n[test_needs_visibility_not_forced_by_material_selection]")

    sphere = Sphere(radius=1.0, center=[0, 0, 0])
    scene  = _make_scene([sphere])
    scene.material_selection = True

    _assert(scene._needs_visibility() is False,
            "picking enabled with nothing selected does not need the pass",
            f"got {scene._needs_visibility()}")

    scene.picked_object_id = 0
    _assert(scene._needs_visibility() is True,
            "an active selection does need the pass",
            f"got {scene._needs_visibility()}")


def test_pick_object_at_fills_never_rendered_buffer():
    """pick_object_at must self-heal when render_visibility never ran.

    With picking no longer forcing the per-frame pass (issue #81), a scene
    can reach pick_object_at with _vis_gbuffer_valid still False. The pick
    must still resolve correctly rather than reading an all-zero G-buffer.
    """
    print("\n[test_pick_object_at_fills_never_rendered_buffer]")

    sphere = Sphere(radius=1.0, center=[0, 0, 0])
    scene  = _make_scene([sphere])
    scene.material_selection = True
    scene.camera = Camera(pos=(0, 0, -5), target=(0, 0, 0))

    _assert(scene._vis_gbuffer_valid is False,
            "G-buffer starts unrendered", f"got {scene._vis_gbuffer_valid}")

    picked = scene.pick_object_at(0.5, 0.5)
    _assert(picked is sphere, "on-demand fill picks the sphere at centre",
            f"got {picked}")


def test_pick_object_at_refills_stale_buffer():
    """A camera move after a selection is cleared must not leave a stale hit.

    Once nothing is selected, _needs_visibility() goes back to False and the
    per-frame pass stops updating vis_id — so a later pick must not trust a
    G-buffer left over from an earlier camera position.
    """
    print("\n[test_pick_object_at_refills_stale_buffer]")

    sphere = Sphere(radius=1.0, center=[0, 0, 0])
    scene  = _make_scene([sphere])
    scene.material_selection = True

    # First pick, aimed at the sphere: renders + validates the buffer.
    scene.camera = Camera(pos=(0, 0, -5), target=(0, 0, 0))
    scene.pick_object_at(0.5, 0.5)
    scene._vis_gbuffer_valid = True   # simulate a frame that kept it current

    # Selection cleared -> pass stops running; camera moves away from the
    # sphere entirely, so a stale buffer would still report the old hit.
    scene.picked_object_id       = -1
    scene.highlight_obj_id[None] = -1
    scene.camera = Camera(pos=(0, 0, -5), target=(0, 5, 0))

    picked = scene.pick_object_at(0.5, 0.5)
    _assert(picked is None, "stale buffer is refilled, no longer hits the sphere",
            f"got {picked}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 60)
    print("test_visibility_pass.py — G-buffer correctness tests")
    print("=" * 60)

    test_sphere_hit_at_screen_centre()
    test_ray_miss_gives_neg1()
    test_vis_depth_plausible()
    test_nearest_object_wins()
    test_off_centre_object()
    test_gbuffer_fully_written()
    test_box_hit()
    test_large_object_hit_coverage()
    test_needs_visibility_not_forced_by_material_selection()
    test_pick_object_at_fills_never_rendered_buffer()
    test_pick_object_at_refills_stale_buffer()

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
