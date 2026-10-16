#!/usr/bin/env python3
"""
test_issue89_references_render.py — Issue #89 regression: References
(Gizmo/RefPlane/RefLine) now actually render.

Background
----------
Every `References` subclass (`RefPlane`, `RefLine`, `Gizmo`) defines its SDF
as a class-level `@ti.func`, so `_is_grid_backed()` never picked them up:
they weren't in `_GRID_BACKED_TYPE_NAMES`, `direct_sdf` was unset, and their
`SDF` being class-level (not `'SDF' in vars(obj)`) meant the closure-wrapped
check missed them too. `sync_objects_to_gpu` left them at the array's
pre-filled `type_id = -1`, which no dispatch branch handles, so
`evaluate_primitive` fell through with `dist = 1e10` — invisible in every
render path (`Examples/Basic/example_references.py` showed an empty scene).

The fix (same shape as issue #85's PointCloud fix) is `direct_sdf = True` on
the `References` base, plus BVH bounds per subclass, plus restoring
`Gizmo.get_material`'s per-axis colours through `get_object_material`.

This test covers:
  R1  _is_grid_backed() True for Gizmo/RefPlane/RefLine; grid_objects non-empty
  R2  RefLine's world AABB (bounds_min/bounds_max) is the plain capsule box,
      not re-offset by a phantom `center` (RefLine has none) -- guards the
      coordinate-space trap in _build_bvh
  R3  after sync, obj_buffer[i].type_id == 33 for all three References objects
  R4  scene.ray_cast() hits a RefLine aimed down its axis, misses aimed away
  R5  a headless render produces non-background pixels
  R6  Gizmo reports different materials at +X vs +Y probe points (guards the
      get_object_material dispatch fix)

Usage
-----
    python Tests/test_issue89_references_render.py
    python -m pytest Tests/test_issue89_references_render.py -v
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.references import RefLine, RefPlane, Gizmo
from fluidform.scene_renderer import Scene, BuildVolume, _is_grid_backed, _collect_grid_objects
from fluidform.primitives import Box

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


# ── Module-level kernel shim (avoids Taichi's _inside_class stack-inspection
#    quirk when probing a @ti.func from Python test code -- same pattern as
#    Tests/test_scene_sdf.py's _eval_single_kernel). ─────────────────────────

_probe_color = ti.Vector.field(3, dtype=ti.f32, shape=())


@ti.kernel
def _probe_material_kernel(scene: ti.template(), obj_idx: int, px: float, py: float, pz: float):
    p = ti.Vector([px, py, pz])
    mat = scene.get_object_material(obj_idx, p)
    _probe_color[None] = mat.color


# ── Shared scene: one RefLine, one Gizmo, one clipped RefPlane, one plain Box
#    (as a control object to confirm existing dispatch is unaffected). Kept
#    to a single Scene() for the whole file -- issue #83's segfault ceiling
#    is real and thin, so every assertion below reuses this one instance. ───

_LINE_START = (5.0, 5.0, 5.0)
_LINE_END = (5.0, 5.0, 0.0)
_LINE_THICKNESS = 0.1

_refline = RefLine(start=ti.Vector(_LINE_START), end=ti.Vector(_LINE_END), thickness=_LINE_THICKNESS)
_gizmo = Gizmo(center=ti.Vector([0.0, 0.0, 0.0]), size=2.0, thickness=0.05)
_refplane = RefPlane(
    center=ti.Vector([0.0, -3.0, 0.0]), normal=ti.Vector([0.0, 1.0, 0.0]), thickness=0.05,
    clip_center=ti.Vector([0.0, -3.0, 0.0]), clip_size=ti.Vector([4.0, 4.0, 4.0]),
)
_box = Box(center=ti.Vector([-5.0, -5.0, -5.0]), bounds=ti.Vector([0.5, 0.5, 0.5]))

_bv = BuildVolume(center=(0, 0, 0), size=(30, 30, 30))
_scene = Scene(
    name="test_issue89",
    res=(96, 96),
    build_volume=_bv,
    objects=[_refline, _gizmo, _refplane, _box],
    headless=True,
    show_controls=False,
)
_scene.camera.cam.position(0.0, 0.0, 8.0)
_scene.camera.cam.lookat(0.0, 0.0, 0.0)


def test_r1_is_grid_backed_and_collected():
    print("\n[R1] _is_grid_backed() True for all three References subclasses")
    _assert(_is_grid_backed(_refline), "_is_grid_backed(RefLine) is True")
    _assert(_is_grid_backed(_gizmo), "_is_grid_backed(Gizmo) is True")
    _assert(_is_grid_backed(_refplane), "_is_grid_backed(RefPlane) is True")
    _assert(not _is_grid_backed(_box), "_is_grid_backed(Box) is False (control)")

    collected = _collect_grid_objects(_scene.objects)
    _assert(len(collected) > 0, "_collect_grid_objects(...) is non-empty", f"got {collected}")
    for obj in (_refline, _gizmo, _refplane):
        _assert(obj in collected, f"{obj.__class__.__name__} is in grid_objects")


def test_r2_refline_world_aabb_not_reoffset():
    print("\n[R2] RefLine world AABB is the plain capsule box (no phantom-center offset)")
    _assert(not hasattr(_refline, "center"), "RefLine has no `center` attribute (world-space bounds path)")
    sx, sy, sz = _LINE_START
    ex, ey, ez = _LINE_END
    t = _LINE_THICKNESS
    expected_min = (min(sx, ex) - t, min(sy, ey) - t, min(sz, ez) - t)
    expected_max = (max(sx, ex) + t, max(sy, ey) + t, max(sz, ez) + t)
    got_min = tuple(float(v) for v in _refline.bounds_min)
    got_max = tuple(float(v) for v in _refline.bounds_max)
    _assert(all(abs(a - b) < 1e-6 for a, b in zip(got_min, expected_min)),
            "bounds_min matches expected capsule box", f"got {got_min}, expected {expected_min}")
    _assert(all(abs(a - b) < 1e-6 for a, b in zip(got_max, expected_max)),
            "bounds_max matches expected capsule box", f"got {got_max}, expected {expected_max}")


def test_r3_type_id_33_after_sync():
    print("\n[R3] obj_buffer[i].type_id == 33 for all three References objects (was -1)")
    for obj in (_refline, _gizmo, _refplane):
        idx = _scene.objects.index(obj)
        tid = int(_scene.obj_buffer[idx].type_id)
        _assert(tid == 33, f"{obj.__class__.__name__}.type_id == 33", f"got {tid}")
    box_idx = _scene.objects.index(_box)
    box_tid = int(_scene.obj_buffer[box_idx].type_id)
    _assert(box_tid == 0, "control Box.type_id unaffected (still 0)", f"got {box_tid}")


def test_r4_ray_cast_hits_refline():
    print("\n[R4] ray_cast() hits the RefLine down its axis, misses when aimed away")
    # Line runs from (5,5,5) to (5,5,0) along -Z; aim straight down that axis.
    hit = _scene.ray_cast(origin=(5.0, 5.0, 10.0), direction=(0.0, 0.0, -1.0))
    _assert(hit["hit"], "ray_cast hits RefLine aimed down its axis", f"got {hit}")

    miss = _scene.ray_cast(origin=(5.0, 5.0, 10.0), direction=(1.0, 0.0, 0.0))
    _assert(not miss["hit"], "ray_cast misses RefLine when aimed away", f"got {miss}")


def test_r5_headless_render_nonbackground():
    print("\n[R5] headless render produces non-background pixels")
    _scene.render()
    pixels = _scene.pixels_accum.to_numpy()
    bg = np.array(_scene.background_color if _scene.background_color is not None else [0.0, 0.0, 0.0])
    diff = np.abs(pixels - bg.reshape(1, 1, 3))
    nonbg_count = int(np.sum(np.any(diff > 0.02, axis=-1)))
    _assert(nonbg_count > 0, "at least one non-background pixel after render()", f"nonbg_count={nonbg_count}")


def test_r6_gizmo_material_varies_by_axis():
    print("\n[R6] Gizmo reports different materials at +X vs +Y probes")
    gizmo_idx = _scene.objects.index(_gizmo)
    # Probe points that lie on the X arm and the Y arm respectively (Gizmo is
    # centered at origin, size=2.0) -- well inside each arm, away from the
    # shared origin sphere (radius 2*thickness=0.1).
    _probe_material_kernel(_scene, gizmo_idx, 1.0, 0.0, 0.0)
    color_x = _probe_color[None].to_numpy().copy()
    _probe_material_kernel(_scene, gizmo_idx, 0.0, 1.0, 0.0)
    color_y = _probe_color[None].to_numpy().copy()

    _assert(np.any(np.abs(color_x - color_y) > 0.05),
            "material color differs between +X and +Y probes",
            f"color_x={color_x}, color_y={color_y}")
    # Sanity: +X probe should read close to Gizmo's mat_x (red-dominant).
    _assert(color_x[0] > color_x[1] and color_x[0] > color_x[2],
            "+X probe material is red-dominant (mat_x)", f"color_x={color_x}")
    _assert(color_y[1] > color_y[0] and color_y[1] > color_y[2],
            "+Y probe material is green-dominant (mat_y)", f"color_y={color_y}")


def main() -> int:
    test_r1_is_grid_backed_and_collected()
    test_r2_refline_world_aabb_not_reoffset()
    test_r3_type_id_33_after_sync()
    test_r4_ray_cast_hits_refline()
    test_r5_headless_render_nonbackground()
    test_r6_gizmo_material_varies_by_axis()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    else:
        print("All tests passed.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
