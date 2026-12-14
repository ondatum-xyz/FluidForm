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
(That Taichi dispatch went with Taichi's renderer, and the type-id dispatch
and grid-object list with plan step 5; the per-axis colours are checked on the
WGSL renderer by `test_wgsl_refs` R2. References render through their IR now.)

This test covers:
  R1  Gizmo/RefPlane/RefLine each have an IR form, inside on their own surface
  R2  RefLine's world AABB (bounds_min/bounds_max) is the plain capsule box,
      not re-offset by a phantom `center` (RefLine has none) -- guards the
      coordinate-space trap in Scene._object_world_aabb
  R3  the scene box (scene_aabb) holds every References object
  R4  scene.ray_cast() hits a RefLine aimed down its axis, misses aimed away
  R5  a headless render produces non-background pixels

Usage
-----
    python Tests/test_issue89_references_render.py
    python -m pytest Tests/test_issue89_references_render.py -v
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fluidform.vec import as_vec

import numpy as np

from fluidform.references import RefLine, RefPlane, Gizmo
from fluidform.scene_renderer import Scene, BuildVolume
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


# ── Shared scene: one RefLine, one Gizmo, one clipped RefPlane, one plain Box
#    (as a control object to confirm existing dispatch is unaffected). Kept
#    to a single Scene() for the whole file -- issue #83's segfault ceiling
#    is real and thin, so every assertion below reuses this one instance. ───

_LINE_START = (5.0, 5.0, 5.0)
_LINE_END = (5.0, 5.0, 0.0)
_LINE_THICKNESS = 0.1

_refline = RefLine(start=as_vec(_LINE_START), end=as_vec(_LINE_END), thickness=_LINE_THICKNESS)
_gizmo = Gizmo(center=as_vec([0.0, 0.0, 0.0]), size=2.0, thickness=0.05)
_refplane = RefPlane(
    center=as_vec([0.0, -3.0, 0.0]), normal=as_vec([0.0, 1.0, 0.0]), thickness=0.05,
    clip_center=as_vec([0.0, -3.0, 0.0]), clip_size=as_vec([4.0, 4.0, 4.0]),
)
_box = Box(center=as_vec([-5.0, -5.0, -5.0]), bounds=as_vec([0.5, 0.5, 0.5]))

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


def test_r1_ir_forms():
    print("\n[R1] Gizmo/RefPlane/RefLine have IR forms, inside on their own surface")
    on = {_refline: (5.0, 5.0, 2.5), _gizmo: (1.0, 0.0, 0.0), _refplane: (0.0, -3.0, 0.0)}
    for obj, p in on.items():
        d = float(obj.evaluate(np.array([p]))[0])
        _assert(d <= 0.0, f"{obj.__class__.__name__}.evaluate <= 0 on it", f"got {d}")
    far = float(_refline.evaluate(np.array([[5.0, 5.0, 10.0]]))[0])
    _assert(abs(far - (5.0 - _LINE_THICKNESS)) < 1e-4, "RefLine distance past its end", f"got {far}")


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


def test_r3_scene_box_holds_refs():
    print("\n[R3] the scene box holds every References object")
    lo, hi = _scene.scene_aabb
    for obj in (_refline, _gizmo, _refplane, _box):
        olo, ohi = _scene._object_leaf_aabb(obj)[:2]
        ok = np.all(np.asarray(olo) >= lo - 1e-6) and np.all(np.asarray(ohi) <= hi + 1e-6)
        _assert(ok, f"{obj.__class__.__name__}'s box is inside scene_aabb", f"{olo} {ohi} vs {lo} {hi}")


def test_r4_ray_cast_hits_refline():
    print("\n[R4] ray_cast() hits the RefLine down its axis, misses when aimed away")
    from fluidform.ir import wgsl_run
    if not wgsl_run.available():
        print("  [SKIP] R4: no wgpu adapter (ray_cast traces on the WGSL renderer)")
        return
    # Line runs from (5,5,5) to (5,5,0) along -Z; aim straight down that axis.
    hit = _scene.ray_cast(origin=(5.0, 5.0, 10.0), direction=(0.0, 0.0, -1.0))
    _assert(hit["hit"], "ray_cast hits RefLine aimed down its axis", f"got {hit}")

    miss = _scene.ray_cast(origin=(5.0, 5.0, 10.0), direction=(1.0, 0.0, 0.0))
    _assert(not miss["hit"], "ray_cast misses RefLine when aimed away", f"got {miss}")


def test_r5_headless_render_nonbackground():
    print("\n[R5] headless render produces non-background pixels")
    from fluidform.ir import wgsl_run
    if not wgsl_run.available():
        print("  [SKIP] R5: no wgpu adapter (the renderer needs one)")
        return
    _scene.render()
    pixels = _scene.frame_image()            # the WGSL renderer, headless
    diff = np.abs(pixels - pixels[0, 0])
    nonbg_count = int(np.sum(np.any(diff > 0.02, axis=-1)))
    _assert(nonbg_count > 0, "at least one non-background pixel after render()", f"nonbg_count={nonbg_count}")


def main() -> int:
    test_r1_ir_forms()
    test_r2_refline_world_aabb_not_reoffset()
    test_r3_scene_box_holds_refs()
    test_r4_ray_cast_hits_refline()
    test_r5_headless_render_nonbackground()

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
