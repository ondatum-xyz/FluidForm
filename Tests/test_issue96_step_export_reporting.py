#!/usr/bin/env python3
"""
test_issue96_step_export_reporting.py — Issue #96 regression: the analytic
STEP writer reports what it skips and writes what it keeps in the right place.

Background
----------
`write_scene_step` returned True on a partial write and never said what it
dropped. Investigating that turned up three more silent losses on objects it
*did* write:

- Supported primitives modified in place (union/subtraction/intersection,
  apply_twist, surface_roughen, ...) keep their class, so a Box with a hole
  was written as a plain Box — and `Scene.export_step()` picked the analytic
  path for it because the class name looked supported.
- `orientation` was ignored: rotated Box/Cylinder exported axis-aligned.
- Cylinders were extruded along z, but FluidForm's Cylinder runs along local
  y, so even an unrotated cylinder exported on its side.

Checks
------
1. Partial write prints a SKIPPED line naming each dropped object and why.
2. strict=True raises ValueError and writes no file.
3. A CSG-modified / deformed Box is skipped (reason: modified), not written
   as a bare Box; Scene.export_step's auto-detect rejects it too.
4. Disabled objects are left out without being reported as skipped.
5. Every STEP vertex of a rotated Box, and of rotated and unrotated
   Cylinders, lies on the primitive's surface in its local frame (computed
   with GeometryObject's rotate_vector/quat_inv convention).
6. Scene.export_step warns when grid-level edits (shell/offset/...) are
   pending: neither export path reads sdf_grid, so they'd be lost silently.

Usage
-----
    python Tests/test_issue96_step_export_reporting.py
"""

import contextlib
import io
import math
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fluidform.vec import as_vec
from fluidform.primitives import Box, Sphere, Cylinder, Torus, HexPrism, Octahedron
from fluidform.step_writer import write_scene_step, step_unsupported_reason
import logging


# FluidForm reports through logging; route it to whatever sys.stdout is at
# emit time so the redirect_stdout captures below see it.
class _StdoutHandler(logging.StreamHandler):
    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, _):
        pass


logging.getLogger("fluidform").addHandler(_StdoutHandler())
logging.getLogger("fluidform").setLevel(logging.INFO)

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def V(*a):
    return as_vec([float(x) for x in a])


def _quat_axis_angle(axis, deg):
    a = np.asarray(axis, dtype=float)
    a /= np.linalg.norm(a)
    s = math.sin(math.radians(deg) / 2.0)
    return V(a[0] * s, a[1] * s, a[2] * s, math.cos(math.radians(deg) / 2.0))


def _write(objs, **kw):
    """Run write_scene_step in a temp dir → (ok, stdout, step text or None)."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "out.step")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = write_scene_step(objs, path, **kw)
        text = open(path, encoding="ascii").read() if os.path.exists(path) else None
    return ok, buf.getvalue(), text


_PT = re.compile(r"CARTESIAN_POINT\('',\(([^)]*)\)\)")


def _points(step_text: str) -> np.ndarray:
    return np.array([[float(v) for v in m.split(",")] for m in _PT.findall(step_text)])


def _to_local(p, center, q):
    # GeometryObject.to_local: rotate_vector(p - center, quat_inv(q))
    v = np.asarray(p, dtype=float) - np.array([center[i] for i in range(3)], dtype=float)
    qx, qy, qz, qw = -float(q[0]), -float(q[1]), -float(q[2]), float(q[3])
    u = np.array([qx, qy, qz])
    uv = np.cross(u, v)
    uuv = np.cross(u, uv)
    return v + 2.0 * (qw * uv + uuv)


def test_partial_write_reports_skips():
    print("\n1  Partial write names what it skipped")
    objs = [Sphere(center=V(0, 0, 0), radius=5.0),
            Octahedron(center=V(20, 0, 0), size=4.0),
            HexPrism(center=V(40, 0, 0), radius=5.0, height=10.0)]
    ok, out, text = _write(objs)
    _assert(ok and text is not None, "returns True and writes the supported Sphere")
    _assert("SKIPPED 2 object(s)" in out and "Octahedron (unsupported type)" in out
            and "HexPrism (unsupported type)" in out,
            "SKIPPED line names Octahedron and HexPrism with a reason", repr(out))

    ok, out, text = _write([Octahedron(center=V(0, 0, 0), size=4.0)])
    _assert(not ok and text is None, "nothing writable → False, no file")
    _assert("SKIPPED 1 object(s): Octahedron" in out,
            "nothing-writable case still names the skip", repr(out))


def test_strict_raises():
    print("\n2  strict=True refuses a partial write")
    objs = [Sphere(center=V(0, 0, 0), radius=5.0),
            Octahedron(center=V(20, 0, 0), size=4.0)]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "out.step")
        raised = None
        try:
            write_scene_step(objs, path, strict=True)
        except ValueError as exc:
            raised = str(exc)
        _assert(raised is not None and "Octahedron" in raised,
                "raises ValueError naming the Octahedron", repr(raised))
        _assert(not os.path.exists(path), "no file written")
    ok, out, _ = _write([Sphere(center=V(0, 0, 0), radius=5.0)], strict=True)
    _assert(ok and "SKIPPED" not in out, "strict=True passes a fully writable scene")


def test_modified_primitives_skipped():
    print("\n3  CSG-modified / deformed primitives are not written as bare primitives")
    cut = Box(center=V(0, 0, 0), bounds=V(5, 5, 5)).subtraction(
        Sphere(center=V(0, 0, 0), radius=6.0))
    twisted = Box(center=V(0, 0, 0), bounds=V(5, 5, 5)).apply_twist(0.3)
    plain = Box(center=V(0, 0, 0), bounds=V(5, 5, 5))
    _assert(step_unsupported_reason(plain) is None, "plain Box is writable")
    _assert(step_unsupported_reason(cut) == "modified by CSG/deformation",
            "Box.subtraction(Sphere) is flagged", repr(step_unsupported_reason(cut)))
    _assert(step_unsupported_reason(twisted) == "modified by CSG/deformation",
            "Box.apply_twist is flagged", repr(step_unsupported_reason(twisted)))
    ok, out, text = _write([cut])
    _assert(not ok and text is None, "a lone CSG Box writes nothing (was a plain box)")
    _assert("Box (modified by CSG/deformation)" in out, "and says why", repr(out))

    # Scene.export_step's auto-detect must route this scene off the analytic
    # path. Check its decision without building a Scene (no GPU compile).
    import inspect
    from fluidform.scene_renderer import Scene
    src = inspect.getsource(Scene._export_step)       # export_step wraps it (build records)
    _assert("step_unsupported_reason(obj) is None" in src,
            "Scene.export_step auto-detect uses step_unsupported_reason")


def test_disabled_excluded():
    print("\n4  Disabled objects are left out quietly")
    hidden = Torus(center=V(0, 0, 0), tx=8.0, ty=2.0).disable()
    hidden_box = Box(center=V(50, 0, 0), bounds=V(1, 1, 1)).disable()
    ok, out, text = _write([Sphere(center=V(0, 0, 0), radius=5.0), hidden, hidden_box])
    _assert(ok and "SKIPPED" not in out, "disabled Torus not reported as skipped", repr(out))
    _assert(text is not None and text.count("MANIFOLD_SOLID_BREP") == 1,
            "disabled Box not written", f"solids={text.count('MANIFOLD_SOLID_BREP') if text else None}")


def test_orientation_and_cylinder_axis():
    print("\n5  Vertices lie on the primitive's surface in its local frame")
    tol = 1e-5

    # Box rotated 30° about (1, 2, 3): every corner has |local| == bounds.
    q = _quat_axis_angle((1, 2, 3), 30.0)
    c = V(3, -2, 7)
    b = (5.0, 1.0, 2.0)
    _, _, text = _write([Box(center=c, bounds=V(*b), orientation=q)])
    loc = np.array([_to_local(p, c, q) for p in _points(text)])
    corners = loc[np.all(np.abs(np.abs(loc) - np.array(b)) < tol, axis=1)]
    _assert(len(corners) >= 8, "rotated Box: all 8 corners land on ±bounds in local frame",
            f"{len(corners)} of {len(loc)} points are corners; max |local| = {np.abs(loc).max(axis=0)}")
    _assert(np.all(np.abs(loc) <= np.array(b) + tol),
            "rotated Box: no point outside the local box",
            f"max |local| = {np.abs(loc).max(axis=0)}")

    # Cylinder (axis = local y, full height h): every point has |y| == h/2 or 0
    # and radial distance r or 0. Unrotated used to come out along z.
    r, h = 2.0, 8.0
    for label, q in (("unrotated", V(0, 0, 0, 1)),
                     ("rotated 50° about (1, 0, 1)", _quat_axis_angle((1, 0, 1), 50.0))):
        c = V(-4, 1, 9)
        _, _, text = _write([Cylinder(radius=r, height=h, center=c, orientation=q)])
        loc = np.array([_to_local(p, c, q) for p in _points(text)])
        ys = np.abs(loc[:, 1])
        radial = np.hypot(loc[:, 0], loc[:, 2])
        ok_y = np.all((np.abs(ys - h / 2) < tol) | (ys < tol))
        ok_r = np.all((np.abs(radial - r) < tol) | (radial < tol))
        _assert(ok_y and ok_r and ys.max() > h / 2 - tol,
                f"{label} Cylinder: caps at y = ±h/2, rim at radius r (local y axis)",
                f"|y| values={sorted(set(np.round(ys, 4)))}, radial={sorted(set(np.round(radial, 4)))}")

    # Sphere: offset centre still honoured.
    c = V(10, -3, 2)
    _, _, text = _write([Sphere(center=c, radius=4.0)])
    d = np.linalg.norm(_points(text) - np.array([10.0, -3.0, 2.0]), axis=1)
    _assert(np.all((np.abs(d - 4.0) < tol) | (d < tol)),
            "Sphere: points at the centre or on the radius", f"distances={sorted(set(np.round(d, 4)))}")


def test_grid_edits_warned():
    print("\n6  Scene.export_step warns about grid edits it can't export")
    from fluidform.scene_renderer import Scene

    scene = Scene(headless=True, objects=[Box(center=V(0, 0, 0), bounds=V(5, 5, 5))])
    # Stub the GPU work so the real _require_grid / _ensure_grid_clean /
    # export_step bookkeeping runs without compiling bake or grid kernels.
    bakes = []
    scene.bake_sdf_grid = lambda: bakes.append(1)
    scene._update_grid_bounds = lambda pad=0.0: None
    scene._grid_edge_inside_count = lambda: 0
    scene._grid_shell = lambda t: None
    scene._grid_offset = lambda mm: None

    scene.shell(2.0).offset(1.0)
    _assert(scene._grid_edits == ["shell", "offset"],
            "shell() and offset() are recorded", repr(scene._grid_edits))

    with tempfile.TemporaryDirectory() as d:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ok = scene.export_step(os.path.join(d, "out.step"), analytic=True)
    out = buf.getvalue()
    _assert(ok and "WARNING: grid edits (shell, offset) are not exported" in out,
            "export_step names the unexported grid edits", repr(out))

    # A rebake from the objects discards the edits, and the warning with them.
    scene._grid_dirty = True
    scene._ensure_grid_clean()
    _assert(bakes and scene._grid_edits == [],
            "rebake clears the recorded edits", f"bakes={len(bakes)} edits={scene._grid_edits}")
    with tempfile.TemporaryDirectory() as d:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            scene.export_step(os.path.join(d, "out.step"), analytic=True)
    _assert("grid edits" not in buf.getvalue(), "no warning once the grid is rebaked",
            repr(buf.getvalue()))


def main() -> int:
    test_partial_write_reports_skips()
    test_strict_raises()
    test_modified_primitives_skipped()
    test_disabled_excluded()
    test_orientation_and_cylinder_axis()
    test_grid_edits_warned()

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
