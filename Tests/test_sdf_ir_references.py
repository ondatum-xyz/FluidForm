"""
Tests/test_sdf_ir_references.py
===============================
SDF IR: the reference objects (`RefPlane`, `RefLine`, `Gizmo`, `RefImage`)
as IR trees: `Slab` for the plane, a `RoundCone` for the line, a `Box` for the
image and a `GizmoAxes` node, each placed by a `Transform`.

  R1  routing: each builds an IR tree with no Native part, equal to the class SDF
  R2  NumPy reference and the Taichi lowering (live and specialised) agree
  R3  analysis: sampled sublevel sets lie inside `bounds` (a plane is
      unbounded unless clipped); sampled gradients stay below the Lipschitz
      constant (the gizmo's arrow heads have none)
  R4  WGSL (needs wgpu): the emitted code against the reference

Run standalone:
    python Tests/test_sdf_ir_references.py
"""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

from fluidform import ir
from fluidform.ir import analysis, nodes as n, numpy_eval, taichi_lower
from fluidform.references import Gizmo, RefImage, RefLine, RefPlane

RNG = np.random.default_rng(53)
_results = []
TOL = 2e-4


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def V(*a):
    return ti.Vector([float(x) for x in a])


def class_sdf(obj, pts):
    @ti.kernel
    def run(p: ti.types.ndarray(dtype=ti.math.vec3, ndim=1),
            out: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(p.shape[0]):
            out[i] = obj.SDF(p[i])

    out = np.empty(len(pts), dtype=np.float32)
    run(np.ascontiguousarray(pts, dtype=np.float32), out)
    return out


_PNG = Path(tempfile.mkdtemp()) / "ref.png"
from PIL import Image
Image.fromarray((RNG.random((20, 30, 3)) * 255).astype(np.uint8)).save(_PNG)

CASES = {
    "plane: axis aligned": lambda: RefPlane(center=V(0, 1, 0), normal=V(0, 1, 0), thickness=0.05),
    "plane: tilted, off the origin": lambda: RefPlane(center=V(1, -2, 0.5), normal=V(1, 2, -1), thickness=0.1),
    "plane: facing -Y": lambda: RefPlane(center=V(0, 0, 0), normal=V(0, -1, 0), thickness=0.2),
    "plane: clipped to a box": lambda: RefPlane(center=V(0, 0, 0), normal=V(0, 0, 1), thickness=0.05,
                                               clip_size=V(6, 4, 2)),
    "plane: clipped, own clip centre": lambda: RefPlane(center=V(0, 0, 0), normal=V(1, 1, 0), thickness=0.1,
                                                       clip_center=V(1, 1, 1), clip_size=V(4, 4, 4)),
    "line: diagonal": lambda: RefLine(start=V(-2, 1, 0), end=V(3, -1, 2), thickness=0.15),
    "line: along Y, pointing down": lambda: RefLine(start=V(0, 4, 0), end=V(0, -3, 0), thickness=0.1),
    "line: zero length": lambda: RefLine(start=V(1, 1, 1), end=V(1, 1, 1), thickness=0.3),
    "gizmo: default": lambda: Gizmo(),
    "gizmo: big, off the origin": lambda: Gizmo(center=V(1, -1, 2), size=3.0, thickness=0.1),
    "image: facing +Z": lambda: RefImage(str(_PNG), center=V(0, 0, 0), width=6.0, thickness=0.1),
    "image: lying flat, facing +Y": lambda: RefImage(str(_PNG), center=V(1, 0, -1), width=5.0, normal=V(0, 1, 0),
                                                    up=V(0, 0, -1), thickness=0.2),
    "image: tilted": lambda: RefImage(str(_PNG), center=V(0, 1, 0), width=4.0, height=3.0, normal=V(1, 1, 1),
                                     up=V(0, 1, 0), thickness=0.15),
}
_OBJS = {}


def obj_of(name):
    if name not in _OBJS:
        _OBJS[name] = CASES[name]()
    return _OBJS[name]


def points(count=4000, span=7.0):
    return RNG.uniform(-span, span, (count, 3))


def frac_ok(a, b, tol=TOL, frac=0.999):
    err = np.abs(np.asarray(a, float) - np.asarray(b, float))
    ok = err <= tol
    return float(ok.mean()) >= frac, float(ok.mean()), float(err.max())


def test_routing():
    print("R1 routing")
    for name in CASES:
        obj = obj_of(name)
        tree = obj.to_ir()
        pts = points()
        ok, fr, err = frac_ok(numpy_eval.evaluate(tree, pts), class_sdf(obj, pts))
        check(f"{name}: no Native part, == the class SDF",
              not any(isinstance(x, n.Native) for x in n.walk(tree)) and ok, f"{fr:.4f} within, max err {err:.1e}")


def test_backends():
    print("R2 NumPy reference vs Taichi lowering")
    for name in CASES:
        obj = obj_of(name)
        tree = obj.to_ir()
        pts = points()
        want = numpy_eval.evaluate(tree, pts)
        live = taichi_lower.compile(tree).evaluate(pts.astype(np.float32))
        baked = taichi_lower.compile(tree, specialize=True).evaluate(pts.astype(np.float32))
        o1, f1, _ = frac_ok(live, want)
        o2, f2, _ = frac_ok(baked, want)
        check(name, o1 and o2, f"live {f1:.4f}, specialised {f2:.4f}")


def test_analysis():
    print("R3 bounds and Lipschitz")
    for name in CASES:
        obj = obj_of(name)
        tree = obj.to_ir()
        pts = RNG.uniform(-14, 14, (100_000, 3))
        d = numpy_eval.evaluate(tree, pts)
        b0 = analysis.bounds(tree)
        if name.startswith("plane") and "clipped" not in name:
            check(f"{name}: unbounded", b0 is None)
        else:
            ok, parts = True, []
            for level in (0.0, 0.5):
                b = analysis.bounds(tree, level)
                inside = d <= level
                out = inside & ~(((pts >= b[0] - 1e-6) & (pts <= b[1] + 1e-6)).all(axis=1))
                ok &= not out.any()
                parts.append(f"{int(inside.sum())} in / {int(out.sum())} out")
            check(f"{name}: bounds hold", ok, "; ".join(parts))
        lip = analysis.lipschitz(tree, native=math.nan)
        if name.startswith("plane") and "clipped" not in name:
            check(f"{name}: Lipschitz 1 although unbounded (a rigid placement stretches nothing)", lip == 1.0)
        if name.startswith("gizmo"):
            check(f"{name}: no proven Lipschitz constant (arrow heads jump at their base)", math.isnan(lip))
            continue
        p0 = pts[:20_000]
        h = 1e-5
        base = numpy_eval.evaluate(tree, p0)
        g = np.stack([(numpy_eval.evaluate(tree, p0 + h * np.eye(3)[i]) - base) / h for i in range(3)], axis=1)
        grad = np.linalg.norm(g, axis=1)
        grad = grad[np.isfinite(grad) & (grad < 50)]
        check(f"{name}: sampled |grad| {grad.max():.3f} <= L = {lip:.3f}", grad.max() <= lip * 1.002 + 1e-3)


def test_wgsl():
    print("R4 WGSL")
    try:
        from fluidform.ir import wgsl_run
        wgsl_run.compile(n.Sphere(1.0)).evaluate(np.zeros((1, 3)))
    except Exception as e:
        print(f"  [SKIP] needs wgpu and an adapter ({type(e).__name__})")
        return
    for name in CASES:
        tree = obj_of(name).to_ir()
        pts = points(6000)
        ok, fr, err = frac_ok(wgsl_run.compile(tree).evaluate(pts), numpy_eval.evaluate(tree, pts), 2 * TOL)
        check(name, ok, f"{fr:.4f} within, max err {err:.1e}")


if __name__ == "__main__":
    test_routing()
    test_backends()
    test_analysis()
    test_wgsl()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
