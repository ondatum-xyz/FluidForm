"""
Tests/test_sdf_ir_wgsl.py
=========================
SDF IR phase 4: a second backend that does not go through Taichi.

  W1  emitter (text only): one structure emits one text whatever the values;
      a different structure or STATIC field emits different text; Native has
      no WGSL form
  W2  evaluate: the emitted WGSL, run on the GPU through wgpu, against the
      float64 NumPy reference for every node type, hard and smooth CSG, a
      twist about each axis, a rotated placement, a sheared and a shelled tree
  W3  sharing: a second tree of one structure reuses the compiled pipelines
      and only rewrites the parameter buffer; the new values take effect
  W4  tracing: the WGSL sphere tracer, with the Taichi renderer's step guard,
      against a brute-force march of the exact field on thin twisted ribbons
      (which tunnel without the guard); and it hits the same pixels as the
      Taichi renderer's visibility pass on the same scene and camera

W2-W4 need the optional `wgpu` package and an adapter; without them they are
skipped (W1 always runs).

Run standalone:
    python Tests/test_sdf_ir_wgsl.py
"""
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform import ir
from fluidform.ir import numpy_eval, wgsl_emit

RNG = np.random.default_rng(23)
_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


C = (0.3, -0.2, 0.4)
Q = (0.0, float(np.sin(0.4)), 0.0, float(np.cos(0.4)))


def trees():
    """name -> tree: every node type, and a twist about each axis."""
    box = lambda h=(1.0, 0.7, 0.5): ir.Box(h)
    return {
        "sphere": ir.Sphere(1.2),
        "box": box().at(C),
        "gyroid (skeletal)": ir.Gyroid(1.7, 0.25),
        "gyroid (sheet, inverted)": ir.Gyroid(1.7, 0.25, sheet=True, invert=True),
        "rotated placement": box().at(C, Q),
        "twist x": box().at(C).twist(0.7, axis=0, pivot=C),
        "twist y": box().twist(0.7, axis=1, pivot=(0.1, 0.2, 0.3)),
        "twist z": box().twist(-0.5, axis=2),
        "shear": box().at(C).shear((0.3, 0.1, -0.2, 0.15, 0.05, 0.25), pivot=C),
        "shell": ir.Sphere(1.2).shell(0.15),
        "union": box().union(ir.Sphere(0.9).at(C)),
        "smooth union": box().union(ir.Sphere(0.9).at(C), k=0.4),
        "smooth subtract": box().subtract(ir.Sphere(0.6).at(C), k=0.3),
        "hard subtract": box().subtract(ir.Sphere(0.6).at(C)),
        "smooth intersect": box().intersect(ir.Gyroid(1.7, 0.25).at(C), k=0.15),
        "twisted CSG": box().at(C).intersect(ir.Gyroid(1.7, 0.25), k=0.15).twist(0.4, axis=1, pivot=C),
    }


def test_emitter():
    print("W1 emitter")
    a = ir.Box((1.0, 2.0, 3.0)).twist(0.5, axis=1).union(ir.Sphere(1.0), k=0.1)
    b = ir.Box((0.1, 0.2, 0.3)).twist(9.0, axis=1, pivot=(1, 1, 1)).union(ir.Sphere(5.0), k=0.0)
    check("same structure, different values: identical text",
          wgsl_emit.emit_sdf(a) == wgsl_emit.emit_sdf(b))
    c = ir.Box((1.0, 2.0, 3.0)).twist(0.5, axis=2).union(ir.Sphere(1.0), k=0.1)
    check("a different twist axis: different text",
          wgsl_emit.emit_sdf(a) != wgsl_emit.emit_sdf(c))
    g1, g2 = ir.Gyroid(1.0, 0.2), ir.Gyroid(1.0, 0.2, sheet=True)
    check("a STATIC field (gyroid sheet): different text",
          wgsl_emit.emit_sdf(g1) != wgsl_emit.emit_sdf(g2))
    src = wgsl_emit.emit_sdf(a)
    check("one function per node plus ir_sdf",
          len(re.findall(r"fn ir_n\d+\(", src)) == len(list(ir.walk(a))) and "fn ir_sdf" in src)
    native = ir.Native(lambda p: p.norm())
    check("Native: unsupported, and emit_sdf says so",
          not wgsl_emit.supported(ir.Sphere(1.0).union(native)))
    try:
        wgsl_emit.emit_sdf(ir.Sphere(1.0).union(native))
        raised = False
    except NotImplementedError:
        raised = True
    check("... raises NotImplementedError", raised)


def test_evaluate(wgsl_run):
    print("W2 evaluate vs the NumPy reference")
    pts = RNG.uniform(-3.5, 3.5, (20_000, 3))
    for name, tree in trees().items():
        want = numpy_eval.evaluate(tree, pts)
        got = wgsl_run.compile(tree).evaluate(pts)
        err = np.abs(got - want)
        tol = 2e-4 + 2e-5 * np.abs(want)
        check(f"{name}", bool((err <= tol).all()), f"max err {err.max():.1e}")


def test_sharing(wgsl_run):
    print("W3 sharing")
    pts = RNG.uniform(-3, 3, (4_000, 3))
    t1 = ir.Box((1.0, 0.5, 0.5)).twist(0.4, axis=0)
    t2 = ir.Box((0.4, 0.9, 0.3)).twist(1.1, axis=0)
    p1 = wgsl_run.compile(t1)
    p1.evaluate(pts)
    pipe = p1.program._pipeline_
    p2 = wgsl_run.compile(t2)
    check("same structure: the same program", p2.program is p1.program)
    got = p2.evaluate(pts)
    check("... pipelines are not rebuilt", p2.program._pipeline_ is pipe and pipe is not None)
    check("... and the new values apply",
          np.abs(got - numpy_eval.evaluate(t2, pts)).max() < 2e-4
          and np.abs(got - numpy_eval.evaluate(t1, pts)).max() > 1e-2)
    check("... and the first handle keeps its own values",
          np.abs(p1.evaluate(pts) - numpy_eval.evaluate(t1, pts)).max() < 2e-4)
    other = wgsl_run.compile(ir.Box((1.0, 0.5, 0.5)).twist(0.4, axis=2))
    check("a different structure: a different program", other.program is not p1.program)


def _first_hits(trees_, cam, rd, t_max=16.0, step=0.004):
    truth = np.full(len(rd), np.inf)
    for t in np.arange(step, t_max, step):
        d = np.min([numpy_eval.evaluate(tr, cam + t * rd) for tr in trees_], axis=0)
        truth[(d <= 0) & np.isinf(truth)] = t
    return truth


def _rays(res, cam, tgt):
    i, j = np.meshgrid(np.arange(res[0]), np.arange(res[1]), indexing="ij")
    uv = np.stack([(i - 0.5 * res[0]) / res[1], (j - 0.5 * res[1]) / res[1]], -1)
    fwd = (tgt - cam) / np.linalg.norm(tgt - cam)
    right = np.cross(fwd, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rd = uv[..., :1] * right + uv[..., 1:] * up + 1.5 * fwd
    return (rd / np.linalg.norm(rd, axis=-1, keepdims=True)).reshape(-1, 3)


def test_trace(wgsl_run):
    print("W4 sphere tracing (thin twisted ribbons)")
    res = (80, 50)
    cam, tgt = np.array([2.5, 1.5, -7.0]), np.zeros(3)
    # apply_twist pivots about the object's centre: so must this tree.
    ribbon = lambda y: ir.Box((3.0, 0.03, 1.2)).at((0, y, 0)).twist(1.2, axis=0, pivot=(0, y, 0))
    ribbons = [ribbon(y) for y in (-0.9, -0.3, 0.3, 0.9)]
    truth = _first_hits(ribbons, cam, _rays(res, cam, tgt)).reshape(res)
    hit = np.isfinite(truth)
    # One tree: the four ribbons as a union, so a one-object scene traces them whole.
    scene = ribbons[0].union(ribbons[1]).union(ribbons[2]).union(ribbons[3])
    prog = wgsl_run.compile(scene)
    depth = wgsl_run.WgslScene([scene]).trace(cam, tgt, res)[0]
    got = depth >= 0
    tunnelled = int((hit & got & (depth > truth + 0.05)).sum())
    missed = int((hit & ~got).sum())
    check("<= 0.5% tunnelled or missed vs the brute-force march",
          (tunnelled + missed) <= 0.005 * hit.sum(),
          f"{hit.sum()} hits: {tunnelled} tunnelled, {missed} missed")
    # The guard scales the field by 1/L, so "d_guarded < eps" accepts hits
    # up to eps * L from the surface (as in the Taichi renderer): every pixel
    # hit beyond the exact field's first hit must lie that close.
    from fluidform.ir import analysis
    inv_l = analysis.guard_values(scene)[3]
    ii, jj = np.nonzero(got & ~hit)
    rd0 = _rays(res, cam, tgt).reshape(*res, 3)
    d_extra = numpy_eval.evaluate(scene, cam + depth[ii, jj, None] * rd0[ii, jj])
    check("hits beyond the exact field's are within eps / (1/L) of the surface",
          bool((d_extra <= 1e-3 / inv_l + 1e-4).all()),
          f"{len(ii)} extra, max d {d_extra.max() if len(ii) else 0:.4f}, bound {1e-3 / inv_l:.4f}")
    # Both backends' fields agree where it matters: the march's hit points
    # are solid (or on the surface) in the NumPy reference.
    ii, jj = np.nonzero(got & hit)
    rd = _rays(res, cam, tgt).reshape(*res, 3)
    pos = cam + depth[ii, jj, None] * rd[ii, jj]
    d_ref = numpy_eval.evaluate(scene, pos)
    check("hit points lie on the surface (|d| small)", float(np.percentile(np.abs(d_ref), 99)) < 0.05,
          f"p99 |d| = {np.percentile(np.abs(d_ref), 99):.3f}")
    try:
        import taichi as ti
        from fluidform.ir import taichi_lower
    except Exception:
        print("  [SKIP] Taichi not importable: no cross-backend checks")
        return
    pts = RNG.uniform(-3.5, 3.5, (20_000, 3))
    tai = taichi_lower.compile(scene).evaluate(pts)
    wg = prog.evaluate(pts)
    check("WGSL and Taichi fields agree on the same tree", float(np.abs(tai - wg).max()) < 5e-4,
          f"max diff {np.abs(tai - wg).max():.1e}")
    # The Taichi renderer's own visibility pass on the same scene and camera.
    ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.WARN)
    from fluidform.primitives import Box
    from fluidform.scene_renderer import Scene
    V = lambda *a: ti.Vector([float(x) for x in a])
    ys = (-0.9, -0.3, 0.3, 0.9)
    objs = [Box(center=V(0, y, 0), bounds=V(3.0, 0.03, 1.2)).apply_twist(1.2, axis=0) for y in ys]
    check("the hand-built tree is the objects' to_ir()",
          all(o.to_ir() == ribbon(y) for o, y in zip(objs, ys)))
    s = Scene(objects=objs, res=res, headless=True, build_volume=None, sdf_cache=False)
    s._build_bvh()
    s.sync_uniforms()
    u = s.uniforms[None]
    s.taa_jitter[None] = ti.Vector([0.0, 0.0])
    s.render_visibility(V(*cam), V(*tgt), s.oob_mode, u.has_bv, u.bv_center, u.bv_bounds, 1, 0, 1)
    th = s.vis_id.to_numpy() >= 0
    union_ = int((th | got).sum())
    differ = int((th ^ got).sum())
    check("Taichi's visibility pass and the WGSL tracer hit the same pixels (<= 1% differ)",
          differ <= 0.01 * union_, f"{th.sum()} vs {got.sum()} hits, {differ} differ")


if __name__ == "__main__":
    test_emitter()
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:  # missing package or no adapter
        print(f"  [SKIP] W2-W4: wgpu unavailable ({e})")
    else:
        test_evaluate(wgsl_run)
        test_sharing(wgsl_run)
        test_trace(wgsl_run)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
