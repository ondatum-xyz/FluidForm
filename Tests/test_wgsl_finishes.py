"""
Tests/test_wgsl_finishes.py
===========================
Production finishes (issue #221, ``fluidform.finishes``): render-only surface
models drawn as an ``ir.nodes.Finish`` around an object's tree.

  P1  the node on NumPy against WGSL, every method on three shapes (powder's
      high-frequency grain to 3% of points: float32 value noise)
  P2  render only: ``to_ir()``, ``evaluate``, the mesh export and the scene grid
      bake are the same with a finish set; the renderer's trees carry it
  P3  the finished surface stays near the designed one: within half a layer
      plus the groove and ridges (layered), the cusp height (machined); the
      finished solid lies inside ``analysis.bounds``; the FDM top skin has its
      ridges and the walls their layer steps
  P4  the WGSL tracer on finished parts against a brute-force march of the
      NumPy field: no ray steps through the surface by more than 5 um (finer
      than every feature), on a sphere and at grazing angles over a box's
      ridged top skin and a sphere's stepped crown
  P5  in a Scene: a finish changes the render, ``set_finish(None)`` restores it
      exactly, the finish survives save / load and undo, bad values are refused
  P6  the tracer's lower bound: on parts with edges (boxes, a sphere, a twisted
      box) the field's slope over 2 um steps never exceeds
      ``analysis.lipschitz``, and the ball of radius F / L round a point holds
      no inside point (no jumps at layer planes, band edges or skins)

P1, P4 and P5's renders need wgpu (skipped without it). Run standalone:
    python Tests/test_wgsl_finishes.py
"""
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fluidform import (Box, Cylinder, FDMFinish, MachinedFinish, PowderBedFinish, ResinFinish, Scene, Sphere)
from fluidform.ir import analysis, numpy_eval
from fluidform.ir import nodes as n

_results = []
RNG = np.random.default_rng(221)


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _wgpu():
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


SHAPES = {
    "sphere": lambda: n.Sphere(5.0),
    "rotated box": lambda: n.Box((4.0, 3.0, 2.5)).at((0.3, 0.2, -0.1), (0.2, 0.1, 0.0, 0.974679)),
    "torus": lambda: n.Torus(4.0, 1.2),
}
FINISHES = {
    "fdm": FDMFinish(layer_height=0.3, line_width=0.45),
    "powder": PowderBedFinish(),
    "resin": ResinFinish(),
    "cnc": MachinedFinish(tool_radius=3.0, stepover=0.6, build_direction=(0.0, 0.0, 1.0)),
}


def _near_points(tree, count, spread=0.6):
    """Points within ``spread`` of the surface (and some anywhere), float32."""
    p = RNG.uniform(-6.5, 6.5, (count * 8, 3))
    d = numpy_eval.evaluate(tree, p)
    near = p[np.abs(d) < spread][: count // 2]
    return np.concatenate([near, p[: count - len(near)]]).astype(np.float32)


def test_backends():
    print("P1 NumPy against WGSL")
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return
    from fluidform.ir import wgsl_run
    for sname, make in SHAPES.items():
        for fname, fin in FINISHES.items():
            tree = fin.node(make())
            pts = _near_points(make(), 6000)
            want = numpy_eval.evaluate(tree, pts.astype(np.float64))
            got = np.asarray(wgsl_run.compile(tree).evaluate(pts), np.float64)
            err = np.abs(got - want)
            if fname == "powder":
                ok = (err > 1e-4).mean() < 0.03 and err.max() < 0.05
            else:
                ok = err.max() < 1e-4
            check(f"{sname}, {fname}: WGSL = NumPy", ok, f"max {err.max():.1e}, {(err > 1e-4).mean():.2%} past 1e-4")


def _part():
    part = Box(center=(0.0, 3.0, 0.0), bounds=(5.0, 3.0, 5.0))
    part.subtraction(Cylinder(center=(0.0, 3.0, 0.0), radius=2.0, height=8.0))
    return part


def test_render_only():
    print("P2 render only")
    from fluidform.ir import from_scene
    plain, fin = _part(), _part()
    fin.set_finish(FDMFinish(layer_height=0.25))
    check("to_ir() is the same tree with a finish set", fin.to_ir() == plain.to_ir())
    pts = RNG.uniform(-6, 6, (2000, 3))
    check("evaluate() is the designed field", np.array_equal(fin.evaluate(pts), plain.evaluate(pts)))
    from fluidform import MarchingCubes
    sc_f = Scene(name="f", res=(32, 24), objects=[_part().set_finish(ResinFinish())], headless=True)
    sc_p = Scene(name="p", res=(32, 24), objects=[_part()], headless=True)
    ma, mb = MarchingCubes.mesh_scene(sc_f, resolution=48), MarchingCubes.mesh_scene(sc_p, resolution=48)
    check("the mesh export is the designed surface",
          np.array_equal(ma.vertices, mb.vertices) and np.array_equal(ma.faces, mb.faces), f"{len(ma.vertices)} vertices")
    from fluidform.scene_sampling import sample_grid
    gmin, step, shape = np.array([-6.0, -1.0, -6.0]), np.full(3, 0.5), (24, 18, 24)
    check("the scene grid bake ignores the finish",
          np.array_equal(sample_grid(sc_f, gmin, step, shape, backend="numpy"),
                         sample_grid(sc_p, gmin, step, shape, backend="numpy")))
    t = from_scene.trees(sc_f)[0]
    check("the renderer's tree carries the finish", isinstance(t, n.Finish) and t.method == "resin"
          and t.child == sc_f.objects[0].to_ir())


def test_surface():
    print("P3 the finished surface")
    for sname, make in SHAPES.items():
        child = make()
        for fname, fin in FINISHES.items():
            tree = fin.node(child)
            pts = _near_points(child, 20000, spread=1.0).astype(np.float64)
            c, d = numpy_eval.evaluate(child, pts), numpy_eval.evaluate(tree, pts)
            # The finished solid lies in the part grown by `out`, and holds every
            # point deeper than `deep` (a layer and a half plus the groove,
            # ridges and grain: the next layer may be missing above a point).
            if fname == "cnc":
                out, deep = fin.cusp_height, 0.0
            else:
                L = fin.layer_height
                extra = fin.seam_depth + getattr(fin, "ridge_height", 0.0) \
                    + getattr(fin, "roughness", 0.0) * 1.75 * (1.0 + getattr(fin, "downskin", 0.0))
                out, deep = 0.5 * L, 1.5 * L + extra
            grown = c[d < 0].max(initial=-np.inf)
            lost = int(((c < -deep) & (d >= 0)).sum())
            check(f"{sname}, {fname}: within {out:.3f} outside the part, solid {deep:.3f} inside it",
                  grown <= out + 1e-6 and lost == 0, f"grows {grown:+.3f}, {lost} deep points lost")
            lo, hi = analysis.bounds(tree)
            inside = pts[d < 0]
            check(f"{sname}, {fname}: the finished solid lies in analysis.bounds",
                  bool(np.all((inside >= np.asarray(lo) - 1e-6) & (inside <= np.asarray(hi) + 1e-6))))

    # The FDM top skin: ridges of the line width's pitch; the walls: layer steps.
    box = n.Box((4.0, 2.0, 4.0)).at((0.0, 2.0, 0.0))
    fdm = FDMFinish(layer_height=0.25, line_width=0.5, perimeters=1).node(box)
    xs = np.linspace(-2.0, 2.0, 400)
    heights = []
    for x in xs:
        lo, hi = 3.0, 5.0
        for _ in range(40):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if numpy_eval.evaluate(fdm, np.array([[x, m, 1.0]]))[0] < 0 else (lo, m)
        heights.append(lo)
    heights = np.asarray(heights)
    swing = heights.max() - heights.min()
    check("FDM: the top skin carries ridges", 0.5 * fdm.ridge < swing < 2.5 * fdm.ridge, f"{swing:.4f} vs ridge {fdm.ridge:.4f}")
    ys = np.linspace(0.3, 3.7, 600)
    wall = [next(x for x in np.linspace(3.6, 4.6, 400)
                 if numpy_eval.evaluate(fdm, np.array([[x, y, 0.0]]))[0] > 0) for y in ys]
    check("FDM: a vertical wall keeps its place, grooved at each layer line",
          abs(max(wall) - 4.0) < 0.01 and 0.5 * fdm.seam < 4.0 - min(wall) < 1.6 * fdm.seam,
          f"wall x in [{min(wall):.3f}, {max(wall):.3f}]")
    sph = FDMFinish(layer_height=0.4, seam_depth=0.0, ridge_height=0.0).node(n.Sphere(4.0))
    ys = np.linspace(-3.5, 3.5, 300)
    r = np.array([next(x for x in np.linspace(0.0, 4.5, 900)
                       if numpy_eval.evaluate(sph, np.array([[x, y, 0.0]]))[0] > 0) for y in ys])
    k = np.floor(ys / 0.4)
    spread = max(np.ptp(r[k == kk]) for kk in np.unique(k)[2:-2])
    steps = np.abs(np.diff([r[k == kk].mean() for kk in np.unique(k)[2:-2]]))
    # (the two layers either side of the equator share a radius)
    flat = spread < 0.012 and steps.max() > 0.1
    check("FDM: a sloped wall steps once per layer (the radius is flat within a layer)", flat,
          f"spread {spread:.4f} within a layer, largest step {steps.max():.3f}")


def _first_below(tree, cam, rd, t_min, t_max, step, level):
    """The first t on a march of ``step`` from ``t_min`` where the NumPy field is <= ``level`` (inf if none)."""
    truth = np.full(len(rd), np.inf)
    for t in np.arange(t_min, t_max, step):
        live = np.isinf(truth)
        if not live.any():
            break
        d = numpy_eval.evaluate(tree, cam + t * rd[live])
        idx = np.flatnonzero(live)[d <= level]
        truth[idx] = t
    return truth


def _trace_vs_march(name, tree, cam, tgt, res, t_min, t_max, tol=0.005, step=0.002, slack=1e-4):
    """WGSL trace against a brute-force march (``step`` finer than the features):
    a ray that hits must stop no further than ``tol`` past the march's first
    sample below ``-slack`` (``slack``: float32 against float64), and every stop
    must be on the surface: the field there within the tracer's hit tolerance
    eps * L, plus ``slack``. A grazing ray stops where it comes within eps * L of
    the surface, which can be well short of the crossing, or on a ridge or grain
    it only touches. A ray that runs out of steps skimming a rough surface (a
    degree above the powder bed's grain) has not stepped through: those are
    counted apart, and may be up to 5% of the hits."""
    from fluidform.ir import wgsl_run
    from test_sdf_ir_wgsl_scene import _rays
    rd = _rays(res, cam, tgt)
    truth = _first_below(tree, cam, rd, t_min, t_max, step, -slack).reshape(res)
    eps = 1e-3
    max_steps = 512
    d, _, steps = wgsl_run.WgslScene([tree]).trace(cam, tgt, res, t_max, eps=eps, max_steps=max_steps)
    hit, got = np.isfinite(truth), d >= 0
    spent = hit & ~got & (steps >= max_steps)
    through = int((hit & got & (d > truth + tol)).sum()) + int((hit & ~got & ~spent).sum())
    f = numpy_eval.evaluate(tree, cam + d[got][:, None] * rd.reshape(res + (3,))[got])
    K = analysis.lipschitz(tree, native=1.0)
    off = int((np.abs(f) > 2.0 * eps * K + slack).sum())
    check(f"{name}: no ray steps through the surface (tolerance {tol * 1e3:.0f} um, {int(hit.sum())} hits)",
          through == 0 and off == 0 and spent.sum() <= 0.05 * hit.sum(),
          f"{through} through, {off} of {int(got.sum())} stops off the surface (largest |F| {np.abs(f).max():.4f}), "
          f"{int(spent.sum())} out of steps")


def test_trace():
    print("P4 tracing against a brute-force march")
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return
    res, cam, tgt = (64, 40), np.array([2.0, 5.0, -12.0]), np.zeros(3)
    for fname, fin in FINISHES.items():
        _trace_vs_march(f"sphere, {fname}", fin.node(n.Sphere(4.0)), cam, tgt, res, 7.0, 16.0,
                        slack=0.01 if fname == "powder" else 1e-4)
    # Grazing: the eye 0.15 and 0.6 above a box's top skin, 10-13 away (1-4
    # degrees), and skimming over a sphere's stepped crown. A tracer stepping on
    # a field with jumps passes 10-40 um through the 30 um ridges here, or stops
    # well off the surface on a jump.
    box = n.Box((4.0, 2.0, 4.0)).at((0.0, 2.0, 0.0), (0.0, 0.0866, 0.0, 0.996243))
    for fname, fin in FINISHES.items():
        if fname == "cnc":
            fin = MachinedFinish(tool_radius=3.0, stepover=0.6)
        slack = 0.01 if fname == "powder" else 1e-4   # (powder's grain: float32 value noise, as P1)
        tree = fin.node(box)
        _trace_vs_march(f"grazing low over a box's top, {fname}", tree, np.array([0.3, 4.15, -13.0]),
                        np.array([0.0, 3.98, 0.0]), (48, 32), 9.0, 17.0, slack=slack)
        _trace_vs_march(f"grazing over a box's top, {fname}", tree, np.array([0.3, 4.6, -10.0]),
                        np.array([0.0, 3.9, 0.0]), (48, 32), 6.0, 14.0, slack=slack)
        _trace_vs_march(f"grazing over a sphere's crown, {fname}", fin.node(n.Sphere(4.0)),
                        np.array([0.0, 4.5, -12.0]), np.array([0.0, 3.6, 0.0]), (48, 32), 6.0, 16.0, slack=slack)


def test_lower_bound():
    print("P6 the tracer's lower bound")
    shapes = {
        "box": n.Box((3.0, 2.0, 2.5)),
        "rotated box": n.Box((3.0, 2.0, 2.5)).at((0.1, 0.37, -0.2), (0.2, 0.1, 0.0, 0.974679)),
        "sphere": n.Sphere(4.0),
        "twisted box": n.Box((1.5, 3.0, 1.0)).twist(0.4),
    }
    fins = dict(FINISHES)
    fins["fdm, default"] = FDMFinish()
    fins["powder, default"] = PowderBedFinish()
    h = 0.002
    for sname, child in shapes.items():
        p = RNG.uniform(-5.0, 5.0, (300000, 3))
        p = p[np.abs(numpy_eval.evaluate(child, p)) < 0.6][:30000]
        for fname, fin in fins.items():
            tree = fin.node(child)
            K = analysis.lipschitz(tree, native=1.0)
            dirs = RNG.normal(size=p.shape)
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            F = numpy_eval.evaluate(tree, p)
            slope = float((np.abs(numpy_eval.evaluate(tree, p + h * dirs) - F) / h).max())
            pos, fp = p[F > 1e-4][:3000], F[F > 1e-4][:3000]
            inside = 0
            for _ in range(6):
                dd = RNG.normal(size=pos.shape)
                dd /= np.linalg.norm(dd, axis=1, keepdims=True)
                q = pos + dd * (fp / K * RNG.uniform(0.5, 1.0, len(pos)))[:, None]
                inside += int((numpy_eval.evaluate(tree, q) < 0.0).sum())
            check(f"{sname}, {fname}: slope {slope:.2f} <= Lipschitz bound {K:.2f}, no inside point within F / L",
                  slope <= K and inside == 0, f"{inside} of {6 * len(pos)} ball samples inside")


def test_scene():
    print("P5 in a Scene")
    part = Sphere(center=(0.0, 4.0, 0.0), radius=4.0)
    part.subtraction(Box(center=(0.0, 8.0, 0.0), bounds=(5.0, 1.5, 5.0)))
    sc = Scene(name="fin", res=(64, 48), objects=[part], headless=True)
    sc.show_bbox = False
    if _wgpu():
        a = np.asarray(sc.render_image(samples=4, res=(64, 48))).copy()
        part.set_finish(FDMFinish(layer_height=0.4))
        sc._scene_dirty = True
        b = np.asarray(sc.render_image(samples=4, res=(64, 48))).copy()
        part.set_finish(None)
        sc._scene_dirty = True
        c = np.asarray(sc.render_image(samples=4, res=(64, 48))).copy()
        check("a finish changes the render", float(np.abs(a - b).mean()) > 1e-3, f"MAE {np.abs(a - b).mean():.4f}")
        check("set_finish(None) draws the designed part again", float(np.abs(a - c).max()) < 1e-5,
              f"max {np.abs(a - c).max():.1e}")
    from fluidform import scene_io
    part.set_finish(PowderBedFinish(layer_height=0.08, grain_size=0.05, roughness=0.02, build_direction=(0, 0, 1)))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.json")
        scene_io.save_scene(sc, path)
        objs = scene_io.load_scene(path, headless=True).objects
    got = getattr(objs[0], "finish", None)
    check("the finish survives save and load", got == part.finish, repr(got))
    snap = sc._snapshot_state()
    saved = part.finish
    part.set_finish(ResinFinish())
    sc._restore_state(snap)
    check("undo restores the finish", part.finish == saved and part.finish is not saved)
    for bad, why in ((lambda: FDMFinish(layer_height=0.0), "a zero layer"),
                     (lambda: MachinedFinish(tool_radius=1.0, stepover=2.5), "a stepover past the tool"),
                     (lambda: ResinFinish(build_direction=(0, 0, 0)), "a zero build direction"),
                     (lambda: part.set_finish("fdm"), "a string for a finish"),
                     (lambda: n.Finish(n.Sphere(1.0), "laser"), "an unknown method")):
        try:
            bad()
            check(f"refuses {why}", False)
        except (ValueError, TypeError):
            check(f"refuses {why}", True)


if __name__ == "__main__":
    test_backends()
    test_render_only()
    test_surface()
    test_trace()
    test_scene()
    test_lower_bound()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
