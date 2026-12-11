#!/usr/bin/env python3
"""
test_example_generative_bracket.py — the topology-optimised Ti-6Al-4V engine bracket
====================================================================================
Example (Examples/Advanced/example_generative_bracket.py), on NumPy or WGSL.
The optimisation runs once and is cached (FLUIDFORM_DATA, else
~/.cache/fluidform); the first run of this suite takes a few minutes more.

S1  Every part is a CustomSDF; NumPy and WGSL agree for the printed bracket
    (as printed and as finished), the machined baseline, the design space and
    the pin; every part is positive outside its bounds
S2  The loads are the challenge's: each case's rasterised forces sum to the
    stated load (8000, 8500 and 9500 lbf; the torsion a pure 5000 lb in
    couple, to within the half voxel its faces sit off the arms' mid-planes),
    on the half of the bores the pin bears on; the half model's loads are
    half of them
S3  The optimisation: the cached design converged, uses its share of the
    space, is mirror-symmetric, keeps its interfaces and leaves the socket and
    rod-end room empty
S4  Interfaces, present and to size on the finished part: four bolt holes
    25/64 in on their pattern, flat seats on the mounting face, bosses BOSS_H
    tall with socket room above them; the 0.75 in pin bore through both arms,
    each LUG_T thick, either side of a clear 20 mm gap. As printed: the bolt
    holes STOCK undersize and the pin bore a teardrop inside the finished bore
S5  No support: no sampled face of the printed part overhangs more than 45 deg
    (bar the mounting face, which is on the plate); on 0.5 mm voxels every
    solid voxel rests on one of the five below it, bar crowns that bridge
    under 2 mm
S6  No islands (every layer stands on the one below within a 45 deg step,
    bar single-voxel tips), one piece, and no sealed pockets
S7  The claim: against the machined bracket, on the same FEA, at least 2x
    lighter while at least as stiff in every load case (on 1.0 and on 1.5 mm
    voxels), both under the allowable stress, the baseline within 20 % of it
S8  Every part's measured Lipschitz constant is no more than it declares
S9  --render: 1600 x 1000 (800 x 500 quick), full mode, dark, no floor or box
    (save_image stubbed)

Run:
    python Tests/run_tests.py example_generative_bracket
    python Tests/test_example_generative_bracket.py
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))

import numpy as np
from scipy import ndimage

import example_generative_bracket as E
from fluidform.custom_sdf import CustomSDF

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}" + (f"  ({detail})" if detail else ""))
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _wgsl_available():
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


WGSL = _wgsl_available()
BACKEND = "wgsl" if WGSL else "numpy"
RNG = np.random.default_rng(11)

TOPO = E.topology()
FIN, BASE = E.build_parts(TOPO)                       # as finished, and the baseline
PRN, _ = E.build_parts(TOPO, machined=False)          # as printed
SPACE = E.DesignSpace()
PIN = E.Pin()
PARTS = [(FIN, "printed bracket, finished"), (PRN, "printed bracket, as printed"), (BASE, "machined baseline"),
         (SPACE, "design space"), (PIN, "pin")]


def sdf(obj, pts):
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    return np.concatenate([np.asarray(obj.evaluate(pts[i:i + 1_000_000], backend=BACKEND), np.float64)
                           for i in range(0, max(len(pts), 1), 1_000_000)])


def _bounds(o):
    return tuple(np.asarray(v, float) for v in o.sdf_bounds())


def _grad(f, P, h=1e-3):
    return np.stack([(f(P + h * e) - f(P - h * e)) / (2 * h) for e in np.eye(3)], 1)


def _project(f, P, steps=8):
    for _ in range(steps):
        g = _grad(f, P)
        P = P - f(P)[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), 1e-6)
    return P[np.abs(f(P)) < 1e-3]


def _voxels(obj, h):
    lo, hi = _bounds(obj)
    lo, hi = lo - 2 * h, hi + 2 * h
    axes = [np.arange(lo[a] + 0.5 * h, hi[a], h) for a in range(3)]
    out = np.empty([len(a) for a in axes], np.float32)
    for i, x in enumerate(axes[0]):
        P = np.stack(np.meshgrid([x], axes[1], axes[2], indexing="ij"), -1).reshape(-1, 3)
        out[i] = sdf(obj, P).reshape(len(axes[1]), len(axes[2]))
    return out, axes


H_VOX = 0.5 if WGSL else 1.0
BRIDGE = 1.0      # mm: half the span LPBF Ti-6Al-4V bridges without support (about 2 mm; build-specific)
TIP_AREA = H_VOX ** 2   # mm^2: the largest downward tip (a feature's first layer on powder) let through: a voxel


# ─────────────────────────────────────────────────────────────────────────────

def test_parity():
    print("\nS1  CustomSDF parts, NumPy = WGSL, bounds")
    for o, label in PARTS:
        _assert(isinstance(o, CustomSDF) and o.to_ir() is not None, f"{label}: a CustomSDF with an IR form")
        lo, hi = _bounds(o)
        ext = hi - lo
        pts = RNG.uniform(lo - 0.2 * ext, hi + 0.2 * ext, size=(20_000, 3))
        near = RNG.uniform(lo, hi, size=(100_000, 3))
        dn = o.evaluate(near, backend="numpy")
        pts = np.vstack([pts, near[np.argsort(np.abs(dn))[:20_000]]])
        if WGSL:
            a = o.evaluate(pts, backend="numpy")
            w = np.asarray(o.evaluate(pts, backend="wgsl"), float)
            tol = 1e-5 * np.maximum(1.0, np.abs(a)) + 4e-7 * np.abs(pts).max(axis=1) + 2e-5
            err = float(np.max(np.abs(a - w) / tol))
            _assert(err < 1.0, f"{label}: NumPy and WGSL agree", f"{err:.2f} of the f32 tolerance")
        out = pts[np.any((pts < lo - 0.01) | (pts > hi + 0.01), axis=1)]
        d = sdf(o, out)
        _assert(np.all(d > 0.0), f"{label}: positive outside its bounds", f"min {d.min():.4f}")
    if not WGSL:
        print("  (no wgpu adapter: NumPy = WGSL skipped)")


def test_loads():
    print("\nS2  The challenge's loads")
    from fluidform.physics import voxelise
    for half, h in ((False, E.CHECK_CELL), (True, E.CELL)):
        space = E.DesignSpace(half=half)
        grid, _, _ = voxelise(space, cell=h)
        k = 0.5 if half else 1.0
        for case in E.load_cases(h, half=half):
            loads = case.rasterise(grid)
            spec = E.LOADS[case.name]
            F = loads.total_force
            nodes = grid.nodes()
            M = np.cross(nodes - np.array([0.0, E.PIN_Y, 0.0]), loads.force).reshape(-1, 3).sum(axis=0)
            tag = f" (half model, {h:g} mm)" if half else f" ({h:g} mm)"
            if "moment" in spec:
                # the couple acts at the arms' mid-planes; the voxel faces it
                # lands on sit up to half a voxel off them
                tol = 0.5 * h / (E.GAP + 0.5 * E.LUG_T)
                net = abs(F[1]) if half else np.linalg.norm(F)
                want_net = spec["moment"] / (2 * (E.GAP + 0.5 * E.LUG_T)) if half else 0.0
                ok = abs(net - want_net) < 1e-6 * spec["moment"] and abs(M[0] / (k * spec["moment"]) - 1) <= tol
                _assert(ok, f"torsion{tag}: a couple of {k * spec['moment'] / 1e6:.3f} kN m about x"
                            + (" (one arm; the plane takes the other)" if half else ""),
                        f"M_x {M[0] / 1e6:.3f} kN m, within {100 * tol:.0f} %")
            else:
                a = math.radians(spec["angle"])
                want = k * spec["force"] * np.array([math.sin(a), math.cos(a), 0.0])
                _assert(np.allclose(F, want, rtol=1e-9, atol=1e-6),
                        f"{case.name}{tag}: {k * spec['force'] / E.LBF:.0f} lbf at {spec['angle']:.0f} deg "
                        f"from vertical", f"{F[0] / 1e3:.2f}, {F[1] / 1e3:.2f}, {F[2] / 1e3:.2f} kN")
            # the load acts on the bores, on the half facing along it
            f = loads.force.reshape(-1, 3)
            on = np.abs(f).sum(1) > 0
            n, fl = nodes.reshape(-1, 3)[on], f[on]
            rel = n - np.array([0.0, E.PIN_Y, 0.0])
            r = np.hypot(rel[:, 0], rel[:, 1])
            cos = (rel[:, 0] * fl[:, 0] + rel[:, 1] * fl[:, 1]) / (r * np.linalg.norm(fl[:, :2], axis=1))
            _assert(np.all(np.abs(r - E.PIN_R) < 1.5 * h) and np.all(cos > -1.5 * h / E.PIN_R),
                    f"{case.name}{tag}: on the bore surfaces, the half the pin bears on",
                    f"{len(n)} nodes, least cos {cos.min():.2f}")


def test_optimisation():
    print("\nS3  The optimisation")
    t = TOPO
    _assert(t.converged, "the cached design converged", f"{t.iterations} iterations, {t.seconds:.0f} s")
    v = t.history[-1]["volume"]
    _assert(abs(v - E.VOLUME_FRACTION) < 0.005, "it uses its share of the design space", f"{v:.4f}")
    s = t.solid()
    _assert(np.array_equal(s, s[:, :, ::-1]), "mirror-symmetric about z = 0 (the half model, mirrored)")
    c = t.grid.centres().reshape(-1, 3)
    keep = ((E.boss_keep(c) <= 0) | (E.arm_keep(c) <= 0)).reshape(s.shape) & t.grid.solid
    _assert(t.density[keep].min() > 1 - 1e-9, "the bosses and arms are solid", f"{int(keep.sum())} voxels")
    avoid = (E.clearance(c) <= 0).reshape(s.shape) & t.grid.solid
    _assert(t.density[avoid].max() < 1e-9, "the socket and rod-end room is empty", f"{int(avoid.sum())} voxels")


def _ring(cx, cy, cz, r, axis, n=400):
    th = RNG.random(n) * 2 * math.pi
    if axis == "y":
        return np.stack([cx + r * np.cos(th), np.full(n, cy), cz + r * np.sin(th)], 1)
    return np.stack([cx + r * np.cos(th), cy + r * np.sin(th), np.full(n, cz)], 1)


def test_interfaces():
    print("\nS4  Interfaces")
    _assert(abs(2 * E.PIN_R - 19.05) < 1e-9 and abs(2 * E.HOLE_R - 9.92124) < 1e-4,
            "sizes: the 0.75 in pin, 25/64 in holes for 0.375-24 bolts")
    _assert(E.BOSS_R - E.NUT_FACE_R > 3.0 and E.WRENCH_R > E.NUT_FACE_R,
            "each boss is wider than the nut face (0.558 in), with socket room above")
    for bx, bz in E.BOLTS:
        for y in (0.5, 0.5 * E.BOSS_H, E.BOSS_H - 0.5):
            inside = _ring(bx, y, bz, E.HOLE_R - 0.05, "y")
            wall = _ring(bx, y, bz, E.HOLE_R + 0.6, "y")
            prn = _ring(bx, y, bz, E.HOLE_R - 0.5 * E.STOCK, "y")
            ok = (sdf(FIN, inside) > 0).all() and (sdf(FIN, wall) < 0).all()
            ok &= (sdf(PRN, prn) < 0).all()
            if not ok:
                break
        seat = _ring(bx, 0.3, bz, 0.5 * (E.HOLE_R + E.BOSS_R), "y")
        under = _ring(bx, -0.3, bz, 0.5 * (E.HOLE_R + E.BOSS_R), "y")
        above = _ring(bx, E.BOSS_H + 0.3, bz, 0.5 * (E.HOLE_R + E.WRENCH_R), "y")
        ok &= (sdf(FIN, seat) < 0).all() and (sdf(FIN, under) > 0).all() and (sdf(FIN, above) > 0).all()
        _assert(ok, f"bolt at ({bx:+.0f}, {bz:+.0f}): finished hole to size through the boss, printed "
                    f"{E.STOCK} mm undersize, flat seat, socket room above")
    for sz in (-1, 1):
        mid = sz * (E.GAP + 0.5 * E.LUG_T)
        bore = _ring(0.0, E.PIN_Y, mid, E.PIN_R - 0.05, "z")
        arm = _ring(0.0, E.PIN_Y, mid, 0.5 * (E.PIN_R + E.LUG_R), "z")
        faces = [sz * (E.GAP + 0.3), sz * (E.GAP + E.LUG_T - 0.3)]
        ok = (sdf(FIN, bore) > 0).all() and (sdf(FIN, arm) < 0).all()
        for z in faces:
            ok &= (sdf(FIN, _ring(0.0, E.PIN_Y, z, 0.5 * (E.PIN_R + E.LUG_R), "z")) < 0).all()
        out = sdf(FIN, _ring(0.0, E.PIN_Y, sz * (E.GAP + E.LUG_T + 0.3), 0.5 * (E.PIN_R + E.LUG_R), "z"))
        _assert(ok, f"arm {'+z' if sz > 0 else '-z'}: the 0.75 in bore, a ring of metal to R {E.LUG_R:.0f}, "
                    f"{E.LUG_T:.0f} mm thick", f"outside its face: {'clear' if (out > 0).all() else 'metal'}")
        # as printed: a teardrop inside the finished bore, its crown under the bore's top
        th = np.linspace(0, 2 * math.pi, 361)
        ring = np.stack([(E.PIN_R - 0.3) * np.cos(th), E.PIN_Y + (E.PIN_R - 0.3) * np.sin(th),
                         np.full_like(th, mid)], 1)
        _assert((sdf(PRN, ring) < 0).all() and sdf(PRN, [(0.0, E.PIN_Y, mid)])[0] > 0,
                f"arm {'+z' if sz > 0 else '-z'} as printed: a teardrop bore inside the finished one (bored out)",
                f"crown {E.PIN_PRINT_R * math.sqrt(2):.2f} mm above the axis, finished radius {E.PIN_R:.2f}")
    gap = RNG.uniform([-E.LUG_R - 10, E.SLOT_Y + E.SLOT_RC + 0.2, -E.GAP + 0.2],
                      [E.LUG_R + 10, E.ENV[1] + 5, E.GAP - 0.2], size=(50_000, 3))
    _assert((sdf(FIN, gap) > 0).all() and (sdf(BASE, gap) > 0).all(),
            f"the clevis gap is clear ({2 * E.GAP:.0f} mm, from {E.SLOT_Y:.0f} mm up) in both parts")
    lo, hi = _bounds(FIN)
    _assert(np.all(lo >= np.array([-E.ENV[0], 0.0, -E.ENV[2]]) - 1e-6) and np.all(hi <= np.array(E.ENV) + 1e-6),
            "the printed part fits the envelope", f"{np.round(lo, 1)} .. {np.round(hi, 1)}")


_GRID = None


def printed_grid():
    global _GRID
    if _GRID is None:
        _GRID = _voxels(PRN, H_VOX)
    return _GRID


def test_overhang():
    print("\nS5  No support: face overhangs")
    f = lambda X: sdf(PRN, X)   # noqa: E731
    lo, hi = _bounds(PRN)
    n = 600_000 if WGSL else 60_000
    P = RNG.uniform(lo, hi, size=(n, 3))
    P = P[np.abs(f(P)) < 2.0]
    surf = _project(f, P)
    surf = surf[surf[:, 1] > 0.3]                       # the mounting face is on the plate
    g = _grad(f, surf)
    gm = np.linalg.norm(g, axis=1)
    face = gm > 0.97                                    # a crease averages two faces: |g| < 1
    nrm = g[face] / gm[face, None]
    limit = -math.cos(math.radians(E.OVERHANG))
    bad = nrm[:, 1] < limit - 0.01
    _assert(bad.mean() < 0.001, "no face of the printed bracket overhangs more than 45 deg",
            f"lowest n_y {nrm[:, 1].min():.3f} vs {limit:.3f}, {100 * bad.mean():.3f}% over, {face.sum()} faces, "
            f"{100 * (1 - face.mean()):.1f}% of samples on creases or in the smoothed field")
    # The topology's smoothed distance has |grad| under 1 in places, so the
    # faces above skip some of its surface. A voxel check has no such gap: on
    # a fine grid every solid voxel should rest on one of the five below it (a
    # 45 deg step per layer). What doesn't is where two 45 deg flanks meet in
    # a crown, rounded by the field's smoothing into a short flat ceiling.
    # Laser powder bed fusion bridges a short span unsupported: allowed where
    # every unsupported voxel is within BRIDGE mm of a supported one in its
    # layer (a span of 2 BRIDGE).
    d, _ = printed_grid()
    s = np.moveaxis(d < 0, 1, 0)
    p = np.pad(s, ((0, 0), (1, 1), (1, 1)))
    below = np.zeros_like(s)
    for da, db in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        below[1:] |= p[:-1, 1 + da:p.shape[1] - 1 + da, 1 + db:p.shape[2] - 1 + db]
    first = int(np.nonzero(s.any(axis=(1, 2)))[0][0])
    bad = s & ~below
    bad[:first + 1] = False
    span = 0.0
    for k in np.nonzero(bad.any(axis=(1, 2)))[0]:
        # a ceiling patch is bridged across its narrow way: twice the
        # farthest any of it lies from the patch's edge
        inner = ndimage.distance_transform_edt(np.pad(bad[k], 1), sampling=H_VOX)
        span = max(span, 2.0 * float(inner.max()))
    _assert(span <= 2.0 * BRIDGE, f"every solid voxel rests on one below it, bar crowns bridging under "
                                  f"{2 * BRIDGE:g} mm",
            f"{int(bad.sum())} unsupported of {int(s.sum())} at {H_VOX} mm ({bad.sum() * H_VOX ** 2:.0f} mm^2), "
            f"widest span {span:.1f} mm")


def _islands(solid):
    islands, tips = 0, 0
    filled = np.nonzero(solid.any(axis=(0, 2)))[0]
    for j in range(int(filled[0]) + 1 if len(filled) else solid.shape[1], solid.shape[1]):
        lab, n = ndimage.label(solid[:, j, :])
        if n == 0:
            continue
        below = ndimage.binary_dilation(solid[:, j - 1, :], iterations=1)
        held = set(np.unique(lab[below & (lab > 0)]).tolist())
        size = np.bincount(lab.ravel(), minlength=n + 1)
        for c in range(1, n + 1):
            if c not in held:
                if size[c] * H_VOX ** 2 <= TIP_AREA:
                    tips += 1
                else:
                    islands += 1
    return islands, tips


def test_islands_and_pockets():
    print("\nS6  No islands, no sealed pockets")
    d, _ = printed_grid()
    solid = d < 0
    # A layer's piece with nothing under it starts on powder. A point (the
    # tip of a downward cone, which the 45 deg fill hangs under the clevis
    # arms' ridge) starts on powder too, but as a point: one voxel is let
    # through, and counted.
    islands, tips = _islands(solid)
    _assert(islands == 0, "every layer of the printed bracket stands on the one below, bar downward tips",
            f"{islands} islands, {tips} tips of at most {TIP_AREA:g} mm^2 at {H_VOX} mm voxels")
    lab, n = ndimage.label(solid)
    _assert(n == 1, "the bracket is one piece", f"{n} piece(s)")
    void = ~solid
    lab, n = ndimage.label(void)
    outside = set(np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel(),
                                            lab[:, :, 0].ravel(), lab[:, :, -1].ravel()])).tolist())
    sealed = [c for c in range(1, n + 1) if c not in outside]
    _assert(not sealed, "every void reaches the outside (no trapped powder)", f"{len(sealed)} sealed pocket(s)")


def test_claim():
    print("\nS7  Against the machined bracket")
    c = E.compare(TOPO)
    E.print_report(c)
    p, b = c["printed"], c["baseline"]
    _assert(c["mass_ratio"] >= 2.0, "at least 2x lighter than the machined bracket",
            f"{p['mass']:.0f} g vs {b['mass']:.0f} g, {c['mass_ratio']:.2f}x")
    _assert(c["min_stiffness_ratio"] >= 1.0, "and at least as stiff in every load case",
            ", ".join(f"{k} {v:.2f}x" for k, v in c["stiffness_ratio"].items()))
    coarse = c["coarse"]["ratio"]
    _assert(min(coarse.values()) >= 1.0, f"still on {c['coarse']['cell']:g} mm voxels (the ratios move with the mesh)",
            ", ".join(f"{k} {v:.2f}x" for k, v in coarse.items()))
    _assert(c["peak"]["baseline"] >= 0.8 * E.ALLOWABLE,
            "the baseline is sized to its allowable, not oversized (within 20 %)",
            f"{c['peak']['baseline']:.0f} of {E.ALLOWABLE:.0f} MPa")
    _assert(c["peak"]["printed"] <= E.ALLOWABLE, "the printed bracket's peak stress is under the allowable",
            f"{c['peak']['printed']:.0f} vs {E.ALLOWABLE:.0f} MPa")
    _assert(c["peak"]["baseline"] <= E.ALLOWABLE, "so is the machined bracket's (a fair baseline)",
            f"{c['peak']['baseline']:.0f} vs {E.ALLOWABLE:.0f} MPa")
    conv = all(v["converged"] for k in ("printed", "baseline") for v in c[k]["cases"].values())
    _assert(conv, "every solve converged")


def test_lipschitz():
    print("\nS8  Lipschitz")
    n = 400_000 if WGSL else 60_000
    for o, label in PARTS:
        lo, hi = _bounds(o)
        P = RNG.uniform(lo - 3.0, hi + 3.0, (n, 3))
        D = RNG.normal(size=P.shape)
        D /= np.linalg.norm(D, axis=1)[:, None]
        h = 0.02
        r = np.abs(sdf(o, P + h * D) - sdf(o, P)) / h
        _assert(r.max() <= o.LIPSCHITZ * 1.001, f"{label}: |grad| <= {o.LIPSCHITZ}",
                f"max {r.max():.3f} over {len(P)} pairs")


def test_render_setup():
    print("\nS9  --render setup (save_image stubbed)")
    from fluidform.scene_renderer import Scene
    seen = {}

    def fake(self, path, **kw):
        seen.update(res=tuple(self.res), mode=self.render_mode, bbox=self.show_bbox, floor=self.show_floor,
                    bv=self.build_volume, bg=tuple(self.background_color), n=len(self.objects), kw=kw)

    orig = Scene.save_image
    Scene.save_image = fake
    try:
        for quick, res in ((False, (1600, 1000)), (True, (800, 500))):
            seen.clear()
            E.render("unused.png", quick=quick)
            ok = (seen.get("res") == res and seen.get("mode") == "full" and not seen.get("bbox", True)
                  and not seen.get("floor", True) and seen.get("bv") is None and max(seen.get("bg", (1,))) < 0.1)
            _assert(ok, f"{res[0]} x {res[1]}{' (quick)' if quick else ''}, full mode, dark, no floor or box",
                    f"{seen.get('n')} objects, {seen.get('kw')}")
    finally:
        Scene.save_image = orig


if __name__ == "__main__":
    for t in (test_parity, test_loads, test_optimisation, test_interfaces, test_overhang, test_islands_and_pockets,
              test_claim, test_lipschitz, test_render_setup):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
