"""Shared helpers for the representation study (question: what should hold the geometry).
Never writes grids or meshes to disk. Run with the integration worktree on PYTHONPATH."""
import json, math, os, resource, sys, time
import numpy as np

REPO = "/Users/joshuagibbins/Documents/Coding/FluidForm/.claude/worktrees/next-steps-integ"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "Examples", "Advanced"))
HERE = os.path.dirname(os.path.abspath(__file__))

from fluidform import Box, Cylinder, Sphere, Gyroid   # noqa: E402
from fluidform.ir import wgsl_run, numpy_eval          # noqa: E402
from fluidform import scene_sampling                    # noqa: E402


def emit(name, **row):
    row = {"t": time.strftime("%H:%M:%S"), **row}
    with open(os.path.join(HERE, name + ".jsonl"), "a") as fh:
        fh.write(json.dumps(row, default=float) + "\n")
    print(json.dumps(row, default=float), flush=True)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30   # bytes on macOS


def free_gb():
    s = os.statvfs("/System/Volumes/Data")
    return s.f_bavail * s.f_frsize / 2 ** 30


def guard():
    f = free_gb()
    if f < 4.0:
        print(f"STOP: only {f:.1f} GB free", flush=True)
        sys.exit(3)
    if rss_gb() > 14.0:
        print(f"STOP: peak RSS {rss_gb():.1f} GB", flush=True)
        sys.exit(4)


def quat(axis, deg):
    a = np.asarray(axis, float); a /= np.linalg.norm(a)
    s = math.sin(math.radians(deg) / 2)
    return (a[0] * s, a[1] * s, a[2] * s, math.cos(math.radians(deg) / 2))


class Case:
    """objects (their union is the field), a box, and whether the field is a true distance."""
    def __init__(self, name, objects, lo, hi, exact):
        self.name, self.objects, self.exact = name, objects, exact
        self.lo, self.hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        self.trees = [o.to_ir() for o in objects]

    def f64(self, pts):
        """Union on NumPy float64: the reference formula."""
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        out = None
        for t in self.trees:
            v = np.concatenate([np.asarray(numpy_eval.evaluate(t, pts[a:a + 500_000]), np.float64)
                                for a in range(0, len(pts), 500_000)]) if len(pts) else np.zeros(0)
            out = v if out is None else np.minimum(out, v)
        return out

    def gpu(self, pts):
        pts = np.asarray(pts, np.float32).reshape(-1, 3)
        out = None
        for t in self.trees:
            inst = wgsl_run.compile(t)
            v = np.concatenate([np.asarray(inst.evaluate(pts[a:a + 4_000_000]), np.float32)
                                for a in range(0, len(pts), 4_000_000)])
            out = v if out is None else np.minimum(out, v)
        return out

    def grad64(self, pts, eps=1e-4):
        g = np.empty((len(pts), 3))
        for a in range(3):
            d = np.zeros(3); d[a] = eps
            g[:, a] = (self.f64(pts + d) - self.f64(pts - d)) / (2 * eps)
        return g

    def grid_spec(self, n):
        """Cubic voxels, n vertex samples along the longest axis: (origin, h, shape, gmax)."""
        size = self.hi - self.lo
        h = size.max() / (n - 1)
        shape = tuple(int(math.ceil(s / h - 1e-9)) + 1 for s in size)
        gmax = self.lo + (np.array(shape) - 1) * h
        return self.lo.copy(), h, shape, gmax

    def sample(self, n, backend="wgsl"):
        o, h, shape, gmax = self.grid_spec(n)
        if backend == "wgsl":
            d, _ = wgsl_run.sample_grid_union(self.trees, list(range(len(self.trees))), o, (h, h, h), shape)
            return d.reshape(shape), o, h, gmax
        ijk = np.stack(np.meshgrid(*[np.arange(s) for s in shape], indexing="ij"), -1).reshape(-1, 3)
        return self.f64(o + ijk * h).astype(np.float32).reshape(shape), o, h, gmax


def cases(which=None):
    out = {}
    def add(name, make):
        if which is None or name in which:
            out[name] = make()
    add("sphere", lambda: Case("sphere", [Sphere((0, 0, 0), 20.0)], (-25,) * 3, (25,) * 3, True))
    def bracket():
        b = Box((0, 0, 0), (20, 12, 8), orientation=quat((1, 2, 3), 25))
        b.subtraction(Cylinder(6.0, 60.0, center=(6, 0, 0), orientation=quat((1, 2, 3), 25)), k=0.0)
        b.union(Cylinder(4.0, 40.0, center=(-10, 0, 0), orientation=quat((0, 0, 1), 60)), k=0.0)
        return Case("bracket", [b], (-25,) * 3, (25,) * 3, True)
    add("bracket", bracket)
    def gyroid():
        g = Gyroid(period=8.0, thickness=0.3, lattice_type="skeletal")
        g.intersection(Sphere((0, 0, 0), 20.0), k=0.0)
        return Case("gyroid", [g], (-25,) * 3, (25,) * 3, False)
    add("gyroid", gyroid)
    def hx():
        import example_heat_exchanger as ex
        d = ex.design()
        parts = [ex.HeatExchangerPart(ex._WALL, d), ex.HeatExchangerPart(ex._HOUSING, d)]
        los, his = [], []
        for p in parts:
            lo, hi = p.sdf_bounds()
            c = np.asarray(p.center, float)
            los.append(np.asarray(lo) + c); his.append(np.asarray(hi) + c)
        lo, hi = np.min(los, 0), np.max(his, 0)
        pad = 0.02 * (hi - lo).max()
        return Case("hx", parts, lo - pad, hi + pad, False)
    add("hx", hx)
    def hxwall():
        import example_heat_exchanger as ex
        d = ex.design()
        p = ex.HeatExchangerPart(ex._WALL, d)
        lo, hi = p.sdf_bounds(); c = np.asarray(p.center, float)
        lo, hi = np.asarray(lo) + c, np.asarray(hi) + c
        pad = 0.02 * (hi - lo).max()
        return Case("hxwall", [p], lo - pad, hi + pad, False)
    add("hxwall", hxwall)
    return out


def trilinear(grid, gmin, h, pts, smooth=False):
    """Plain (or smoothstep) trilinear lookup, clamped to the grid. float64 weights."""
    res = np.array(grid.shape)
    gp = (np.asarray(pts, np.float64) - gmin) / h
    b = np.clip(np.floor(gp).astype(np.int64), 0, res - 2)
    f = np.clip(gp - b, 0.0, 1.0)
    if smooth:
        f = f * f * (3 - 2 * f)
    i, j, k = b[:, 0], b[:, 1], b[:, 2]
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    g = grid
    c00 = g[i, j, k] * (1 - fx) + g[i + 1, j, k] * fx
    c10 = g[i, j + 1, k] * (1 - fx) + g[i + 1, j + 1, k] * fx
    c01 = g[i, j, k + 1] * (1 - fx) + g[i + 1, j, k + 1] * fx
    c11 = g[i, j + 1, k + 1] * (1 - fx) + g[i + 1, j + 1, k + 1] * fx
    return (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz


def lookup(mode, grid, gmin, gmax, h, detail=None):
    """pts -> value. 'tri' plain trilinear, 'smooth' the scene grid's lookup
    (scene_sampling.grid_values), 'detail' the same with the detail layer."""
    if mode == "tri":
        return lambda p: trilinear(grid, gmin, h, p)
    if mode == "smooth":
        return lambda p: scene_sampling.grid_values(grid, gmin, gmax, p).astype(np.float64)
    if mode == "detail":
        return lambda p: scene_sampling.grid_values(grid, gmin, gmax, p, detail).astype(np.float64)
    raise ValueError(mode)


def crossing_cells(grid):
    """Indices of cells whose eight corners are not all one sign."""
    neg = grid < 0
    s = np.zeros(tuple(n - 1 for n in grid.shape), np.uint8)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                s += neg[i:i + s.shape[0], j:j + s.shape[1], k:k + s.shape[2]]
    return np.argwhere((s > 0) & (s < 8))


def grid_surface_points(g, grid, gmin, h, n, rng):
    """Points on the zero set of lookup ``g``: in random crossing cells, a random
    axis-parallel line across the cell, bisected where g changes sign along it."""
    cells = crossing_cells(grid)
    if len(cells) == 0:
        return np.zeros((0, 3)), 0
    pick = cells[rng.integers(0, len(cells), 3 * n)]
    ax = rng.integers(0, 3, len(pick))
    uv = rng.random((len(pick), 3)) * 0.998 + 0.001
    a = uv.copy(); b = uv.copy()
    a[np.arange(len(pick)), ax] = 0.001
    b[np.arange(len(pick)), ax] = 0.999
    pa, pb = gmin + (pick + a) * h, gmin + (pick + b) * h
    va, vb = g(pa), g(pb)
    ok = (va < 0) != (vb < 0)
    pa, pb, va = pa[ok][:n], pb[ok][:n], va[ok][:n]
    for _ in range(26):
        pm = 0.5 * (pa + pb)
        vm = g(pm)
        left = (vm < 0) == (va < 0)
        pa = np.where(left[:, None], pm, pa); va = np.where(left, vm, va)
        pb = np.where(left[:, None], pb, pm)
    return 0.5 * (pa + pb), len(cells)


def true_surface_points(case, n, h, rng, band=1.0):
    """Points on the formula's zero set: uniform points within ``band`` voxels of it, then Newton steps."""
    got = []
    tries = 0
    while sum(len(x) for x in got) < n and tries < 40:
        tries += 1
        p = case.lo + rng.random((2_000_000, 3)) * (case.hi - case.lo)
        v = case.gpu(p)
        p = p[np.abs(v) < band * h].astype(np.float64)
        for _ in range(6):
            f = case.f64(p); gr = case.grad64(p)
            g2 = np.maximum((gr ** 2).sum(1), 1e-12)
            p = p - (f / g2)[:, None] * gr
        f = case.f64(p)
        keep = np.abs(f) < 1e-5
        keep &= np.all((p > case.lo + h) & (p < case.hi - h), axis=1)
        # a real boundary: the sign changes across it (two parts that only touch give f = 0 with no solid/void change)
        gr = case.grad64(p)
        nrm = gr / np.maximum(np.linalg.norm(gr, axis=1, keepdims=True), 1e-9)
        keep &= (case.f64(p + 0.02 * nrm) > 0) & (case.f64(p - 0.02 * nrm) < 0)
        got.append(p[keep])
    p = np.concatenate(got)[:n]
    return p


def stats(d, h):
    d = np.abs(np.asarray(d, np.float64))
    if len(d) == 0:
        return {"n": 0}
    q = lambda x: float(np.percentile(d, x))
    return {"n": int(len(d)), "mean_mm": float(d.mean()), "rms_mm": float(np.sqrt((d ** 2).mean())),
            "p50_mm": q(50), "p95_mm": q(95), "p99_mm": q(99), "max_mm": float(d.max()),
            "mean_vox": float(d.mean() / h), "p95_vox": q(95) / h, "p99_vox": q(99) / h, "max_vox": float(d.max() / h),
            "frac_gt_half_vox": float((d > 0.5 * h).mean()), "frac_gt_1_vox": float((d > h).mean())}


def first_order_distance(case, p):
    """|f| / |grad f| at p from the float64 formula: the distance to the true surface, to first order."""
    f = case.f64(p)
    gn = np.linalg.norm(case.grad64(p), axis=1)
    return np.abs(f) / np.maximum(gn, 1e-3), gn


def shoot(fn, p, direction, h, reach=2.0, steps=81):
    """Distance from each point to the nearest sign change of ``fn`` along +-direction, searched to
    ``reach`` voxels in ``steps`` samples and placed by linear interpolation. Returns (distance, found):
    points with no sign change in reach get distance = reach * h and found False. Works for fields that
    are not distances (flat or understated), where |f| / |grad f| does not."""
    d = np.asarray(direction, np.float64)
    nrm = np.linalg.norm(d, axis=1, keepdims=True)
    d = np.where(nrm > 1e-9, d / np.maximum(nrm, 1e-9), np.array([1.0, 0.0, 0.0]))
    s = np.linspace(-reach * h, reach * h, steps)
    pts = (p[:, None, :] + s[None, :, None] * d[:, None, :]).reshape(-1, 3)
    v = np.asarray(fn(pts), np.float64).reshape(len(p), steps)
    neg = v < 0
    ch = neg[:, 1:] != neg[:, :-1]
    a, b = v[:, :-1], v[:, 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        root = s[:-1] + (s[1] - s[0]) * a / (a - b)
    root = np.where(ch, np.abs(root), np.inf)
    dist = root.min(1)
    found = np.isfinite(dist)
    return np.where(found, dist, reach * h), found


def shoot_stats(dist, found, h):
    st = stats(dist, h)
    st["frac_no_surface_within_2_vox"] = float((~found).mean()) if len(found) else 0.0
    return st
