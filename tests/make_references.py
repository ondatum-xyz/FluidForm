"""Write the reference values the Rust tests read, from FluidForm 42a0542 and scikit-image.

Run by hand when a shape is added: .venv/bin/python tests/make_references.py"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / ".ref/fluidform"), str(ROOT / "bench")]
from fluidform.ir import nodes as n  # noqa: E402
from fluidform.ir.numpy_eval import evaluate  # noqa: E402

OUT = ROOT / "tests/data"
rng = np.random.default_rng(7)


def text(t):
    """A tree as words: name, numbers, then children in brackets."""
    w = lambda *v: " ".join(str(int(x)) if isinstance(x, (bool, np.bool_)) else repr(x) for x in v)
    kids = lambda *c: " ".join(f"( {text(x)} )" for x in c)
    match t:
        case n.Sphere(): return "sphere " + w(t.radius)
        case n.Box(): return "box " + w(*t.half)
        case n.Cylinder(): return "cylinder " + w(t.radius, t.height)
        case n.Gyroid(): return "gyroid " + w(t.period, t.thickness, t.sheet, t.invert, t.coords)
        case n.Transform(): return "transform " + w(*t.center, *t.quat) + " " + kids(t.child)
        case n.Twist(): return "twist " + w(t.k, *t.pivot, t.axis) + " " + kids(t.child)
        case n.Union(): return "union " + w(t.k) + " " + kids(t.a, t.b)
        case n.Subtract(): return "subtract " + w(t.k) + " " + kids(t.a, t.b)
        case n.Intersect(): return "intersect " + w(t.k) + " " + kids(t.a, t.b)
    raise TypeError(t)


q = np.array([0.3, -0.5, 0.2, 0.7]); q = tuple(q / np.linalg.norm(q))
ball, box, rod = n.Sphere(1.5), n.Box((1.0, 0.75, 1.25)), n.Cylinder(0.6, 4.0)
moved = n.Transform(box, (0.5, -0.25, 0.3), q)
shapes = {
    "sphere": ball, "box": box, "cylinder": rod, "transform": moved,
    # halves and quarters, so that d1 - d2 lands exactly on the blend's ends
    "sharp_union": n.Union(ball, box, 0.0), "negative_k": n.Union(ball, box, -0.5), "tiny_k": n.Subtract(ball, box, 1e-300),
    "union": n.Union(box, n.Transform(box, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), 0.5),
    "subtract": n.Subtract(box, n.Transform(box, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), 0.5),
    "intersect": n.Intersect(box, n.Transform(box, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)), 0.5),
    "sharp_subtract": n.Subtract(ball, rod, 0.0), "sharp_intersect": n.Intersect(ball, rod, 0.0),
}
for axis in (0, 1, 2):
    shapes[f"twist_{axis}"] = n.Twist(box, 0.7, (0.1, 0.2, -0.3), axis)
for sheet in (False, True):
    for invert in (False, True):
        for coords in (0, 1, 2):
            shapes[f"gyroid_{int(sheet)}{int(invert)}{coords}"] = n.Gyroid(1.3, 0.4, sheet, invert, coords)
shapes["part"] = n.Subtract(n.Union(n.Twist(moved, 0.4, (0, 0, 0), 1), n.Transform(rod, (0.2, 0, 0), q), 0.3),
                            n.Intersect(n.Gyroid(0.9, 0.3), n.Sphere(1.1), 0.05), 0.1)

g = np.arange(-2.0, 2.01, 0.25)
P = np.concatenate([
    np.stack(np.meshgrid(g, g[::4], g[::2], indexing="ij"), -1).reshape(-1, 3), rng.uniform(-3, 3, (1500, 3)),
    rng.normal(0, 1, (200, 3)) * 10.0 ** rng.uniform(-12, 12, (200, 1)),
])
odd = [0.0, -0.0, np.nan, np.inf, -np.inf, 1e-320, 1e200, 1.0]
P = np.concatenate([P, np.stack(np.meshgrid(odd, odd, odd, indexing="ij"), -1).reshape(-1, 3)])
P.T.astype("<f8").tofile(OUT / "points.f64")
lines = []
with np.errstate(all="ignore"):
    for name, t in shapes.items():
        evaluate(t, P).astype("<f8").tofile(OUT / f"{name}.f64")
        lines.append(f"{name}: {text(t)}")
(OUT / "shapes.txt").write_text("\n".join(lines) + "\n")

# The manifold: its WGSL, its parameters, and its NumPy twin at points in and near it.
from shapes2 import manifold  # noqa: E402
em, k, lo, hi = manifold()
c = em.Manifold
(OUT / "manifold.body.wgsl").write_text(c.WGSL.replace("PFX_", "u_"))
(OUT / "manifold.helpers.wgsl").write_text(c.HELPERS.replace("PFX_", "u_"))
k.astype("<f8").tofile(OUT / "manifold.params.f64")
Q = rng.uniform(lo - 5, hi + 5, (12000, 3))
np.concatenate([Q.T.ravel(), em.manifold_sdf(Q, k)]).astype("<f8").tofile(OUT / "manifold.values.f64")

# Marching cubes: a smooth grid, and noise, which meets every ambiguous case.
from skimage.measure import marching_cubes  # noqa: E402
x, y, z = np.meshgrid(np.linspace(-2, 2, 23), np.linspace(-2, 2, 19), np.linspace(-2, 2, 27), indexing="ij")
grids = {"smooth": evaluate(shapes["part"], np.stack([x, y, z], -1).reshape(-1, 3)).reshape(x.shape),
         "noise": rng.normal(size=(17, 21, 14)), "ties": rng.integers(-1, 2, (15, 13, 16)).astype(float)}
for name, d in grids.items():
    d = d.astype("<f4")
    v, f, nrm, _ = marching_cubes(d, 0.0)
    v0, f0, *_ = marching_cubes(d, 0.0, allow_degenerate=False)
    with open(OUT / f"mc_{name}.bin", "wb") as o:
        np.array([*d.shape, len(v), len(f), len(v0), len(f0)], "<u4").tofile(o)
        for a, t in ((d, "<f4"), (v, "<f4"), (f, "<u4"), (nrm, "<f4"), (v0, "<f4"), (f0, "<u4")):
            a.astype(t).tofile(o)
print(len(P), "points,", len(shapes), "shapes")
