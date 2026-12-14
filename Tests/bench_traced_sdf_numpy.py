"""Traced SDF formulas (Docs/plans/traced_sdf_spike.md): NumPy evaluation time of the converted
nodes, before vs after, in one process, alternating call by call. ``python ... . /tmp/base 40 Sphere Box``
times only the named rows.

    git archive origin/main fluidform | tar -x -C /tmp/base && mv /tmp/base/fluidform /tmp/base/fluidform_base
    python Tests/bench_traced_sdf_numpy.py . /tmp/base 40
"""
import sys, time
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import numpy as np
from fluidform.ir import nodes as nn, numpy_eval as ne
from fluidform_base.ir import nodes as nb, numpy_eval as be
Q = (0.0, np.sin(0.4), 0.0, np.cos(0.4))


def cases(n):
    return {"Torus": n.Torus(1.0, 0.3), "Cylinder": n.Cylinder(0.8, 1.5), "Pipe": n.Pipe(1.5, 0.8, 0.2),
            "RoundedBox": n.RoundedBox((0.8, 0.5, 0.6), 0.1), "Ellipsoid": n.Ellipsoid((1.0, 0.5, 0.7)),
            "RoundedCylinder": n.RoundedCylinder(0.8, 0.1, 1.5), "Link": n.Link(0.5, 0.6, 0.15),
            "TriangularPrism": n.TriangularPrism(0.8, 1.2), "Helix": n.Helix(0.8, 2.0, 0.5, 0.1),
            "SolidAngle": n.SolidAngle(1.0, 0.6), "CutHollowSphere": n.CutHollowSphere(1.0, 0.3, 0.1),
            "DeathStar": n.DeathStar(1.0, 0.8, 0.9), "Vesica": n.Vesica(1.0, 0.6),
            "Union (hard)": n.Union(n.Sphere(1.0), n.Sphere(0.5), 0.0),
            "Union (smooth)": n.Union(n.Sphere(1.0), n.Sphere(0.5), 0.2),
            "Subtract (hard)": n.Subtract(n.Sphere(1.0), n.Sphere(0.5), 0.0),
            "Subtract (smooth)": n.Subtract(n.Sphere(1.0), n.Sphere(0.5), 0.2),
            "Intersect (hard)": n.Intersect(n.Sphere(1.0), n.Sphere(0.5), 0.0),
            "Intersect (smooth)": n.Intersect(n.Sphere(1.0), n.Sphere(0.5), 0.2),
            "Transform (of a Sphere)": n.Transform(n.Sphere(1.0), (0.1, 0.2, 0.3), Q),
            "Thread (external)": n.Thread(1.0, 1.5, 0.3, 0.02, 0.15, True),
            "Thread (internal)": n.Thread(1.0, 1.5, 0.3, 0.02, 0.15, False),
            # E2.2
            "Sphere": n.Sphere(1.0), "Box": n.Box((0.8, 0.5, 1.1)), "Slab": n.Slab(0.4),
            "RoundCone": n.RoundCone(0.9, 0.3, 1.6), "Cone": n.Cone(1.0, 0.4, 1.8),
            "Pyramid": n.Pyramid(1.6, 1.4), "HexPrism": n.HexPrism(0.9, 1.4),
            "Octahedron": n.Octahedron(1.3), "CutSphere": n.CutSphere(1.2, 0.4),
            # E2.3
            "Gyroid": n.Gyroid(1.6, 0.3), "Gyroid (sheet, cylindrical)": n.Gyroid(1.6, 0.3, True, False, 1),
            "Gyroid (polar)": n.Gyroid(1.6, 0.3, False, False, 2), "GyroidShell": n.GyroidShell(1.6, 0.3),
            "SchwarzP": n.SchwarzP(1.6, 0.3), "SchwarzD": n.SchwarzD(1.6, 0.3), "Lidinoid": n.Lidinoid(1.6, 0.3),
            "Neovius": n.Neovius(1.6, 0.3), "FischerKoch": n.FischerKoch(1.6, 0.3), "SplitP": n.SplitP(1.6, 0.3),
            "GridLattice (axes)": n.GridLattice(1.4, 0.12, 0, 0),
            "GridLattice (both, polar)": n.GridLattice(1.4, 0.12, 2, 2),
            "CurvilinearGyroid (cylindrical)": n.CurvilinearGyroid(1.6, 0.3, 6.0, 5.0, 0.3, 0.3, 0.45, 0.25, 2),
            "CurvilinearGyroid (blended)": n.CurvilinearGyroid(1.6, 0.3, 6.0, 5.0, 0.3, 0.3, 0.45, 0.25, 7),
            # E2.4 (each of a Sphere, so the row is the operator's own cost plus one sphere)
            "Twist": n.Twist(n.Sphere(1.0), 0.6, (0.1, -0.2, 0.3), 1),
            "Shear": n.Shear(n.Sphere(1.0), (0.1, -0.2, 0.3, 0.15, -0.25, 0.2), (0.2, 0.1, -0.1)),
            "Bend": n.Bend(n.Sphere(1.0), 0.5, (0.1, 0.0, 0.2)),
            "Bend (k = 0)": n.Bend(n.Sphere(1.0), 0.0, (0.1, 0.0, 0.2)),
            "Tile (infinite, one axis)": n.Tile(n.Sphere(0.3), (1.2, 0.0, 0.0), (-1.0, -1.0, -1.0)),
            "Tile (finite, three axes)": n.Tile(n.Sphere(0.3), (1.0, 1.1, 1.3), (1.5, 0.0, 2.0)),
            "PatternLinear": n.PatternLinear(n.Sphere(0.3), (1.0, 2.0, -0.5), 0.9, 5.0),
            "PatternGrid": n.PatternGrid(n.Sphere(0.3), (0.9, 1.1, 1.3), (3.0, 2.0, 1.0)),
            "PatternCircular": n.PatternCircular(n.Transform(n.Sphere(0.3), (1.2, 0.0, 0.0)), 5.0),
            "Shell": n.Shell(n.Sphere(1.0), 0.05),
            # E2.5 (Roughen keeps its loop; its noise is the formula)
            "GizmoAxes": n.GizmoAxes(1.5, 0.08),
            "FractalTree": n.FractalTree(2, True, 0.2, 2.2, 1.9, 0.25, 0.1, 0.5, 0.5, ((0.6, 0.4, 0.0), (0.0, 0.4, 0.5)),
                                         (0.2, 0.14), ((-2.0, -2.5, -2.0), (2.0, 2.5, 2.0))),
            "Roughen (4 octaves, of a Sphere)": n.Roughen(n.Sphere(1.0), 1.0, 0.1, 4.0)}


A, B = cases(nb), cases(nn)
if len(sys.argv) > 4:
    A = {k: v for k, v in A.items() if k in sys.argv[4:]}
pts = np.random.default_rng(7).uniform(-2.0, 2.0, (2_000_000, 3))
R = int(sys.argv[3])
res = {}
for k in A:
    ta, tb = [], []
    for _ in range(R):
        t0 = time.perf_counter(); be.evaluate(A[k], pts); ta.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); ne.evaluate(B[k], pts); tb.append(time.perf_counter() - t0)
    va, vb = be.evaluate(A[k], pts), ne.evaluate(B[k], pts)
    res[k] = (min(ta), min(tb), float(np.median(ta)), float(np.median(tb)), bool(np.array_equal(va, vb, equal_nan=True)))
print("| Node | before, best (ms) | after, best (ms) | change (best) | change (median) | bitwise equal |")
print("|---|---:|---:|---:|---:|:-:|")
for k, (a, b, ma, mb, eq) in res.items():
    print(f"| {k} | {a*1e3:.1f} | {b*1e3:.1f} | {100*(b/a-1):+.1f}% | {100*(mb/ma-1):+.1f}% | {'yes' if eq else 'NO'} |")
ta = sum(v[0] for v in res.values()); tb = sum(v[1] for v in res.values())
print(f"| **Total** | {ta*1e3:.0f} | {tb*1e3:.0f} | {100*(tb/ta-1):+.1f}% | | |")
