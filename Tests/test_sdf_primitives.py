"""
Tests/test_sdf_primitives.py
============================
The library's shapes at points worked out by hand: each class, evaluated on
NumPy, is negative at the interior points, positive at the exterior ones and
zero on the surface. `test_sdf_ir_nodes.py` compares the same classes with
frozen reference values and WGSL; this is the check that needs no reference.

Run standalone:
    python Tests/test_sdf_primitives.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform.infills import GridLattice, Gyroid
from fluidform.primitives import (Box, Capsule, Cone, CutHollowSphere, CutSphere, Cylinder, DeathStar, Pipe, RoundCone,
                                  SolidAngle, Sphere, Torus, TriangularPrism, Vesica)
from Tests._checks import check, finish

O = (0.0, 0.0, 0.0)

# name: (shape, interior points, exterior points, surface points)
CASES = {
    "Box": (Box(O, (5, 5, 5)),
            [(0, 0, 0), (4, 0, 0), (0, 4, 0), (4, 4, 4)], [(6, 0, 0), (0, 6, 0), (-6, 0, 0), (10, 10, 10)],
            [(5, 0, 0), (0, 5, 0), (0, 0, 5), (-5, 0, 0)]),
    "Box off centre": (Box((10, 10, 10), (5, 5, 5)),
                       [(10, 10, 10), (14, 10, 10)], [(0, 0, 0), (20, 20, 20)], [(15, 10, 10), (10, 15, 10)]),
    "Sphere": (Sphere(O, 5),
               [(0, 0, 0), (3, 0, 0), (0, 4, 0), (2, 2, 2)], [(6, 0, 0), (0, 6, 0), (10, 10, 10)],
               [(5, 0, 0), (0, 5, 0), (0, 0, 5), (-5, 0, 0)]),
    "Sphere off centre": (Sphere((3, 0, 0), 5), [(3, 0, 0), (7, 0, 0)], [(20, 0, 0), (-5, 0, 0)], [(8, 0, 0), (-2, 0, 0)]),
    "Cylinder": (Cylinder(3, 10),
                 [(0, 0, 0), (2, 0, 0), (0, 4, 0), (2, 4, 0)], [(4, 0, 0), (0, 6, 0), (3.5, 0, 3.5)],
                 [(3, 0, 0), (0, 5, 0), (-3, 0, 0), (0, -5, 0)]),
    "Torus": (Torus(O, 5, 1), [(5.5, 0, 0), (4.5, 0, 0), (5, 0.5, 0)], [(0, 0, 0), (0, 5, 0), (10, 0, 0)],
              [(6, 0, 0), (4, 0, 0), (5, 1, 0)]),
    "Capsule": (Capsule(8, 2), [(0, 0, 0), (1, 4, 0), (0, -4, 1)], [(3, 0, 0), (0, 8, 0), (0, -8, 0)],
                [(2, 0, 0), (0, 6, 0), (0, -6, 0)]),
    "Cone (to a point)": (Cone(4, 0, 10), [(0, 0, 0), (1, -3, 0)], [(5, 0, 0), (0, 6, 0), (0, -6, 0)],
                          [(4, -5, 0), (0, -5, 0), (2, 0, 0), (0, 5, 0)]),
    "Cone (truncated)": (Cone(4, 2, 10), [(0, 0, 0), (1, 0, 0), (0, -4, 0)], [(5, 0, 0), (0, 6, 0), (0, -6, 0)],
                         [(2, 5, 0), (4, -5, 0), (3, 0, 0)]),
    "Pipe (radius is mid-wall)": (Pipe(10, 5, 1), [(5, 0, 0), (5.3, 0, 0), (4.7, 0, 0), (5, 3, 0)],
                                  [(0, 0, 0), (10, 0, 0), (5, 6, 0)], [(4.5, 0, 0), (5.5, 0, 0), (5, 5, 0)]),
    "TriangularPrism": (TriangularPrism(O, 5, 8), [(0, -1, 0), (0, 0, 0), (0, 0, 2)], [(6, 0, 0), (0, 6, 0), (0, 0, 5)],
                        [(0, 0, 4), (0, -2.5, 0), (0, 5, 0)]),
    "CutSphere (hemisphere)": (CutSphere(O, 5, 0), [(0, 1, 0), (0, 3, 0), (3, 1, 0)], [(0, -1, 0), (6, 0, 0), (0, 6, 0)],
                               [(5, 0, 0), (0, 5, 0), (0, 0, 0)]),
    "CutHollowSphere": (CutHollowSphere(O, 5, 2, 0.3), [(5, 0, 0), (5.1, 0, 0), (4.8, 0, 0)],
                        [(10, 0, 0), (0, 10, 0), (0, 0, 0)], [(5.3, 0, 0), (4.7, 0, 0), (0, -5.3, 0)]),
    "SolidAngle": (SolidAngle(O, 5, math.pi / 4), [(0, 4, 0), (0, 3, 0)], [(5, 0, 0), (0, -1, 0), (6, 3, 0)],
                   [(0, 5, 0), (2, 2, 0)]),
    "RoundCone": (RoundCone(O, 3, 1, 10), [(0, 0, 0), (0, 4, 0), (0, -4, 0)], [(10, 0, 0), (0, 9, 0), (0, -9, 0)],
                  [(0, -8, 0), (0, 6, 0)]),
    "DeathStar": (DeathStar(O, 5, 3, 4), [(-4, 0, 0), (0, 0, 0), (-3, 0, 0)], [(8, 0, 0), (0, 7, 0), (-7, 0, 0), (4, 0, 0)],
                  [(-5, 0, 0), (0, 5, 0), (1, 0, 0)]),
    "Vesica": (Vesica(O, 5, 2), [(0, 0, 0), (0, 1, 0), (0, -1, 0)], [(0, 6, 0), (0, -6, 0), (6, 0, 0)],
               [(3, 0, 0), (0, math.sqrt(21), 0)]),
    "Gyroid": (Gyroid(10, 0.5), [(0, 0, 0), (5, 5, 5)], [(2.5, 2.5, 0)], []),
    # GridLattice is always skeletal; a lattice_type passed to it used to raise (issue #28).
    "GridLattice": (GridLattice(10, 1, lattice_type="skeletal"), [(0, 0, 0)], [(5, 5, 5)], []),
}

A, B = (-3, 0, 0), (3, 0, 0)
CASES |= {
    "union": (Sphere(A, 4).union(Sphere(B, 4), k=0), [A, B, O], [(0, 4, 0)], [(-7, 0, 0), (7, 0, 0)]),
    "subtraction": (Sphere(A, 4).subtraction(Sphere(B, 4), k=0), [A], [B, O], [(-7, 0, 0), (-1, 0, 0)]),
    "intersection": (Sphere(A, 4).intersection(Sphere(B, 4), k=0), [O], [A, B], [(1, 0, 0), (-1, 0, 0)]),
}


def at(shape, pts):
    return shape.evaluate(np.array(pts, float).reshape(-1, 3))


def test_known_points():
    print("Known points")
    for name, (shape, inside, outside, surface) in CASES.items():
        i, o, s = at(shape, inside), at(shape, outside), at(shape, surface)
        check(name, (i < 0).all() and (o > 0).all() and (abs(s) < 1e-6).all(),
              f"inside {i.round(4)}, outside {o.round(4)}, surface {s.round(7)}")


def test_centre_depth():
    print("The depth at the centre is the distance to the nearest face")
    for name, shape, want in (("Sphere", Sphere(O, 7), -7), ("Box", Box(O, (3, 5, 7)), -3), ("Cylinder", Cylinder(3, 10), -3)):
        d = at(shape, O)[0]
        check(name, abs(d - want) < 1e-9, f"{d}")


if __name__ == "__main__":
    test_known_points()
    test_centre_depth()
    sys.exit(finish())
