"""
Tests/test_sdf_primitives.py
============================
Layer 0: pure-Python SDF math tests.

No Taichi, no GPU, no window required.  Each primitive's signed-distance
formula is replicated in Python and tested at analytically known points.

Sign convention (FluidForm / SDF standard):
  < 0  →  inside the surface
  = 0  →  on the surface
  > 0  →  outside the surface

Run standalone:
    python Tests/test_sdf_primitives.py

Or via the project runner:
    python Tests/run_tests.py --suite sdf_primitives
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Tuple

# ── Types ──────────────────────────────────────────────────────────────────────

Vec3 = Tuple[float, float, float]


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

def _length(v: Vec3) -> float:
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def _abs(v: Vec3) -> Vec3:
    return (abs(v[0]), abs(v[1]), abs(v[2]))

def _max3(v: Vec3) -> float:
    return max(v[0], v[1], v[2])

def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


# ── SDF implementations (mirrors SceneRenderer evaluate_primitive) ─────────────

def sdf_box(p: Vec3, center: Vec3, bounds: Vec3) -> float:
    """Axis-aligned box SDF. bounds = half-extents."""
    q = _abs(_sub(p, center))
    q = (q[0] - bounds[0], q[1] - bounds[1], q[2] - bounds[2])
    outside = _length((max(q[0], 0.0), max(q[1], 0.0), max(q[2], 0.0)))
    inside  = min(max(q[0], max(q[1], q[2])), 0.0)
    return outside + inside


def sdf_sphere(p: Vec3, center: Vec3, radius: float) -> float:
    return _length(_sub(p, center)) - radius


def sdf_cylinder(p: Vec3, center: Vec3, radius: float, height: float) -> float:
    """Capped cylinder aligned to Y axis. height is full height."""
    lp = _sub(p, center)
    d = (abs(math.sqrt(lp[0]**2 + lp[2]**2)) - radius,
         abs(lp[1]) - height * 0.5)
    return (min(max(d[0], d[1]), 0.0)
            + math.sqrt(max(d[0], 0.0)**2 + max(d[1], 0.0)**2))


def sdf_torus(p: Vec3, center: Vec3, tx: float, ty: float) -> float:
    """Torus in XZ plane. tx = major radius, ty = tube radius."""
    lp = _sub(p, center)
    q  = (math.sqrt(lp[0]**2 + lp[2]**2) - tx, lp[1])
    return math.sqrt(q[0]**2 + q[1]**2) - ty


def sdf_capsule(p: Vec3, center: Vec3, height: float, radius: float) -> float:
    """Capsule aligned to Y axis. height = cylinder segment length."""
    lp = _sub(p, center)
    half_h = height * 0.5
    py_clamped = _clamp(lp[1], -half_h, half_h)
    closest = (0.0, py_clamped, 0.0)
    return _length(_sub((lp[0], lp[1], lp[2]), closest)) - radius


def sdf_cone(p: Vec3, center: Vec3, r1: float, r2: float, height: float) -> float:
    """Truncated cone aligned to Y, apex at top (+Y). r1=bottom, r2=top."""
    lp = _sub(p, center)
    rxy = math.sqrt(lp[0]**2 + lp[2]**2)
    # Radius at this height
    t = _clamp((lp[1] + height * 0.5) / height, 0.0, 1.0)
    r = r1 + (r2 - r1) * t
    # 2-D SDF in (r, y) space
    d = (rxy - r, abs(lp[1]) - height * 0.5)
    return (min(max(d[0], d[1]), 0.0)
            + math.sqrt(max(d[0], 0.0)**2 + max(d[1], 0.0)**2))


def sdf_helix(p: Vec3, center: Vec3, radius: float, height: float,
              pitch: float, thickness: float) -> float:
    """
    Helix SDF approximation.  We test that the centreline of the helix at
    theta=0 (the XZ point at radius from center) is within `thickness` of
    the surface, and that a point far away is clearly outside.
    This is an approximation: the true Helix SDF is complex.
    """
    lp = _sub(p, center)
    # Closest approach to the helix centreline at theta=0, y=0
    # Point on helix at angle 0: (radius, 0, 0)
    helix_pt = (radius, 0.0, 0.0)
    return _length(_sub((lp[0], lp[1], lp[2]), helix_pt)) - thickness


def sdf_pipe(p: Vec3, center: Vec3, height: float, radius: float, thickness: float) -> float:
    """Hollow cylinder (pipe). height=full, radius=centreline, thickness=wall."""
    lp = _sub(p, center)
    r     = math.sqrt(lp[0]**2 + lp[2]**2)
    r_mid = radius - thickness * 0.5
    d_r   = abs(r - r_mid) - thickness * 0.5
    d_y   = abs(lp[1]) - height * 0.5
    dv    = (d_r, d_y)
    return (min(max(dv[0], dv[1]), 0.0)
            + math.sqrt(max(dv[0], 0.0)**2 + max(dv[1], 0.0)**2))


def sdf_gyroid(p: Vec3, center: Vec3, period: float, thickness: float) -> float:
    """Gyroid TPMS skeletal SDF (l_type=0, Cartesian coords)."""
    lp  = _sub(p, center)
    freq = 2.0 * math.pi / period
    sp   = (lp[0]*freq, lp[1]*freq, lp[2]*freq)
    val  = (math.sin(sp[0])*math.cos(sp[1])
          + math.sin(sp[1])*math.cos(sp[2])
          + math.sin(sp[2])*math.cos(sp[0]))
    return 0.5 * (abs(val) - thickness) / freq


# ── Test helpers ───────────────────────────────────────────────────────────────

@dataclass
class SDFCase:
    name: str
    sdf: Callable[[Vec3], float]
    # Points guaranteed to be inside (d < 0)
    interior: list[Vec3]
    # Points guaranteed to be outside (d > 0)
    exterior: list[Vec3]
    # Points approximately on the surface (|d| < tol)
    surface: list[Vec3]
    surface_tol: float = 0.05


class Result:
    def __init__(self, name: str, passed: bool, detail: str):
        self.name    = name
        self.passed  = passed
        self.detail  = detail

    def __repr__(self):
        tag = "PASS" if self.passed else "FAIL"
        return f"[{tag}] {self.name}: {self.detail}"


def _col(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if sys.stdout.isatty() else text


def run_case(case: SDFCase) -> list[Result]:
    results = []

    for pt in case.interior:
        d = case.sdf(pt)
        ok = d < 0.0
        results.append(Result(
            f"{case.name} interior {pt}",
            ok,
            f"d={d:.4f} (expected < 0)"
        ))

    for pt in case.exterior:
        d = case.sdf(pt)
        ok = d > 0.0
        results.append(Result(
            f"{case.name} exterior {pt}",
            ok,
            f"d={d:.4f} (expected > 0)"
        ))

    for pt in case.surface:
        d = case.sdf(pt)
        ok = abs(d) < case.surface_tol
        results.append(Result(
            f"{case.name} surface {pt}",
            ok,
            f"d={d:.4f} (expected |d| < {case.surface_tol})"
        ))

    return results


# ── Test case definitions ──────────────────────────────────────────────────────

ORIGIN: Vec3 = (0.0, 0.0, 0.0)

SDF_CASES: list[SDFCase] = [

    SDFCase(
        name="Box(bounds=5)",
        sdf=lambda p: sdf_box(p, ORIGIN, (5.0, 5.0, 5.0)),
        interior=[(0, 0, 0), (4, 0, 0), (0, 4, 0), (4, 4, 4)],
        exterior=[(6, 0, 0), (0, 6, 0), (-6, 0, 0), (10, 10, 10)],
        surface=[(5, 0, 0), (0, 5, 0), (0, 0, 5), (-5, 0, 0)],
    ),

    SDFCase(
        name="Box(bounds=5) offset center (10,10,10)",
        sdf=lambda p: sdf_box(p, (10, 10, 10), (5.0, 5.0, 5.0)),
        interior=[(10, 10, 10), (14, 10, 10)],
        exterior=[(0, 0, 0), (20, 20, 20)],
        surface=[(15, 10, 10), (10, 15, 10)],
    ),

    SDFCase(
        name="Sphere(r=5)",
        sdf=lambda p: sdf_sphere(p, ORIGIN, 5.0),
        interior=[(0, 0, 0), (3, 0, 0), (0, 4, 0), (2, 2, 2)],
        exterior=[(6, 0, 0), (0, 6, 0), (10, 10, 10)],
        surface=[(5, 0, 0), (0, 5, 0), (0, 0, 5), (-5, 0, 0)],
    ),

    SDFCase(
        name="Sphere(r=5) off-centre",
        sdf=lambda p: sdf_sphere(p, (3, 0, 0), 5.0),
        interior=[(3, 0, 0), (7, 0, 0)],
        exterior=[(20, 0, 0), (-5, 0, 0)],
        surface=[(8, 0, 0), (-2, 0, 0)],
    ),

    SDFCase(
        name="Cylinder(r=3, h=10)",
        sdf=lambda p: sdf_cylinder(p, ORIGIN, 3.0, 10.0),
        interior=[(0, 0, 0), (2, 0, 0), (0, 4, 0), (2, 4, 0)],
        exterior=[(4, 0, 0), (0, 6, 0), (3.5, 0, 3.5)],
        surface=[(3, 0, 0), (0, 5, 0), (-3, 0, 0), (0, -5, 0)],
    ),

    SDFCase(
        name="Torus(tx=5, ty=1)",
        sdf=lambda p: sdf_torus(p, ORIGIN, 5.0, 1.0),
        # Centre of the tube ring at (5, 0, 0): points slightly inside
        interior=[(5.5, 0, 0), (4.5, 0, 0), (5, 0.5, 0)],
        # Centre of torus: far from tube wall → outside
        exterior=[(0, 0, 0), (0, 5, 0), (10, 0, 0)],
        # On the tube surface
        surface=[(6, 0, 0), (4, 0, 0), (5, 1, 0)],
    ),

    SDFCase(
        name="Capsule(h=8, r=2)",
        sdf=lambda p: sdf_capsule(p, ORIGIN, 8.0, 2.0),
        interior=[(0, 0, 0), (1, 4, 0), (0, -4, 1)],
        exterior=[(3, 0, 0), (0, 8, 0), (0, -8, 0)],
        surface=[(2, 0, 0), (0, 6, 0), (0, -6, 0)],
    ),

    SDFCase(
        name="Cone(r1=4, r2=0, h=8) — full cone",
        sdf=lambda p: sdf_cone(p, ORIGIN, 4.0, 0.0, 8.0),
        interior=[(0, 0, 0), (1, -3, 0)],
        exterior=[(5, 0, 0), (0, 5, 0), (0, -5, 0)],
        surface=[(4, -4, 0), (0, -4, 0)],
        surface_tol=0.15,
    ),

    SDFCase(
        name="Pipe(h=10, r=5, wall=1)",
        sdf=lambda p: sdf_pipe(p, ORIGIN, 10.0, 5.0, 1.0),
        # On the centreline ring (r=5) inside the wall extent
        interior=[(5.0, 0, 0), (5.3, 0, 0), (4.7, 0, 0), (5, 3, 0)],
        # Outside the pipe radially or axially
        exterior=[(0, 0, 0), (10, 0, 0), (5, 6, 0)],
        surface=[(4.5, 0, 0), (5.5, 0, 0), (5, 5, 0)],
    ),

    SDFCase(
        name="Gyroid(period=10, thickness=0.5)",
        sdf=lambda p: sdf_gyroid(p, ORIGIN, 10.0, 0.5),
        # Gyroid nodal surface at p=(period/4, period/4, 0): val≈0
        # Inside skeletal (val near 0): abs(val)-t can be negative
        interior=[(2.5, 2.5, 0)],
        # Far from nodal surface: val ≈ ±1.5, |val|-t > 0
        exterior=[(0, 0, 0), (5, 5, 5)],
        surface=[(2.5, 0, 5.0)],
        surface_tol=0.5,  # TPMS approximation tolerance
    ),

]


# Additional analytical property tests
def test_sdf_sign_consistency() -> list[Result]:
    """
    For each SDF, verify that:
    1. d(interior) < d(surface) < d(exterior)  (monotonicity along a ray)
    2. d is Lipschitz-1 at adjacent sample points (gradient ≤ 1)
    """
    results = []

    # Sphere: analytical gradient = 1 everywhere outside
    for t in [0.1, 1.0, 3.0, 5.5, 10.0]:
        p_a = (t, 0.0, 0.0)
        p_b = (t + 0.01, 0.0, 0.0)
        da = sdf_sphere(p_a, ORIGIN, 5.0)
        db = sdf_sphere(p_b, ORIGIN, 5.0)
        grad = abs(db - da) / 0.01
        ok   = grad <= 1.001  # allow tiny floating-point overshoot
        results.append(Result(
            f"Sphere Lipschitz at t={t}",
            ok,
            f"|grad|={grad:.4f} (must be ≤ 1)"
        ))

    # Box: gradient check along axis
    for t in [1.0, 3.0, 4.9, 5.1, 8.0]:
        p_a = (t, 0.0, 0.0)
        p_b = (t + 0.01, 0.0, 0.0)
        da = sdf_box(p_a, ORIGIN, (5.0, 5.0, 5.0))
        db = sdf_box(p_b, ORIGIN, (5.0, 5.0, 5.0))
        grad = abs(db - da) / 0.01
        ok   = grad <= 1.001
        results.append(Result(
            f"Box Lipschitz at t={t}",
            ok,
            f"|grad|={grad:.4f} (must be ≤ 1)"
        ))

    return results


def test_sdf_negation_at_centre() -> list[Result]:
    """Interior distance at centre should equal -min_dimension for convex shapes."""
    results = []

    # Sphere centre: d = -radius
    d = sdf_sphere(ORIGIN, ORIGIN, 7.0)
    ok = abs(d - (-7.0)) < 1e-9
    results.append(Result("Sphere centre d=-r", ok, f"d={d}"))

    # Box centre: d = -min(half_extent)
    d = sdf_box(ORIGIN, ORIGIN, (3.0, 5.0, 7.0))
    ok = abs(d - (-3.0)) < 1e-9
    results.append(Result("Box centre d=-min_half", ok, f"d={d}"))

    # Cylinder centre: d = -min(radius, half_height)
    d = sdf_cylinder(ORIGIN, ORIGIN, 3.0, 10.0)
    ok = abs(d - (-3.0)) < 1e-9
    results.append(Result("Cylinder centre d=-min(r,h/2)", ok, f"d={d}"))

    return results


def test_type_id_coverage() -> list[Result]:
    """
    Verify that every primitive class in Primitives.py has a corresponding
    type_id mapping in sync_objects_to_gpu.  This catches the known bug where
    Torus, Helix, Capsule, Cone, and Pyramid fall through to type_id=-1.
    """
    results = []

    # Read sync_objects_to_gpu source and check for each class name
    renderer_path = Path(__file__).resolve().parents[1] / "fluidform" / "SceneRenderer.py"
    src = renderer_path.read_text()

    # Primitives that MUST have a type_id mapping
    must_have = {
        "Box": 0,
        "Sphere": 1,
        "Cylinder": 2,
        "Gyroid": 3,
        "SchwarzP": 4,
        "SchwarzD": 5,
        "GridLattice": 6,
        "Lidinoid": 7,
        "Neovius": 8,
        "Thread": 9,
        "Pipe": 14,
        # These currently fall through to type_id=-1 → KNOWN BUGS:
        "Torus": None,
        "Helix": None,
        "Capsule": None,
        "Cone": None,
        "Pyramid": None,
    }

    import re
    # Find all "elif name == 'X':" patterns inside sync_objects_to_gpu
    mapped_names = set(re.findall(r"elif name == '(\w+)':", src))

    for name, expected_id in must_have.items():
        is_mapped = name in mapped_names
        if expected_id is not None:
            # Must be mapped
            results.append(Result(
                f"sync_objects_to_gpu maps '{name}'",
                is_mapped,
                "mapped" if is_mapped else "MISSING — will render as type_id=-1 (invisible)"
            ))
        else:
            # Currently known to be missing — report as informational failure
            results.append(Result(
                f"sync_objects_to_gpu maps '{name}' (known bug)",
                is_mapped,
                "mapped (fixed!)" if is_mapped
                else "not mapped — objects of this type will be invisible"
            ))

    return results


def test_sdf_csgo_mode_signs() -> list[Result]:
    """
    CSG operations must preserve sign convention:
    - Union: inside either object → negative
    - Subtraction: inside A but outside B → negative
    - Intersection: inside both → negative
    """
    results = []

    sphere_a = lambda p: sdf_sphere(p, (-3.0, 0.0, 0.0), 4.0)  # centre -3
    sphere_b = lambda p: sdf_sphere(p, ( 3.0, 0.0, 0.0), 4.0)  # centre +3

    def sdf_union(p: Vec3) -> float:
        return min(sphere_a(p), sphere_b(p))

    def sdf_subtraction(p: Vec3) -> float:
        return max(sphere_a(p), -sphere_b(p))

    def sdf_intersection(p: Vec3) -> float:
        return max(sphere_a(p), sphere_b(p))

    # Union: deep inside either sphere should be negative
    for pt, label in [
        ((-3, 0, 0), "centre A"),
        ((3, 0, 0),  "centre B"),
        ((0, 0, 0),  "overlap"),
    ]:
        d = sdf_union(pt)
        results.append(Result(f"Union inside {label}", d < 0, f"d={d:.4f}"))

    # Subtraction A-B: centre of A (not inside B) should be negative
    # Point (-3,0,0): in A (d_A<0), out B (d_B>0) → d=max(d_A,-d_B) < 0
    d = sdf_subtraction((-3, 0, 0))
    results.append(Result("Subtraction: centre A", d < 0, f"d={d:.4f}"))
    # Point (3,0,0): in B (d_B<0) → -d_B>0 → d=max(d_A,-d_B) > 0
    d = sdf_subtraction((3, 0, 0))
    results.append(Result("Subtraction: centre B (removed)", d > 0, f"d={d:.4f}"))

    # Intersection: overlap region (0,0,0) is inside both
    d = sdf_intersection((0, 0, 0))
    results.append(Result("Intersection: overlap", d < 0, f"d={d:.4f}"))
    # Centre of A only is NOT in both → positive
    d = sdf_intersection((-3, 0, 0))
    results.append(Result("Intersection: centre A only (outside)", d > 0, f"d={d:.4f}"))

    return results


# ── Runner ─────────────────────────────────────────────────────────────────────

def run_all() -> tuple[list[Result], list[Result]]:
    all_results: list[Result] = []

    for case in SDF_CASES:
        all_results.extend(run_case(case))

    all_results.extend(test_sdf_sign_consistency())
    all_results.extend(test_sdf_negation_at_centre())
    all_results.extend(test_type_id_coverage())
    all_results.extend(test_sdf_csgo_mode_signs())

    passed = [r for r in all_results if r.passed]
    failed = [r for r in all_results if not r.passed]
    return passed, failed


def main() -> None:
    print("\n" + "─" * 70)
    print("  Layer 0 — SDF Primitive Tests (pure Python, no GPU)")
    print("─" * 70)

    passed, failed = run_all()

    for r in passed:
        print(f"  {_col('32', 'PASS')}  {r.name}")
    for r in failed:
        print(f"  {_col('31', 'FAIL')}  {r.name}: {r.detail}")

    print("─" * 70)
    print(f"  {len(passed)} passed  |  {len(failed)} failed")
    print("─" * 70 + "\n")

    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
