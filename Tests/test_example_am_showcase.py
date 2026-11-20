#!/usr/bin/env python3
"""
test_example_am_showcase.py — Examples/Advanced/example_am_showcase.py
======================================================================
Probes the bearing bracket's four CustomSDF parts at points whose answer
follows from its dimensions (the example's _Spec), on NumPy or WGSL (no
Taichi).

1  Skin: solid all round a round bearing seat, in the plate's top wall and
   round a bolt hole; hollow throughout the cavity
2  Core: one Gyroid, present (partly solid, partly open) in the plate, the
   legs and the bearing housing, right up to the skin round the bore;
   denser near the loads than away from them; none outside the cavity
3  Openings: the bearing bore and all four bolt holes are open through
   the skin
4  Cutaway: the front-right quarter (x > 0, z > 0) is empty of skin, core
   and bearing; the four screws stay whole
5  References: the bearing/shaft and shield/screws aren't printed, the skin
   and core are; references=False leaves them out; four objects in all
6  Bounds: every part is empty just outside its bounds
7  Every part is a CustomSDF (no Native part), and its NumPy and WGSL forms agree

Run:
    python Tests/run_tests.py example_am_showcase
    python Tests/test_example_am_showcase.py
"""

import math
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Advanced"))

import numpy as np

import example_am_showcase as E
from fluidform.custom_sdf import CustomSDF
from fluidform.ir import nodes

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def _backend():
    try:
        from fluidform.ir import wgsl_run
        return "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        return "numpy"


BACKEND = _backend()


def sdf(obj, pts):
    """The part's signed distance at each point, on the GPU (WGSL) or, without wgpu, NumPy."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    return np.asarray(obj.evaluate(pts, backend=BACKEND), dtype=np.float64)


RNG = np.random.default_rng(0)
OBJECTS, SPEC = E.build_bracket_objects()
SKIN, CORE, STEEL, BLACK = OBJECTS
S = SPEC

# Points well inside the lattice cavity, rear half (z < 0, clear of the cut).
_P = RNG.uniform((-S.plate_hx, 0.0, -S.plate_hz), (S.plate_hx, S.top, 0.0), (400000, 3))
CAVITY = _P[SKIN.cavity(_P) < -0.5]
R_AXIS = np.hypot(CAVITY[:, 0], CAVITY[:, 1] - S.axis_y)
PLATE = CAVITY[CAVITY[:, 1] < S.plate_t]
HOUSING = CAVITY[R_AXIS < S.boss_r]
LEGS = CAVITY[(CAVITY[:, 1] > S.plate_t + 3.0) & (R_AXIS > S.boss_r + 3.0)]


def test_1_skin():
    t = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    r = S.bore_r + 0.5 * S.skin
    seat = [(r * math.cos(a), S.axis_y + r * math.sin(a), -5.0) for a in t]
    _assert(sdf(SKIN, seat).max() < 0, "1 skin solid all round the bearing seat (round, no teardrop)")
    solid = [(0.0, S.plate_t - 0.5 * S.skin, -10.0),                    # plate top wall
             (-S.bolt_x - S.bolt_r - 1.0, 0.5 * S.plate_t, -S.bolt_z)]    # bolt pad
    _assert(sdf(SKIN, solid).max() < 0, "1 skin solid in the plate wall and round a bolt hole")
    _assert(len(CAVITY) > 1000 and sdf(SKIN, CAVITY).min() > 0, "1 skin hollow throughout the cavity",
            f"{len(CAVITY)} points")


def solid_fraction(pts):
    return float((sdf(CORE, pts) < 0).mean())


def test_2_core():
    for label, pts in (("plate", PLATE), ("legs", LEGS), ("bearing housing", HOUSING)):
        f = solid_fraction(pts) if len(pts) > 200 else -1.0
        _assert(0.05 < f < 0.8, f"2 lattice in the {label}: part solid, part open", f"{f:.2f} solid, {len(pts)} pts")
    _assert(len(HOUSING) > 200 and R_AXIS[R_AXIS < S.boss_r].min() < S.bore_r + 2.0 * S.skin + 0.5,
            "2 the lattice fills the housing right up to the skin round the bore")

    # Graded by load: denser near a load than far from every one.
    d = CORE.load_distance(CAVITY)
    near, far = solid_fraction(CAVITY[d < 3.0]), solid_fraction(CAVITY[d > 15.0])
    _assert(near > 1.5 * far, "2 one Gyroid, denser near the loads than away from them",
            f"near {near:.2f}, far {far:.2f}")

    outside = [(0.0, S.plate_t + 3.0, -5.0),        # in the window, over the plate
               (-20.0, 0.5, -10.0),                  # plate's bottom skin
               (-20.0, 0.5 * S.plate_t, -S.plate_hz + 0.5),  # plate's back wall
               (0.0, S.axis_y, -5.0)]                # bearing axis
    _assert(sdf(CORE, outside).min() > 0, "2 no lattice outside the cavity", str(sdf(CORE, outside)))


def test_3_openings():
    t = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    bore = [(0.97 * S.bore_r * math.cos(a), S.axis_y + 0.97 * S.bore_r * math.sin(a), z)
            for a in t for z in (-S.depth + 0.5, -5.0, 0.0)]
    _assert(sdf(SKIN, bore).min() > 0, "3 bearing bore open front to back")
    holes = [(sx * S.bolt_x, y, sz * S.bolt_z) for sx in (-1, 1) for sz in (-1, 1)
             for y in np.linspace(0.2, S.plate_t - 0.2, 8)]
    _assert(sdf(SKIN, holes).min() > 0, "3 all four bolt holes open through the plate")


def test_4_cutaway():
    p = RNG.uniform((0.25, 0.0, 0.25), (S.plate_hx + 1.0, S.top + 1.0, S.plate_hz + 1.0), (20000, 3))
    for label, obj in (("skin", SKIN), ("core", CORE), ("bearing and shaft", STEEL)):
        _assert(sdf(obj, p).min() > 0, f"4 cut-away quarter empty of {label}")
    r = 7.6 / math.sqrt(2.0)
    _assert(sdf(BLACK, [(r, S.axis_y + r, S.depth - 3.5)])[0] > 0, "4 shield cut away")
    heads = [(sx * S.bolt_x, S.plate_t + 1.0, sz * S.bolt_z) for sx in (-1, 1) for sz in (-1, 1)]
    _assert(sdf(BLACK, heads).max() < 0, "4 all four screws whole (front-right too)")
    _assert(sdf(STEEL, [(-S.bore_r + 0.9, S.axis_y, S.depth - 3.5), (0.0, S.axis_y, -S.depth)]).max() < 0,
            "4 outer race and shaft solid outside the cut")


def test_5_references():
    _assert(len(OBJECTS) == 4, "5 four objects, one per material", str(len(OBJECTS)))
    _assert(getattr(SKIN, "printed", True) and getattr(CORE, "printed", True),
            "5 skin and core are printed")
    _assert(STEEL.printed is False and BLACK.printed is False, "5 references not printed")
    objs, _ = E.build_bracket_objects(references=False)
    _assert(len(objs) == 2, "5 references=False leaves only skin and core")


def test_6_bounds():
    bad = []
    for obj in OBJECTS:
        lo, hi = (np.asarray(v, float) for v in obj.aabb_hint())
        pts = RNG.uniform(lo - 5.0, hi + 5.0, (20000, 3))
        out = ((pts < lo) | (pts > hi)).any(1)
        if sdf(obj, pts[out]).min() <= 0:
            bad.append(obj.name)
    _assert(not bad, "6 every part empty outside its bounds", str(bad))


def test_7_custom_sdf():
    for obj in OBJECTS:
        _assert(isinstance(obj, CustomSDF) and not any(isinstance(n, nodes.Native) for n in nodes.walk(obj.to_ir())),
                f"7 {obj.name}: a CustomSDF, no Native part")
        if BACKEND != "wgsl":
            continue
        lo, hi = (np.asarray(v, float) for v in obj.aabb_hint())
        pts = RNG.uniform(lo - 2.0, hi + 2.0, (50000, 3))
        a = obj.evaluate(pts, backend="numpy")
        w = np.asarray(obj.evaluate(pts, backend="wgsl"), float)
        tol = 1e-5 * np.maximum(1.0, np.abs(a)) + 4e-7 * np.abs(pts).max(axis=1)
        err = float(np.max(np.abs(a - w) / tol))
        _assert(err < 1.0, f"7 {obj.name}: NumPy and WGSL agree", f"{err:.2f} of the f32 tolerance")


if __name__ == "__main__":
    print("=" * 60)
    print("AM showcase example")
    print("=" * 60)
    test_1_skin()
    test_2_core()
    test_3_openings()
    test_4_cutaway()
    test_5_references()
    test_6_bounds()
    test_7_custom_sdf()
    print()
    if _failures:
        print(f"FAILED  {_failures} check(s)")
        sys.exit(1)
    print("All AM showcase example tests passed.")
    sys.exit(0)
