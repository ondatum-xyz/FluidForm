#!/usr/bin/env python3
"""
test_example_am_showcase.py — Examples/Advanced/example_am_showcase.py
======================================================================
Probes the bearing bracket's four direct-SDF parts at points whose answer
follows from its dimensions (the example's _Spec).

1  Skin: solid in the plate's top wall, the boss and a bolt lug; hollow
   in the plate's and both legs' cavities
2  Core: lattice present (partly solid, partly open) in the plate's
   Schwarz-D zone and in both legs' Gyroid; denser at a leg's foot than
   mid-span (the closed-form grading); none of it outside the cavities
3  Openings: the bearing bore and all four bolt holes are open through
   the skin
4  Cutaway: the front-right quarter (x > 0, z > 0) is empty of skin, core
   and bearing; the four screws stay whole
5  References: the bearing/shaft and shield/screws aren't printed, the skin
   and core are; references=False leaves them out; four objects in all
6  Bounds: every part is empty just outside its bounds_min / bounds_max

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

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

import example_am_showcase as E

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


def sdf(obj, pts):
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    out = ti.ndarray(ti.f32, shape=pts.shape[0])
    inp = ti.ndarray(ti.math.vec3, shape=pts.shape[0])
    inp.from_numpy(pts)

    @ti.kernel
    def k(a: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), b: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(a.shape[0]):
            b[i] = obj.SDF(a[i])

    k(inp, out)
    return out.to_numpy()


RNG = np.random.default_rng(0)
OBJECTS, SPEC = E.build_bracket_objects()
SKIN, CORE, STEEL, BLACK = OBJECTS
S = SPEC


def in_box(center, half, n=4000, angle=0.0, shrink=0.0):
    """n random points inside a box (rotated by `angle` about Z)."""
    half = np.asarray(half, float) - shrink
    q = RNG.uniform(-1.0, 1.0, (n, 3)) * half
    c, s = math.cos(angle), math.sin(angle)
    p = np.stack([c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1], q[:, 2]], 1)
    return p + np.asarray(center, float)


def plate_cavity(n=4000):
    """Points well inside the plate's cavity, rear half (z < 0)."""
    p = in_box((0.0, 0.5 * S.plate_t, 0.0), (S.cav_hx, 0.5 * S.plate_t - S.skin, S.plate_hz - S.skin),
               n, shrink=0.5)
    p[:, 2] = -np.abs(p[:, 2])
    return p


def leg_cavity(side, n=4000):
    """Points well inside one leg's cavity, rear half (z < 0)."""
    center, half, angle = S.leg_cavity(side)
    p = in_box(center, half, n, angle, shrink=0.5)
    p[:, 2] = -np.abs(p[:, 2])
    return p


def test_1_skin():
    solid = [(0.0, S.plate_t - 0.5 * S.skin, -10.0),                       # plate top wall
             (0.0, S.axis_y + S.bore_r + 0.5 * (S.boss_r - S.bore_r), -5.0),  # boss above the bore
             (-S.bolt_x - S.bolt_r - 1.0, 0.5 * S.plate_t, -S.bolt_z)]        # bolt lug
    _assert(sdf(SKIN, solid).max() < 0, "1 skin solid in the plate wall, boss and bolt lug",
            str(sdf(SKIN, solid)))
    for label, pts in (("plate", plate_cavity()), ("right leg", leg_cavity(+1)), ("left leg", leg_cavity(-1))):
        d = sdf(SKIN, pts)
        _assert(d.min() > 0, f"1 skin hollow in the {label} cavity", f"min {d.min():.3f}")


def solid_fraction(pts):
    return float((sdf(CORE, pts) < 0).mean())


def test_2_core():
    for label, pts in (("plate Schwarz-D", plate_cavity()), ("right leg Gyroid", leg_cavity(+1)),
                       ("left leg Gyroid", leg_cavity(-1))):
        f = solid_fraction(pts)
        _assert(0.05 < f < 0.7, f"2 lattice in the {label}: part solid, part open", f"{f:.2f} solid")

    # Grading: a slab of the left leg's cavity round its foot vs mid-span.
    center, half, angle = S.leg_cavity(-1)
    c, s = math.cos(angle), math.sin(angle)
    axis = np.array([c, s, 0.0])

    def slab(t):
        p = in_box(np.asarray(center) + t * axis, (4.0, half[1], half[2]), 6000, angle, shrink=0.3)
        p[:, 2] = -np.abs(p[:, 2])
        return p

    foot = np.array([-S.leg_point(S.plate_t)[0], S.plate_t, 0.0])
    t_foot = float(np.dot(foot - np.asarray(center), axis))
    t_mid = 0.0  # the box centre is far from both load points
    f_foot, f_mid = solid_fraction(slab(t_foot)), solid_fraction(slab(t_mid))
    _assert(f_foot > 1.5 * f_mid, "2 Gyroid denser at the leg's foot than mid-span",
            f"foot {f_foot:.2f}, mid {f_mid:.2f}")

    outside = [(0.0, S.plate_t + 3.0, -5.0),        # in the window, over the plate
               (-20.0, 0.5, -10.0),                  # plate's bottom skin
               (-20.0, 0.5 * S.plate_t, -S.plate_hz + 0.5),  # plate's back wall
               (0.0, S.axis_y, -5.0)]                # bearing axis
    _assert(sdf(CORE, outside).min() > 0, "2 no lattice outside the cavities", str(sdf(CORE, outside)))


def test_3_openings():
    t = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    bore = [(0.95 * S.bore_r * math.cos(a), S.axis_y + 0.95 * S.bore_r * math.sin(a), z)
            for a in t for z in (-S.depth + 0.5, -5.0, 0.0)]
    _assert(sdf(SKIN, bore).min() > 0, "3 bearing bore open front to back")
    holes = [(sx * S.bolt_x, y, sz * S.bolt_z) for sx in (-1, 1) for sz in (-1, 1)
             for y in np.linspace(0.2, S.plate_t - 0.2, 8)]
    _assert(sdf(SKIN, holes).min() > 0, "3 all four bolt holes open through the plate")


def test_4_cutaway():
    p = in_box((0.5 * S.plate_hx + 0.25, 0.5 * S.top, 0.5 * S.plate_hz + 0.25),
               (0.5 * S.plate_hx, 0.5 * S.top, 0.5 * S.plate_hz), 20000, shrink=0.25)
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
        lo = np.asarray(obj.bounds_min, float) + obj.center.to_numpy()
        hi = np.asarray(obj.bounds_max, float) + obj.center.to_numpy()
        pts = RNG.uniform(lo - 5.0, hi + 5.0, (20000, 3))
        out = ((pts < lo) | (pts > hi)).any(1)
        if sdf(obj, pts[out]).min() <= 0:
            bad.append(obj.name)
    _assert(not bad, "6 every part empty outside its bounds", str(bad))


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
    print()
    if _failures:
        print(f"FAILED  {_failures} check(s)")
        sys.exit(1)
    print("All AM showcase example tests passed.")
    sys.exit(0)
