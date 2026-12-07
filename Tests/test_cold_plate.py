#!/usr/bin/env python3
"""
test_cold_plate.py — the lattice cold plate (issue #313)
========================================================
Examples/Advanced/example_cold_plate.py: a graded gyroid copper cold plate
with a reduced-order thermal and hydraulic report against a skived-fin plate.

C1  Each zone's thickness gives its target porosity (within 0.02); the walls
    over the die are thicker than outside
C2  Every check in the report passes (struts >= 0.3 mm, 10th-percentile
    pores >= 0.5 mm)
C3  The model is sane: fin efficiencies in (0, 1) and taken over the
    cavity's full height (one fin fed from the base, adiabatic tip at the
    unheated lid), the wetted floor near each zone's porosity, the thermal
    resistance above the base-plus-coolant floor, the die rise = load x
    resistance, a pressure drop that grows with flow, and the Shah & London
    duct numbers at their parallel-plate limit
C3b The comparison the docs state: at the same flow the lattice has the
    lower resistance and the higher pressure drop; at the same pressure drop
    the skived plate (at a higher flow) has the lower resistance
C4  The parts: the cavity is open at the plenums, the port bores reach the
    plenums, the lattice zones meet at the hot-spot radius, the base under
    the die is solid, and the cut takes the lid off
C5  The scene builds headless with every part

Run:
    python Tests/run_tests.py cold_plate
    python Tests/test_cold_plate.py
"""

import importlib.util
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "example_cold_plate", os.path.join(ROOT, "Examples", "Advanced", "example_cold_plate.py"))
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)

PASS, FAIL = "PASS", "FAIL"
_failures = []


def _assert(cond, label, detail=""):
    if cond:
        print(f"  {PASS}  {label}" + (f"  ({detail})" if detail else ""))
    else:
        _failures.append(label)
        print(f"  {FAIL}  {label}" + (f": {detail}" if detail else ""))


REPORT = ex.report()


def test_zones():
    print("\nC1  Zones")
    for name, z in REPORT["zones"].items():
        _assert(abs(z["porosity"] - ex.ZONES[name]) < 0.02, f"{name}: porosity on target",
                f"{z['porosity']:.3f} vs {ex.ZONES[name]:.2f}")
    die, outer = REPORT["zones"]["over die"], REPORT["zones"]["outer"]
    _assert(die["thickness"] > outer["thickness"] and die["strut"] > outer["strut"],
            "thicker walls over the die", f"{die['strut']:.2f} > {outer['strut']:.2f} mm")


def test_checks():
    print("\nC2  Report checks")
    for label, ok in REPORT["checks"].items():
        _assert(ok, label)


def test_model():
    print("\nC3  The model")
    lat, ski = REPORT["lattice"], REPORT["skived"]
    effs = [z["fin_eff"] for z in lat["zones"].values()] + [ski["fin_eff"]]
    _assert(all(0 < e < 1 for e in effs), "fin efficiencies in (0, 1)", str([round(e, 2) for e in effs]))
    h = ex.CAVITY_H * 1e-3
    full = [(z["fin_eff"], z["m"] * h) for z in lat["zones"].values()] + [(ski["fin_eff"], ski["m"] * h)]
    _assert(all(math.isclose(e, math.tanh(x) / x) for e, x in full),
            "fins span the full cavity height (adiabatic tip at the lid)")
    _assert(all(abs(z["floor_open"] - z["porosity"]) < 0.1 for z in REPORT["zones"].values()),
            "wetted floor share near the porosity",
            str([round(z["floor_open"], 3) for z in REPORT["zones"].values()]))
    floor = 1.0 / (lat["m_dot"] * ex.WATER["cp"]) + ex._r_base()
    _assert(lat["r_th"] > floor and ski["r_th"] > floor, "resistance above the base + coolant floor",
            f"{lat['r_th']:.4f}, {ski['r_th']:.4f} > {floor:.4f}")
    _assert(math.isclose(lat["dT"], ex.LOAD * lat["r_th"]), "die rise = load x resistance")
    flow = ex.FLOW_LPM
    try:
        ex.FLOW_LPM = 2.0 * flow
        dp2 = ex.lattice_model(REPORT["zones"])["dp"]
    finally:
        ex.FLOW_LPM = flow
    _assert(dp2 > 2.0 * lat["dp"], "pressure drop grows faster than flow (Ergun)",
            f"{lat['dp']:.0f} -> {dp2:.0f} Pa")
    # Shah & London at alpha -> 0 are the parallel-plate values.
    gap, pitch = ex.FIN_T, ex.FIN_PITCH
    try:
        ex.FIN_T, ex.FIN_PITCH = 1e-6, 1e-6 + 1e-6
        thin = ex.skived_model()
    finally:
        ex.FIN_T, ex.FIN_PITCH = gap, pitch
    _assert(abs(thin["nu"] - 8.235) < 0.01, "duct Nu -> 8.235 for parallel plates", f"{thin['nu']:.3f}")
    _assert(REPORT["lattice"]["ua"] > 0 and ski["channels"] == int(2 * ex.LATTICE_HALF[1] * 1e-3 / ex.FIN_PITCH),
            "skived channels fill the width", str(ski["channels"]))


def test_comparison():
    print("\nC3b The comparison")
    lat, ski, same = REPORT["lattice"], REPORT["skived"], REPORT["skived_same_dp"]
    _assert(lat["r_th"] < ski["r_th"] and lat["dp"] > ski["dp"],
            "same flow: lattice lower resistance, higher pressure drop",
            f"{lat['r_th']:.4f} vs {ski['r_th']:.4f} K/W, {lat['dp']:.0f} vs {ski['dp']:.0f} Pa")
    _assert(math.isclose(same["dp"], lat["dp"], rel_tol=1e-3) and same["flow"] > ex.FLOW_LPM
            and same["r_th"] < lat["r_th"],
            "same pressure drop: skived fins at a higher flow, lower resistance",
            f"{same['flow']:.2f} L/min, {same['r_th']:.4f} vs {lat['r_th']:.4f} K/W")


def _inside(objects, pts):
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    return np.min([o.evaluate(pts) for o in objects], axis=0) < 0


def test_parts():
    print("\nC4  The parts")
    plate = ex.build_plate()
    housing, die_zone, outer_zone = plate.objects
    cy = ex._cy()
    lx, lz = ex.LATTICE_HALF
    plenum_x = lx + 0.5 * ex.PLENUM
    plenums = [[sx * plenum_x, cy, z] for sx in (-1, 1) for z in (-20.0, 0.0, 20.0)]
    _assert(not _inside(plate.objects, plenums).any(), "the plenums are open")
    bores = [[sx * (ex.PLATE_HALF[0] + 0.5 * ex.PORT_LENGTH), cy, 0.0] for sx in (-1, 1)]
    bores += [[sx * (ex.PLATE_HALF[0] - 0.5), cy, 0.0] for sx in (-1, 1)]
    _assert(not _inside([housing], bores).any(), "the port bores run through to the plenums")
    base = [[x, 0.5 * ex.BASE, z] for x in (-15.0, 0.0, 15.0) for z in (-15.0, 0.0, 15.0)]
    _assert(_inside([housing], base).all(), "the base under the die is solid")
    # Inside the hot-spot radius only the die zone has solid, outside only the outer zone.
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(-lx, lx, 4000), rng.uniform(ex.BASE, ex.BASE + ex.CAVITY_H, 4000),
                rng.uniform(-lz, lz, 4000)]
    r = np.hypot(pts[:, 0], pts[:, 2])
    in_die, in_outer = _inside([die_zone], pts), _inside([outer_zone], pts)
    _assert(not in_die[r > ex.HOT_RADIUS + 0.05].any() and not in_outer[r < ex.HOT_RADIUS - 0.05].any()
            and in_die.any() and in_outer.any(), "the zones meet at the hot-spot radius")
    lid = [[x, ex.BASE + ex.CAVITY_H + 1.0, z] for x in (-10.0, 10.0) for z in (-10.0, 10.0)]
    cut = ex.build_plate(cut=True)
    _assert(_inside([housing], lid).all() and not _inside(cut.objects, lid).any(), "the cut takes the lid off")
    _assert(plate.chip.printed is False, "the package is not printed")


def test_scene():
    print("\nC5  The scene")
    scene = ex.build_scene(headless=True)
    _assert(len(scene.objects) == 4, "every part is in the scene", str(len(scene.objects)))


if __name__ == "__main__":
    for t in (test_zones, test_checks, test_model, test_comparison, test_parts, test_scene):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
