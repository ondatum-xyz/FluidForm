#!/usr/bin/env python3
"""
test_issue308_openfoam.py — OpenFOAM case export and validation (issue #308)
============================================================================
O1  export_flow_case: the box as blockMesh's background (inlet, outlet,
    sides), the solid as walls.stl in metres, snappyHexMesh's point in the
    fluid, every field naming every patch, the function objects, Allrun
O2  export_cht_case: hot, wall and cold regions, a point inside each,
    counterflow inlets, coupled temperatures on the interfaces, one
    thermophysicalProperties per region
O3  The readers on postProcessing files written as OpenFOAM writes them:
    restarts merged, the tail averaged, pressure in Pa, NTU between planes,
    UA by the log-mean temperature difference in counterflow
O4  The heat exchanger's validation: its section's geometry, and the
    reference CFD results kept beside the example reproduce the manual's
    comparison (Flow-and-Thermal-Validation.md)
O5  run_case: a missing docker is an error, not a silent pass; with
    FLUIDFORM_OPENFOAM=1 and the image present, a small case runs for real

Run:
    python Tests/run_tests.py issue308
    python Tests/test_issue308_openfoam.py
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Advanced"))

import numpy as np  # noqa: E402

from fluidform import Sphere  # noqa: E402
from fluidform import openfoam as of  # noqa: E402

PASS, FAIL = "PASS", "FAIL"
_failures = []
TMP = Path(tempfile.mkdtemp(prefix="openfoam_"))


def _assert(cond, label, detail=""):
    if cond:
        print(f"  {PASS}  {label}" + (f"  ({detail})" if detail else ""))
    else:
        print(f"  {FAIL}  {label}" + (f"  ({detail})" if detail else ""))
        _failures.append(label)


def _stl_vertices(path):
    return np.array([[float(x) for x in line.split()[1:]] for line in path.read_text().splitlines()
                     if line.strip().startswith("vertex")])


def _patches(field_text):
    body = field_text[field_text.index("boundaryField"):]
    return set(re.findall(r"^    (\S+)\n    \{", body, re.M))


def test_flow_export():
    print("\nO1  export_flow_case")
    sphere = Sphere(center=(5, 3, 3), radius=2.0)
    case = of.export_flow_case(TMP / "flow", sphere, ((0, 0, 0), (10, 6, 6)), 0.05,
                               cell=1.0, refine=1, planes=(2.0, 8.0), processors=2)
    files = ["system/blockMeshDict", "system/snappyHexMeshDict", "system/controlDict", "system/fvSchemes",
             "system/fvSolution", "system/decomposeParDict", "constant/transportProperties",
             "constant/turbulenceProperties", "constant/triSurface/walls.stl", "0.orig/U", "0.orig/p",
             "0.orig/T", "Allrun", "Allclean", "fluidform_case.json"]
    missing = [f for f in files if not (case / f).is_file()]
    _assert(not missing, "every file written", str(missing) if missing else f"{len(files)} files")
    bm = (case / "system/blockMeshDict").read_text()
    _assert("(10 6 6)" in bm and "(0.01 0.006 0.006)" in bm, "blockMesh: the box in metres, 1 mm cells")
    _assert(all(f"    {p}\n" in bm for p in ("inlet", "outlet", "sides")), "inlet, outlet and sides patches")
    _assert("faces ((0 4 7 3))" in bm and "faces ((2 6 5 1))" in bm, "inlet at -x, outlet at +x")
    v = _stl_vertices(case / "constant/triSurface/walls.stl")
    r = np.linalg.norm(v - np.array([0.005, 0.003, 0.003]), axis=1)
    _assert(abs(r.mean() - 0.002) < 2e-5 and r.max() < 0.00205, "walls.stl: the sphere, in metres",
            f"mean radius {r.mean() * 1e3:.4f} mm")
    meta = json.loads((case / "fluidform_case.json").read_text())
    loc = np.array(meta["location"])
    _assert(float(sphere.evaluate(loc[None])[0]) > 0.5 and np.all(loc > 0) and np.all(loc < (10, 6, 6)),
            "locationInMesh in the fluid, clear of the solid", str(np.round(loc, 3)))
    snappy = (case / "system/snappyHexMeshDict").read_text()
    _assert(re.search(r"locationInMesh\s+\(0\.00", snappy) is not None and "level (1 1)" in snappy,
            "snappyHexMesh: the point in metres, one refinement at the walls")
    for name in ("U", "p", "T"):
        got = _patches((case / "0.orig" / name).read_text())
        _assert(got == {"inlet", "outlet", "sides", "walls"}, f"0.orig/{name} names every patch", str(sorted(got)))
    u = (case / "0.orig/U").read_text()
    _assert("uniform (0.05 0 0)" in u and "slip" in u and "noSlip" in u, "U: inlet velocity, slip sides, no-slip walls")
    t = (case / "0.orig/T").read_text()
    _assert(re.search(r"walls\s+\{\s+type\s+fixedValue;\s+value\s+uniform 1;", t) is not None,
            "T: walls at 1, inlet at 0")
    ctl = (case / "system/controlDict").read_text()
    alpha = of.WATER_40C.alpha
    _assert(f"D               {alpha:.6e};" in ctl and "scalarTransport" in ctl, "passive T with D = k / rho cp",
            f"{alpha:.3e} m2/s")
    _assert(all(f"    {n}\n" in ctl for n in ("inletP", "outletP", "outletT", "wallArea", "plane0", "plane1_T")),
            "function objects for pressure, bulk temperature, wall area and both planes")
    _assert("point       (0.002 0.003 0.003)" in ctl, "plane 0 at x = 2 mm, in metres")
    tr = (case / "constant/transportProperties").read_text()
    _assert(f"{of.WATER_40C.nu:.6e}" in tr, "kinematic viscosity mu / rho")
    allrun = (case / "Allrun").read_text()
    _assert(os.access(case / "Allrun", os.X_OK) and "snappyHexMesh -overwrite || exit 1" in allrun
            and "runParallel $(getApplication)" in allrun, "Allrun executable, meshes, solves in parallel")
    try:
        of.export_flow_case(TMP / "bad", sphere, ((0, 0, 0), (10, 6, 6)), 0.05, sides="periodic")
        _assert(False, "a bad sides value raises")
    except ValueError:
        _assert(True, "a bad sides value raises")


def _slab_regions():
    """Hot below y = 2.6, cold above y = 3.4, a 0.8 mm wall between."""
    return (lambda p: p[:, 1] - 2.6), (lambda p: 3.4 - p[:, 1])


def test_cht_export():
    print("\nO2  export_cht_case")
    hot, cold = _slab_regions()
    case = of.export_cht_case(TMP / "cht", hot, cold, ((0, 0, 0), (8, 6, 4)), 0.03, t_hot=70, t_cold=10,
                              cell=1.0, refine=1, planes=(2.0, 6.0), processors=1)
    meta = json.loads((case / "fluidform_case.json").read_text())
    loc = {r: np.array(p) for r, p in meta["locations"].items()}
    _assert(loc["hot"][1] < 2.6 and loc["cold"][1] > 3.4 and 2.6 < loc["wall"][1] < 3.4,
            "a point inside each region", ", ".join(f"{r} y={p[1]:.2f}" for r, p in loc.items()))
    snappy = (case / "system/snappyHexMeshDict").read_text()
    _assert("locationsInMesh" in snappy and all(f") {r})" in snappy for r in ("hot", "wall", "cold")),
            "snappyHexMesh zones the three regions")
    rp = (case / "constant/regionProperties").read_text()
    _assert("fluid (hot cold)" in rp and "solid (wall)" in rp, "regionProperties: two fluids, one solid")
    th = (case / "constant/hot/thermophysicalProperties").read_text()
    tw = (case / "constant/wall/thermophysicalProperties").read_text()
    _assert("rhoConst" in th and "Pr 4.32" in th and "heSolidThermo" in tw and "kappa 130" in tw,
            "water at constant properties, AlSi10Mg wall")
    uh, uc = (case / "0.orig/hot/U").read_text(), (case / "0.orig/cold/U").read_text()
    q = 0.03 * 6e-3 * 4e-3
    _assert(re.search(r"low\s+\{\s+type\s+flowRateInletVelocity;\s+volumetricFlowRate constant " + f"{q:.9e}", uh)
            is not None and re.search(r"high\s+\{\s+type\s+flowRateInletVelocity;", uc) is not None,
            "counterflow: hot in at low x, cold in at high x, flow = velocity x cross-section")
    th0, tc0 = (case / "0.orig/hot/T").read_text(), (case / "0.orig/cold/T").read_text()
    _assert("uniform 343.15" in th0 and "uniform 283.15" in tc0, "inlet temperatures in kelvin")
    tw0 = (case / "0.orig/wall/T").read_text()
    _assert(th0.count(of._COUPLED) == 1 and tw0.count(of._COUPLED) == 1 and '".*_to_.*"' in tw0,
            "coupled temperature on every interface")
    for r in ("hot", "wall", "cold"):
        _assert((case / "system" / r / "fvSolution").is_file() and (case / "system" / r / "fvSchemes").is_file(),
                f"system/{r}: schemes and solution")
    allrun = (case / "Allrun").read_text()
    _assert("splitMeshRegions -cellZones -overwrite || exit 1" in allrun
            and "runApplication $(getApplication) || exit 1" in allrun, "Allrun splits the regions and solves (serial)")


def _write_dat(case, name, header, rows, start="0"):
    d = case / "postProcessing" / name / start
    d.mkdir(parents=True, exist_ok=True)
    lines = ["# Region type : patch", "# Time          \t" + "\t".join(header)]
    for row in rows:
        lines.append("\t".join(f"({' '.join(str(c) for c in v)})" if isinstance(v, tuple) else f"{v}" for v in row))
    (d / "surfaceFieldValue.dat").write_text("\n".join(lines) + "\n")


def test_readers():
    print("\nO3  Readers")
    case = TMP / "read_flow"
    case.mkdir()
    meta = dict(kind="flow", axis=0, box=[[0, 0, 0], [20, 10, 10]], velocity=0.02,
                fluid=dict(name="water", rho=1000.0, mu=1e-3, k=0.6, cp=4000.0), planes=[5.0, 15.0])
    (case / "fluidform_case.json").write_text(json.dumps(meta))
    its = list(range(10, 210, 10))
    wobble = lambda i: 0.001 * (-1) ** (i // 10)
    _write_dat(case, "inletP", ["Area", "areaAverage(p)"], [(i, 1e-4, 0.050 + wobble(i)) for i in its])
    _write_dat(case, "outletP", ["Area", "areaAverage(p)"], [(i, 1e-4, 0.0) for i in its])
    _write_dat(case, "outletT", ["weightedAverage(T)"], [(i, 0.4) for i in its])
    _write_dat(case, "wallArea", ["Area", "areaAverage(p)"], [(i, 2e-3, 0.01) for i in its])
    _write_dat(case, "plane0", ["Area", "areaAverage(p)"], [(i, 4e-5, 0.040) for i in its])
    _write_dat(case, "plane1", ["Area", "areaAverage(p)"], [(i, 4e-5, 0.010) for i in its])
    _write_dat(case, "plane0_T", ["weightedAverage(T)", "weightedAverage(U)"], [(i, 0.1, (0.05, 0, 0)) for i in its])
    # A restart from 150: its rows replace the first run's from there on.
    _write_dat(case, "plane1_T", ["weightedAverage(T)", "weightedAverage(U)"], [(i, 0.9, (0.05, 0, 0)) for i in its])
    _write_dat(case, "plane1_T", ["weightedAverage(T)", "weightedAverage(U)"],
               [(i, 0.5, (0.05, 0, 0)) for i in range(150, 260, 10)], start="150")
    r = of.read_flow_results(case, average=0.3)
    _assert(abs(r["dp"] - 50.0) < 1.0 and r["dp_sd"] > 0.5, "inlet-outlet drop in Pa, the tail averaged",
            f"{r['dp']:.2f} +- {r['dp_sd']:.2f} Pa")
    _assert(r["iterations"] == 200 and abs(r["flow"] - 0.02 * 1e-4) < 1e-12, "iterations and flow rate")
    s = r["stretches"][0]
    _assert(abs(s["dp"] - 30.0) < 1e-9, "drop between the planes", f"{s['dp']:.1f} Pa")
    _assert(abs(s["ntu"] - math.log(0.9 / 0.5)) < 1e-9, "NTU = ln((1 - theta1) / (1 - theta2)), restart merged",
            f"{s['ntu']:.4f}")
    _assert(abs(r["wall_area"] - 2e-3) < 1e-12 and abs(r["planes"][0]["area"] - 4e-5) < 1e-12, "areas read")

    case = TMP / "read_cht"
    case.mkdir()
    meta = dict(kind="cht", axis=0, velocity=[0.02, 0.02], cross_section=1e-4, planes=[5.0, 15.0],
                fluid=dict(name="water", rho=1000.0, mu=1e-3, k=0.6, cp=4000.0))
    (case / "fluidform_case.json").write_text(json.dumps(meta))
    k = 273.15
    temps = {"hot": (60.0, 55.0, 45.0, 40.0), "cold": (30.0, 25.0, 15.0, 10.0)}    # low, plane0, plane1, high
    for region, (lo, p0, p1, hi) in temps.items():
        _write_dat(case, f"{region}_lowT", ["weightedAverage(T)"], [(i, lo + k) for i in its])
        _write_dat(case, f"{region}_highT", ["weightedAverage(T)"], [(i, hi + k) for i in its])
        _write_dat(case, f"{region}_lowP", ["Area", "areaAverage(p_rgh)"], [(i, 1e-4, 1e5 + (20 if region == "hot" else 0)) for i in its])
        _write_dat(case, f"{region}_highP", ["Area", "areaAverage(p_rgh)"], [(i, 1e-4, 1e5 + (0 if region == "hot" else 20)) for i in its])
        _write_dat(case, f"{region}_plane0", ["Area", "areaAverage(p_rgh)"], [(i, 4e-5, 1e5 + 15) for i in its])
        _write_dat(case, f"{region}_plane1", ["Area", "areaAverage(p_rgh)"], [(i, 4e-5, 1e5 + 5) for i in its])
        _write_dat(case, f"{region}_plane0_T", ["weightedAverage(T)", "weightedAverage(U)"], [(i, p0 + k, (0, 0, 0)) for i in its])
        _write_dat(case, f"{region}_plane1_T", ["weightedAverage(T)", "weightedAverage(U)"], [(i, p1 + k, (0, 0, 0)) for i in its])
    r = of.read_cht_results(case)
    st = r["stretches"][0]
    m_cp = 1000.0 * 0.02 * 1e-4 * 4000.0
    _assert(abs(st["q_hot"] - 10 * m_cp) < 1e-9 and abs(st["q_cold"] - 10 * m_cp) < 1e-9,
            "heat each side gives and takes", f"{st['q_hot']:.2f} W")
    _assert(abs(st["lmtd"] - 30.0) < 1e-9 and abs(st["ua"] - 10 * m_cp / 30.0) < 1e-9,
            "UA = q / LMTD (equal ends: LMTD is the difference)", f"{st['ua']:.4f} W/K")
    _assert(abs(r["hot"]["T_in"] - 60) < 1e-9 and abs(r["cold"]["T_in"] - 10) < 1e-9
            and abs(r["hot"]["dp"] - 20) < 1e-9 and abs(r["cold"]["dp"] - 20) < 1e-9,
            "inlets and drops follow each fluid's direction")
    _assert(abs(of._lmtd(30.0, 10.0) - 20.0 / math.log(3.0)) < 1e-12, "log-mean of unequal ends")
    t = np.arange(1, 101, dtype=float)
    full, cut = of._window(t, t * 2, 0.3), of._window(t[70:], t[70:] * 2, 0.3)
    _assert(np.array_equal(full, cut) and len(full) == 30,
            "the averaging window counts iterations, so a trimmed series reads the same")
    try:
        of.read_flow_results(TMP / "flow")
        _assert(False, "an unrun case is an error")
    except FileNotFoundError:
        _assert(True, "an unrun case is an error")


def test_heat_exchanger():
    print("\nO4  Heat exchanger validation")
    import example_heat_exchanger as hx
    d = hx.design()
    geo = hx.section_geometry(d)
    _assert(abs(geo["eps_hot"] - geo["eps_cold"]) < 1e-9 and 0.38 < geo["eps_hot"] < 0.42,
            "the section's two labyrinths are alike", f"porosity {geo['eps_hot']:.3f}")
    _assert(420 < geo["av_hot"] < 455 and 0.4 < geo["wall_t"] < 0.55, "area per volume and wall thickness",
            f"a_v {geo['av_hot']:.0f} 1/m, wall {geo['wall_t']:.2f} mm")
    p = np.array([[1.0, 2.0, 3.0], [4.0, 0.5, 6.5], [2.2, 5.1, 0.3]])
    g = hx._gyroid(np, p[:, 0], p[:, 1], p[:, 2], d.freq)
    hot, cold, solid = (hx._section_sdf(d, s)(p) for s in ("hot", "cold", "solid"))
    _assert(np.array_equal(hot < 0, g < -d.level) and np.array_equal(cold < 0, g > d.level)
            and np.array_equal(solid < 0, g > -d.level), "region signs follow the field's thresholds")
    ref = Path(ROOT) / "Examples" / "Advanced" / "cfd_reference"
    r = hx.cfd_report(ref, d, verbose=False)
    page = (Path(ROOT) / "wiki" / "Flow-and-Thermal-Validation.md").read_text()
    for key, pair, fmt in (("dp", r["flow"]["dp"], "{:.1f}"), ("h", r["flow"]["h"], "{:.0f}"),
                           ("ua", r["cht"]["ua"], "{:.3f}"), ("conjugate h", r["cht"]["h_hot"], "{:.0f}")):
        shown = [fmt.format(v) for v in pair]
        _assert(all(s in page for s in shown), f"the manual shows the reference {key}: CFD and model",
                " vs ".join(shown))


def test_run_case():
    print("\nO5  run_case")
    try:
        of.run_case(TMP / "flow", docker="/nonexistent/docker")
        _assert(False, "a missing docker raises")
    except FileNotFoundError:
        _assert(True, "a missing docker raises")
    if os.environ.get("FLUIDFORM_OPENFOAM") != "1" or not shutil.which("docker"):
        print("  skip  real run (set FLUIDFORM_OPENFOAM=1 with Docker and the image present)")
        return
    sphere = Sphere(center=(5, 3, 3), radius=2.0)
    case = of.export_flow_case(TMP / "run", sphere, ((0, 0, 0), (10, 6, 6)), 0.01, cell=1.0, refine=1,
                               planes=(2.0, 8.0), processors=1, iterations=200)
    try:
        of.run_case(case)
        r = of.read_flow_results(case)
        _assert(r["dp"] > 0 and 0 < r["theta_out"] < 1, "a small case meshes and solves in OpenFOAM",
                f"dp {r['dp']:.3f} Pa, theta_out {r['theta_out']:.3f}")
    except subprocess.CalledProcessError as e:
        _assert(False, "a small case meshes and solves in OpenFOAM", str(e)[:200])


if __name__ == "__main__":
    for t in (test_flow_export, test_cht_export, test_readers, test_heat_exchanger, test_run_case):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
