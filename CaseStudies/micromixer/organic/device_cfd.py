"""End-to-end 3D OpenFOAM run of the whole micromixer: both trees, the slots, the channel and the outlet, one mesh.

The fluid volume is the example's own SDF (tree_surfaces.py ALL), meshed with snappyHexMesh. simpleFoam gives the
flow with the two inlets set to the calibrated flows (A 7.5, B 22.5 uL/min; tree_cfd.py showed the real trees deliver
these at one pressure). In Stokes flow with set inflows the velocity field does not depend on the viscosity's value,
so one viscosity (the mixed stream's) is used throughout. scalarTransportFoam then carries the mixture fraction
(1 = fluid A, 0 = fluid B) to steady state with the mixed stream's diffusivity.

    python tree_surfaces.py ALL 1600
    python device_cfd.py           # mesh + flow + mixture fraction (Docker, about an hour), writes device_cfd.json
    python device_cfd.py --sample  # only re-read the fields: mixing index along the channel, maps for the render

The mixture fraction's residual stalls near 3e-4 (the bounded limiter), so the solve runs a fixed 2400 iterations; the
fields at 1200 and 2400 agree to 1e-6.
"""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from organic_model import D0, Spec, mix_viscosity
from tree_cfd import BASHRC, HDR, IMAGE

HERE = Path(__file__).resolve().parent
CASE = HERE / "cfd_device"
CELL = 0.030          # background cell, mm; refined two levels at the walls (7.5 um)
NPROC = 6


def params():
    g = json.loads((HERE / "organic_design.json").read_text())
    spec = Spec()
    f = g["f"]
    q = g["Q_ul_min"] * 1e-9 / 60.0
    mu = mix_viscosity(spec.mu_a, spec.mu_b, f)
    return dict(g=g, f=f, qa=q * f, qb=q * (1.0 - f), nu=mu / 1000.0, D=D0 * 1e-3 / mu)


def write_case():
    p = params()
    d = CASE
    info = json.loads((d / "surface.json").read_text())
    for sub in ("0", "constant/triSurface", "system"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    txt = re.sub(r"^\s*vertex\s+(\S+)\s+(\S+)\s+(\S+)",
                 lambda m: "   vertex " + " ".join("%.8g" % (float(v) * 1e-3) for v in m.groups()),
                 (d / "surface.stl").read_text(), flags=re.M)
    (d / "constant/triSurface/device.stl").write_text(txt)
    lo = np.array(info["bounds"][0]) - 0.08
    hi = np.array(info["bounds"][1]) + 0.08
    lo[0], hi[0] = info["x_in"] - 0.06, info["x_out"] + 0.06
    n = np.ceil((hi - lo) / CELL).astype(int)
    (d / "system/blockMeshDict").write_text(HDR % ("dictionary", "blockMeshDict") + f"""
scale 0.001;
vertices (({lo[0]} {lo[1]} {lo[2]}) ({hi[0]} {lo[1]} {lo[2]}) ({hi[0]} {hi[1]} {lo[2]}) ({lo[0]} {hi[1]} {lo[2]})
          ({lo[0]} {lo[1]} {hi[2]}) ({hi[0]} {lo[1]} {hi[2]}) ({hi[0]} {hi[1]} {hi[2]}) ({lo[0]} {hi[1]} {hi[2]}));
blocks (hex (0 1 2 3 4 5 6 7) ({n[0]} {n[1]} {n[2]}) simpleGrading (1 1 1));
boundary ( walls {{ type wall; faces ((0 3 2 1) (4 5 6 7) (0 1 5 4) (3 7 6 2) (0 4 7 3) (1 2 6 5)); }} );
""")
    patches = ["inletA", "inletB", "outlet"]
    regions = "".join(f"{k} {{ name {k}; }} " for k in patches + ["wall"])
    rlev = "".join(f"{k} {{ level (2 2); patchInfo {{ type {'wall' if k == 'wall' else 'patch'}; }} }} " for k in patches + ["wall"])
    loc = " ".join(str(v * 1e-3) for v in info["inside"])
    (d / "system/snappyHexMeshDict").write_text(HDR % ("dictionary", "snappyHexMeshDict") + f"""
castellatedMesh true; snap true; addLayers false;
geometry {{ device.stl {{ type triSurfaceMesh; name device; regions {{ {regions} }} }} }}
castellatedMeshControls {{
  maxLocalCells 30000000; maxGlobalCells 60000000; minRefinementCells 0; nCellsBetweenLevels 2;
  features ();
  refinementSurfaces {{ device {{ level (2 2); regions {{ {rlev} }} }} }}
  resolveFeatureAngle 60; refinementRegions {{}};
  locationInMesh ({loc}); allowFreeStandingZoneFaces true;
}}
snapControls {{ nSmoothPatch 3; tolerance 2.0; nSolveIter 60; nRelaxIter 5; nFeatureSnapIter 10;
  implicitFeatureSnap false; explicitFeatureSnap false; multiRegionFeatureSnap false; }}
addLayersControls {{ relativeSizes true; layers {{}}; expansionRatio 1.0; finalLayerThickness 0.3; minThickness 0.1;
  nGrow 0; featureAngle 60; nRelaxIter 3; nSmoothSurfaceNormals 1; nSmoothNormals 3; nSmoothThickness 10;
  maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3; minMedialAxisAngle 90; nBufferCellsNoExtrude 0;
  nLayerIter 50; }}
meshQualityControls {{ maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-30;
  minTetQuality -1e30; minArea -1; minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.02; minVolRatio 0.01;
  minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75; }}
mergeTolerance 1e-6;
""")
    (d / "system/decomposeParDict").write_text(HDR % ("dictionary", "decomposeParDict") +
                                               f"numberOfSubdomains {NPROC}; method scotch;\n")
    flow = """
application simpleFoam; startFrom latestTime; startTime 0; stopAt endTime; endTime 4000; deltaT 1;
writeControl timeStep; writeInterval 4000; purgeWrite 1; writeFormat binary; runTimeModifiable false;
"""
    (d / "system/controlDict").write_text(HDR % ("dictionary", "controlDict") + flow)
    (d / "system/controlDict.flow").write_text(HDR % ("dictionary", "controlDict") + flow)
    (d / "system/controlDict.scalar").write_text(HDR % ("dictionary", "controlDict") + """
application scalarTransportFoam; startFrom latestTime; startTime 0; stopAt endTime; endTime 2525; deltaT 1;
writeControl timeStep; writeInterval 400; purgeWrite 1; writeFormat binary; runTimeModifiable false;
""")
    (d / "system/fvSchemes").write_text(HDR % ("dictionary", "fvSchemes") + """
ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U); div((nuEff*dev2(T(grad(U))))) Gauss linear;
             div(phi,T) bounded Gauss limitedLinear01 1; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
    (d / "system/fvSolution").write_text(HDR % ("dictionary", "fvSolution") + """
solvers { p { solver GAMG; smoother GaussSeidel; tolerance 1e-10; relTol 0.01; }
          U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0.1; }
          T { solver PBiCGStab; preconditioner DILU; tolerance 1e-12; relTol 0.001; } }
SIMPLE { nNonOrthogonalCorrectors 1; consistent yes; residualControl { p 1e-6; U 1e-7; T 1e-8; } }
relaxationFactors { equations { U 0.9; T 0.95; } }
""")
    (d / "constant/transportProperties").write_text(HDR % ("dictionary", "transportProperties") +
                                                    f"transportModel Newtonian; nu {p['nu']:.8g}; DT {p['D']:.8g};\n")
    for nm in ("momentumTransport", "turbulenceProperties"):
        (d / "constant" / nm).write_text(HDR % ("dictionary", nm) + "simulationType laminar;\n")
    (d / "0/p").write_text(HDR % ("volScalarField", "p") + """
dimensions [0 2 -2 0 0 0 0]; internalField uniform 0;
boundaryField { inletA { type zeroGradient; } inletB { type zeroGradient; } outlet { type fixedValue; value uniform 0; }
  wall { type zeroGradient; } walls { type zeroGradient; } }
""")
    (d / "0/U").write_text(HDR % ("volVectorField", "U") + f"""
dimensions [0 1 -1 0 0 0 0]; internalField uniform (0 0 0);
boundaryField {{
  inletA {{ type flowRateInletVelocity; volumetricFlowRate {p['qa']:.8g}; value uniform (0 0 0); }}
  inletB {{ type flowRateInletVelocity; volumetricFlowRate {p['qb']:.8g}; value uniform (0 0 0); }}
  outlet {{ type zeroGradient; }} wall {{ type noSlip; }} walls {{ type noSlip; }} }}
""")
    (d / "T.template").write_text(HDR % ("volScalarField", "T") + """
dimensions [0 0 0 0 0 0 0]; internalField uniform 0.25;
boundaryField { inletA { type fixedValue; value uniform 1; } inletB { type fixedValue; value uniform 0; }
  outlet { type zeroGradient; } wall { type zeroGradient; } walls { type zeroGradient; } }
""")
    mpi = f"mpirun --allow-run-as-root --oversubscribe -np {NPROC}"
    (d / "run.sh").write_text(f"""#!/bin/bash
source {BASHRC}
cd /case
set -e
if [ "$1" != "scalar" ]; then
  rm -rf constant/polyMesh processor* [1-9]*
  blockMesh > log.blockMesh 2>&1
  snappyHexMesh -overwrite > log.snappy 2>&1
  checkMesh > log.checkMesh 2>&1
  cp system/controlDict.flow system/controlDict
  decomposePar -force > log.decompose 2>&1
  {mpi} simpleFoam -parallel > log.simpleFoam 2>&1
  reconstructPar -latestTime > log.reconstruct 2>&1
  rm -rf processor*
fi
t=$(foamListTimes -latestTime | tail -1)
cp T.template $t/T
cp system/controlDict.scalar system/controlDict
decomposePar -force -latestTime > log.decompose2 2>&1
{mpi} scalarTransportFoam -parallel > log.scalar 2>&1
reconstructPar -latestTime > log.reconstruct2 2>&1
rm -rf processor*
sed -i 's/writeFormat binary/writeFormat ascii/' system/controlDict
postProcess -latestTime -func writeCellCentres > log.cc 2>&1
postProcess -latestTime -func writeCellVolumes > log.cv 2>&1
foamFormatConvert -latestTime > log.convert 2>&1
""")
    return d


def read_field(path, ncomp):
    """internalField of an ASCII OpenFOAM field file, as an (n,) or (n, ncomp) array."""
    txt = path.read_text()
    m = re.search(r"internalField\s+nonuniform\s+List<\w+>\s*(\d+)\s*\(", txt)
    if m is None:
        v = float(re.search(r"internalField\s+uniform\s+(\S+);", txt).group(1))
        return None if ncomp > 1 else v
    n = int(m.group(1))
    body = txt[m.end():]
    if ncomp == 1:
        return np.array(body[:body.index(")")].split()[:n], float)
    vals = re.findall(r"\(([^()]*)\)", body[:body.index("\n)")])[:n]
    return np.array([v.split() for v in vals], float)


def sample():
    """Mixing index along the channel and a mid-depth map of the mixture fraction, from the last time."""
    p = params()
    g = p["g"]
    t = max((q for q in CASE.iterdir() if q.is_dir() and re.fullmatch(r"\d+", q.name)), key=lambda q: int(q.name))
    T = read_field(t / "T", 1)
    U = read_field(t / "U", 3)
    C = read_field(t / "C", 3) * 1e3                    # mm
    V = read_field(t / "V", 1)
    L = g["L_taper_mm"] + g["L_straight_mm"]
    f = p["f"]
    xs = np.linspace(0.05, L, 160)
    dx = xs[1] - xs[0]
    mix = []
    for x in xs:
        s = (np.abs(C[:, 0] - x) < dx / 2) & (np.abs(C[:, 1]) < 0.06)
        w = np.clip(U[s, 0], 0, None) * V[s]
        cbar = (w * T[s]).sum() / w.sum()
        var = (w * (T[s] - cbar) ** 2).sum() / w.sum()
        mix.append(1.0 - math.sqrt(var) / math.sqrt(f * (1 - f)))
    # a map for the render: mixture fraction on a grid over x (mm) and z (mm), averaged through the depth
    nx, nz = 1100, 280
    x0, x1, z0, z1 = -0.05, L + 2.4, -1.30, 1.30
    s = (C[:, 0] > x0) & (C[:, 0] < x1) & (np.abs(C[:, 1]) < 0.35)
    ix = np.clip(((C[s, 0] - x0) / (x1 - x0) * nx).astype(int), 0, nx - 1)
    iz = np.clip(((C[s, 2] - z0) / (z1 - z0) * nz).astype(int), 0, nz - 1)
    num = np.zeros((nx, nz)); den = np.zeros((nx, nz))
    np.add.at(num, (ix, iz), T[s] * V[s]); np.add.at(den, (ix, iz), V[s])
    cmap = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
    np.savez_compressed(CASE / "mixture_map.npz", c=cmap, x0=x0, x1=x1, z0=z0, z1=z1, xs=xs, mix=np.array(mix))
    ina = (C[:, 0] < -2.0) & (C[:, 2] < 0)
    out = dict(cells=int(len(T)), time=t.name, mix_at_mm={str(k): float(np.interp(k, xs, mix)) for k in (1, 2, 4, 6, 8)},
               mix_exit=float(mix[-1]), T_min=float(T.min()), T_max=float(T.max()),
               outlet_mean_T=float(np.average(T[C[:, 0] > L + 1.4], weights=V[C[:, 0] > L + 1.4])))
    json.dump(out, open(HERE / "device_cfd.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def main():
    if "--sample" not in sys.argv:
        d = write_case()
        arg = ["scalar"] if "--scalar" in sys.argv else []
        subprocess.run(["docker", "run", "--rm", "--entrypoint", "bash", "-v", f"{d}:/case", IMAGE, "/case/run.sh"] + arg,
                       check=True)
    sample()


if __name__ == "__main__":
    main()
