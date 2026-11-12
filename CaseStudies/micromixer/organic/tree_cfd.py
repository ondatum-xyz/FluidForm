"""3D OpenFOAM check of the flow through each tree, as built (the SDF's own surface, not the design model's tubes).

Each tree's fluid volume (tree_surfaces.py) is meshed with snappyHexMesh and solved with simpleFoam (laminar,
incompressible; Re is about 1, so effectively Stokes flow) at the same pressure drop from the inlet to the leaf
slots. The flow through each leaf and the total then answer two questions the design model could only assume:
does every leaf of a tree carry its intended share, and is the delivered ratio A : B still 1 : 3 with the real
bends, slots and fork blends in the way?

    python tree_surfaces.py A 800 && python tree_surfaces.py B 800
    python tree_cfd.py            # meshes and solves both (Docker), writes tree_cfd.json
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASES = HERE / "cfd_tree"
IMAGE = "opencfd/openfoam-default:2312"
BASHRC = "/usr/lib/openfoam/openfoam2312/etc/bashrc"
RHO = 1000.0
DP = 500.0                       # Pa, inlet to leaf slots, the same for both trees
NU = {"A": 1.2e-3 / RHO, "B": 4.0e-3 / RHO}
CELL = 0.030                     # background cell, mm; the surface is refined two levels (7.5 um)
HDR = "FoamFile\n{ version 2.0; format ascii; class %s; object %s; }\n"


def write_case(which, level=2):
    d = CASES / which
    info = json.loads((d / "surface.json").read_text())
    for sub in ("0", "constant/triSurface", "system"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    # the surface is in mm, the mesh in m
    def metres(m):
        return "   vertex " + " ".join("%.8g" % (float(v) * 1e-3) for v in m.groups())
    txt = re.sub(r"^\s*vertex\s+(\S+)\s+(\S+)\s+(\S+)", metres, (d / "surface.stl").read_text(), flags=re.M)
    (d / "constant/triSurface/tree.stl").write_text(txt)
    mm = 1e-3
    lo = np.array(info["bounds"][0]) - 0.08
    hi = np.array(info["bounds"][1]) + 0.08
    n = np.ceil((hi - lo) / CELL).astype(int)
    patches = [k for k in info["faces"] if k != "wall"]
    leaves = [k for k in patches if k.startswith("leaf")]
    (d / "system/blockMeshDict").write_text(HDR % ("dictionary", "blockMeshDict") + f"""
scale {mm};
vertices (({lo[0]} {lo[1]} {lo[2]}) ({hi[0]} {lo[1]} {lo[2]}) ({hi[0]} {hi[1]} {lo[2]}) ({lo[0]} {hi[1]} {lo[2]})
         ({lo[0]} {lo[1]} {hi[2]}) ({hi[0]} {lo[1]} {hi[2]}) ({hi[0]} {hi[1]} {hi[2]}) ({lo[0]} {hi[1]} {hi[2]}));
blocks (hex (0 1 2 3 4 5 6 7) ({n[0]} {n[1]} {n[2]}) simpleGrading (1 1 1));
boundary ( walls {{ type wall; faces ((0 3 2 1) (4 5 6 7) (0 1 5 4) (3 7 6 2) (0 4 7 3) (1 2 6 5)); }} );
""")
    regions = "".join(f"{k} {{ name {k}; }} " for k in patches + ["wall"])
    rlev = "".join(f"{k} {{ level ({level} {level}); patchInfo {{ type {'wall' if k == 'wall' else 'patch'}; }} }} " for k in patches + ["wall"])
    loc = " ".join(str(v * mm) for v in info["inside"])
    (d / "system/snappyHexMeshDict").write_text(HDR % ("dictionary", "snappyHexMeshDict") + f"""
castellatedMesh true; snap true; addLayers false;
geometry {{ tree.stl {{ type triSurfaceMesh; name tree; regions {{ {regions} }} }} }}
castellatedMeshControls {{
  maxLocalCells 20000000; maxGlobalCells 40000000; minRefinementCells 0; nCellsBetweenLevels 2;
  features ();
  refinementSurfaces {{ tree {{ level ({level} {level}); regions {{ {rlev} }} }} }}
  resolveFeatureAngle 60;
  refinementRegions {{}};
  locationInMesh ({loc});
  allowFreeStandingZoneFaces true;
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
    (d / "system/controlDict").write_text(HDR % ("dictionary", "controlDict") + """
application simpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime 3000; deltaT 1;
writeControl timeStep; writeInterval 3000; purgeWrite 1; writeFormat ascii; runTimeModifiable false;
""")
    (d / "system/fvSchemes").write_text(HDR % ("dictionary", "fvSchemes") + """
ddtSchemes { default steadyState; } gradSchemes { default Gauss linear; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U); div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; } interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
    (d / "system/fvSolution").write_text(HDR % ("dictionary", "fvSolution") + """
solvers { p { solver GAMG; smoother GaussSeidel; tolerance 1e-10; relTol 0.01; }
          U { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-12; relTol 0.1; } }
SIMPLE { nNonOrthogonalCorrectors 1; consistent yes; residualControl { p 1e-7; U 1e-8; } }
relaxationFactors { equations { U 0.9; } }
""")
    (d / "constant/transportProperties").write_text(HDR % ("dictionary", "transportProperties") +
                                                    f"transportModel Newtonian; nu {NU[which] * 1.0:.8g};\n")
    for nm in ("momentumTransport", "turbulenceProperties"):
        (d / "constant" / nm).write_text(HDR % ("dictionary", nm) + "simulationType laminar;\n")
    pin = DP / RHO
    bp = "".join(f"{k} {{ type fixedValue; value uniform 0; }} " for k in leaves)
    bu = "".join(f"{k} {{ type zeroGradient; }} " for k in leaves)
    (d / "0/p").write_text(HDR % ("volScalarField", "p") + f"""
dimensions [0 2 -2 0 0 0 0]; internalField uniform 0;
boundaryField {{ inlet {{ type fixedValue; value uniform {pin}; }} {bp} wall {{ type zeroGradient; }} walls {{ type zeroGradient; }} }}
""")
    (d / "0/U").write_text(HDR % ("volVectorField", "U") + f"""
dimensions [0 1 -1 0 0 0 0]; internalField uniform (0 0 0);
boundaryField {{ inlet {{ type pressureInletVelocity; value uniform (0 0 0); }} {bu} wall {{ type noSlip; }} walls {{ type noSlip; }} }}
""")
    (d / "run.sh").write_text(f"""#!/bin/bash
source {BASHRC}
cd /case
rm -rf constant/polyMesh postProcessing 0.orig [1-9]*
blockMesh > log.blockMesh 2>&1
snappyHexMesh -overwrite > log.snappy 2>&1
checkMesh > log.checkMesh 2>&1
simpleFoam > log.simpleFoam 2>&1
""")
    return d, patches


def run_case(d):
    subprocess.run(["docker", "run", "--rm", "--entrypoint", "bash", "-v", f"{d}:/case", IMAGE, "/case/run.sh"], check=True)


def collect(d, patches):
    """Volumetric flow (m^3/s) through each patch: the sum of phi over its faces, from the last time written."""
    t = max((p for p in d.iterdir() if p.is_dir() and re.fullmatch(r"\d+", p.name) and p.name != "0"), key=lambda p: int(p.name))
    txt = (t / "phi").read_text()
    bf = txt[txt.index("boundaryField"):]
    q = {}
    for k in patches:
        m = re.search(r"\b%s\s*\{[^}]*?value\s+(?:nonuniform\s+List<scalar>\s*\d+\s*\(([^)]*)\)|uniform\s+(\S+);)" % k, bf, re.S)
        q[k] = float(sum(float(v) for v in m.group(1).split())) if m.group(1) else 0.0
    return q


def model_flows():
    """What the design model predicts at DP: the straight-tube resistance of each tree. B's is the optimised
    eight-leaf tree's, which wall_tree.py matches by construction."""
    from organic_model import Tree
    g = json.loads((HERE / "organic_design.json").read_text())
    out = {}
    for which, widths, mu, stem in (("A", g["a_diam_mm"], 1.2e-3, g["stem_mm"][0]), ("B", g["b_diam_mm"], 4.0e-3, g["stem_mm"][1])):
        t = Tree(3, g["lam_mm"] * 1e-3 * 8, np.asarray(widths) * 1e-3, mu, stem=stem * 1e-3)
        out[which] = DP / t.resistance()
    return out


def main(trees=("A", "B")):
    path = HERE / "tree_cfd.json"
    out = json.loads(path.read_text()) if path.exists() and len(trees) < 2 else {}
    model = model_flows()
    for which in trees:
        d, patches = write_case(which)
        print("running", which, flush=True)
        run_case(d)
        q = collect(d, patches)
        leaves = np.array([q[k] for k in patches if k.startswith("leaf")])
        cells = re.findall(r"cells:\s+(\d+)", (d / "log.checkMesh").read_text())
        out[which] = dict(Q_ul_min=-q["inlet"] * 6e10, Q_model_ul_min=model[which] * 6e10, leaf_share=(leaves / leaves.sum()).tolist(),
                          leaf_flow_ul_min=(leaves * 6e10).tolist(), cells=int(cells[0]) if cells else None,
                          mass_balance=float(leaves.sum() + q["inlet"]) / abs(q["inlet"]))
    out["B_scale"] = json.loads((HERE / "organic_design.json").read_text())["b_tree"].get("scale", 1.0)
    out["ratio_A_to_B_cfd"] = out["A"]["Q_ul_min"] / out["B"]["Q_ul_min"]
    out["ratio_A_to_B_model"] = model["A"] / model["B"]
    out["dp_pa"] = DP
    json.dump(out, open(HERE / "tree_cfd.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    import sys
    main(tuple(sys.argv[1:]) or ("A", "B"))
