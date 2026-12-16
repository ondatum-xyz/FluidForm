"""OpenFOAM cases from SDFs, and their results read back (issue #308).

FluidForm's flow parts report performance from correlations (Ergun,
Wakao-Kaguei, Gnielinski). This module writes a case that checks such a
figure against a flow solution, and reads the answer back.

`export_flow_case` writes a laminar, incompressible case for ``simpleFoam``
over a box of fluid with a solid in it:

* the box is the ``blockMesh`` background mesh; its face at the low end of
  the flow axis is the ``inlet`` (uniform velocity), the high end the
  ``outlet`` (fixed pressure) and the other four the ``sides`` (``slip`` by
  default: a cut through a larger lattice, not a duct);
* the solid, any FluidForm object or ``f(points) -> sdf`` in millimetres, is
  meshed (marching cubes, clipped a little past the box) to
  ``constant/triSurface/walls.stl`` in metres, and ``snappyHexMesh`` cuts it
  out of the box as the no-slip ``walls`` patch;
* a temperature rides along as a passive scalar (the ``scalarTransport``
  function object, diffusivity k / (rho cp)): 0 at the inlet, 1 on the walls.
  Constant properties make it exact for heat transfer from an isothermal
  wall, so the bulk temperature along the flow gives the heat-transfer
  coefficient (`read_flow_results`);
* ``surfaceFieldValue`` function objects write the area-averaged pressure
  and the flow-weighted temperature on the inlet, the outlet and on planes
  across the flow, and the wetted area of the walls.

The case runs unmodified with ``./Allrun`` in an OpenFOAM v2312 (openfoam.com)
environment; `run_case` runs it in the ``opencfd/openfoam-default`` Docker
image. Nothing here needs OpenFOAM to write a case or read one back.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

IMAGE = "opencfd/openfoam-default:2312"
_AXES = "xyz"


@dataclass(frozen=True)
class Fluid:
    """A constant-property Newtonian fluid (SI units)."""
    name: str = "water"
    rho: float = 992.2           # kg/m^3
    mu: float = 0.653e-3         # Pa s
    k: float = 0.631             # W/m K
    cp: float = 4179.0           # J/kg K

    @property
    def nu(self) -> float:
        return self.mu / self.rho

    @property
    def alpha(self) -> float:
        """Thermal diffusivity, m^2/s."""
        return self.k / (self.rho * self.cp)

    @property
    def pr(self) -> float:
        return self.mu * self.cp / self.k


WATER_40C = Fluid()


# ── Geometry ────────────────────────────────────────────────────────────────

def _sdf_function(solid):
    """``f(points mm) -> sdf mm`` for a FluidForm object or a callable."""
    if hasattr(solid, "evaluate"):
        return lambda p: np.asarray(solid.evaluate(np.asarray(p, np.float64)), np.float64)
    if callable(solid):
        return lambda p: np.asarray(solid(np.asarray(p, np.float64)), np.float64)
    raise TypeError("solid must be a FluidForm object (with .evaluate) or f(points) -> sdf")


def _box_sdf(p, lo, hi):
    c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
    q = np.abs(p - c) - h
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)


def _grid_points(origin, step, shape):
    axes = [origin[i] + np.arange(shape[i]) * step[i] for i in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def solid_surface(solid, box, cell, voxel=None, tolerance=None):
    """The solid's surface inside ``box`` (plus a margin of two cells, so the
    surface runs out through the box's faces), as a trimesh in millimetres.
    ``voxel`` is the marching-cubes grid (default a third of ``cell``) and
    ``tolerance`` the simplification tolerance (default a quarter of ``voxel``)."""
    from .marching_cubes import _mesh_fields
    f = _sdf_function(solid)
    lo, hi = (np.asarray(b, np.float64) for b in box)
    m = 2.0 * cell
    clip_lo, clip_hi = lo - m, hi + m
    voxel = float(voxel or cell / 3.0)
    tolerance = voxel / 4.0 if tolerance is None else tolerance
    origin = clip_lo - voxel
    shape = tuple(int(n) for n in np.ceil((clip_hi - clip_lo) / voxel).astype(int) + 3)

    def sample(o, st, sh):
        p = _grid_points(np.asarray(o, np.float64), np.asarray(st, np.float64), sh)
        d = np.maximum(f(p), _box_sdf(p, clip_lo, clip_hi))
        return [d.reshape(sh).astype(np.float32)]

    mesh = _mesh_fields(sample, 1, origin, voxel, shape, tolerance or None)[0]
    if mesh is None:
        raise ValueError("the solid has no surface inside the box")
    return mesh


def _write_stl(path, mesh, name, scale):
    """ASCII STL with a named solid (snappyHexMesh names regions by it)."""
    v = np.asarray(mesh.vertices, np.float64) * scale
    f = np.asarray(mesh.faces, np.int64)
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    rows = np.concatenate([n[:, None, :], tri], axis=1).reshape(len(f), 12)
    fmt = ("facet normal %.6e %.6e %.6e\n outer loop\n  vertex %.9e %.9e %.9e\n"
           "  vertex %.9e %.9e %.9e\n  vertex %.9e %.9e %.9e\n endloop\nendfacet\n")
    with open(path, "w") as fh:
        fh.write(f"solid {name}\n")
        for lo in range(0, len(rows), 100_000):
            fh.write("".join(fmt % tuple(r) for r in rows[lo:lo + 100_000].tolist()))
        fh.write(f"endsolid {name}\n")


def _location_in_mesh(clearance, box, axis, cell, clear_fraction=0.6):
    """A point in a region (where ``clearance(points)``, its distance to the
    region's walls, is positive), well clear of them, as near the inlet as
    such points go (snappyHexMesh keeps the region holding it)."""
    lo, hi = (np.asarray(b, np.float64) for b in box)
    step = np.full(3, cell / 2.0)
    shape = tuple(int(n) for n in np.maximum(np.floor((hi - lo) / step).astype(int) - 1, 1))
    p = _grid_points(lo + step, step, shape)
    clear = np.minimum(clearance(p), -_box_sdf(p, lo, hi))
    if clear.max() <= 0:
        raise ValueError("the region has no cells inside the box")
    good = clear >= clear_fraction * clear.max()
    i = np.flatnonzero(good)[np.argmin(p[good, axis])]
    # Off any cell face of the background mesh.
    return p[i] + np.array([0.0123, 0.0217, 0.0311]) * cell


# ── Dictionaries ────────────────────────────────────────────────────────────

_BANNER = """/*--------------------------------*- C++ -*----------------------------------*\\
  Written by FluidForm (fluidform.openfoam) for OpenFOAM v2312 (openfoam.com)
\\*---------------------------------------------------------------------------*/
"""


def _header(cls, obj, location=None):
    loc = f'    location    "{location}";\n' if location else ""
    return (_BANNER + "FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
            f"    class       {cls};\n{loc}    object      {obj};\n}}\n\n")


def _vec(v):
    return "(" + " ".join(f"{x:.9g}" for x in v) + ")"


# Hex faces of the box block, outward, by (axis, side).
_FACES = {(0, 0): (0, 4, 7, 3), (0, 1): (2, 6, 5, 1), (1, 0): (1, 5, 4, 0),
          (1, 1): (3, 7, 6, 2), (2, 0): (0, 3, 2, 1), (2, 1): (4, 5, 6, 7)}


def _block_mesh(lo, hi, n, axis, names=("inlet", "outlet", "sides")):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
             (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    face = lambda k: "(" + " ".join(map(str, _FACES[k])) + ")"
    sides = [face((a, s)) for a in range(3) if a != axis for s in (0, 1)]
    return (_header("dictionary", "blockMeshDict") + "scale 1;\n\nvertices\n(\n"
            + "".join(f"    {_vec(v)}\n" for v in verts) + ");\n\n"
            f"blocks\n(\n    hex (0 1 2 3 4 5 6 7) ({n[0]} {n[1]} {n[2]}) simpleGrading (1 1 1)\n);\n\n"
            "boundary\n(\n"
            f"    {names[0]}\n    {{\n        type patch;\n        faces ({face((axis, 0))});\n    }}\n"
            f"    {names[1]}\n    {{\n        type patch;\n        faces ({face((axis, 1))});\n    }}\n"
            f"    {names[2]}\n    {{\n        type patch;\n        faces ({' '.join(sides)});\n    }}\n"
            ");\n")


def _snappy(location, refine, layers, surfaces=("walls",)):
    """``location``: one point (single region), or {region: point} (one
    cellZone per region, for splitMeshRegions)."""
    geometry = "".join(f"    {s}.stl\n    {{\n        type triSurfaceMesh;\n        name {s};\n    }}\n"
                       for s in surfaces)
    refinement = "".join(f"        {s}\n        {{\n            level ({refine} {refine});\n"
                         f"            patchInfo {{ type wall; }}\n        }}\n" for s in surfaces)
    if isinstance(location, dict):
        where = ("locationsInMesh\n    (\n" + "".join(f"        ({_vec(p)} {r})\n" for r, p in location.items())
                 + "    );")
    else:
        where = f"locationInMesh      {_vec(location)};"
    layer_spec = "".join(f"        {s} {{ nSurfaceLayers {int(layers)}; }}\n" for s in surfaces)
    return (_header("dictionary", "snappyHexMeshDict") + f"""castellatedMesh true;
snap            true;
addLayers       {"true" if layers else "false"};

geometry
{{
{geometry}}}

castellatedMeshControls
{{
    maxLocalCells       2000000;
    maxGlobalCells      20000000;
    minRefinementCells  0;
    maxLoadUnbalance    0.10;
    nCellsBetweenLevels 3;
    features            ();
    refinementSurfaces
    {{
{refinement}    }}
    resolveFeatureAngle 30;
    refinementRegions   {{}}
    {where}
    allowFreeStandingZoneFaces true;
}}

snapControls
{{
    nSmoothPatch        3;
    tolerance           2.0;
    nSolveIter          50;
    nRelaxIter          5;
    nFeatureSnapIter    10;
    implicitFeatureSnap true;
    explicitFeatureSnap false;
    multiRegionFeatureSnap false;
}}

addLayersControls
{{
    relativeSizes       true;
    layers
    {{
{layer_spec}    }}
    expansionRatio      1.2;
    finalLayerThickness 0.4;
    minThickness        0.1;
    nGrow               0;
    featureAngle        120;
    slipFeatureAngle    30;
    nRelaxIter          3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals      3;
    nSmoothThickness    10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle  90;
    nBufferCellsNoExtrude 0;
    nLayerIter          50;
}}

meshQualityControls
{{
    maxNonOrtho         65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave          80;
    minVol              1e-18;
    minTetQuality       1e-15;
    minArea             -1;
    minTwist            0.02;
    minDeterminant      0.001;
    minFaceWeight       0.05;
    minVolRatio         0.01;
    minTriangleTwist    -1;
    nSmoothScale        4;
    errorReduction      0.75;
    relaxed {{ maxNonOrtho 75; }}
}}

mergeTolerance 1e-6;
""")


def _plane_fo(name, point, normal):
    return f"""    {name}
    {{
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    timeStep;
        writeInterval   10;
        log             false;
        writeFields     false;
        regionType      sampledSurface;
        name            {name};
        sampledSurfaceDict
        {{
            type        cuttingPlane;
            point       {_vec(point)};
            normal      {_vec(normal)};
            interpolate false;
        }}
        operation       areaAverage;
        fields          (p);
        writeArea       true;
    }}
    {name}_T
    {{
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    timeStep;
        writeInterval   10;
        log             false;
        writeFields     false;
        regionType      sampledSurface;
        name            {name}_T;
        sampledSurfaceDict
        {{
            type        cuttingPlane;
            point       {_vec(point)};
            normal      {_vec(normal)};
            interpolate false;
        }}
        operation       weightedAverage;
        weightField     U;
        fields          (T U);
    }}
"""


def _patch_fo(name, patch, operation, fields, weight=None, area=False):
    w = f"        weightField     {weight};\n" if weight else ""
    a = "        writeArea       true;\n" if area else ""
    return f"""    {name}
    {{
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    timeStep;
        writeInterval   10;
        log             false;
        writeFields     false;
        regionType      patch;
        name            {patch};
        operation       {operation};
        fields          ({" ".join(fields)});
{w}{a}    }}
"""


def _control(iterations, alpha, planes, axis):
    normal = [0.0, 0.0, 0.0]
    normal[axis] = 1.0
    fos = (f"""    T
    {{
        type            scalarTransport;
        libs            (solverFunctionObjects);
        field           T;
        D               {alpha:.6e};
        bounded01       false;
        writeControl    writeTime;
    }}
"""
           + _patch_fo("inletP", "inlet", "areaAverage", ["p"], area=True)
           + _patch_fo("outletP", "outlet", "areaAverage", ["p"], area=True)
           + _patch_fo("inletT", "inlet", "weightedAverage", ["T"], weight="phi")
           + _patch_fo("outletT", "outlet", "weightedAverage", ["T"], weight="phi")
           + _patch_fo("wallArea", "walls", "areaAverage", ["p"], area=True)
           + "".join(_plane_fo(f"plane{i}", pt, normal) for i, pt in enumerate(planes))
           + """    residuals
    {
        type            solverInfo;
        libs            (utilityFunctionObjects);
        fields          (U p T);
        writeResidualFields no;
    }
""")
    return (_header("dictionary", "controlDict") + f"""application     simpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {int(iterations)};
deltaT          1;
writeControl    timeStep;
writeInterval   {int(iterations)};
purgeWrite      1;
writeFormat     binary;
writePrecision  8;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{{
{fos}}}
""")


_FV_SCHEMES = """ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; grad(U) cellLimited Gauss linear 1; grad(T) cellLimited Gauss linear 1; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div(phi,T)      bounded Gauss linearUpwind grad(T);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes   { default limited corrected 0.5; }
wallDist        { method meshWave; }
"""

_FV_SOLUTION = """solvers
{
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-8;
        relTol          0.05;
    }
    "(U|T)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-9;
        relTol          0.05;
    }
}

SIMPLE
{
    consistent      yes;
    nNonOrthogonalCorrectors 1;
    residualControl
    {
        p               1e-5;
        U               1e-6;
    }
}

relaxationFactors
{
    equations
    {
        U               0.9;
        T               0.9;
    }
}
"""


def _field(cls, name, dims, internal, patches):
    body = "".join(f"    {p}\n    {{\n" + "".join(f"        {k:<15} {v};\n" for k, v in entries.items())
                   + "    }\n" for p, entries in patches.items())
    return (_header(cls, name, "0") + f"dimensions      {dims};\n\ninternalField   {internal};\n\n"
            f"boundaryField\n{{\n{body}}}\n")


def _fields(velocity, axis, sides):
    u = [0.0, 0.0, 0.0]
    u[axis] = velocity
    side_u = {"type": "slip"} if sides == "slip" else {"type": "noSlip"}
    U = _field("volVectorField", "U", "[0 1 -1 0 0 0 0]", f"uniform {_vec(u)}", {
        "inlet": {"type": "fixedValue", "value": f"uniform {_vec(u)}"},
        "outlet": {"type": "inletOutlet", "inletValue": "uniform (0 0 0)", "value": f"uniform {_vec(u)}"},
        "walls": {"type": "noSlip"},
        "sides": side_u,
    })
    p = _field("volScalarField", "p", "[0 2 -2 0 0 0 0]", "uniform 0", {
        "inlet": {"type": "zeroGradient"},
        "outlet": {"type": "fixedValue", "value": "uniform 0"},
        "walls": {"type": "zeroGradient"},
        "sides": {"type": "zeroGradient"},
    })
    T = _field("volScalarField", "T", "[0 0 0 0 0 0 0]", "uniform 0", {
        "inlet": {"type": "fixedValue", "value": "uniform 0"},
        "outlet": {"type": "inletOutlet", "inletValue": "uniform 0", "value": "uniform 0"},
        "walls": {"type": "fixedValue", "value": "uniform 1"},
        "sides": {"type": "zeroGradient"},
    })
    return {"U": U, "p": p, "T": T}


_ALLRUN = """#!/bin/sh
# Mesh and solve. Needs an OpenFOAM v2312 (openfoam.com) environment, e.g.
#   docker run --rm -v "$PWD":/case --entrypoint bash \\
#       -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \\
#       {image} -lc /case/Allrun
cd "${{0%/*}}" || exit
. ${{WM_PROJECT_DIR:?}}/bin/tools/RunFunctions

runApplication blockMesh || exit 1
runApplication snappyHexMesh -overwrite || exit 1
runApplication checkMesh -constant || exit 1
restore0Dir
{solve}
"""

_ALLCLEAN = """#!/bin/sh
cd "${0%/*}" || exit
. ${WM_PROJECT_DIR:?}/bin/tools/CleanFunctions
cleanCase0
rm -rf constant/polyMesh
"""


def _decompose(n):
    return (_header("dictionary", "decomposeParDict")
            + f"numberOfSubdomains {int(n)};\n\nmethod          scotch;\n")


# ── Export ──────────────────────────────────────────────────────────────────

def export_flow_case(case_dir, solid, box, velocity, *, fluid: Fluid = WATER_40C, axis=0,
                     cell=0.5, refine=1, layers=0, sides="slip", planes=(), voxel=None,
                     tolerance=None, processors=4, iterations=3000, image=IMAGE, notes=None):
    """Write a laminar flow case: the fluid in ``box`` around ``solid``.

    Args:
        case_dir: The case directory (made; files in it are overwritten).
        solid: The solid, negative inside, in mm: a FluidForm object or
            ``f(points) -> sdf``.
        box: ``(lo, hi)`` corners of the fluid domain, mm.
        velocity: Inlet velocity, m/s (with a clear inlet face, the
            superficial velocity of whatever the flow passes through).
        fluid: Constant properties (`Fluid`).
        axis: Flow axis, 0-2: inlet at the box's low end, outlet at its high end.
        cell: Background cell size, mm; ``refine`` halvings at the walls.
        layers: Prism layers on the walls (0: none; laminar cases rarely need them).
        sides: ``"slip"`` (a cut through something larger) or ``"wall"``.
        planes: Positions along ``axis`` (mm) of planes across the flow on
            which the pressure and the bulk temperature are reported.
        voxel, tolerance: The STL's marching-cubes grid and simplification
            tolerance, mm (default half the refined cell, a quarter of that).
        processors: Parallel solve (1: serial).
        iterations: SIMPLE iterations at most (it stops earlier when converged).
        notes: Anything to keep in ``fluidform_case.json`` beside the settings.

    Returns:
        The case directory, as a Path.
    """
    if sides not in ("slip", "wall"):
        raise ValueError(f"sides must be 'slip' or 'wall', got {sides!r}")
    case = Path(case_dir)
    lo, hi = (np.asarray(b, np.float64) for b in box)
    if np.any(hi <= lo):
        raise ValueError("box must be (lo, hi) with lo < hi on every axis")
    f = _sdf_function(solid)
    fine = cell / 2 ** refine
    mesh = solid_surface(solid, (lo, hi), cell, voxel=voxel or fine / 2.0, tolerance=tolerance)
    location = _location_in_mesh(f, (lo, hi), axis, fine)
    n = np.maximum(np.round((hi - lo) / cell).astype(int), 1)

    for sub in ("0.orig", "constant/triSurface", "system"):
        (case / sub).mkdir(parents=True, exist_ok=True)
    shutil.rmtree(case / "0", ignore_errors=True)
    mm = 1e-3
    _write_stl(case / "constant/triSurface/walls.stl", mesh, "walls", mm)
    sysd, cons = case / "system", case / "constant"
    (sysd / "blockMeshDict").write_text(_block_mesh(lo * mm, hi * mm, n, axis))
    (sysd / "snappyHexMeshDict").write_text(_snappy(location * mm, refine, layers))
    (sysd / "controlDict").write_text(_control(iterations, fluid.alpha, [
        tuple(float(c) for c in np.where(np.arange(3) == axis, x, 0.5 * (lo + hi)) * mm) for x in planes], axis))
    (sysd / "fvSchemes").write_text(_header("dictionary", "fvSchemes") + _FV_SCHEMES)
    (sysd / "fvSolution").write_text(_header("dictionary", "fvSolution") + _FV_SOLUTION)
    (sysd / "decomposeParDict").write_text(_decompose(max(1, processors)))
    (cons / "transportProperties").write_text(
        _header("dictionary", "transportProperties", "constant")
        + f"transportModel  Newtonian;\n\nnu              {fluid.nu:.6e};\n")
    (cons / "turbulenceProperties").write_text(
        _header("dictionary", "turbulenceProperties", "constant") + "simulationType  laminar;\n")
    for name, text in _fields(velocity, axis, sides).items():
        (case / "0.orig" / name).write_text(text)
    if processors > 1:
        solve = ("runApplication decomposePar || exit 1\nrunParallel $(getApplication) || exit 1\n"
                 "runApplication reconstructPar -latestTime\n")
    else:
        solve = "runApplication $(getApplication) || exit 1\n"
    for name, text in (("Allrun", _ALLRUN.format(image=image, solve=solve)), ("Allclean", _ALLCLEAN)):
        (case / name).write_text(text)
        os.chmod(case / name, 0o755)
    meta = dict(kind="flow", axis=int(axis), box=[lo.tolist(), hi.tolist()], velocity=float(velocity),
                fluid=asdict(fluid), cell=float(cell), refine=int(refine), sides=sides,
                planes=[float(x) for x in planes], location=location.tolist(),
                stl_triangles=int(len(mesh.faces)), notes=notes or {})
    (case / "fluidform_case.json").write_text(json.dumps(meta, indent=2) + "\n")
    return case


# ── Conjugate heat transfer ─────────────────────────────────────────────────

@dataclass(frozen=True)
class Solid:
    """A constant-property solid (SI units)."""
    name: str = "AlSi10Mg"
    rho: float = 2670.0          # kg/m^3
    k: float = 130.0             # W/m K
    cp: float = 900.0            # J/kg K


ALSI10MG = Solid()

_CHT_FLUID_SCHEMES = """ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwind grad(U);
    div(phi,h)      bounded Gauss linearUpwind grad(h);
    div(phi,K)      bounded Gauss linear;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes   { default limited corrected 0.5; }
"""

_CHT_SOLID_SCHEMES = """ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; }
divSchemes      { default none; }
laplacianSchemes { default Gauss linear limited corrected 0.5; }
interpolationSchemes { default linear; }
snGradSchemes   { default limited corrected 0.5; }
"""

_CHT_FLUID_SOLUTION = """solvers
{
    rho
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-7;
        relTol          0;
    }
    p_rgh
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-8;
        relTol          0.01;
    }
    "(U|h)"
    {
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       1e-9;
        relTol          0.05;
    }
}

SIMPLE
{
    momentumPredictor yes;
    nNonOrthogonalCorrectors 1;
    pRefCell        0;
    pRefValue       100000;
    residualControl
    {
        p_rgh           1e-5;
        U               1e-6;
        h               1e-7;
    }
}

relaxationFactors
{
    fields          { p_rgh 0.7; rho 1; }
    equations       { U 0.7; h 0.9; }
}
"""

_CHT_SOLID_SOLUTION = """solvers
{
    h
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-9;
        relTol          0.05;
    }
}

SIMPLE
{
    nNonOrthogonalCorrectors 1;
    residualControl { h 1e-7; }
}

relaxationFactors
{
    equations       { h 1; }
}
"""

_EMPTY_SCHEMES = ("ddtSchemes {}\ngradSchemes {}\ndivSchemes {}\nlaplacianSchemes {}\n"
                  "interpolationSchemes {}\nsnGradSchemes {}\n")


def _fluid_thermo(fl: Fluid):
    return f"""thermoType
{{
    type            heRhoThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState rhoConst;
    specie          specie;
    energy          sensibleEnthalpy;
}}

mixture
{{
    specie          {{ molWeight 18.0; }}
    equationOfState {{ rho {fl.rho:.6g}; }}
    thermodynamics  {{ Cp {fl.cp:.6g}; Hf 0; }}
    transport       {{ mu {fl.mu:.6e}; Pr {fl.pr:.6g}; }}
}}
"""


def _solid_thermo(so: Solid):
    return f"""thermoType
{{
    type            heSolidThermo;
    mixture         pureMixture;
    transport       constIso;
    thermo          hConst;
    equationOfState rhoConst;
    specie          specie;
    energy          sensibleEnthalpy;
}}

mixture
{{
    specie          {{ molWeight 27.0; }}
    equationOfState {{ rho {so.rho:.6g}; }}
    thermodynamics  {{ Cp {so.cp:.6g}; Hf 0; }}
    transport       {{ kappa {so.k:.6g}; }}
}}
"""


_COUPLED = "compressible::turbulentTemperatureRadCoupledMixed"


def _cht_fluid_fields(flow, axis, sign, t_in, t0, sides):
    """Fields of one fluid region: in at ``low`` (sign +1) or ``high`` (-1)."""
    inlet, outlet = ("low", "high") if sign > 0 else ("high", "low")
    u0 = [0.0, 0.0, 0.0]
    side_u = {"type": "slip"} if sides == "slip" else {"type": "noSlip"}
    walls = '".*_to_.*"'          # the wall region's faces (mapped patches made by splitMeshRegions)
    ends = '"(hot|cold)"'         # a few surface faces left where the surfaces leave the box: adiabatic walls
    U = _field("volVectorField", "U", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)", {
        inlet: {"type": "flowRateInletVelocity", "volumetricFlowRate": f"constant {flow:.9e}",
                "extrapolateProfile": "no", "value": "uniform (0 0 0)"},
        outlet: {"type": "inletOutlet", "inletValue": "uniform (0 0 0)", "value": "uniform (0 0 0)"},
        "sides": side_u,
        walls: {"type": "noSlip"},
        ends: {"type": "noSlip"},
    })
    T = _field("volScalarField", "T", "[0 0 0 1 0 0 0]", f"uniform {t0:.6g}", {
        inlet: {"type": "fixedValue", "value": f"uniform {t_in:.6g}"},
        outlet: {"type": "inletOutlet", "inletValue": f"uniform {t_in:.6g}", "value": f"uniform {t_in:.6g}"},
        "sides": {"type": "zeroGradient"},
        walls: {"type": _COUPLED, "Tnbr": "T", "qr": "none", "qrNbr": "none", "kappaMethod": "fluidThermo",
                "value": "$internalField"},
        ends: {"type": "zeroGradient"},
    })
    p_rgh = _field("volScalarField", "p_rgh", "[1 -1 -2 0 0 0 0]", "uniform 100000", {
        inlet: {"type": "fixedFluxPressure", "value": "$internalField"},
        outlet: {"type": "fixedValue", "value": "$internalField"},
        "sides": {"type": "fixedFluxPressure", "value": "$internalField"},
        walls: {"type": "fixedFluxPressure", "value": "$internalField"},
        ends: {"type": "fixedFluxPressure", "value": "$internalField"},
    })
    p = _field("volScalarField", "p", "[1 -1 -2 0 0 0 0]", "uniform 100000", {
        '".*"': {"type": "calculated", "value": "$internalField"},
    })
    return {"U": U, "T": T, "p_rgh": p_rgh, "p": p}


def _cht_solid_fields(t0):
    T = _field("volScalarField", "T", "[0 0 0 1 0 0 0]", f"uniform {t0:.6g}", {
        '"(low|high|sides|hot|cold)"': {"type": "zeroGradient"},
        '".*_to_.*"': {"type": _COUPLED, "Tnbr": "T", "qr": "none", "qrNbr": "none", "kappaMethod": "solidThermo",
                       "value": "$internalField"},
    })
    p = _field("volScalarField", "p", "[1 -1 -2 0 0 0 0]", "uniform 100000", {
        '".*"': {"type": "calculated", "value": "$internalField"},
    })
    return {"T": T, "p": p}


def _cht_control(iterations, planes, axis):
    normal = [0.0, 0.0, 0.0]
    normal[axis] = 1.0
    fos = ""
    for region in ("hot", "cold"):
        for patch in ("low", "high"):
            fos += _patch_fo(f"{region}_{patch}T", patch, "weightedAverage", ["T"], weight="phi").replace(
                "regionType      patch;", f"region          {region};\n        regionType      patch;")
            fos += _patch_fo(f"{region}_{patch}P", patch, "areaAverage", ["p_rgh"], area=True).replace(
                "regionType      patch;", f"region          {region};\n        regionType      patch;")
        for i, pt in enumerate(planes):
            fos += _plane_fo(f"{region}_plane{i}", pt, normal).replace(
                "regionType      sampledSurface;", f"region          {region};\n        regionType      sampledSurface;"
            ).replace("fields          (p);", "fields          (p_rgh);")
        fos += _patch_fo(f"{region}_wallT", f"{region}_to_wall", "areaAverage", ["T"], area=True).replace(
            "regionType      patch;", f"region          {region};\n        regionType      patch;")
        fos += f"""    {region}_wallHeatFlux
    {{
        type            wallHeatFlux;
        libs            (fieldFunctionObjects);
        region          {region};
        writeControl    timeStep;
        writeInterval   10;
        log             false;
        writeFields     false;
    }}
"""
    return (_header("dictionary", "controlDict") + f"""application     chtMultiRegionSimpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {int(iterations)};
deltaT          1;
writeControl    timeStep;
writeInterval   {int(iterations)};
purgeWrite      1;
writeFormat     binary;
writePrecision  8;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{{
{fos}}}
""")


_CHT_ALLRUN = """#!/bin/sh
# Mesh, split into regions and solve. Needs an OpenFOAM v2312 (openfoam.com)
# environment, e.g.
#   docker run --rm -v "$PWD":/case --entrypoint bash \\
#       -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \\
#       {image} -lc /case/Allrun
cd "${{0%/*}}" || exit
. ${{WM_PROJECT_DIR:?}}/bin/tools/RunFunctions

runApplication blockMesh || exit 1
runApplication snappyHexMesh -overwrite || exit 1
runApplication splitMeshRegions -cellZones -overwrite || exit 1
for region in hot wall cold
do
    runApplication -s $region checkMesh -region $region -constant || exit 1
done
restore0Dir
{solve}
"""


def export_cht_case(case_dir, hot, cold, box, velocity, *, t_hot=60.0, t_cold=20.0,
                    fluid: Fluid = WATER_40C, wall: Solid = ALSI10MG, axis=0, cell=0.5, refine=1,
                    sides="slip", planes=(), voxel=None, tolerance=None, processors=4,
                    iterations=3000, image=IMAGE, notes=None):
    """Write a counterflow conjugate heat-transfer case for
    ``chtMultiRegionSimpleFoam``: two fluids and the wall between them,
    solved together, so the wall's temperature comes from the coupled
    solution rather than being fixed.

    Args:
        case_dir: The case directory.
        hot, cold: Each fluid's region, negative inside, in mm (FluidForm
            objects or ``f(points) -> sdf``). Everything in ``box`` outside
            both is the wall (``wall`` material).
        box: ``(lo, hi)`` corners, mm. The hot fluid enters through the box's
            face at the low end of ``axis`` and the cold through the high end
            (counterflow); the other four faces are ``sides``.
        velocity: Superficial velocity, m/s, of each fluid (one number, or
            ``(hot, cold)``): the flow rate is it times the box's cross-section.
        t_hot, t_cold: Inlet temperatures, C.
        planes: Positions along ``axis`` (mm) of planes across the flow on
            which each fluid's pressure and bulk temperature are reported.
        Others: as `export_flow_case`.

    Returns:
        The case directory, as a Path.
    """
    if sides not in ("slip", "wall"):
        raise ValueError(f"sides must be 'slip' or 'wall', got {sides!r}")
    case = Path(case_dir)
    lo, hi = (np.asarray(b, np.float64) for b in box)
    if np.any(hi <= lo):
        raise ValueError("box must be (lo, hi) with lo < hi on every axis")
    v_hot, v_cold = (velocity, velocity) if np.isscalar(velocity) else velocity
    fh, fc = _sdf_function(hot), _sdf_function(cold)
    fine = cell / 2 ** refine
    vox = voxel or fine / 2.0
    surfaces = {name: solid_surface(lambda p, f=f: -f(p), (lo, hi), cell, voxel=vox, tolerance=tolerance)
                for name, f in (("hot", fh), ("cold", fc))}
    locations = {
        "hot": _location_in_mesh(lambda p: -fh(p), (lo, hi), axis, fine / 2, 0.9),
        "wall": _location_in_mesh(lambda p: np.minimum(fh(p), fc(p)), (lo, hi), axis, fine / 2, 0.9),
        "cold": _location_in_mesh(lambda p: -fc(p), (lo, hi), axis, fine / 2, 0.9),
    }
    n = np.maximum(np.round((hi - lo) / cell).astype(int), 1)
    cross = float(np.prod(np.delete(hi - lo, axis))) * 1e-6     # m^2
    t_mean = 0.5 * (t_hot + t_cold) + 273.15

    shutil.rmtree(case / "0", ignore_errors=True)
    for sub in ["constant/triSurface", "system"] + [f"{d}/{r}" for d in ("0.orig", "constant", "system")
                                                    for r in ("hot", "wall", "cold")]:
        (case / sub).mkdir(parents=True, exist_ok=True)
    mm = 1e-3
    for name, mesh in surfaces.items():
        _write_stl(case / f"constant/triSurface/{name}.stl", mesh, name, mm)
    sysd, cons = case / "system", case / "constant"
    (sysd / "blockMeshDict").write_text(_block_mesh(lo * mm, hi * mm, n, axis, ("low", "high", "sides")))
    (sysd / "snappyHexMeshDict").write_text(
        _snappy({r: p * mm for r, p in locations.items()}, refine, 0, surfaces=("hot", "cold")))
    (sysd / "controlDict").write_text(_cht_control(iterations, [
        tuple(float(c) for c in np.where(np.arange(3) == axis, x, 0.5 * (lo + hi)) * mm) for x in planes], axis))
    (sysd / "fvSchemes").write_text(_header("dictionary", "fvSchemes") + _EMPTY_SCHEMES)
    (sysd / "fvSolution").write_text(_header("dictionary", "fvSolution"))
    (sysd / "decomposeParDict").write_text(_decompose(max(1, processors)))
    (cons / "regionProperties").write_text(
        _header("dictionary", "regionProperties", "constant")
        + "regions\n(\n    fluid (hot cold)\n    solid (wall)\n);\n")
    (cons / "g").write_text(_header("uniformDimensionedVectorField", "g", "constant")
                            + "dimensions      [0 1 -2 0 0 0 0];\nvalue           (0 0 0);\n")
    for region, v, sign, t_in in (("hot", v_hot, 1, t_hot), ("cold", v_cold, -1, t_cold)):
        (sysd / region / "fvSchemes").write_text(_header("dictionary", "fvSchemes") + _CHT_FLUID_SCHEMES)
        (sysd / region / "fvSolution").write_text(_header("dictionary", "fvSolution") + _CHT_FLUID_SOLUTION)
        (cons / region / "thermophysicalProperties").write_text(
            _header("dictionary", "thermophysicalProperties", f"constant/{region}") + _fluid_thermo(fluid))
        (cons / region / "turbulenceProperties").write_text(
            _header("dictionary", "turbulenceProperties", f"constant/{region}") + "simulationType  laminar;\n")
        (cons / region / "g").write_text((cons / "g").read_text())
        for name, text in _cht_fluid_fields(v * cross, axis, sign, t_in + 273.15, t_mean, sides).items():
            (case / "0.orig" / region / name).write_text(text)
    (sysd / "wall" / "fvSchemes").write_text(_header("dictionary", "fvSchemes") + _CHT_SOLID_SCHEMES)
    (sysd / "wall" / "fvSolution").write_text(_header("dictionary", "fvSolution") + _CHT_SOLID_SOLUTION)
    (cons / "wall" / "thermophysicalProperties").write_text(
        _header("dictionary", "thermophysicalProperties", "constant/wall") + _solid_thermo(wall))
    for name, text in _cht_solid_fields(t_mean).items():
        (case / "0.orig" / "wall" / name).write_text(text)
    for region in ("hot", "wall", "cold"):
        (sysd / region / "decomposeParDict").write_text(_decompose(max(1, processors)))
    if processors > 1:
        solve = ("runApplication decomposePar -allRegions || exit 1\nrunParallel $(getApplication) || exit 1\n"
                 "runApplication reconstructPar -allRegions -latestTime\n")
    else:
        solve = "runApplication $(getApplication) || exit 1\n"
    for name, text in (("Allrun", _CHT_ALLRUN.format(image=image, solve=solve)), ("Allclean", _ALLCLEAN)):
        (case / name).write_text(text)
        os.chmod(case / name, 0o755)
    meta = dict(kind="cht", axis=int(axis), box=[lo.tolist(), hi.tolist()], velocity=[float(v_hot), float(v_cold)],
                cross_section=cross, t_hot=float(t_hot), t_cold=float(t_cold), fluid=asdict(fluid),
                wall=asdict(wall), cell=float(cell), refine=int(refine), sides=sides,
                planes=[float(x) for x in planes], locations={r: p.tolist() for r, p in locations.items()},
                stl_triangles={r: int(len(m.faces)) for r, m in surfaces.items()}, notes=notes or {})
    (case / "fluidform_case.json").write_text(json.dumps(meta, indent=2) + "\n")
    return case


# ── Running ─────────────────────────────────────────────────────────────────

def run_case(case_dir, image=IMAGE, docker="docker", log=None):
    """Run the case's ``Allrun`` in the OpenFOAM Docker image (which must
    already be present or pullable). Returns the completed process; raises
    CalledProcessError when ``Allrun`` fails."""
    case = Path(case_dir).resolve()
    # The image's own entrypoint sources a script it's given before running
    # it; a login bash sets OpenFOAM's environment without that.
    cmd = [docker, "run", "--rm", "-v", f"{case}:/case", "--entrypoint", "bash",
           "-e", "OMPI_ALLOW_RUN_AS_ROOT=1", "-e", "OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1",
           image, "-lc", "/case/Allrun"]
    out = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if log:
        Path(log).write_text(out.stdout + out.stderr)
    if out.returncode != 0 or _failed_logs(case):
        raise subprocess.CalledProcessError(out.returncode or 1, cmd, out.stdout, out.stderr)
    return out


def _failed_logs(case):
    """Logs of applications that stopped on a FOAM FATAL ERROR."""
    return [p.name for p in case.glob("log.*") if "FOAM FATAL" in p.read_text(errors="ignore")]


# ── Results ─────────────────────────────────────────────────────────────────

_TOKEN = re.compile(r"\([^)]*\)|\S+")


def _series(case, name):
    """``postProcessing/<name>``'s rows, every restart's in time order:
    (columns, rows), each row a list of floats or arrays (vectors)."""
    root = case / "postProcessing" / name
    if not root.is_dir():                      # a region's function objects write under its name
        root = next(iter(sorted((case / "postProcessing").glob(f"*/{name}"))), root)
    files = sorted(root.glob("*/*.dat"), key=lambda p: float(p.parent.name)) if root.is_dir() else []
    if not files:
        raise FileNotFoundError(f"no postProcessing/{name}: has the case been run?")
    header, rows = None, {}
    for path in files:
        for line in path.read_text().splitlines():
            if line.startswith("#"):
                cols = line[1:].split()
                if cols and cols[0] == "Time":
                    header = cols
            elif line.strip():
                vals = [np.array(t[1:-1].split(), float) if t.startswith("(") else _num(t)
                        for t in _TOKEN.findall(line)]
                rows[vals[0]] = vals                   # a restart overwrites what it repeats
    if header is None or not rows:
        raise ValueError(f"postProcessing/{name} has no data")
    return header, [rows[t] for t in sorted(rows)]


def _num(t):
    try:
        return float(t)
    except ValueError:
        return t


def _tail(case, name, prefix, average):
    """Mean and standard deviation of the column starting ``prefix`` over the
    last ``average`` fraction of the iterations (a steady solver on a weakly
    unsteady flow leaves the monitored values wandering round their mean)."""
    header, rows = _series(case, name)
    k = next(i for i, c in enumerate(header) if c.startswith(prefix))
    vals = _window([r[0] for r in rows], [r[k] for r in rows], average)
    return float(vals.mean()), float(vals.std())


def _window(times, vals, average):
    """``vals`` over the last ``average`` fraction of the run, counted in
    iterations (not rows), so a series trimmed to that window reads the same."""
    times, vals = np.asarray(times, float), np.asarray(vals, float)
    if len(vals) < 2:
        return vals
    return vals[times > times[-1] * (1.0 - average)]


def _iterations(case, name):
    return int(_series(case, name)[1][-1][0])


def read_flow_results(case_dir, average=0.3):
    """A solved `export_flow_case` case's numbers, SI, each the mean over the
    last ``average`` fraction of the iterations (with ``*_sd`` its standard
    deviation there).

    Returns a dict: ``dp`` inlet to outlet (Pa), ``flow`` (m^3/s),
    ``wall_area`` (m^2), the outlet bulk temperature ``theta_out``, and per
    plane (``planes``) its position ``x`` (mm), pressure ``p`` (Pa), fluid
    area and bulk temperature ``theta``. Between successive planes
    (``stretches``): the pressure drop and the number of transfer units
    ``ntu = ln((1 - theta1) / (1 - theta2))``; with the walls at 1 and the
    inlet at 0, ``h = m cp ntu / A`` for A the wetted area between them."""
    case = Path(case_dir)
    meta = json.loads((case / "fluidform_case.json").read_text())
    fl = Fluid(**meta["fluid"])
    lo, hi = (np.asarray(b) for b in meta["box"])
    cross = float(np.prod(np.delete(hi - lo, meta["axis"]))) * 1e-6
    p_in, p_in_sd = _tail(case, "inletP", "areaAverage(p)", average)
    p_out, p_out_sd = _tail(case, "outletP", "areaAverage(p)", average)
    t_out, t_out_sd = _tail(case, "outletT", "weightedAverage(T)", average)
    out = dict(iterations=_iterations(case, "outletP"), flow=meta["velocity"] * cross,
               dp=fl.rho * (p_in - p_out), dp_sd=fl.rho * math.hypot(p_in_sd, p_out_sd),
               theta_out=t_out, theta_out_sd=t_out_sd,
               wall_area=_tail(case, "wallArea", "Area", 1.0)[0])
    planes = []
    for i, x in enumerate(meta["planes"]):
        p, p_sd = _tail(case, f"plane{i}", "areaAverage(p)", average)
        t, t_sd = _tail(case, f"plane{i}_T", "weightedAverage(T)", average)
        planes.append(dict(x=x, p=fl.rho * p, p_sd=fl.rho * p_sd, theta=t, theta_sd=t_sd,
                           area=_tail(case, f"plane{i}", "Area", 1.0)[0]))
    out["planes"] = planes
    out["stretches"] = [dict(x0=a["x"], x1=b["x"], dp=a["p"] - b["p"],
                             ntu=math.log((1.0 - a["theta"]) / (1.0 - b["theta"])))
                        for a, b in zip(planes, planes[1:])]
    return out


def _wall_heat(case, name, patch, average):
    """Mean integrated heat flux (W) through ``patch`` from a wallHeatFlux
    function object's rows (one row per patch per iteration)."""
    _, rows = _series_rows(case, name)
    mine = [r for r in rows if r[1] == patch]
    return float(_window([float(r[0]) for r in mine], [float(r[-1]) for r in mine], average).mean())


def _series_rows(case, name):
    """Every data row of ``postProcessing/<name>`` as tokens, in file order
    (for outputs with several rows per iteration)."""
    root = case / "postProcessing" / name
    if not root.is_dir():
        root = next(iter(sorted((case / "postProcessing").glob(f"*/{name}"))), root)
    files = sorted(root.glob("*/*.dat"), key=lambda p: float(p.parent.name)) if root.is_dir() else []
    if not files:
        raise FileNotFoundError(f"no postProcessing/{name}: has the case been run?")
    rows = [line.split() for path in files for line in path.read_text().splitlines()
            if line.strip() and not line.startswith("#")]
    return None, rows


def _lmtd(d1, d2):
    return d1 if abs(d1 - d2) < 1e-12 else (d1 - d2) / math.log(d1 / d2)


def read_cht_results(case_dir, average=0.3):
    """A solved `export_cht_case` case's numbers, SI (temperatures in C),
    means over the last ``average`` fraction of the iterations.

    Returns a dict: per fluid (``hot``, ``cold``) its inlet and outlet bulk
    temperatures, pressure drop, and per plane its pressure and bulk
    temperature; and between successive planes (``stretches``) the heat each
    fluid gives up or takes (W), their mean ``q``, the log-mean temperature
    difference and ``ua = q / lmtd`` (W/K) of that stretch of counterflow."""
    case = Path(case_dir)
    meta = json.loads((case / "fluidform_case.json").read_text())
    fl = Fluid(**meta["fluid"])
    k = 273.15
    out = dict(iterations=_iterations(case, "hot_highT"))
    for region, v, inlet, outlet in (("hot", meta["velocity"][0], "low", "high"),
                                     ("cold", meta["velocity"][1], "high", "low")):
        m = fl.rho * v * meta["cross_section"]
        planes = []
        for i, x in enumerate(meta["planes"]):
            p, _ = _tail(case, f"{region}_plane{i}", "areaAverage(p_rgh)", average)
            t, t_sd = _tail(case, f"{region}_plane{i}_T", "weightedAverage(T)", average)
            planes.append(dict(x=x, p=p, T=t - k, T_sd=t_sd))
        p_in = _tail(case, f"{region}_{inlet}P", "areaAverage(p_rgh)", average)[0]
        p_out = _tail(case, f"{region}_{outlet}P", "areaAverage(p_rgh)", average)[0]
        side = dict(mass_flow=m, planes=planes, dp=p_in - p_out,
                    T_in=_tail(case, f"{region}_{inlet}T", "weightedAverage(T)", average)[0] - k,
                    T_out=_tail(case, f"{region}_{outlet}T", "weightedAverage(T)", average)[0] - k)
        try:
            # Over the whole length: the heat through this fluid's wall, the wall's
            # mean temperature on its side, and the h they give against the mean
            # of the fluid's inlet and outlet bulk temperatures (a whole-length
            # average, for telling the two sides' resistances apart).
            side["wall_T"] = _tail(case, f"{region}_wallT", "areaAverage(T)", average)[0] - k
            side["wall_area"] = _tail(case, f"{region}_wallT", "Area", 1.0)[0]
            side["wall_heat"] = abs(_wall_heat(case, f"{region}_wallHeatFlux", f"{region}_to_wall", average))
            dt = abs(0.5 * (side["T_in"] + side["T_out"]) - side["wall_T"])
            side["h_mean"] = side["wall_heat"] / (side["wall_area"] * dt)
        except (FileNotFoundError, ValueError, StopIteration):
            pass
        out[region] = side
    stretches = []
    for i in range(len(meta["planes"]) - 1):
        h1, h2 = out["hot"]["planes"][i], out["hot"]["planes"][i + 1]
        c1, c2 = out["cold"]["planes"][i], out["cold"]["planes"][i + 1]
        q_hot = out["hot"]["mass_flow"] * fl.cp * (h1["T"] - h2["T"])
        q_cold = out["cold"]["mass_flow"] * fl.cp * (c1["T"] - c2["T"])
        q = 0.5 * (q_hot + q_cold)
        lm = _lmtd(h1["T"] - c1["T"], h2["T"] - c2["T"])
        stretches.append(dict(x0=h1["x"], x1=h2["x"], q_hot=q_hot, q_cold=q_cold, q=q, lmtd=lm, ua=q / lm,
                              dp_hot=h1["p"] - h2["p"], dp_cold=c2["p"] - c1["p"]))
    out["stretches"] = stretches
    return out
