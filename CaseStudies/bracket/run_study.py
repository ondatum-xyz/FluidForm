#!/usr/bin/env python3
"""Run the bracket study stage by stage. Each stage caches its result in ``data/`` and
later stages read it, so an interrupted run resumes.

    python CaseStudies/bracket/run_study.py homog      # unit-cell runs -> Gibson-Ashby fit
    python CaseStudies/bracket/run_study.py simp       # solid topology optimisation
    python CaseStudies/bracket/run_study.py graded     # graded lattice optimisation
    python CaseStudies/bracket/run_study.py check      # full-resolution voxel FEA of the drawn parts
    python CaseStudies/bracket/run_study.py validate   # S3 benchmarks at the sizes used

Run from the repository root. Design stages run on the CPU backend in float64
(``--gpu`` for the GPU, float32).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

DATA = HERE / "data"
DATA.mkdir(exist_ok=True)

# The study's choices, in one place (the README quotes them).
H_DESIGN = 3.0              # mm, element size of the design grids
BUDGET_G = 450.0            # g, the mass every design is held to (fixed bosses and lugs included)
PERIOD = 10.0               # mm, lattice cell
RHO_BOUNDS = (0.31, 0.65)   # relative density range of the lattice (wall 1.0 to 2.1 mm at 10 mm cells)
SKIN_T = 1.0                # mm
SF_TARGET = 1.5
KIND = "gyroid"


def init(gpu: bool):
    import taichi as ti
    ti.init(arch=ti.gpu if gpu else ti.cpu, offline_cache=True)


def design_problem(h=H_DESIGN):
    import numpy as np
    import bracket as B
    from fluidform.physics import TI6AL4V
    from fluidform.physics.topopt import CaseLoads, DesignDomain
    m, lo, shape = B.voxel_masks(h)
    dom = DesignDomain(m["design"], m["solid"], m["keepout"] | ~m["envelope"])
    cs = [CaseLoads(n, f, fx) for n, f, fx in B.load_cases_on_grid(m["solid"], lo, h)]
    return dom, cs, lo, shape, TI6AL4V


def stage_homog(args):
    from fluidform.physics import fit_gibson_ashby, TI6AL4V
    t = time.time()
    law = fit_gibson_ashby(KIND, (0.2, 0.3, 0.45, 0.65), TI6AL4V, n=40)
    (DATA / "gibson_ashby.json").write_text(json.dumps(law.to_dict(), indent=1))
    print(f"fit in {time.time() - t:.0f} s:  E/Es = {law.C_E:.3f} rho^{law.n_E:.2f}   G/Gs = {law.C_G:.3f} rho^{law.n_G:.2f}"
          f"   k = {law.k_a:.2f} rho^-{law.k_m:.2f}")
    for p in law.points:
        print("  ", {k: round(v, 3) if isinstance(v, float) else v for k, v in p.items()})


def _run_simp(volume_mm3, name, iterations):
    import numpy as np
    from fluidform.physics import SIMP
    dom, cs, lo, shape, mat = design_problem()
    s = SIMP(dom, H_DESIGN, mat, cs, volume_mm3, radius=1.5)
    t = time.time()
    r = s.run(iterations)
    print(f"{name} done in {time.time() - t:.0f} s")
    np.savez_compressed(DATA / f"{name}.npz", density=r.density, filtered=r.filtered, threshold=r.threshold,
                        origin=lo, h=H_DESIGN)
    (DATA / f"{name}_history.json").write_text(json.dumps(r.history, indent=1))


def stage_simp(args):
    """The solid topology design: SIMP at the mass budget."""
    from fluidform.physics import TI6AL4V
    _run_simp(BUDGET_G / (TI6AL4V.density * 1e-3), "simp", args.iterations)


def stage_shape(args):
    """The outline the lattice fills: SIMP at a larger volume (a load-path envelope, not a design)."""
    import bracket as B
    from fluidform.physics import TI6AL4V
    dom, _, _, _, _ = design_problem()
    vol = dom.solid.sum() * H_DESIGN ** 3 + args.shape_cm3 * 1000.0
    _run_simp(vol, "shape", args.iterations)


def load_fields(name):
    import numpy as np
    z = np.load(DATA / f"{name}.npz")
    return {"filtered": z["filtered"], "threshold": float(z["threshold"]), "origin": z["origin"], "h": float(z["h"]) if "h" in z.files else H_DESIGN}


def stage_graded(args):
    import numpy as np
    import parts as PT
    from fluidform.physics import GibsonAshby, GradedLatticeOptimiser, TI6AL4V
    from fluidform.physics.topopt import CaseLoads
    import bracket as B
    law = GibsonAshby.from_dict(json.loads((DATA / "gibson_ashby.json").read_text()))
    pts = PT.Parts(shape=load_fields("shape"), period=PERIOD, skin_t=SKIN_T)
    dom, skin, lo = PT.lattice_domain(pts, H_DESIGN)
    cs = [CaseLoads(n, f, fx) for n, f, fx in B.load_cases_on_grid(dom.solid, lo, H_DESIGN)]
    vol = BUDGET_G / (TI6AL4V.density * 1e-3)
    g = GradedLatticeOptimiser(dom, H_DESIGN, TI6AL4V, cs, law, skin, vol, rho_bounds=RHO_BOUNDS,
                               safety_factor=SF_TARGET, radius=2.0)
    t = time.time()
    r = g.run(args.iterations)
    print(f"graded done in {time.time() - t:.0f} s, mass {g.mass(r.rho_filtered) * TI6AL4V.density * 1e-3:.1f} g")
    np.savez_compressed(DATA / "graded.npz", rho_filtered=r.rho_filtered, rho=r.rho, skin=skin, design=dom.design,
                        origin=lo, h=H_DESIGN)
    (DATA / "graded_history.json").write_text(json.dumps(r.history, indent=1))


def support_volume(mask, h, angle_deg=45.0):
    """Support needed to print ``mask`` with +z up (the mounting plane on the build plate): a solid voxel is
    self-supported if a solid voxel lies below it within tan(angle) x layer in every direction (45 degrees:
    its 3 x 3 neighbours); an unsupported voxel needs support in the empty column beneath it down to solid or
    the plate. Returns (volume mm3, footprint area mm2 of the supported columns)."""
    import numpy as np
    from scipy import ndimage
    r = max(1, int(round(np.tan(np.radians(angle_deg)))))
    st = np.ones((2 * r + 1, 2 * r + 1), bool)
    nx, ny, nz = mask.shape
    need = np.zeros_like(mask)                      # empty voxels that need support
    above_needs = np.zeros((nx, ny), bool)          # something above needs support at the layer being scanned
    for k in range(nz - 1, -1, -1):
        layer = mask[:, :, k]
        if k > 0:
            below_solid = ndimage.binary_dilation(mask[:, :, k - 1], structure=st)
            unsupported = layer & ~below_solid
        else:
            unsupported = np.zeros_like(layer)       # sitting on the plate
        # an empty voxel here needs support if the voxel above it is unsupported solid or support itself
        if k < nz - 1:
            above_solid_unsup = (mask[:, :, k + 1] & ~ndimage.binary_dilation(layer, structure=st))
            need[:, :, k] = ~layer & (above_solid_unsup | need[:, :, k + 1])
    vol = float(need.sum() * h ** 3)
    area = float(need.any(axis=2).sum() * h * h)
    return vol, area


def stage_check(args):
    """Voxelise each final part from its real definition and solve all four load cases, at two voxel sizes."""
    import numpy as np
    import bracket as B
    import parts as PT
    from fluidform.physics import TI6AL4V, VoxelFEA
    pts = PT.Parts(simp=load_fields("simp"), shape=load_fields("shape"), period=PERIOD, skin_t=SKIN_T)
    g = np.load(DATA / "graded.npz")
    pts.graded = {"rho_filtered": g["rho_filtered"], "origin": g["origin"], "h": float(g["h"])}
    import taichi as ti
    gpu_name = args.gpu_name or ("CPU" if not args.gpu else "GPU")
    out_path = DATA / f"check_{'gpu' if args.gpu else 'cpu'}.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for design in args.designs:
        for h in args.h:
            key = f"{design}@{h}"
            if key in results and not args.redo:
                continue
            t0 = time.time()
            mask, lo, shape = pts.mask(design, h)
            occ = np.argwhere(mask)
            a, b = occ.min(axis=0), occ.max(axis=0) + 1
            a[2] = 0                                   # keep z = 0 on a grid plane (the mounting plane)
            crop = tuple(slice(int(a[i]), int(b[i])) for i in range(3))
            sub = mask[crop]
            origin = lo + a * h
            mass = pts.mass_g(sub, h)
            print(f"[{key}] {sub.shape}  {sub.size / 1e6:.1f} M voxels  {int(sub.sum()) / 1e6:.2f} M solid  mass {mass:.1f} g", flush=True)
            fea = VoxelFEA(sub.astype(np.float32), h, TI6AL4V)
            sv, sa = support_volume(sub, h)
            rec = {"design": design, "h": h, "voxels": int(sub.size), "solid_voxels": int(sub.sum()), "mass_g": mass,
                   "precision": fea.precision, "backend": gpu_name, "support_volume_mm3": sv, "support_footprint_mm2": sa, "cases": {}}
            for name, f, fx in B.load_cases_on_grid(sub, origin, h):
                r = fea.solve(f, fx, tol=args.tol)
                rec["cases"][name] = {"compliance_nmm": r.compliance, "max_von_mises_mpa": r.max_von_mises,
                                      "p999_von_mises_mpa": r.percentile_von_mises(99.9),
                                      "max_von_mises_gauss_mpa": r.max_von_mises_gauss,
                                      "max_displacement_mm": r.max_displacement(), "iterations": r.iterations,
                                      "residual": r.residual, "converged": r.converged, "solve_time_s": r.solve_time_s}
                print(f"   {name:10s} comp {r.compliance:10.1f}  vm_max {r.max_von_mises:7.1f}  vm_p99.9 {rec['cases'][name]['p999_von_mises_mpa']:7.1f}"
                      f"  umax {r.max_displacement():.3f}  {r.iterations} its  {r.solve_time_s:.0f} s  res {r.residual:.1e}", flush=True)
                if design == "lattice" and args.save_fields and h == min(args.h):
                    np.savez_compressed(DATA / f"vm_{design}_{name}.npz", vm=r.von_mises.astype(np.float16), origin=origin, h=h)
            rec["wall_time_s"] = time.time() - t0
            results[key] = rec
            out_path.write_text(json.dumps(results, indent=1))


def stage_validate(args):
    """The S3 benchmarks at resolutions up to what the bracket check uses (float64, CPU)."""
    from fluidform.physics import validation as V
    runs = {"cantilever": (2, 3, 4, 6, 8, 16), "plate_with_hole": (6, 12, 24, 36), "thick_cylinder": (4, 8, 16, 32)}
    out = {}
    for name, ns in runs.items():
        out[name] = []
        for n in ns:
            r = V.BENCHMARKS[name](n)
            out[name].append(r)
            print(f"  {name:16s} n={n:3d}  computed {r['computed']:.5g}  analytic {r['analytic']:.5g}  error {r['error_pct']:+.2f} %"
                  f"  ({r['pcg_iterations']} its, {r['solve_time_s']:.1f} s)", flush=True)
    (DATA / "validation.json").write_text(json.dumps(out, indent=1))


STAGES = {"check": stage_check, "validate": stage_validate, "homog": stage_homog, "simp": stage_simp, "shape": stage_shape, "graded": stage_graded}




def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=list(STAGES))
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--iterations", type=int, default=70)
    ap.add_argument("--designs", nargs="+", default=["solid", "topology", "lattice"])
    ap.add_argument("--h", nargs="+", type=float, default=[0.5, 0.4], help="voxel sizes of the full-resolution check, mm")
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--save-fields", action="store_true")
    ap.add_argument("--gpu-name", default=None)
    ap.add_argument("--shape-cm3", type=float, default=150.0, help="design-region volume of the lattice outline")
    args = ap.parse_args()
    init(args.gpu)
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()
