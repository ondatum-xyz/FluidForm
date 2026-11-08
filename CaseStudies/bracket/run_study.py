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


def stage_simp(args):
    import numpy as np
    from fluidform.physics import SIMP
    dom, cs, lo, shape, mat = design_problem()
    vol = BUDGET_G / (mat.density * 1e-3)
    s = SIMP(dom, H_DESIGN, mat, cs, vol, radius=1.5)
    t = time.time()
    r = s.run(args.iterations)
    print(f"simp done in {time.time() - t:.0f} s")
    np.savez_compressed(DATA / "simp.npz", density=r.density, filtered=r.filtered, threshold=r.threshold, origin=lo)
    (DATA / "simp_history.json").write_text(json.dumps(r.history, indent=1))


STAGES = {"homog": stage_homog, "simp": stage_simp}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=list(STAGES))
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--iterations", type=int, default=70)
    args = ap.parse_args()
    init(args.gpu)
    STAGES[args.stage](args)


if __name__ == "__main__":
    main()
