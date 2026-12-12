"""Dump the exact WGSL + parameter buffers FluidForm builds for the benchmark scenes."""
import sys, json
from pathlib import Path
import numpy as np
import fluidform
from fluidform.ir import wgsl_run, wgsl_emit, nodes as n
from fluidform.primitives import Box, Sphere, Cylinder
from fluidform.infills import Gyroid

OUT = Path(__file__).parent / "kernels"
print("fluidform from", fluidform.__file__)


def smooth50():
    rng = np.random.default_rng(1)
    a = Sphere(center=(0.0, 0.0, 0.0), radius=4.0)
    for i in range(49):
        c = tuple(float(x) for x in rng.uniform(-20, 20, 3))
        p = Sphere(center=c, radius=float(rng.uniform(2, 5))) if i % 2 else \
            Box(center=c, bounds=tuple(float(x) for x in rng.uniform(1.5, 4, 3)))
        a.union(p, k=1.5)
    return a


def lattice():
    return Box(center=(0.0, 0.0, 0.0), bounds=(20.0, 20.0, 20.0)).intersection(Gyroid(period=6.0, thickness=0.8))


def dump(name, obj):
    tree = obj.to_ir()
    prog = wgsl_run.compile(tree).program
    params = np.concatenate([np.asarray(list(n.param_values(tree)), np.float32), prog._grid_data])
    (OUT / f"{name}_eval.wgsl").write_text(prog.eval_source)
    (OUT / f"{name}_grid.wgsl").write_text(wgsl_run._GRID_MAIN.format(sdf=prog.sdf_source, wg=wgsl_run._WORKGROUP))
    params.astype(np.float32).tofile(OUT / f"{name}_params.f32")
    print(name, "params", params.size, "eval wgsl bytes", len(prog.eval_source))
    return tree


if __name__ == '__main__':
    trees = {k: dump(k, f()) for k, f in [("smooth50", smooth50), ("lattice", lattice)]}
    # sanity: GPU vs numpy on a few points
    from fluidform.ir import numpy_eval
    pts = np.random.default_rng(0).uniform(-25, 25, (1000, 3))
    for k, t in trees.items():
        g = wgsl_run.compile(t).evaluate(pts)
        c = numpy_eval.evaluate(t, pts)
        print(k, "max |gpu-numpy|", float(np.max(np.abs(g - c))))
        np.save(OUT / f"{k}_ref_pts.npy", pts.astype(np.float32)); np.save(OUT / f"{k}_ref_d.npy", g)
    for k in trees:
        np.load(OUT / f"{k}_ref_pts.npy").tofile(OUT / f"{k}_ref_pts.f32")
        np.load(OUT / f"{k}_ref_d.npy").astype(np.float32).tofile(OUT / f"{k}_ref_d.f32")
    PTS = Path("/private/tmp/claude-501/s/935745381185/scratchpad/pts4m.f32")
    if not PTS.exists():
        np.random.default_rng(42).uniform(-25, 25, (4_000_000, 3)).astype(np.float32).tofile(PTS)
