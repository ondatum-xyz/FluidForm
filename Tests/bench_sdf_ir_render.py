"""
Tests/bench_sdf_ir_render.py
============================
Visibility-pass frame time, closures vs SDF IR (phase 3, Docs/SDF_IR.md),
on two scenes:

  ribbons     4 thin ribbons twisted at 1.2 rad/unit: the step guard's worst
              case (L ~ 3). The closures' time is what tunnelling through
              ~17% of hits cost.
  transforms  a mildly twisted column, a sheared block and two plain parts,
              like Examples/Basic/example_transforms.py.

Each (scene, mode) runs in its own process so kernels and the IR routing
switch don't leak between them. Reports the median of 7 warm frames.
Not a CI suite: timing.

    python Tests/bench_sdf_ir_render.py [--arch cpu|gpu] [--res 640x400]
"""
import argparse
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_one(arch, res, mode, scene):
    sys.path.insert(0, str(ROOT))
    import taichi as ti
    ti.init(arch=getattr(ti, arch), offline_cache=False, log_level=ti.WARN)
    from fluidform import ir
    from fluidform.primitives import Box, Sphere
    from fluidform.scene_renderer import Scene

    ir.set_routing(mode == "ir")
    V = lambda *a: ti.Vector([float(x) for x in a])
    if scene == "ribbons":
        objs = [Box(center=V(0, y, 0), bounds=V(3.0, 0.03, 1.2)).apply_twist(1.2, axis=0)
                for y in (-0.9, -0.3, 0.3, 0.9)]
        cam, tgt = (2.5, 1.5, -7.0), (0, 0, 0)
    else:
        objs = [Box(center=V(-3, 0, 0), bounds=V(0.6, 2.0, 0.6)).apply_twist(0.3, axis=1),
                Box(center=V(0, 0, 0), bounds=V(1.0, 1.0, 1.0)).apply_shear(k_xy=0.4),
                Sphere(center=V(3, 0, 0), radius=1.0),
                Box(center=V(0, -2.5, 0), bounds=V(6, 0.2, 3))]
        cam, tgt = (0, 2, -10), (0, 0, 0)
    s = Scene(objects=objs, res=res, headless=True, build_volume=None, sdf_cache=False)
    s._build_bvh()
    s.sync_uniforms()
    u = s.uniforms[None]

    def frame():
        s.render_visibility(V(*cam), V(*tgt), s.oob_mode, u.has_bv, u.bv_center,
                            u.bv_bounds, 1, 0, 1)
        ti.sync()

    frame()
    times = []
    for _ in range(7):
        t = time.perf_counter()
        frame()
        times.append(time.perf_counter() - t)
    print(f"{statistics.median(times) * 1e3:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="cpu", choices=["cpu", "gpu"])
    ap.add_argument("--res", default="640x400")
    ap.add_argument("--one", nargs=2, metavar=("MODE", "SCENE"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    res = tuple(int(v) for v in args.res.split("x"))
    if args.one:
        run_one(args.arch, res, *args.one)
        return
    print(f"visibility pass, arch={args.arch}, {res[0]}x{res[1]}, median of 7 (ms)")
    print(f"{'scene':12}{'closures':>10}{'IR':>10}")
    for scene in ("ribbons", "transforms"):
        row = []
        for mode in ("closure", "ir"):
            out = subprocess.run([sys.executable, __file__, "--arch", args.arch, "--res", args.res,
                                  "--one", mode, scene], capture_output=True, text=True, check=True)
            row.append(out.stdout.strip().splitlines()[-1])
        print(f"{scene:12}{row[0]:>10}{row[1]:>10}")


if __name__ == "__main__":
    main()
