"""Pipeline benchmark: sampling (A), per-stage with evaluation accounting (B),
shared-grid prototype (C). One measurement per process, appended as a JSON line.

    python bench.py --task sample|stage|shared|bug_print --stage NAME --res N --backend gpu|cpu --out results.jsonl

CPU-only: ``fluidform.ir.wgsl_run.available`` is patched to return False in this process.
Guards: stops if < 4 GB free on /System/Volumes/Data; a watchdog kills the process (writing a
lower-bound record) above 14 GB RSS or 450 s of wall time. Mesh files go to ./tmp and are
deleted as soon as their size is read.
"""
import argparse
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("FF_REPO", HERE.parents[3]))   # FF_REPO: measure another tree (the integration tree)
sys.path.insert(0, str(REPO))
TMP = HERE / "tmp"

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--stage", default="")
ap.add_argument("--res", type=int, default=128)
ap.add_argument("--backend", default="gpu")
ap.add_argument("--out", default=str(HERE / "results.jsonl"))
ap.add_argument("--reps", type=int, default=0)
ap.add_argument("--rss_cap_gb", type=float, default=14.0)
ap.add_argument("--wall_cap_s", type=float, default=450.0)
args = ap.parse_args()

free_gb = shutil.disk_usage("/System/Volumes/Data").free / 1e9
BASE = dict(task=args.task, stage=args.stage, res=args.res, backend=args.backend,
            free_gb_start=round(free_gb, 2), load_start=os.getloadavg()[0])


def emit(rec):
    rec = dict(BASE, **rec)
    rec["load_end"] = os.getloadavg()[0]
    with open(args.out, "a") as fh:
        fh.write(json.dumps(rec, default=float) + "\n")
    print(json.dumps(rec, default=float), flush=True)


if free_gb < 4.0:
    emit(dict(status="skipped_low_disk"))
    sys.exit(3)

import numpy as np          # noqa: E402
import psutil               # noqa: E402

PROC = psutil.Process()
T_START = time.time()
PHASE = {"name": "import", "t0": time.time(), "peak": 0}


def _watch():
    while True:
        rss = PROC.memory_info().rss
        PHASE["peak"] = max(PHASE["peak"], rss)
        wall = time.time() - T_START
        if rss > args.rss_cap_gb * 1e9 or wall > args.wall_cap_s:
            emit(dict(status="killed_rss_cap" if rss > args.rss_cap_gb * 1e9 else "killed_wall_cap",
                      phase=PHASE["name"], lower_bound_s=round(time.time() - PHASE["t0"], 2),
                      rss_gb=round(rss / 1e9, 2), acct=dict(ACCT)))
            shutil.rmtree(TMP, ignore_errors=True)
            os._exit(9)
        time.sleep(0.25)


ACCT = {}


def reset():
    ACCT.clear()
    ACCT.update(sample_calls=0, sample_points=0, point_object_evals=0, t_sample=0.0,
                mc_calls=0, t_mc=0.0, simplify_calls=0, t_simplify=0.0, grid_lookups=0)


reset()
threading.Thread(target=_watch, daemon=True).start()

from fluidform.ir import wgsl_run                                       # noqa: E402
if args.backend == "cpu":
    wgsl_run.available = lambda: False
from fluidform import BuildVolume, Material                              # noqa: E402
from fluidform import marching_cubes as mc, scene_sampling, mesh_simplify  # noqa: E402
from fluidform.infills import Gyroid                                     # noqa: E402
from fluidform.primitives import Box, Cylinder, Sphere, Torus            # noqa: E402
from fluidform.scene_renderer import Scene                               # noqa: E402
from fluidform.vec import Vec                                            # noqa: E402
from skimage import measure                                              # noqa: E402

V = lambda *a: Vec([float(x) for x in a])                                # noqa: E731
GPU_ACTUAL = bool(wgsl_run.available())
BASE["gpu_available"] = GPU_ACTUAL


def make_scene():
    """Examples/Benchmark/bench_grid_sampling.py's scene, plus a build volume and two colours."""
    lattice = Box(center=V(0, 0, 0), bounds=V(20, 20, 20)).intersection(Gyroid(period=6.0, thickness=0.8))
    objs = [lattice,
            Sphere(center=V(30, 0, 0), radius=10.0),
            Cylinder(center=V(-30, 0, 0), radius=6.0, height=30.0),
            Torus(center=V(0, 30, 0), tx=10.0, ty=3.0)]
    for o, c in zip(objs, [(0.8, 0.3, 0.2), (0.8, 0.3, 0.2), (0.2, 0.4, 0.8), (0.2, 0.4, 0.8)]):
        o.material = Material(color=c)
    bv = BuildVolume(center=[2.0, 6.5, 0.0], size=[90.0, 64.0, 50.0])
    return Scene(objects=objs, res=(64, 48), headless=True, build_volume=bv, sdf_cache=False)


# ── Instrumentation ──────────────────────────────────────────────────────────
_real_sample = scene_sampling.sample_grid
_real_mc = measure.marching_cubes
_real_simplify = mesh_simplify.simplify
_real_tri = mc._trilinear


def _sample(scene, origin, step, shape, backend="auto", with_ids=False, rendered=False, only=None):
    n = int(np.prod([int(s) for s in shape]))
    trees = len(scene_sampling._trees(scene, only)[0])
    t = time.perf_counter()
    out = _real_sample(scene, origin, step, shape, backend=backend, with_ids=with_ids, rendered=rendered, only=only)
    ACCT["t_sample"] += time.perf_counter() - t
    ACCT["sample_calls"] += 1
    ACCT["sample_points"] += n
    ACCT["point_object_evals"] += n * trees
    return out


def _mc(*a, **k):
    t = time.perf_counter()
    try:
        return _real_mc(*a, **k)
    finally:
        ACCT["t_mc"] += time.perf_counter() - t
        ACCT["mc_calls"] += 1


def _simplify(*a, **k):
    t = time.perf_counter()
    try:
        return _real_simplify(*a, **k)
    finally:
        ACCT["t_simplify"] += time.perf_counter() - t
        ACCT["simplify_calls"] += 1


def _tri(grid, origin, step):
    f = _real_tri(grid, origin, step)

    def g(pts):
        ACCT["grid_lookups"] += len(pts)
        return f(pts)
    return g


def instrument(sample=_sample):
    scene_sampling.sample_grid = sample
    measure.marching_cubes = _mc
    mesh_simplify.simplify = _simplify
    mc._trilinear = _tri


def write_and_size(fn):
    """Run ``fn(path)`` (writes a file), return (seconds, bytes), delete the file."""
    TMP.mkdir(exist_ok=True)
    path = TMP / f"out_{os.getpid()}"
    t = time.perf_counter()
    p = fn(str(path))
    dt = time.perf_counter() - t
    size = 0
    for f in TMP.glob(f"out_{os.getpid()}*"):
        size += f.stat().st_size
        f.unlink()
    return dt, size, p


def mesh_metrics(mesh):
    if mesh is None:
        return dict(faces=0)
    return dict(faces=int(len(mesh.faces)), verts=int(len(mesh.vertices)),
                volume=float(mesh.volume), area=float(mesh.area))


# ── Stages ───────────────────────────────────────────────────────────────────
def stage_mesh(scene, res, tol_kind="none"):
    origin, step, shape = mc._sampling_grid(scene, res)
    st = float(step[0])
    tol = {"none": None, "half": 0.5 * st, "005": 0.05}[tol_kind]
    t = time.perf_counter()
    mesh = mc.MarchingCubes.mesh_scene(scene, resolution=res, tolerance=tol)
    t_mesh = time.perf_counter() - t
    out = dict(shape=list(shape), step_mm=st, tolerance_mm=tol, t_mesh_scene=t_mesh, **mesh_metrics(mesh))
    if mesh is not None:
        out["t_stl_write"], out["stl_bytes"], _ = write_and_size(lambda p: mesh.export(p + ".stl"))
    return out


def stage_3mf(scene, res):
    dt, size, _ = write_and_size(lambda p: mc.MarchingCubes.export_3mf(scene, p + ".3mf", resolution=res))
    return dict(t_export_3mf=dt, threemf_bytes=size)


def stage_voxelize(scene, res):
    from fluidform.voxelizer import SceneVoxelizer
    vox = SceneVoxelizer(scene, resolution=res)
    t = time.perf_counter()
    vox.voxelize()
    dt = time.perf_counter() - t
    return dict(t_voxelize=dt, solid_voxels=int(vox.solid.sum()),
                solid_volume=float(vox.solid.sum() * np.prod(vox.cell)))


def stage_printability(scene, res):
    from fluidform.printability import PrintabilityAnalyser
    an = PrintabilityAnalyser(scene, resolution=res)
    t = time.perf_counter()
    rep = an.analyse()
    dt = time.perf_counter() - t
    return dict(t_analyse=dt, sdf_shape=list(an._sdf.shape), n_surface=int(rep.n_surface_voxels),
                n_overhang=int(rep.n_overhang_voxels), overhang_fraction=float(rep.overhang_fraction))


def stage_feature(scene, res):
    from fluidform.printability import FeatureSizeChecker
    chk = FeatureSizeChecker(scene, min_feature_size=0.8, resolution=res)
    t = time.perf_counter()
    rep = chk.check()
    dt = time.perf_counter() - t
    return dict(t_check=dt, n_thin_solid=int(rep.n_thin_solid_voxels), n_thin_gap=int(rep.n_thin_gap_voxels))


def stage_lattice(scene, res):
    from fluidform.lattice_metrics import analyse_lattice
    t = time.perf_counter()
    rep = analyse_lattice(scene, region=((-15, -15, -15), (15, 15, 15)), resolution=res)
    dt = time.perf_counter() - t
    return dict(t_analyse_lattice=dt, porosity=float(rep.porosity), surface_area=float(rep.surface_area),
                strut_median=float(rep.strut_thickness.median), pore_median=float(rep.pore_size.median),
                interconnectivity=float(rep.interconnectivity))


STAGES = {
    "mesh": lambda s, r: stage_mesh(s, r, "none"),
    "mesh_tol_half": lambda s, r: stage_mesh(s, r, "half"),
    "mesh_tol_005": lambda s, r: stage_mesh(s, r, "005"),
    "3mf": stage_3mf,
    "voxelize": stage_voxelize,
    "printability": stage_printability,
    "feature": stage_feature,
    "lattice": stage_lattice,
}
WARM_RES = {"lattice": 16, "printability": 64}


def run_stage(scene, name, res, reps):
    fn = STAGES[name]
    PHASE.update(name=f"{name}:warmup", t0=time.time())
    fn(scene, WARM_RES.get(name, 48))          # compiles pipelines, imports
    best = None
    for _ in range(reps):
        reset()
        PHASE.update(name=name, t0=time.time(), peak=0)
        t = time.perf_counter()
        out = fn(scene, res)
        total = time.perf_counter() - t
        rec = dict(out, t_total=total, peak_rss_gb=round(PHASE["peak"] / 1e9, 2), **ACCT)
        rec["t_other"] = total - rec["t_sample"] - rec["t_mc"] - rec["t_simplify"] - rec.get("t_stl_write", 0.0)
        if best is None or total < best["t_total"]:
            best = rec
    best["reps"] = reps
    return best


# ── Shared-grid prototype ────────────────────────────────────────────────────
class Shared:
    """One sample of the scene (distances + owner ids) on the export grid; every later
    ``sample_grid`` call is answered from it by trilinear lookup (ids: nearest sample)."""

    def __init__(self, scene, res):
        self.origin, self.step, self.shape = mc._sampling_grid(scene, res)
        t = time.perf_counter()
        self.d, self.ids = _real_sample(scene, self.origin, self.step, self.shape, with_ids=True, rendered=True)
        self.t_sample = time.perf_counter() - t
        self.points = int(np.prod(self.shape))
        self.trees = len(scene_sampling._trees(scene)[0])
        self.lookups = 0
        self.t_lookup = 0.0

    def sample(self, scene, origin, step, shape, backend="auto", with_ids=False, rendered=False, only=None):
        from scipy import ndimage as ndi
        t = time.perf_counter()
        nx, ny, nz = (int(s) for s in shape)
        o = np.asarray(origin, np.float64)
        st = np.broadcast_to(np.asarray(step, np.float64), (3,))
        o0 = np.asarray(self.origin, np.float64)
        s0 = float(self.step[0])
        ax = [(o[a] + np.arange(n) * st[a] - o0[a]) / s0 for a, n in enumerate((nx, ny, nz))]
        # Outside the shared grid the field is its clamped value plus the distance to the box.
        cl = [np.clip(a, 0, n - 1) for a, n in zip(ax, self.shape)]
        out = np.empty((nx, ny, nz), np.float32)
        ids = np.empty((nx, ny, nz), np.int32) if with_ids else None
        for i0 in range(0, nx, 32):                      # slabs, to bound the coordinate arrays
            sl = slice(i0, min(i0 + 32, nx))
            X, Y, Z = np.meshgrid(cl[0][sl], cl[1], cl[2], indexing="ij")
            out[sl] = ndi.map_coordinates(self.d, [X, Y, Z], order=1, mode="nearest")
            if with_ids:
                ids[sl] = self.ids[np.rint(X).astype(np.intp), np.rint(Y).astype(np.intp), np.rint(Z).astype(np.intp)]
        ex = [np.abs(a - c) * s0 for a, c in zip(ax, cl)]
        if any(e.any() for e in ex):
            out += np.sqrt(ex[0][:, None, None] ** 2 + ex[1][None, :, None] ** 2 + ex[2][None, None, :] ** 2).astype(np.float32)
        self.lookups += nx * ny * nz
        self.t_lookup += time.perf_counter() - t
        return (out, ids) if with_ids else out


def run_shared(scene, res):
    # Warm-up of pipelines and imports (not timed).
    PHASE.update(name="shared:warmup", t0=time.time())
    _real_sample(scene, *mc._sampling_grid(scene, 48), with_ids=True, rendered=True)
    PHASE.update(name="shared", t0=time.time(), peak=0)
    t_all = time.perf_counter()
    sh = Shared(scene, res)
    rec = dict(shape=list(sh.shape), step_mm=float(sh.step[0]), t_shared_sample=sh.t_sample,
               shared_points=sh.points, shared_point_object_evals=sh.points * sh.trees)
    instrument(sample=sh.sample)

    def timed(key, fn):
        l0, tl0 = sh.lookups, sh.t_lookup
        PHASE.update(name=f"shared:{key}", t0=time.time())
        t = time.perf_counter()
        out = fn()
        rec[key] = dict(out, t_total=time.perf_counter() - t, lookups=sh.lookups - l0, t_lookup=sh.t_lookup - tl0)

    def mesh():
        t = time.perf_counter()
        m = mc._to_mesh(sh.d, np.asarray(sh.origin, np.float32), sh.step)     # one piece, straight off the grid
        out = dict(t_mc_only=time.perf_counter() - t, **mesh_metrics(m))
        out["t_stl_write"], out["stl_bytes"], _ = write_and_size(lambda p: m.export(p + ".stl"))
        return out

    timed("mesh", mesh)
    timed("voxelize", lambda: stage_voxelize(scene, res))
    timed("printability", lambda: stage_printability(scene, res))
    timed("feature", lambda: stage_feature(scene, 256))
    if args.stage != "nolattice":
        timed("lattice", lambda: stage_lattice(scene, res))
    rec["t_total"] = time.perf_counter() - t_all
    rec["peak_rss_gb"] = round(PHASE["peak"] / 1e9, 2)
    return rec


# ── Sampling (A) ─────────────────────────────────────────────────────────────
def run_sample(scene, res, reps):
    origin, step, shape = mc._sampling_grid(scene, res)
    n = int(np.prod(shape))
    trees = len(scene_sampling._trees(scene)[0])
    PHASE.update(name="sample:warmup", t0=time.time())
    w = mc._sampling_grid(scene, 64)
    _real_sample(scene, *w)
    _real_sample(scene, *w, with_ids=True)
    rec = dict(shape=list(shape), step_mm=float(step[0]), points=n, trees=trees, reps=reps)
    for key, ids in (("plain", False), ("with_ids", True)):
        times = []
        PHASE.update(name=f"sample:{key}", t0=time.time(), peak=0)
        for _ in range(reps):
            t = time.perf_counter()
            out = _real_sample(scene, origin, step, shape, with_ids=ids)
            times.append(time.perf_counter() - t)
            d = out[0] if ids else out
            rec[f"{key}_inside_fraction"] = float((d < 0).mean())
            del out, d
        rec[f"t_{key}_best"] = min(times)
        rec[f"t_{key}_all"] = times
        rec[f"{key}_ns_per_point"] = min(times) / n * 1e9
        rec[f"{key}_ns_per_point_object"] = min(times) / (n * trees) * 1e9
        rec[f"{key}_peak_rss_gb"] = round(PHASE["peak"] / 1e9, 2)
    return rec


def main():
    scene = make_scene()
    reps = args.reps or (3 if args.res <= 256 else 1)
    if args.task == "sample":
        emit(dict(status="ok", **run_sample(scene, args.res, reps)))
    elif args.task == "stage":
        instrument()
        emit(dict(status="ok", **run_stage(scene, args.stage, args.res, args.reps or (2 if args.res <= 256 else 1))))
    elif args.task == "shared":
        emit(dict(status="ok", **run_shared(scene, args.res)))
    elif args.task == "bug_print":
        from fluidform.printability import PrintabilityAnalyser
        out = {}
        for r in (32, 64, 128):
            an = PrintabilityAnalyser(scene, resolution=r)
            rep = an.analyse()
            out[str(r)] = dict(sdf_shape=list(an._sdf.shape), n_surface=int(rep.n_surface_voxels),
                               n_overhang=int(rep.n_overhang_voxels))
        emit(dict(status="ok", by_requested_resolution=out))
    shutil.rmtree(TMP, ignore_errors=True)


try:
    main()
except SystemExit:
    raise
except BaseException as e:      # noqa: BLE001  (MemoryError included: record and leave)
    import traceback
    emit(dict(status="error", error=f"{type(e).__name__}: {e}", phase=PHASE["name"],
              lower_bound_s=round(time.time() - PHASE["t0"], 2), trace=traceback.format_exc()[-1500:]))
    shutil.rmtree(TMP, ignore_errors=True)
    sys.exit(1)
