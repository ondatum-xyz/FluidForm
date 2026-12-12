from common import *
import numpy as np, trimesh
force_cpu()
from scenes import SCENES
from fluidform import marching_cubes as mc, scene_sampling
from fluidform.mesh_simplify import simplify
import fast_simplification, pymeshlab, pyfqmr, meshoptimizer as mo
name = sys.argv[1]; TOL = 0.05
scene = SCENES[name]()
origin, step, shape = mc._sampling_grid(scene, 128)
g = scene_sampling.sample_grid(scene, origin, step, shape, backend="numpy", rendered=True)
m = mc._to_mesh(g, origin, step)
V0, F0 = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
tri = mc._trilinear(g, origin, float(step[0]))
print(f"== {name}: input tris {len(F0)} verts {len(V0)} step {float(step[0]):.4f} load {os.getloadavg()[0]:.1f}", flush=True)

def probes(v, f):
    t = v[f]
    return np.concatenate([v, t.mean(1), 0.5*(t[:,0]+t[:,1]), 0.5*(t[:,1]+t[:,2]), 0.5*(t[:,2]+t[:,0])])

def stats(v, f):
    p = probes(v, f)
    nv = len(v)
    dg = np.abs(tri(p))
    dt = np.abs(np.asarray(scene_sampling.sample_points(scene, p.astype(np.float32), backend="numpy"), np.float64).ravel())
    tm = trimesh.Trimesh(v, f, process=False)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    nonman = int((cnt != 2).sum())
    return dict(tris=len(f), grid_max=dg.max(), grid_vert=dg[:nv].max(), grid_p99=np.percentile(dg, 99), grid_frac=(dg > TOL).mean(), true_max=dt.max(), true_vert=dt[:nv].max(),
                true_p99=np.percentile(dt, 99), watertight=tm.is_watertight, wind=tm.is_winding_consistent,
                euler=tm.euler_number, bad_edges=nonman)

def compact(v, f):
    used = np.unique(f); idx = np.full(len(v), -1); idx[used] = np.arange(len(used))
    return v[used], idx[f]

def run(label, fn):
    l0 = os.getloadavg()[0]
    w0, c0 = time.perf_counter(), time.process_time()
    v, f = fn()
    w, c = time.perf_counter() - w0, time.process_time() - c0
    s = stats(np.asarray(v, np.float64), np.asarray(f, np.int64))
    print(f"{label:38s} wall {w:7.2f}s cpu {c:7.2f}s tris {s['tris']:7d}  |sdf| max true {s['true_max']:.4f} (verts {s['true_vert']:.4f}, p99 {s['true_p99']:.4f})  "
          f"GRID max verts {s['grid_vert']:.4f} all {s['grid_max']:.4f} p99 {s['grid_p99']:.4f} >tol {100*s['grid_frac']:.2f}%  watertight {s['watertight']} wind {s['wind']} euler {s['euler']} bad_edges {s['bad_edges']}  load {l0:.1f}", flush=True)
    return s

base = run("input (marching cubes)", lambda: (V0, F0))
ff = run("fluidform simplify (tol 0.05, SDF check)", lambda: simplify(V0, F0, TOL, distance=tri)[:2])
ff2 = run("fluidform simplify (repeat)", lambda: simplify(V0, F0, TOL, distance=tri)[:2])
target = ff["tris"]

def fast(t):
    return fast_simplification.simplify(V0.astype(np.float32), F0, target_reduction=1 - t / len(F0))
def meshlab(t, topo=True):
    def go():
        ms = pymeshlab.MeshSet(); ms.add_mesh(pymeshlab.Mesh(V0, F0))
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(t), preservetopology=topo, preservenormal=True,
                                                    optimalplacement=True, qualitythr=0.3)
        mm = ms.current_mesh(); return mm.vertex_matrix(), mm.face_matrix()
    return go
def fqmr(t):
    s = pyfqmr.Simplify(); s.setMesh(V0, F0); s.simplify_mesh(target_count=int(t), aggressiveness=7, preserve_border=True, verbose=False)
    v, f, _ = s.getMesh(); return v, f
def fqmr_lossless(th):
    def go():
        s = pyfqmr.Simplify(); s.setMesh(V0, F0); s.simplify_mesh_lossless(epsilon=th, verbose=False) if hasattr(s, "simplify_mesh_lossless") else s.simplify_mesh(lossless=True, threshold_lossless=th, verbose=False)
        v, f, _ = s.getMesh(); return v, f
    return go
def meshopt(err, t=0, opts=None):
    def go():
        idx = F0.astype(np.uint32).ravel(); vv = np.ascontiguousarray(V0, np.float32)
        dst = np.zeros_like(idx)
        o = mo.SIMPLIFY_ERROR_ABSOLUTE if opts is None else opts
        n = mo.simplify(dst, idx, vv, target_index_count=int(t) * 3, target_error=err, options=o)
        return compact(V0, dst[:n].reshape(-1, 3).astype(np.int64))
    return go

for mult in (1.0, 2.0):
    t = int(target * mult)
    run(f"fast-simplification @{mult}x ff tris", lambda: fast(t))
    run(f"pymeshlab qec topo @{mult}x", meshlab(t, True))
    run(f"pyfqmr @{mult}x", lambda: fqmr(t))
    run(f"meshoptimizer @{mult}x (err unbounded)", meshopt(1.0, t))
run("meshoptimizer abs err 0.05", meshopt(TOL))
run("meshoptimizer abs err 0.025", meshopt(TOL / 2))
run("meshoptimizer abs err 0.0125", meshopt(TOL / 4))
run("meshoptimizer abs err 0.05 lockborder", meshopt(TOL, 0, mo.SIMPLIFY_ERROR_ABSOLUTE | mo.SIMPLIFY_LOCK_BORDER))
