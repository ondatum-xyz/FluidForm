"""C. Grid edits (Scene.offset/shell/smoothen/fillet/bool_*) against the same operation on the formula:
time of the edit, and where the edited surface ends up compared with the exact answer.
usage: c_grid_edits.py <grid_n> [case,case,...]
Surface-position error: the grid's zero level set is meshed (skimage marching cubes, linear), each vertex
is then moved along the exact field's normal onto the zero of the renderer's own lookup
(scene_sampling.grid_values, smoothstep-trilinear), and the exact field is read there: |exact| is the
distance the drawn surface is from where it should be. Reported for both (mc_ = linear, rd_ = renderer)."""
import sys, time
import numpy as np
import common as C

grid_n = int(sys.argv[1])
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
C.open_results("c_grid_edits")
from fluidform import grid_ops, scene_sampling
from fluidform.ir import numpy_eval
from fluidform.primitives import Box, Sphere, Cylinder

# which re-distancing path ran
calls = dict(jfa_ok=0, jfa_none=0, scipy=0)
_w, _n = grid_ops._redistance_wgsl, grid_ops._redistance_numpy
def w(g, a, b):
    t = time.perf_counter(); out = _w(g, a, b); calls["jfa_ok" if out is not None else "jfa_none"] += 1
    print(f"  redistance: GPU jump flooding {'ran' if out is not None else 'returned None (no warning logged)'} "
          f"on {g.shape} = {g.size / 1e6:.1f}M voxels (limit {grid_ops._JFA_MAX_VOXELS / 1e6:.1f}M), {time.perf_counter() - t:.2f} s", flush=True)
    return out
def nmp(g, a, b):
    calls["scipy"] += 1
    print(f"  redistance: SciPy fallback starts, rss {C.rss() / 2**30:.1f} GiB", flush=True)
    t = time.perf_counter(); out = _n(g, a, b)
    print(f"  redistance: SciPy fallback done in {time.perf_counter() - t:.1f} s, rss {C.rss() / 2**30:.1f} GiB", flush=True)
    return out
grid_ops._redistance_wgsl, grid_ops._redistance_numpy = w, nmp

ev = lambda obj: (lambda p: np.asarray(numpy_eval.evaluate(obj.to_ir(), p), np.float64))
BOX = (20.0, 12.0, 8.0)
box = lambda: Box(center=(0, 0, 0), bounds=BOX)
sph = lambda: Sphere(center=(0, 0, 0), radius=20.0)
cyl = lambda: Cylinder(radius=5.0, height=40.0, center=(4.0, 0.0, 0.0))
inner = lambda r: Box(center=(0, 0, 0), bounds=tuple(b - r for b in BOX))


def scene(objs):
    return C.make_scene("box", sdf_cache=True, objs=objs, grid_n=grid_n)


def sub_formula():
    b = box(); b.subtraction(cyl(), k=0.0); return b

def thick_formula():
    s = sph(); s.thicken(2.0); return s

# name -> (objects, edit(scene), exact field, the formula's own route to the same shape, exactness note)
CASES = {
    "bake_sphere":      ([sph], None, lambda: ev(sph()), "Sphere(20)", "exact"),
    "bake_box":         ([box], None, lambda: ev(box()), "Box", "exact"),
    "offset_sphere+2":  ([sph], lambda s: s.offset(2.0), lambda: ev(Sphere(center=(0, 0, 0), radius=22.0)), "Sphere(radius=22)", "exact"),
    "offset_box+2":     ([box], lambda s: s.offset(2.0), lambda: (lambda p, f=ev(box()): f(p) - 2.0), "no offset operator on objects (RoundedBox for this case)", "exact"),
    "offset_box-2":     ([box], lambda s: s.offset(-2.0), lambda: ev(inner(2.0)), "Box with smaller bounds", "exact (the true inward offset of a box is a smaller sharp box)"),
    "shell_sphere_2":   ([sph], lambda s: s.shell(2.0), lambda: ev(thick_formula()), "obj.thicken(2)", "exact"),
    "fillet_box_2":     ([box], lambda s: s.fillet(2.0), lambda: (lambda p, f=ev(inner(2.0)): f(p) - 2.0), "RoundedBox(radius=2); no general fillet on objects", "exact (all edges convex)"),
    "smoothen_box+2":   ([box], lambda s: s.smoothen(2.0), lambda: ev(box()), "no operator; closing a convex box leaves it unchanged", "exact"),
    "smoothen_box-2":   ([box], lambda s: s.smoothen(-2.0), lambda: (lambda p, f=ev(inner(2.0)): f(p) - 2.0), "RoundedBox(radius=2)", "exact"),
    "bool_subtract":    ([box], "bool", lambda: ev(sub_formula()), "obj.subtraction(cyl, k=0)", "max(d1,-d2): exact on the surface, a lower bound off it"),
    "gaussian_box_1":   ([box], lambda s: s.gaussian(1.0), lambda: ev(box()), "none", "no exact answer: error is how far the filter moved the surface"),
}


PAD = {"offset_sphere+2": 2.0, "offset_box+2": 2.0, "shell_sphere_2": 1.0, "fillet_box_2": 2.0, "smoothen_box+2": 2.0}


def surface_error(sc, exact):
    from skimage import measure
    g = sc.grid_store.array
    lo, hi = sc.grid_bounds()
    h = (hi - lo) / (np.array(g.shape) - 1.0)
    if not ((g < 0).any() and (g > 0).any()):
        return dict(error="no surface in the grid")
    v, f, _, _ = measure.marching_cubes(g, 0.0, spacing=tuple(h))
    v = v.astype(np.float64) + lo
    area = float(measure.mesh_surface_area(v - lo, f))
    del f
    rng = np.random.default_rng(0)
    if len(v) > 300_000:
        v = v[rng.choice(len(v), 300_000, replace=False)]
    hm = float(h.max())
    e = np.abs(exact(v))
    out = dict(voxel_mm=[round(float(x), 4) for x in h], verts=int(len(v)), area_mm2=round(area, 1))
    st = lambda e: dict(mean=float(e.mean()), p50=float(np.median(e)), p99=float(np.percentile(e, 99)), max=float(e.max()),
                        max_voxels=float(e.max() / hm), p99_voxels=float(np.percentile(e, 99) / hm))
    out["mc_err_mm"] = st(e)
    # move each vertex along the exact field's normal onto the zero of the renderer's lookup
    eps = 1e-3
    n = np.stack([exact(v + d) - exact(v - d) for d in np.eye(3) * eps], 1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    look = lambda p: scene_sampling.grid_values(g, lo.astype(np.float32), hi.astype(np.float32), p)
    a, b = -1.5 * hm * np.ones(len(v)), 1.5 * hm * np.ones(len(v))
    fa, fb = look(v + a[:, None] * n), look(v + b[:, None] * n)
    ok = (fa < 0) != (fb < 0)
    for _ in range(18):
        m = 0.5 * (a + b)
        fm = look(v + m[:, None] * n)
        left = (fm < 0) == (fa < 0)
        a = np.where(left, m, a); fa = np.where(left, fm, fa); b = np.where(left, b, m)
    p = v + (0.5 * (a + b))[:, None] * n
    out["rd_err_mm"] = st(np.abs(exact(p[ok])))
    out["rd_bracketed_frac"] = float(ok.mean())
    return out


for cname, (objs, edit, exact_fn, formula_route, note) in CASES.items():
    if only and cname not in only:
        continue
    rec = dict(case=cname, grid_n=grid_n, supported=(grid_n == 256), formula_route=formula_route, exactness=note)
    try:
        for k in calls: calls[k] = 0
        sc = scene([o() for o in objs])
        # room for the edit, as the edit itself would ask for (so the bake time is separable)
        t0 = time.perf_counter()
        if edit == "bool":
            other = scene([cyl()])
            other._require_grid()
            sc._require_grid()
            rec["bake_s"] = round((time.perf_counter() - t0) / 2, 3)
            t0 = time.perf_counter(); sc.bool_subtract(other); rec["edit_s"] = round(time.perf_counter() - t0, 3)
        elif edit is None:
            sc._require_grid()
            rec["bake_s"] = round(time.perf_counter() - t0, 3); rec["edit_s"] = 0.0
        else:
            pad = PAD.get(cname, 0.0)
            sc._require_grid(None, grow=pad)            # the bake, with the room the edit will ask for
            rec["bake_s"] = round(time.perf_counter() - t0, 3)
            edits_before = len(sc._grid_edits)
            for k in calls: calls[k] = 0
            t0 = time.perf_counter(); edit(sc); rec["edit_s"] = round(time.perf_counter() - t0, 3)
            rec["rebaked_inside_edit"] = bool(abs(sc._grid_pad - pad) > 1e-9)
        rec["redistance_calls"] = dict(calls)
        rec["grid_edits"] = list(sc._grid_edits)
        rec.update(surface_error(sc, exact_fn()))
    except MemoryError as e:
        rec["error"] = f"MemoryError: {e}"[:200]
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    C.emit("c_grid_edits", rec)
