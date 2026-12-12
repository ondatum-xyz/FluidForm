import sys, time, os, json, zlib, numpy as np
sys.argv += []
import fluidform.marching_cubes as mc
from skimage import measure
import fluidform_mesh as fm
from fluidform import threemf
G = "/private/tmp/claude-501/s/935745381185/scratchpad/grids"; OUT = "/private/tmp/claude-501/s/935745381185/scratchpad/out"
def tm(fn, *a):
    t0, c0 = time.perf_counter(), time.process_time(); r = fn(*a); return r, [round(time.perf_counter()-t0, 3), round(time.process_time()-c0, 3)]
orig = measure.marching_cubes
def rust_mc(grid, level=0.0, **k):
    v, f, n = fm.marching_cubes(np.ascontiguousarray(grid, np.float32), level)
    return v, f, n, None
def sampler(g, o, st):
    def sample(origin, step, shape):
        s = float(np.asarray(step).ravel()[0])
        i0 = np.rint((np.asarray(origin) - o) / st).astype(int)
        if abs(s - st) > 1e-9:
            k = int(round(s / st)); sub = g[i0[0]::k, i0[1]::k, i0[2]::k]
            sub = np.pad(sub, [(0, max(0, shape[a] - sub.shape[a])) for a in range(3)], mode="edge")[:shape[0], :shape[1], :shape[2]]
            return [sub]
        return [g[i0[0]:i0[0]+shape[0], i0[1]:i0[1]+shape[1], i0[2]:i0[2]+shape[2]]]
    return sample
os.system("uptime")
mode = sys.argv[1]; NAMES = sys.argv[2:] or ("smooth", "gyroid")
for rep in range(3):
  for name in NAMES:
    for res in (128, 256, 512):
        d = np.load(f"{G}/{name}_{res}.npz"); g, o, st = d["grid"], d["origin"].astype(np.float64), float(d["step"][0])
        r = dict(case=f"{name}_{res}", rep=rep)
        if mode == "mc":
            for lab, f in (("py", orig), ("rust", rust_mc)):
                mc.measure.marching_cubes = f
                m, r[f"pipeline_{lab}"] = tm(lambda: mc._mesh_fields(sampler(g, o, st), 1, o, np.full(3, st), g.shape)[0])
                r[f"F_{lab}"] = len(m.faces)
            mc.measure.marching_cubes = orig
            _, r["rust_whole_grid_mc"] = tm(fm.marching_cubes, g, 0.0)
        elif rep == 0:
            m = mc._mesh_fields(sampler(g, o, st), 1, o, np.full(3, st), g.shape)[0]
            v, f = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
            _, r["stl_trimesh"] = tm(m.export, f"{OUT}/a.stl")
            _, r["stl_rust"] = tm(fm.write_stl, f"{OUT}/b.stl", v, f)
            a, b = open(f"{OUT}/a.stl", "rb").read(), open(f"{OUT}/b.stl", "rb").read()
            r["stl_body_equal"] = a[80:] == b[80:]
            if not r["stl_body_equal"]:
                A = np.frombuffer(a[84:], np.dtype([("n", "<f4", 3), ("v", "<f4", 9), ("x", "<u2")])); B = np.frombuffer(b[84:], A.dtype)
                r["stl_v_equal"] = bool(np.array_equal(A["v"], B["v"])); r["stl_max_dn"] = float(np.abs(A["n"] - B["n"]).max())
            vz = np.c_[v[:, 0], -v[:, 2], v[:, 1]]
            pv, r["xml_py"] = tm(lambda: "".join(threemf._rows('<vertex x="%.6f" y="%.6f" z="%.6f"/>\n', vz)).encode() + "".join(threemf._rows('<triangle v1="%d" v2="%d" v3="%d"/>\n', f)).encode())
            (xv, xf), r["xml_rust"] = tm(fm.threemf_mesh_xml, vz, f)
            r["xml_equal"] = pv == xv + xf
            r["xml_MB"] = round(len(pv) / 1e6, 1)
            _, r["deflate_zlib6"] = tm(zlib.compress, pv, 6)
            _, r["deflate_zlib1"] = tm(zlib.compress, pv, 1)
        print(json.dumps(r), flush=True)
  if mode != "mc": break
os.system("uptime")
