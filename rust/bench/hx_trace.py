"""E3 on the heat exchanger: trace its backend-agnostic formulas (`m` = _NP) through the
formula vocabulary (fluidform.ir.formula) onto the Rust tape, and time
NumPy-original vs traced-NumPy (tape.eval_numpy and the F vocabulary on arrays) vs Rust.

usage: python hx_trace.py [N_points] [n_plugs]
"""
import importlib.util, os, sys, time, resource, subprocess
import numpy as np
import fluidform
from fluidform.ir import formula as F, tape as T
import fluidform_core

WT = os.environ.get("WT")
if WT: assert fluidform.__file__.startswith(WT), fluidform.__file__
spec = importlib.util.spec_from_file_location(
    "hx", os.path.join(os.path.dirname(os.path.dirname(fluidform.__file__)), "Examples/Advanced/example_heat_exchanger.py"))
hx = importlib.util.module_from_spec(spec); spec.loader.exec_module(hx)


class _FB:
    """The example's backend `m`, in the traced formula vocabulary (works on Syms and arrays)."""
    sin, cos, sqrt, abs, floor, atan2 = F.sin, F.cos, F.sqrt, F.abs, F.floor, F.atan2
    min, max = F.min, F.max
    where = staticmethod(lambda c, a, b: F.select(b, a, c))
    clamp = staticmethod(lambda x, lo, hi: F.min(F.max(x, lo), hi))       # _NP: minimum(maximum)
    hypot = staticmethod(lambda a, b: F.sqrt(a * a + b * b))             # _NP: sqrt(a*a+b*b)
    and_ = staticmethod(lambda a, b: a & b if isinstance(a, F.Sym) or isinstance(b, F.Sym) else np.logical_and(a, b))


def _plugs_F(P, x, y, z, val):
    """_plugs_np with the F vocabulary: the plug list is parameters, so the loop
    and its `if` unroll at trace time; np.hypot -> length(vec2) (the tape's hypot)."""
    m = _FB
    n = int(round(P.n_plugs))
    for i in range(n):
        o = P.index("n_plugs") + 1 + 5 * i
        cx, cy, cz, r, sg = (P._v[o + j] for j in range(5))
        d = hx._steep_r(m, F.length(F.vec2(x - cx, z - cz)), y - cy, P.keel_c, P.keel_s) - r
        if abs(sg) > 1.5:
            s = float(np.sign(sg))
            val = s * hx._smax(m, s * val, P.level + 0.2 - P.cap_k * d, P.cap_round)
        else:
            cap = P.level + P.bias * hx._smoothstep(m, 0.0, P.plug_band, d)
            val = sg * F.min(sg * val, cap)
    return val


def _field_F(m, P, x, y, z, env):
    # hx._field with the plug loop swapped (its NumPy branch calls np directly)
    old = hx._plugs_np
    hx._plugs_np = _plugs_F
    try:
        return _orig_field(m, P, x, y, z, env)
    finally:
        hx._plugs_np = old


_orig_field = hx._field


def formula_fn(obj, which="part"):
    names, k = obj._names, obj.sdf_params()
    P = hx._Params(names, k)
    def fn(x, y, z):
        if which == "gyroid":
            return hx._gyroid(_FB, x, y, z, P.freq)
        if which == "plugs":
            return _plugs_F(P, x, y, z, 0.1 * x)
        hx._field = _field_F
        try:
            return hx._part(_FB, P, x, y, z, obj.part, obj.cutaway, obj.section)
        finally:
            hx._field = _orig_field
    return fn


def np_fn(obj, which="part"):
    P = hx._Params(obj._names, obj.sdf_params())
    if which == "gyroid":
        return lambda x, y, z: hx._gyroid(hx._NP, x, y, z, P.freq)
    if which == "plugs":
        return lambda x, y, z: hx._plugs_np(P, x, y, z, 0.1 * x)
    return lambda x, y, z: hx._part(hx._NP, P, x, y, z, obj.part, obj.cutaway, obj.section)


def build_tape(fn):
    t = F._Trace(); F._STACK.append(t)
    try:
        p = F._mk("arg", "vec3", (), "p")
        out = F._lift(fn(p.x, p.y, p.z))
    finally:
        F._STACK.pop()
    lw = T._Lower()
    xyz = [("s", -1), ("s", -2), ("s", -3)]
    # reuse tape.build's register allocation by faking trace_scene
    old = T.trace_scene
    T.trace_scene = lambda node: (out, p, t)
    try:
        tp = T.build(None)
    finally:
        T.trace_scene = old
    return tp


def cpu():
    r = resource.getrusage(resource.RUSAGE_SELF); return r.ru_utime + r.ru_stime


def best(fn, reps):
    res = []
    for _ in range(reps):
        c0, t0 = cpu(), time.perf_counter(); fn(); res.append((time.perf_counter() - t0, cpu() - c0))
    return min(res)


def plugs_for(d, n, seed=0):
    r = np.random.default_rng(seed); out = []
    for i in range(n):
        c = r.uniform([-d.half_len * .8, -d.reach * .6, -d.reach * .6], [d.half_len * .8, d.reach * .6, d.reach * .6])
        sg = [1.0, -1.0, 2.0, -2.0][i % 4]
        out.append((*c, r.uniform(1.0, 3.0), sg))
    return out


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    nplug = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    print("load:", subprocess.check_output(["uptime"]).decode().strip(), f"N={N} plugs={nplug}", flush=True)
    d = hx.design()
    plugs = plugs_for(d, nplug)
    rng = np.random.default_rng(3)
    for part, label in ((hx._SCAN, "scan"), (hx._WALL, "wall"), (hx._HOUSING, "housing")):
        obj = hx.HeatExchangerPart(part, d, plugs)
        lo, hi = map(np.asarray, obj.sdf_bounds())
        pts = rng.uniform(lo, hi, (N, 3))
        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        whiches = ("part", "gyroid", "plugs") if part == hx._WALL else ("part",)
        for which in whiches:
            nf, ff = np_fn(obj, which), formula_fn(obj, which)
            t0 = time.perf_counter(); tp = build_tape(ff); tb = time.perf_counter() - t0
            rt = fluidform_core.Tape(tp.ops, tp.imms, tp.consts, tp.n_slots, tp.out_slot)
            with np.errstate(all="ignore"):
                ref = nf(x, y, z).astype(np.float64)
                fnp = np.broadcast_to(np.asarray(ff(x, y, z), np.float64), ref.shape)
            got = rt.eval(pts, threads=0)
            ten = T.eval_numpy(tp, pts[:200_000])
            def cmp(a, b):
                same = (a == b) | (np.isnan(a) & np.isnan(b))
                return f"{np.count_nonzero(~same)} mism, maxabs {np.nanmax(np.abs(a - b)):.1e}"
            print(f"[{label}/{which}] tape {len(tp)} instr, {tp.n_slots} slots, build {tb*1e3:.0f} ms | "
                  f"F-numpy vs orig: {cmp(fnp, ref)} | rust vs orig: {cmp(got, ref)} | tape-numpy vs orig: {cmp(ten, ref[:200_000])}", flush=True)
            R = {k: [] for k in ("np", "fnp", "r1", "ra")}
            with np.errstate(all="ignore"):
                for _ in range(2):   # alternate engines
                    R["np"].append(best(lambda: nf(x, y, z), 1))
                    R["fnp"].append(best(lambda: ff(x, y, z), 1))
                    R["r1"].append(best(lambda: rt.eval(pts, threads=1), 2))
                    R["ra"].append(best(lambda: rt.eval(pts, threads=0), 3))
            b = {k: min(v) for k, v in R.items()}
            print(f"    numpy-orig {b['np'][0]:.3f}s (cpu {b['np'][1]:.2f}) | traced-F-numpy {b['fnp'][0]:.3f}s | "
                  f"rust 1T {b['r1'][0]:.3f}s ({b['np'][0]/b['r1'][0]:.1f}x) | rust allT {b['ra'][0]:.4f}s cpu {b['ra'][1]:.2f}s "
                  f"({b['np'][0]/b['ra'][0]:.0f}x)", flush=True)
    print("load:", subprocess.check_output(["uptime"]).decode().strip())


if __name__ == "__main__":
    main()
