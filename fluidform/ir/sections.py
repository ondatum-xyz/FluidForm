"""``EvolvingSection`` solids in the IR.

An ``EvolvingSection`` is a thresholded 2-D field ``F(x, z; s)`` along an
axis (``fluidform/evolving_section.py``). The IR describes one as a single
:class:`~fluidform.ir.nodes.SectionSolid` leaf in the object's local frame,
carrying a :class:`SectionSpec`: the library object, plus the generator's
tables as a flat float32 array. A spec compares and hashes by identity (one
solid is one structure, as for a ``Grid``), so its numbers are baked into the
generated code and its table is appended to the WGSL parameter buffer.

Each generator has a :class:`_Gen` entry here: its table, a NumPy
``eval``/``envelope`` (float64) and the WGSL for the same. The band,
envelope, skin, twist and ends are shared.
"""
from __future__ import annotations

import math

import numpy as np


class SectionSpec:
    """The library solid and the table its generator reads."""

    def __init__(self, solid, gen: "_Gen"):
        self.solid = solid
        self.gen = gen
        self.table = np.ascontiguousarray(gen.table(), dtype=np.float32).ravel()
        self._reach = None

    @property
    def is_strip(self) -> bool:
        return hasattr(self.solid, "half_t")

    @property
    def inv_len(self) -> float:
        """1 / the axis length the band's lean is measured over (0 for a strip's flat slices)."""
        return 0.0 if self.is_strip else 1.0 / self.solid.length

    @property
    def twist(self) -> float:
        return 0.0 if self.is_strip else self.solid.section_twist

    @property
    def reach(self) -> float:
        """How far {d <= level} extends radially past {d <= 0} per unit level:
        the envelope's distance is divided by sqrt(1 + (dR/ds / length)^2),
        so a level grows the radius by level * sqrt(1 + slope^2) (sampled).
        With no envelope the far field is the band's own distance, divided by
        sqrt(1 + lean^2) and scaled by the safety factor, so the reach is the
        largest sqrt(1 + lean^2) / safety met just outside the section."""
        if self._reach is None:
            s = self.solid
            if self.is_strip:
                k = 1.0
            elif s.fixed_radius > 0.0:
                k = 1.0
            else:
                ss = np.linspace(0.0, 1.0, 401)
                _, dr = self.gen.np_envelope(ss)
                k = math.sqrt(1.0 + (float(np.abs(dr).max()) / s.length) ** 2)
                if not s.use_envelope:
                    k = max(k, self._band_reach(ss))
            self._reach = 1.02 * k
        return self._reach

    def _band_reach(self, ss) -> float:
        """max sqrt(1 + lean^2) / safety on rings just outside the section, over ss."""
        s = self.solid
        R = float(s.section.max_radius)
        a = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
        ring = np.concatenate([np.column_stack([r * np.cos(a), r * np.sin(a)]) for r in (R + 1.0, R + 4.0, R + 12.0)])
        rho = np.hypot(ring[:, 0], ring[:, 1])
        k = 1.0
        for sv in ss:
            _, g, rate = self.gen.np_eval(ring, np.full(len(ring), sv))
            g = np.maximum(g, 1e-6)
            lean = (rate + abs(s.section_twist) * rho * g) / (s.length * g)
            k = max(k, float(np.sqrt(1.0 + lean * lean).max()))
        return k / float(getattr(s, "safety", 1.0))

    def __repr__(self):
        return f"SectionSpec({type(self.solid.section).__name__}, table {self.table.size})"


def spec_for(solid):
    """A SectionSpec for an ``EvolvingSection``, or None when its generator
    has no IR form (a section generator of the user's own: the solid then raises)."""
    gen = _GENS.get(type(solid.section))
    if gen is None:
        return None
    spec = getattr(solid, "_ir_spec", None)
    if spec is None or spec.solid is not solid:
        spec = solid._ir_spec = SectionSpec(solid, gen(solid.section))
    return spec


def _f(x) -> str:
    """A WGSL f32 literal."""
    return repr(float(x))


class _Gen:
    """A section generator's IR form."""

    def __init__(self, section):
        self.section = section

    def table(self) -> np.ndarray:
        return np.zeros(0, np.float32)

    def np_eval(self, p, s):
        """(F, |grad xy F|, |dF/ds|) at points p (N, 2), stations s (N,)."""
        raise NotImplementedError

    def np_envelope(self, s):
        """(R, dR/ds) at stations s (N,)."""
        raise NotImplementedError

    def np_envelope_dist(self, p, s):
        raise NotImplementedError

    def wgsl(self, g: str, at: int) -> str:
        """WGSL defining ``{g}_eval(p: vec2<f32>, s: f32) -> vec3<f32>`` and
        ``{g}_env(s: f32) -> vec2<f32>`` (and ``{g}_envd`` for a custom
        envelope shape), reading its table from ``P[at...]``."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# NumPy: the shared band, envelope, skin, twist and ends
# ---------------------------------------------------------------------------

def eval_numpy(spec: SectionSpec, q):
    """The solid's distance at local-frame points q (N, 3):
    ``EvolvingSection.local_sdf``."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return _eval_numpy(spec, q)


def _eval_numpy(spec, q):
    if spec.is_strip:
        return _eval_strip(spec, q)
    sol = spec.solid
    s = np.clip(q[:, 1] / sol.length, 0.0, 1.0)
    d = np.full(len(q), -1e9)
    if sol.has_lo or sol.has_hi:
        p = np.stack([q[:, 0], q[:, 2]], axis=1)
        if sol.section_twist != 0.0:
            a = -sol.section_twist * s
            c, sn = np.cos(a), np.sin(a)
            p = np.stack([c * p[:, 0] - sn * p[:, 1], sn * p[:, 0] + c * p[:, 1]], axis=1)
        d = _band_distance(spec, p, s)
    if sol.use_envelope or sol.skin > 0.0:
        env = _envelope_distance(spec, q, s)
        if sol.use_envelope:
            d = np.maximum(d, env)
        if sol.skin > 0.0:
            d = np.minimum(d, np.maximum(env - sol.skin, -env))
    return np.maximum(d, np.abs(q[:, 1] - 0.5 * sol.length) - 0.5 * sol.length)


def _round_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _strip_slice(spec, q, i):
    sol, gen = spec.solid, spec.gen
    s = sol.s_first + i * sol.ds
    x0 = (i - 0.5 * (sol.count - 1)) * sol.spacing
    p = np.stack([q[:, 0] - x0, q[:, 2]], axis=1) / sol.scale
    d = np.full(len(q), -1e9)
    if sol.has_lo or sol.has_hi:
        d = _band_distance(spec, p, s)
    if sol.use_envelope or sol.skin > 0.0:
        if sol.custom_env:
            env = gen.np_envelope_dist(p, s)[0]
        else:
            env = np.linalg.norm(p, axis=1) - gen.np_envelope(s)[0]
        if sol.use_envelope:
            d = np.maximum(d, env)
        if sol.skin > 0.0:
            d = np.minimum(d, np.maximum(env - sol.skin, -env))
    return np.maximum(d * sol.scale, np.abs(q[:, 1]) - sol.half_t)


def _eval_strip(spec, q):
    """``SectionStrip.local_sdf``: the nearest slice and its neighbour on the point's side."""
    sol = spec.solid
    t = q[:, 0] / sol.spacing + 0.5 * (sol.count - 1)
    i = np.clip(_round_away(t).astype(np.int64), 0, sol.count - 1)
    j = np.clip(i + np.where(t > i, 1, -1), 0, sol.count - 1)
    return np.minimum(_strip_slice(spec, q, i), _strip_slice(spec, q, j))


def _band_distance(spec, p, s):
    sol, gen = spec.solid, spec.gen
    if not sol.exact:
        return gen.np_band_distance(spec, p, s)
    f, gxy_raw, dfds = gen.np_eval(p, s)
    rate = dfds + abs(spec.twist) * np.linalg.norm(p, axis=1) * gxy_raw
    gxy = np.maximum(gxy_raw, 1e-6)
    dg = f / gxy
    lean = rate * spec.inv_len / gxy
    band = np.full(len(p), -1e9)
    if sol.has_lo:
        band = np.maximum(band, sol.lo - dg)
    if sol.has_hi:
        band = np.maximum(band, dg - sol.hi)
    return band * sol.safety / np.sqrt(1.0 + lean * lean)


def _envelope_distance(spec, q, s):
    sol, gen = spec.solid, spec.gen
    r = np.hypot(q[:, 0], q[:, 2])
    if sol.fixed_radius > 0.0:
        return r - sol.fixed_radius
    if sol.custom_env:
        e = gen.np_envelope_dist(np.stack([q[:, 0], q[:, 2]], axis=1), s)
        return e[0] / np.sqrt(1.0 + (e[1] / sol.length) ** 2)
    R, dR = gen.np_envelope(s)
    return (r - R) / np.sqrt(1.0 + (dR / sol.length) ** 2)


# ---------------------------------------------------------------------------
# WGSL: the same, around a generator's eval / env
# ---------------------------------------------------------------------------

def emit_wgsl(spec: SectionSpec, name: str, at: int) -> str:
    """WGSL for ``fn {name}(p: vec3<f32>, b: u32) -> f32`` (``p`` local)."""
    sol, gen = spec.solid, spec.gen
    g = name + "_g"
    out = [gen.wgsl(g, at)]
    if sol.has_lo or sol.has_hi:
        out.append(emit_band_fn(spec, g) if sol.exact else gen.wgsl_band(spec, g, at))
    if spec.is_strip:
        out.append(_emit_strip(spec, name, g))
        return "\n".join(out)
    L = _f(sol.length)
    out.append(f"fn {name}(p: vec3<f32>, b: u32) -> f32 {{")
    out.append(f"    let s = clamp(p.y / {L}, 0.0, 1.0);")
    out.append("    var d = -1e9;")
    if sol.has_lo or sol.has_hi:
        out.append("    var pp = vec2<f32>(p.x, p.z);")
        if sol.section_twist != 0.0:
            out.append(f"    let ta = -{_f(sol.section_twist)} * s;")
            out.append("    pp = vec2<f32>(cos(ta) * pp.x - sin(ta) * pp.y, sin(ta) * pp.x + cos(ta) * pp.y);")
        out.append(f"    d = {g}_band(pp, s);")
    if sol.use_envelope or sol.skin > 0.0:
        if sol.fixed_radius > 0.0:
            out.append(f"    let env = length(vec2<f32>(p.x, p.z)) - {_f(sol.fixed_radius)};")
        elif sol.custom_env:
            out.append(f"    let ee = {g}_envd(vec2<f32>(p.x, p.z), s);")
            out.append(f"    let env = ee.x / sqrt(1.0 + (ee.y / {L}) * (ee.y / {L}));")
        else:
            out.append(f"    let ee = {g}_env(s);")
            out.append(f"    let env = (length(vec2<f32>(p.x, p.z)) - ee.x) / sqrt(1.0 + (ee.y / {L}) * (ee.y / {L}));")
        if sol.use_envelope:
            out.append("    d = max(d, env);")
        if sol.skin > 0.0:
            out.append(f"    d = min(d, max(env - {_f(sol.skin)}, -env));")
    out.append(f"    return max(d, abs(p.y - {_f(0.5 * sol.length)}) - {_f(0.5 * sol.length)});")
    out.append("}\n")
    return "\n".join(out)


def _emit_strip(spec, name, g):
    sol = spec.solid
    c = _f(0.5 * (sol.count - 1))
    body = [f"fn {name}_slice(q: vec3<f32>, i: i32) -> f32 {{",
            f"    let s = {_f(sol.s_first)} + f32(i) * {_f(sol.ds)};",
            f"    let x0 = (f32(i) - {c}) * {_f(sol.spacing)};",
            f"    let pp = vec2<f32>(q.x - x0, q.z) / {_f(sol.scale)};",
            "    var d = -1e9;"]
    if sol.has_lo or sol.has_hi:
        body.append(f"    d = {g}_band(pp, s);")
    if sol.use_envelope or sol.skin > 0.0:
        if sol.custom_env:
            body.append(f"    let env = {g}_envd(pp, s).x;")
        else:
            body.append(f"    let env = length(pp) - {g}_env(s).x;")
        if sol.use_envelope:
            body.append("    d = max(d, env);")
        if sol.skin > 0.0:
            body.append(f"    d = min(d, max(env - {_f(sol.skin)}, -env));")
    body.append(f"    return max(d * {_f(sol.scale)}, abs(q.y) - {_f(sol.half_t)});")
    body.append("}")
    body.append(f"fn {name}(p: vec3<f32>, b: u32) -> f32 {{")
    body.append(f"    let t = p.x / {_f(sol.spacing)} + {c};")
    body.append(f"    let i = clamp(i32(ir_round(t)), 0, {sol.count - 1});")
    body.append(f"    let j = clamp(i + select(-1, 1, t > f32(i)), 0, {sol.count - 1});")
    body.append(f"    return min({name}_slice(p, i), {name}_slice(p, j));")
    body.append("}\n")
    return "\n".join(body)


def emit_band_fn(spec: SectionSpec, g: str) -> str:
    """``{g}_band(pp, s)``: the exact-generator band distance."""
    sol = spec.solid
    L = _f(spec.inv_len)
    body = [f"fn {g}_band(pp: vec2<f32>, s: f32) -> f32 {{",
            f"    let f = {g}_eval(pp, s);",
            f"    let rate = f.z + {_f(abs(spec.twist))} * length(pp) * f.y;",
            "    let gxy = max(f.y, 1e-6);",
            "    let dg = f.x / gxy;",
            f"    let lean = rate * {L} / gxy;",
            "    var band = -1e9;"]
    if sol.has_lo:
        body.append(f"    band = max(band, {_f(sol.lo)} - dg);")
    if sol.has_hi:
        body.append(f"    band = max(band, dg - {_f(sol.hi)});")
    body.append(f"    return band * {_f(sol.safety)} / sqrt(1.0 + lean * lean);")
    body.append("}\n")
    return "\n".join(body)


_GENS: dict = {}

# EvolvingSection's _BandMixin constants, mirrored for the generated code.
_NEAR_SAFETY = 0.5
_NEAR_CAP = 0.1


# ---------------------------------------------------------------------------
# SplittingSection
# ---------------------------------------------------------------------------

def _ramp(a, b, s):
    t = np.clip((s - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t) / (b - a)


def _progress(a, b, s, symmetric):
    w, dw = _ramp(a, b, s)
    if symmetric:
        d, dd = _ramp(a, b, 1.0 - s)
        w, dw = w * d, dw * d - w * dd
    return w, dw


def _soft_abs(x, e):
    a = np.abs(x)
    soft = 0.5 * (x * x / np.maximum(e, 1e-6) + e)
    return np.where((e > 1e-6) & (a < e), soft, a)


def _stations(s):
    """(the distinct s values, each point's index into them -- or None when
    there is only one). The section reports and bakes evaluate a whole grid
    at one s, so whatever depends on s alone is worked out once."""
    s = np.atleast_1d(np.asarray(s, dtype=np.float64))
    if len(s) and s.min() == s.max():
        return s[:1], None
    return np.unique(s, return_inverse=True)


def _at(a, inv, sel=slice(None)):
    """Per-station values ``a`` for the points: the one row when ``inv`` is None, else gathered."""
    return a[0] if inv is None else a[inv[sel]]


def _nearest(p, cx, cy):
    """Distance from each point to its nearest centre (cx, cy: (N,) shared, or
    (M, N) per point): the square root of the least squared distance -- the
    same number as the least ``norm`` -- one centre at a time, so no (M, N, 2)
    block is built. Points go in cache-sized runs."""
    best = np.full(len(p), np.inf)
    for a in range(0, len(p), _NEAREST_RUN):
        run = slice(a, a + _NEAREST_RUN)
        px, py, b = p[run, 0], p[run, 1], best[run]
        rx, ry = (cx, cy) if cx.ndim == 1 else (cx[run], cy[run])
        for j in range(cx.shape[-1]):
            dx = px - rx[..., j]
            dy = py - ry[..., j]
            np.minimum(b, dx * dx + dy * dy, out=b)
    return np.sqrt(best)


_NEAREST_RUN = 16384


class _Splitting(_Gen):
    def table(self):
        return np.asarray(self.section._lv)

    @property
    def _rows(self):
        return np.asarray(self.section._lv).astype(np.float64)

    def _radius(self, s):
        g, rows = self.section, self._rows
        w = np.zeros_like(s)
        dw = np.zeros_like(s)
        for k in range(g.levels):
            pw, pd = _progress(rows[k, 0], rows[k, 1], s, g.symmetric)
            w = w + pw
            dw = dw + np.abs(pd)
        r = g.r0 * np.exp(-g.shrink * w)
        return r, r * g.shrink * dw

    def np_envelope(self, s):
        g, rows = self.section, self._rows
        s = np.asarray(s, dtype=np.float64)
        e = np.zeros_like(s)
        de = np.zeros_like(s)
        if g.arity == 2:
            ex, ez, dex, dez = (np.zeros_like(s) for _ in range(4))
            for k in range(g.levels):
                pw, pd = _progress(rows[k, 0], rows[k, 1], s, g.symmetric)
                if k % 2 == 0:
                    ex = ex + rows[k, 2] * pw
                    dex = dex + rows[k, 2] * pd
                else:
                    ez = ez + rows[k, 2] * pw
                    dez = dez + rows[k, 2] * pd
            e = np.sqrt(ex * ex + ez * ez)
            with np.errstate(invalid="ignore", divide="ignore"):
                de = np.where(e > 1e-6, (ex * dex + ez * dez) / np.where(e > 1e-6, e, 1.0), 0.0)
        else:
            for k in range(g.levels):
                pw, pd = _progress(rows[k, 0], rows[k, 1], s, g.symmetric)
                e = e + rows[k, 2] * pw
                de = de + rows[k, 2] * pd
        r, dr = self._radius(s)
        k = 1.0 + g.lobe_depth
        return e + r * k + g.gap, de - dr * k

    def np_fold(self, p, s):
        """(u (N, 2), web, |dF/ds| bound, r, lift rate): p in its nearest channel's frame (``SplittingSection._fold``)."""
        g, rows = self.section, self._rows
        # What depends on s alone is worked out per distinct s (usually one).
        su, inv = _stations(s)
        r, drs = (_at(v, inv) for v in self._radius(su))
        u = p.astype(np.float64).copy()
        gs = drs * (1.0 + g.lobe_depth)
        web = np.full(len(u), 1e9)
        wg = np.zeros(len(u))
        for k in range(g.levels):
            pw, pd = (_at(v, inv) for v in _progress(rows[k, 0], rows[k, 1], su, g.symmetric))
            length = rows[k, 2]
            o = length * pw
            dirk = rows[k, 3:5]
            # Projections by hand, not ``u @ nn``: numpy 2's Accelerate matmul
            # raises spurious FP flags (#184).
            if g.pointed:
                for f in range(g.n_folds):
                    nn = rows[k, 5 + 2 * f:7 + 2 * f]
                    d = u[:, 0] * nn[0] + u[:, 1] * nn[1]
                    u = u + (np.abs(d) - d)[:, None] * nn
                half = r * (1.0 - pw / g.web_close)
                lw, ld = _ramp(g.web_close, 1.0, pw)
                ok = (o > 1e-4) & (lw < 1.0)
                if np.any(ok):
                    rb = np.stack([u[:, 0] * dirk[0] + u[:, 1] * dirk[1], u[:, 1] * dirk[0] - u[:, 0] * dirk[1]], axis=1)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        wr = _rhombus_v(rb, o, np.maximum(half, 1e-9))
                    wsg = np.hypot(np.maximum(np.abs(rb[:, 0]) - o, 0.0), rb[:, 1]) + lw * (length + r)
                    wd = np.where(half > 0.0, wr, wsg)
                    web = np.where(ok, np.minimum(web, wd), web)
                gs = gs + (length + r / g.web_close) * np.abs(pd) + drs
                wg = wg + np.abs(ld * pd) * (length + r)
            else:
                e = g.blend * r * pw * (1.0 - pw) * 4.0
                for f in range(g.n_folds):
                    nn = rows[k, 5 + 2 * f:7 + 2 * f]
                    d = u[:, 0] * nn[0] + u[:, 1] * nn[1]
                    u = u + (_soft_abs(d, e) - d)[:, None] * nn
                gs = gs + g.n_folds * 2.0 * g.blend * (r * np.abs(pd) + drs)
            u = u - np.asarray(o)[..., None] * dirk
            gs = gs + length * np.abs(pd)
        n = len(u)
        return u, web, np.broadcast_to(gs, n).copy(), np.broadcast_to(r, n).copy(), np.broadcast_to(wg, n).copy()

    @staticmethod
    def with_lift(d, web, gs, r, wg):
        """``SplittingSection._with_lift``: the lift rate counts where the web is nearest."""
        return gs + np.where(web < d, wg, 0.0)

    def np_eval(self, p, s):
        g = self.section
        u, web, gs, r, wg = self.np_fold(p, s)
        rho = np.linalg.norm(u, axis=1)
        d = rho - r
        if g.motif == 1:
            th = np.arctan2(u[:, 1], u[:, 0])
            amp = r * g.lobe_depth
            d = (rho - r - amp * np.cos(g.lobes * th)) / np.sqrt(
                1.0 + (amp * g.lobes / np.maximum(rho, 0.5 * r)) ** 2)
        return np.minimum(d, web), np.ones_like(d), self.with_lift(d, web, gs, r, wg)

    def wgsl(self, g, at):
        sec = self.section
        W = 5 + 2 * sec.n_folds
        sym = "true" if sec.symmetric else "false"
        L = []
        L.append(f"""fn {g}_ramp(a: f32, b: f32, s: f32) -> vec2<f32> {{
    let t = clamp((s - a) / (b - a), 0.0, 1.0);
    return vec2<f32>(t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t) / (b - a));
}}
fn {g}_prog(k: u32, s: f32) -> vec2<f32> {{
    let a = P[{at}u + k * {W}u];
    let b = P[{at}u + k * {W}u + 1u];
    var w = {g}_ramp(a, b, s);
    if ({sym}) {{
        let dn = {g}_ramp(a, b, 1.0 - s);
        w = vec2<f32>(w.x * dn.x, w.y * dn.x - w.x * dn.y);
    }}
    return w;
}}
fn {g}_radius(s: f32) -> vec2<f32> {{
    var w = 0.0;
    var dw = 0.0;
    for (var k = 0u; k < {sec.levels}u; k = k + 1u) {{
        let p = {g}_prog(k, s);
        w = w + p.x;
        dw = dw + abs(p.y);
    }}
    let r = {_f(sec.r0)} * exp(-{_f(sec.shrink)} * w);
    return vec2<f32>(r, r * {_f(sec.shrink)} * dw);
}}""")
        if sec.arity == 2:
            L.append(f"""fn {g}_env(s: f32) -> vec2<f32> {{
    var ex = 0.0; var ez = 0.0; var dex = 0.0; var dez = 0.0;
    for (var k = 0u; k < {sec.levels}u; k = k + 1u) {{
        let p = {g}_prog(k, s);
        let len = P[{at}u + k * {W}u + 2u];
        if (k % 2u == 0u) {{ ex = ex + len * p.x; dex = dex + len * p.y; }}
        else {{ ez = ez + len * p.x; dez = dez + len * p.y; }}
    }}
    let e = sqrt(ex * ex + ez * ez);
    var de = 0.0;
    if (e > 1e-6) {{ de = (ex * dex + ez * dez) / e; }}
    let rr = {g}_radius(s);
    let kk = {_f(1.0 + sec.lobe_depth)};
    return vec2<f32>(e + rr.x * kk + {_f(sec.gap)}, de - rr.y * kk);
}}""")
        else:
            L.append(f"""fn {g}_env(s: f32) -> vec2<f32> {{
    var e = 0.0; var de = 0.0;
    for (var k = 0u; k < {sec.levels}u; k = k + 1u) {{
        let p = {g}_prog(k, s);
        let len = P[{at}u + k * {W}u + 2u];
        e = e + len * p.x; de = de + len * p.y;
    }}
    let rr = {g}_radius(s);
    let kk = {_f(1.0 + sec.lobe_depth)};
    return vec2<f32>(e + rr.x * kk + {_f(sec.gap)}, de - rr.y * kk);
}}""")
        # the fold
        folds = []
        for f in range(sec.n_folds):
            c = f"{at}u + k * {W}u + {5 + 2 * f}u"
            folds.append(f"        let nn{f} = vec2<f32>(P[{c}], P[{c} + 1u]);")
        fold_decl = "\n".join(folds)
        if sec.pointed:
            fold_body = "\n".join(
                f"        {{ let d = dot(u, nn{f}); u = u + (abs(d) - d) * nn{f}; }}" for f in range(sec.n_folds))
            web = f"""        let half = r * (1.0 - pr.x / {_f(sec.web_close)});
        let lf = {g}_ramp({_f(sec.web_close)}, 1.0, pr.x);
        if (o > 1e-4 && lf.x < 1.0) {{
            let t0 = vec2<f32>(-dirk.y, dirk.x);
            let rb = vec2<f32>(dot(u, dirk), dot(u, t0));
            var wd = 0.0;
            if (half > 0.0) {{
                wd = ir_rhombus(rb, vec2<f32>(o, half));
            }} else {{
                wd = length(vec2<f32>(max(abs(rb.x) - o, 0.0), rb.y)) + lf.x * (len + r);
            }}
            web = min(web, wd);
        }}
        gs = gs + (len + r / {_f(sec.web_close)}) * abs(pr.y) + rr.y;
        wg = wg + abs(lf.y * pr.y) * (len + r);"""
        else:
            fold_body = "\n".join(
                f"        {{ let d = dot(u, nn{f}); u = u + (ir_soft_abs(d, e) - d) * nn{f}; }}" for f in range(sec.n_folds))
            fold_body = f"        let e = {_f(sec.blend)} * r * pr.x * (1.0 - pr.x) * 4.0;\n" + fold_body
            web = f"        gs = gs + {_f(sec.n_folds * 2.0 * sec.blend)} * (r * abs(pr.y) + rr.y);"
        motif = ""
        if sec.motif == 1:
            motif = f"""    let th = atan2(u.y, u.x);
    let amp = r * {_f(sec.lobe_depth)};
    d = (rho - r - amp * cos({_f(sec.lobes)} * th)) / sqrt(1.0 + pow(amp * {_f(sec.lobes)} / max(rho, 0.5 * r), 2.0));
"""
        L.append(f"""struct {g}_Fold {{ u: vec2<f32>, web: f32, gs: f32, r: f32, wg: f32 }}
fn {g}_fold(p: vec2<f32>, s: f32) -> {g}_Fold {{
    let rr = {g}_radius(s);
    let r = rr.x;
    var u = p;
    var gs = rr.y * {_f(1.0 + sec.lobe_depth)};
    var web = 1e9;
    var wg = 0.0;
    for (var k = 0u; k < {sec.levels}u; k = k + 1u) {{
        let pr = {g}_prog(k, s);
        let len = P[{at}u + k * {W}u + 2u];
        let o = len * pr.x;
        let dirk = vec2<f32>(P[{at}u + k * {W}u + 3u], P[{at}u + k * {W}u + 4u]);
{fold_decl}
{fold_body}
{web}
        u = u - dirk * o;
        gs = gs + len * abs(pr.y);
    }}
    return {g}_Fold(u, web, gs, r, wg);
}}
fn {g}_with_lift(d: f32, f: {g}_Fold) -> f32 {{
    return f.gs + select(0.0, f.wg, f.web < d);
}}
fn {g}_eval(p: vec2<f32>, s: f32) -> vec3<f32> {{
    let f = {g}_fold(p, s);
    let u = f.u;
    let r = f.r;
    let rho = length(u);
    var d = rho - r;
{motif}    return vec3<f32>(min(d, f.web), 1.0, {g}_with_lift(d, f));
}}""")
        return "\n".join(L) + "\n"


def _rhombus_v(p, o, half):
    """Rhombus SDF with per-point half-diagonals (o, half)."""
    q = np.abs(p)
    bx, by = o, half
    nd = bx * (bx - 2.0 * q[:, 0]) - by * (by - 2.0 * q[:, 1])
    h = np.clip(nd / (bx * bx + by * by), -1.0, 1.0)
    d = np.hypot(q[:, 0] - 0.5 * bx * (1.0 - h), q[:, 1] - 0.5 * by * (1.0 + h))
    return d * np.sign(q[:, 0] * by + q[:, 1] * bx - bx * by)


class _Disc(_Gen):
    """DiscSplittingSection: tables lvl (K, 3), off (N, K, 2), nodes (N-1, 3), env (257)."""

    def __init__(self, section):
        super().__init__(section)
        g = section
        self._lvl = np.asarray(g._lvl).astype(np.float64)
        self._off = np.asarray(g._off).astype(np.float64)
        self._nodes = np.asarray(g._nodes).astype(np.float64)
        self._env = np.asarray(g._env).astype(np.float64)
        K, N = g.levels, 2 ** g.levels
        self.o_lvl = 0
        self.o_off = self.o_lvl + K * 3
        self.o_nodes = self.o_off + N * K * 2
        self.o_env = self.o_nodes + (N - 1) * 3

    def table(self):
        return np.concatenate([self._lvl.ravel(), self._off.ravel(), self._nodes.ravel(), self._env]).astype(np.float32)

    def np_envelope(self, s):
        n = self.section._env_n - 1
        t = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0) * n
        i = np.minimum(t.astype(np.int64), n - 1)
        a, b = self._env[i], self._env[i + 1]
        return a + (b - a) * (t - i), (b - a) * n

    def np_eval(self, p, s):
        g = self.section
        K = g.levels
        # Everything but the points' own distances depends on s alone: work it
        # out per distinct s (usually one), then read it per point.
        s, inv = _stations(s)
        ws = np.empty((len(s), K))
        dws = np.empty((len(s), K))
        for k in range(K):
            ws[:, k], dws[:, k] = _ramp(self._lvl[k, 0], self._lvl[k, 1], s)
        r = g.r0 * np.exp(-g.shrink * ws.sum(axis=1))
        gs = r * g.shrink * np.abs(dws).sum(axis=1)
        gs = gs + (np.abs(dws) * (self._lvl[:, 2][None, :] + r[:, None] / g.web_close)).sum(axis=1)
        lift = np.empty((len(s), K))
        for k in range(K):
            a, b = self._lvl[k, 0], self._lvl[k, 1]
            sc = a + g.t_close * (b - a)
            lift[:, k], dl = _ramp(sc, b, s)
            gs = gs + np.abs(dl) * (self._lvl[k, 2] + r)
        # Leaf centres per station, summed level by level. (Not a BLAS matmul:
        # numpy 2's Accelerate one raises spurious FP flags, as in #184.)
        c = ws[:, 0, None, None] * self._off[None, :, 0, :]
        for k in range(1, K):
            c = c + ws[:, k, None, None] * self._off[None, :, k, :]
        rp = _at(r, inv)
        d = _nearest(p, _at(c[..., 0], inv), _at(c[..., 1], inv)) - rp
        if g.pointed:
            for k in range(K):
                wk = _at(ws[:, k], inv)
                half = rp * (1.0 - wk / g.web_close)
                ok = (wk > 1e-4) & (_at(lift[:, k], inv) < 1.0)
                if not np.any(ok):
                    continue
                for nd in range((1 << k) - 1, (2 << k) - 1):
                    first = int(self._nodes[nd, 0])
                    cc = np.zeros((len(s), 2))
                    for j in range(k):
                        cc = cc + ws[:, j, None] * self._off[first, j]
                    cc = _at(cc, inv)
                    dl = self._nodes[nd, 1:3]
                    ln = float(np.linalg.norm(dl))
                    u = dl / max(ln, 1e-9)
                    q = p - cc
                    rb = np.stack([q[:, 0] * u[0] + q[:, 1] * u[1], q[:, 1] * u[0] - q[:, 0] * u[1]], axis=1)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        wd = _rhombus_v(rb, ln * wk, np.maximum(half, 1e-9))
                    if not np.all(half > 0.0):
                        seg = (np.hypot(np.maximum(np.abs(rb[:, 0]) - ln * wk, 0.0), rb[:, 1])
                               + _at(lift[:, k], inv) * (ln + rp))
                        wd = np.where(half > 0.0, wd, seg)
                    d = np.where(ok, np.minimum(d, wd), d)
        return d, np.ones_like(d), np.broadcast_to(_at(gs, inv), d.shape).copy()

    def wgsl(self, g, at):
        sec = self.section
        K, N = sec.levels, 2 ** sec.levels
        lvl, off, nodes, env = at + self.o_lvl, at + self.o_off, at + self.o_nodes, at + self.o_env
        nE = sec._env_n - 1
        pointed = ""
        if sec.pointed:
            pointed = f"""    for (var k = 0u; k < {K}u; k = k + 1u) {{
        let wk = ws[k];
        let half = r * (1.0 - wk / {_f(sec.web_close)});
        let a = P[{lvl}u + k * 3u];
        let b = P[{lvl}u + k * 3u + 1u];
        let sc = a + {_f(sec.t_close)} * (b - a);
        let lift = {g}_ramp(sc, b, s).x;
        if (wk > 1e-4 && lift < 1.0) {{
            for (var nd = (1u << k) - 1u; nd < (2u << k) - 1u; nd = nd + 1u) {{
                let first = u32(P[{nodes}u + nd * 3u]);
                var c = vec2<f32>(0.0);
                for (var i = 0u; i < k; i = i + 1u) {{
                    c = c + ws[i] * vec2<f32>(P[{off}u + (first * {K}u + i) * 2u], P[{off}u + (first * {K}u + i) * 2u + 1u]);
                }}
                let dl = vec2<f32>(P[{nodes}u + nd * 3u + 1u], P[{nodes}u + nd * 3u + 2u]);
                let ln = length(dl);
                let u = dl / max(ln, 1e-9);
                let q = p - c;
                let qr = vec2<f32>(dot(q, u), dot(q, vec2<f32>(-u.y, u.x)));
                var wd = length(vec2<f32>(max(abs(qr.x) - ln * wk, 0.0), qr.y)) + lift * (ln + r);
                if (half > 0.0) {{
                    wd = ir_rhombus(qr, vec2<f32>(ln * wk, half));
                }}
                d = min(d, wd);
            }}
        }}
    }}
"""
        return f"""fn {g}_ramp(a: f32, b: f32, s: f32) -> vec2<f32> {{
    let t = clamp((s - a) / (b - a), 0.0, 1.0);
    return vec2<f32>(t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t) / (b - a));
}}
fn {g}_env(s: f32) -> vec2<f32> {{
    let t = clamp(s, 0.0, 1.0) * {_f(nE)};
    let i = min(u32(t), {nE - 1}u);
    let a = P[{env}u + i];
    let b = P[{env}u + i + 1u];
    return vec2<f32>(a + (b - a) * (t - f32(i)), (b - a) * {_f(nE)});
}}
fn {g}_eval(p: vec2<f32>, s: f32) -> vec3<f32> {{
    var ws: array<f32, {K}>;
    var wsum = 0.0;
    var dwsum = 0.0;
    var gs = 0.0;
    for (var k = 0u; k < {K}u; k = k + 1u) {{
        let w = {g}_ramp(P[{lvl}u + k * 3u], P[{lvl}u + k * 3u + 1u], s);
        ws[k] = w.x;
        wsum = wsum + w.x;
        dwsum = dwsum + abs(w.y);
    }}
    let r = {_f(sec.r0)} * exp(-{_f(sec.shrink)} * wsum);
    gs = r * {_f(sec.shrink)} * dwsum;
    for (var k = 0u; k < {K}u; k = k + 1u) {{
        let w = {g}_ramp(P[{lvl}u + k * 3u], P[{lvl}u + k * 3u + 1u], s);
        gs = gs + abs(w.y) * (P[{lvl}u + k * 3u + 2u] + r / {_f(sec.web_close)});
        let sc = P[{lvl}u + k * 3u] + {_f(sec.t_close)} * (P[{lvl}u + k * 3u + 1u] - P[{lvl}u + k * 3u]);
        let lr = {g}_ramp(sc, P[{lvl}u + k * 3u + 1u], s);
        gs = gs + abs(lr.y) * (P[{lvl}u + k * 3u + 2u] + r);
    }}
    var d = 1e9;
    for (var j = 0u; j < {N}u; j = j + 1u) {{
        var c = vec2<f32>(0.0);
        for (var k = 0u; k < {K}u; k = k + 1u) {{
            c = c + ws[k] * vec2<f32>(P[{off}u + (j * {K}u + k) * 2u], P[{off}u + (j * {K}u + k) * 2u + 1u]);
        }}
        d = min(d, length(p - c) - r);
    }}
{pointed}    return vec3<f32>(d, 1.0, gs);
}}
"""


def _round_half_away(x):
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


class _Maze(_Gen):
    """MazeSection: the (2n+1)^2 records (parent x, parent z, grow start, end)."""

    def table(self):
        return np.asarray(self.section._rec).astype(np.float32)

    def np_envelope(self, s):
        s = np.asarray(s, dtype=np.float64)
        return np.full_like(s, self.section.radius), np.zeros_like(s)

    def np_eval(self, p, s):
        g = self.section
        rec = np.asarray(g._rec).astype(np.float64)
        n = g.n
        s = np.asarray(s, dtype=np.float64)
        gg = np.minimum(s, 1.0 - s) if g.symmetric else s
        d = np.minimum(np.linalg.norm(p, axis=1) - (g.hub_r - g.half_w), g.cell)
        i0 = _round_half_away(p[:, 0] / g.cell).astype(np.int64)
        j0 = _round_half_away(p[:, 1] / g.cell).astype(np.int64)
        growing = np.zeros(len(p))
        for k in range(9):
            i, j = i0 + k // 3 - 1, j0 + k % 3 - 1
            inside = (i >= -n) & (i <= n) & (j >= -n) & (j <= n)
            r = rec[np.clip(i + n, 0, 2 * n), np.clip(j + n, 0, 2 * n)]
            with np.errstate(invalid="ignore", divide="ignore"):
                t = np.clip((gg - r[:, 2]) / (r[:, 3] - r[:, 2]), 0.0, 1.0)
            use = inside & (r[:, 2] >= 0.0) & (t > 0.0)
            pa = r[:, :2]
            tip = pa + t[:, None] * (np.stack([i, j], axis=1) * g.cell - pa)
            ab = tip - pa
            h = np.clip(np.einsum("mc,mc->m", p - pa, ab) / np.maximum(np.einsum("mc,mc->m", ab, ab), 1e-12), 0.0, 1.0)
            dd = np.linalg.norm(p - pa - ab * h[:, None], axis=1)
            d = np.where(use, np.minimum(d, dd), d)
            growing = np.where(use & (t < 1.0), 1.0, growing)
        return d - g.half_w, np.ones_like(d), growing * g.tip_speed

    def wgsl(self, g, at):
        sec = self.section
        n = sec.n
        W = 2 * n + 1
        sym = "min(s, 1.0 - s)" if sec.symmetric else "s"
        return f"""fn {g}_env(s: f32) -> vec2<f32> {{ return vec2<f32>({_f(sec.radius)}, 0.0); }}
fn {g}_eval(p: vec2<f32>, s: f32) -> vec3<f32> {{
    let g = {sym};
    var d = min(length(p) - {_f(sec.hub_r - sec.half_w)}, {_f(sec.cell)});
    let i0 = i32(ir_round(p.x / {_f(sec.cell)}));
    let j0 = i32(ir_round(p.y / {_f(sec.cell)}));
    var growing = 0.0;
    for (var k = 0; k < 9; k = k + 1) {{
        let i = i0 + k / 3 - 1;
        let j = j0 + k % 3 - 1;
        if (i >= -{n} && i <= {n} && j >= -{n} && j <= {n}) {{
            let at = {at}u + u32((i + {n}) * {W} + (j + {n})) * 4u;
            let rz = P[at + 2u];
            if (rz >= 0.0) {{
                let t = clamp((g - rz) / (P[at + 3u] - rz), 0.0, 1.0);
                if (t > 0.0) {{
                    let pa = vec2<f32>(P[at], P[at + 1u]);
                    let tip = pa + t * (vec2<f32>(f32(i), f32(j)) * {_f(sec.cell)} - pa);
                    let ab = tip - pa;
                    let h = clamp(dot(p - pa, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
                    d = min(d, length(p - pa - ab * h));
                    if (t < 1.0) {{ growing = 1.0; }}
                }}
            }}
        }}
    }}
    return vec3<f32>(d - {_f(sec.half_w)}, 1.0, growing * {_f(sec.tip_speed)});
}}
"""


def _rrect_v(p, hx, hz, rc):
    q = np.abs(p) - np.array([hx, hz]) + rc
    return np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.maximum(q[..., 0], q[..., 1]), 0.0) - rc


class _Transition(_Gen):
    """TransitionSection: its disc's tables, then ca (N, 2), cb (N, 2), delta (257)."""

    def __init__(self, section):
        super().__init__(section)
        self.disc = _Disc(section.disc)
        N = section.leaf_count
        self.o_ca = self.disc.table().size
        self.o_cb = self.o_ca + 2 * N
        self.o_delta = self.o_cb + 2 * N

    def table(self):
        t = self.section
        return np.concatenate([self.disc.table().ravel(), np.asarray(t._ca).ravel(), np.asarray(t._cb).ravel(),
                               np.asarray(t._delta)]).astype(np.float32)

    def np_envelope(self, s):
        s = np.asarray(s, dtype=np.float64)
        return np.full_like(s, self.section.max_radius), np.zeros_like(s)

    def np_eval(self, p, s):
        t = self.section
        s = np.asarray(s, dtype=np.float64)
        early = s <= t.morph_start
        # The disc field is only used before the morph starts: evaluate it there alone.
        d0, z0 = np.zeros(len(s)), np.zeros(len(s))
        if early.any():
            d0[early], _, z0[early] = self.disc.np_eval(p[early], s[early])
        su, inv = _stations(s)
        w, dw = _ramp(t.morph_start, t.morph_end, su)
        ca = np.asarray(t._ca).astype(np.float64)
        cb = np.asarray(t._cb).astype(np.float64)
        c = ca[None] + w[:, None, None] * (cb - ca)[None]
        # The leaf field only after the morph starts, likewise.
        late = ~early
        d1 = np.zeros(len(s))
        if late.any():
            d1[late] = _nearest(p[late], _at(c[..., 0], inv, late), _at(c[..., 1], inv, late)) - t.r
        dw = np.broadcast_to(_at(dw, inv), s.shape)
        return (np.where(early, d0, d1), np.ones_like(d0), np.where(early, z0, t.max_move * dw))

    def np_envelope_dist(self, p, s):
        t = self.section
        s = np.asarray(s, dtype=np.float64)
        r = np.linalg.norm(p, axis=1)
        e0, de0 = self.disc.np_envelope(s)
        if t.full_start:
            e0, de0 = np.full_like(s, t.R_disc), np.zeros_like(s)
        early = (r - e0, de0)
        w, dw = _ramp(t.morph_start, t.morph_end, s)
        delta = np.asarray(t._delta).astype(np.float64)
        n = t._n_tab - 1
        tt = np.clip(s, 0.0, 1.0) * n
        i = np.minimum(tt.astype(np.int64), n - 1)
        a, b = delta[i], delta[i + 1]
        dc = r - t.R_disc
        dr = _rrect_v(p, t.hx, t.hz, t.corner)
        late = ((1.0 - w) * dc + w * dr - (a + (b - a) * (tt - i)), np.abs(dr - dc) * dw + np.abs(b - a) * n)
        m = s <= t.morph_start
        return np.where(m, early[0], late[0]), np.where(m, early[1], late[1])

    def wgsl(self, g, at):
        t = self.section
        N = t.leaf_count
        gd = g + "d"
        ca, cb, dl = at + self.o_ca, at + self.o_cb, at + self.o_delta
        nT = t._n_tab - 1
        return self.disc.wgsl(gd, at) + f"""fn {g}_ramp(a: f32, b: f32, s: f32) -> vec2<f32> {{
    let t = clamp((s - a) / (b - a), 0.0, 1.0);
    return vec2<f32>(t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t) / (b - a));
}}
fn {g}_env(s: f32) -> vec2<f32> {{ return vec2<f32>({_f(t.max_radius)}, 0.0); }}
fn {g}_envd(p: vec2<f32>, s: f32) -> vec2<f32> {{
    if (s <= {_f(t.morph_start)}) {{
        var e = {gd}_env(s);
        if ({'true' if t.full_start else 'false'}) {{ e = vec2<f32>({_f(t.R_disc)}, 0.0); }}
        return vec2<f32>(length(p) - e.x, e.y);
    }}
    let m = {g}_ramp({_f(t.morph_start)}, {_f(t.morph_end)}, s);
    let tt = clamp(s, 0.0, 1.0) * {_f(nT)};
    let i = min(u32(tt), {nT - 1}u);
    let a = P[{dl}u + i];
    let b = P[{dl}u + i + 1u];
    let dc = length(p) - {_f(t.R_disc)};
    let q = abs(p) - vec2<f32>({_f(t.hx)}, {_f(t.hz)}) + {_f(t.corner)};
    let dr = length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - {_f(t.corner)};
    return vec2<f32>((1.0 - m.x) * dc + m.x * dr - (a + (b - a) * (tt - f32(i))),
                     abs(dr - dc) * m.y + abs(b - a) * {_f(nT)});
}}
fn {g}_eval(p: vec2<f32>, s: f32) -> vec3<f32> {{
    if (s <= {_f(t.morph_start)}) {{ return {gd}_eval(p, s); }}
    let m = {g}_ramp({_f(t.morph_start)}, {_f(t.morph_end)}, s);
    var d = 1e9;
    for (var j = 0u; j < {N}u; j = j + 1u) {{
        let a = vec2<f32>(P[{ca}u + 2u * j], P[{ca}u + 2u * j + 1u]);
        let b = vec2<f32>(P[{cb}u + 2u * j], P[{cb}u + 2u * j + 1u]);
        d = min(d, length(p - (a + m.x * (b - a))) - {_f(t.r)});
    }}
    return vec3<f32>(d, 1.0, {_f(t.max_move)} * m.y);
}}
"""


class _Chain(_Gen):
    """ChainSection: its SplittingSection's table, then the MazeSection's."""

    def __init__(self, section):
        super().__init__(section)
        self.split = _Splitting(section.split)
        self.maze = _Maze(section.maze)
        self.o_maze = self.split.table().size

    def table(self):
        return np.concatenate([self.split.table().ravel(), self.maze.table().ravel()]).astype(np.float32)

    def np_envelope(self, s):
        c = self.section
        s = np.asarray(s, dtype=np.float64)
        e, de = self.split.np_envelope(np.minimum(s, c.maze_start))
        return e, np.where(s < c.maze_start, de, 0.0)

    def np_eval(self, p, s):
        c = self.section
        s = np.asarray(s, dtype=np.float64)
        u, web, gs, r, wg = self.split.np_fold(p, np.minimum(s, c.maze_start))
        dc = np.linalg.norm(u, axis=1) - r
        d0 = np.minimum(dc, web)
        gs = self.split.with_lift(dc, web, gs, r, wg)
        sm = (s - c.maze_start) / (1.0 - c.maze_start)
        d1, g1, z1 = self.maze.np_eval(u, sm)
        early = s <= c.maze_start
        return np.where(early, d0, d1), np.ones_like(d0), np.where(early, gs, z1 / (1.0 - c.maze_start))

    def wgsl(self, g, at):
        c = self.section
        gs, gm = g + "s", g + "m"
        ms = _f(c.maze_start)
        return (self.split.wgsl(gs, at) + self.maze.wgsl(gm, at + self.o_maze) + f"""fn {g}_env(s: f32) -> vec2<f32> {{
    let e = {gs}_env(min(s, {ms}));
    return vec2<f32>(e.x, select(0.0, e.y, s < {ms}));
}}
fn {g}_eval(p: vec2<f32>, s: f32) -> vec3<f32> {{
    let fo = {gs}_fold(p, min(s, {ms}));
    if (s <= {ms}) {{
        let dc = length(fo.u) - fo.r;
        return vec3<f32>(min(dc, fo.web), 1.0, {gs}_with_lift(dc, fo));
    }}
    let m = {gm}_eval(fo.u, (s - {ms}) / (1.0 - {ms}));
    return vec3<f32>(m.x, m.y, m.z / (1.0 - {ms}));
}}
""")


class _Fingering(_Gen):
    """FingeringSection: the vortex tree, then the baked level-distance and
    face-speed tables its (inexact) band reads."""

    def __init__(self, section):
        super().__init__(section)
        g = section
        self.o_win = 4 * g.n
        self.o_dist = self.o_win + 2 * g.n
        self.o_spd = self.o_dist + len(g.bake_levels) * g._bake_n * g._bake_n * g._bake_ns
        self._dist = None

    def table(self):
        g = self.section
        return np.concatenate([np.asarray(g._vort).ravel(), np.asarray(g._win).ravel(),
                               np.asarray(g._dist).ravel(), np.asarray(g._spd).ravel()]).astype(np.float32)

    def np_envelope(self, s):
        s = np.asarray(s, dtype=np.float64)
        return np.full_like(s, self.section.radius), np.zeros_like(s)

    def np_eval(self, p, s):
        g = self.section
        vort = np.asarray(g._vort).astype(np.float64)
        win = np.asarray(g._win).astype(np.float64)
        m = len(p)
        s = np.broadcast_to(np.asarray(s, dtype=np.float64), (m,))
        # Point, Jacobian and s-derivative as columns (no (m, 2, 2) einsums).
        ux, uy = p[:, 0].astype(np.float64), p[:, 1].astype(np.float64)
        j00, j01, j10, j11 = np.ones(m), np.zeros(m), np.zeros(m), np.ones(m)
        usx, usy = np.zeros(m), np.zeros(m)
        su, inv = _stations(s)
        for i in range(g.n):
            if inv is None:
                # One s (a bake or report station): a vortex outside its
                # window moves nothing, so skip it before touching the points.
                w, dw = _ramp(win[i, 0], win[i, 1], su)
                if g.symmetric:
                    dn, ddn = _ramp(win[i, 0], win[i, 1], 1.0 - su)
                    w, dw = w * dn, dw * dn - w * ddn
                if not ((w[0] > 0.0) or (dw[0] != 0.0)):
                    continue
            v = vort[i]
            dx, dy = ux - v[0], uy - v[1]
            r2 = dx * dx + dy * dy
            rho2 = v[2] * v[2]
            idx = np.flatnonzero(r2 < rho2)          # the vortex moves only its own disc
            if not len(idx):
                continue
            si = s[idx]
            w, dw = _ramp(win[i, 0], win[i, 1], si)
            if g.symmetric:
                dn, ddn = _ramp(win[i, 0], win[i, 1], 1.0 - si)
                w, dw = w * dn, dw * dn - w * ddn
            keep = (w > 0.0) | (dw != 0.0)
            idx, w, dw = idx[keep], w[keep], dw[keep]
            if not len(idx):
                continue
            dx, dy = dx[idx], dy[idx]
            x = r2[idx] / rho2
            gg = (1.0 - x) ** 2
            g_r = -4.0 * (1.0 - x) / rho2
            alpha = v[3] * w * gg
            ca, sa = np.cos(alpha), np.sin(alpha)
            qx, qy = ca * dx - sa * dy, sa * dx + ca * dy
            gr = v[3] * w * g_r
            gax, gay = gr * dx, gr * dy
            m00, m01 = ca - qy * gax, -sa - qy * gay
            m10, m11 = sa + qx * gax, ca + qx * gay
            a00, a01, a10, a11 = j00[idx], j01[idx], j10[idx], j11[idx]
            j00[idx], j01[idx] = m00 * a00 + m01 * a10, m00 * a01 + m01 * a11
            j10[idx], j11[idx] = m10 * a00 + m11 * a10, m10 * a01 + m11 * a11
            e = v[3] * dw * gg
            bx, by = usx[idx], usy[idx]
            usx[idx], usy[idx] = (m00 * bx + m01 * by) - qy * e, (m10 * bx + m11 * by) + qx * e
            ux[idx], uy[idx] = v[0] + qx, v[1] + qy
        nv = np.array(g.normal, dtype=np.float64)
        gx, gy = j00 * nv[0] + j10 * nv[1], j01 * nv[0] + j11 * nv[1]
        return (ux * nv[0] + uy * nv[1], np.sqrt(gx * gx + gy * gy),
                np.abs(usx * nv[0] + usy * nv[1]))

    def np_level_distance(self, p, s, li, dg):
        g = self.section
        dist = np.asarray(g._dist)
        spd = np.asarray(g._spd)
        n, ns, nc = g._bake_n, g._bake_ns, g._bake_nc
        R, h = g._bake_r, g._bake_h
        inside = (np.abs(p[:, 0]) < R) & (np.abs(p[:, 1]) < R)
        gx = np.clip((p + R) / h - 0.5, 0.0, n - 1.001)
        t = np.minimum(np.clip(s, 0.0, 1.0) * (ns - 1), ns - 1.001)
        i, j, k = gx[:, 0].astype(np.int64), gx[:, 1].astype(np.int64), t.astype(np.int64)
        fx, fy, fs = gx[:, 0] - i, gx[:, 1] - j, t - k
        v = np.zeros(len(p))
        for corner in range(8):
            a, b, c = corner & 1, (corner >> 1) & 1, (corner >> 2) & 1
            w = (fx if a else 1.0 - fx) * (fy if b else 1.0 - fy) * (fs if c else 1.0 - fs)
            v += w * dist[li, i + a, j + b, k + c]
        ci = np.clip(((p[:, 0] + R) / g.bake_cell).astype(np.int64), 0, nc - 1)
        cj = np.clip(((p[:, 1] + R) / g.bake_cell).astype(np.int64), 0, nc - 1)
        ck = np.floor(np.clip(s, 0.0, 1.0) * (ns - 1) + 0.5).astype(np.int64)
        speed = spd[ci, cj, ck].astype(np.float64)
        err = h * 1.71 + 0.5 * speed * g.bake_ds
        lo_in, hi_in = v - err, v + err
        c = g.bake_levels[li]
        d = dg - c
        near = np.minimum(np.abs(d), np.maximum(np.linalg.norm(p, axis=1) - 0.92 * g.radius - abs(c), 0.0))
        lo_out = np.where(d > 0.0, near, d)
        hi_out = np.where(d > 0.0, d, np.sign(d) * near)
        return (np.where(inside, lo_in, lo_out), np.where(inside, hi_in, hi_out),
                np.where(inside, speed, 0.0))

    def np_band_distance(self, spec, p, s):
        from ..evolving_section import _BandMixin
        sol = spec.solid
        inv_len = spec.inv_len
        f, gxy_raw, dfds = self.np_eval(p, s)
        rate = dfds + abs(spec.twist) * np.linalg.norm(p, axis=1) * gxy_raw
        gxy = np.maximum(gxy_raw, 1e-6)
        dg = f / gxy
        band = np.full(len(p), -1e9)
        if sol.has_lo:
            band = np.maximum(band, sol.lo - dg)
        if sol.has_hi:
            band = np.maximum(band, dg - sol.hi)
        lo_b = np.full(len(p), -1e9)
        hi_b = np.full(len(p), -1e9)
        speed = np.zeros(len(p))
        if sol.has_lo:
            a, b, c = self.np_level_distance(p, s, sol.lo_i, dg)
            lo_b, hi_b, speed = np.maximum(lo_b, -b), np.maximum(hi_b, -a), np.maximum(speed, c)
        if sol.has_hi:
            a, b, c = self.np_level_distance(p, s, sol.hi_i, dg)
            lo_b, hi_b, speed = np.maximum(lo_b, a), np.maximum(hi_b, b), np.maximum(speed, c)
        g = self.section
        cap = min(g.bake_cell, g.bake_ds / max(inv_len, 1e-9))
        lean = (np.maximum(speed, rate / gxy) + abs(spec.twist) * (np.linalg.norm(p, axis=1) + cap)) * inv_len
        k = 1.0 / np.sqrt(1.0 + lean * lean)
        near = np.minimum(np.maximum(band * _BandMixin._NEAR_SAFETY, np.maximum(lo_b, -_BandMixin._NEAR_CAP)),
                          np.minimum(hi_b, _BandMixin._NEAR_CAP)) * k
        return np.where(lo_b > 0.0, np.minimum(lo_b, cap) * k,
                        np.where(hi_b < 0.0, -np.minimum(-hi_b, cap) * k, near))

    def wgsl(self, g, at):
        sec = self.section
        sym = "true" if sec.symmetric else "false"
        vort, win = at, at + self.o_win
        nx, nz = sec.normal
        return f"""fn {g}_ramp(a: f32, b: f32, s: f32) -> vec2<f32> {{
    let t = clamp((s - a) / (b - a), 0.0, 1.0);
    return vec2<f32>(t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t) / (b - a));
}}
fn {g}_env(s: f32) -> vec2<f32> {{ return vec2<f32>({_f(sec.radius)}, 0.0); }}
fn {g}_eval(p: vec2<f32>, s: f32) -> vec3<f32> {{
    var u = p;
    var j0 = vec2<f32>(1.0, 0.0);   // columns of J
    var j1 = vec2<f32>(0.0, 1.0);
    var us = vec2<f32>(0.0);
    for (var i = 0u; i < {sec.n}u; i = i + 1u) {{
        let vc = vec2<f32>(P[{vort}u + 4u * i], P[{vort}u + 4u * i + 1u]);
        let vz = P[{vort}u + 4u * i + 2u];
        let vw = P[{vort}u + 4u * i + 3u];
        let d = u - vc;
        let r2 = dot(d, d);
        let rho2 = vz * vz;
        if (r2 < rho2) {{
            let wa = P[{win}u + 2u * i];
            let wb = P[{win}u + 2u * i + 1u];
            var w = {g}_ramp(wa, wb, s);
            if ({sym}) {{
                let dn = {g}_ramp(wa, wb, 1.0 - s);
                w = vec2<f32>(w.x * dn.x, w.y * dn.x - w.x * dn.y);
            }}
            if (w.x > 0.0 || w.y != 0.0) {{
                let x = r2 / rho2;
                let gg = (1.0 - x) * (1.0 - x);
                let g_r = -4.0 * (1.0 - x) / rho2;
                let alpha = vw * w.x * gg;
                let ca = cos(alpha);
                let sa = sin(alpha);
                let q = vec2<f32>(ca * d.x - sa * d.y, sa * d.x + ca * d.y);
                let dq = vec2<f32>(-q.y, q.x);
                let ga = vw * w.x * g_r * d;
                // M = [[ca + dq.x ga.x, -sa + dq.x ga.y], [sa + dq.y ga.x, ca + dq.y ga.y]]
                let m00 = ca + dq.x * ga.x;
                let m01 = -sa + dq.x * ga.y;
                let m10 = sa + dq.y * ga.x;
                let m11 = ca + dq.y * ga.y;
                let n0 = vec2<f32>(m00 * j0.x + m01 * j0.y, m10 * j0.x + m11 * j0.y);
                let n1 = vec2<f32>(m00 * j1.x + m01 * j1.y, m10 * j1.x + m11 * j1.y);
                j0 = n0;
                j1 = n1;
                us = vec2<f32>(m00 * us.x + m01 * us.y, m10 * us.x + m11 * us.y) + dq * (vw * w.y * gg);
                u = vc + q;
            }}
        }}
    }}
    let nrm = vec2<f32>({_f(nx)}, {_f(nz)});
    // J^T n: component a is the a-th column of J dotted with n
    let grad = vec2<f32>(dot(j0, nrm), dot(j1, nrm));
    return vec3<f32>(dot(u, nrm), length(grad), abs(dot(us, nrm)));
}}
"""

    def wgsl_band(self, spec, g, at):
        sol, sec = spec.solid, self.section
        L = _f(spec.inv_len)
        ns, n, nc = sec._bake_ns, sec._bake_n, sec._bake_nc
        dist, spd = at + self.o_dist, at + self.o_spd
        R, h = _f(sec._bake_r), _f(sec._bake_h)
        out = [f"""fn {g}_ld(p: vec2<f32>, s: f32, li: u32, c: f32, dg: f32) -> vec3<f32> {{
    if (abs(p.x) < {R} && abs(p.y) < {R}) {{
        let gx = clamp((p + {R}) / {h} - 0.5, vec2<f32>(0.0), vec2<f32>({_f(n - 1.001)}));
        let t = min(clamp(s, 0.0, 1.0) * {_f(ns - 1)}, {_f(ns - 1.001)});
        let i = u32(gx.x);
        let j = u32(gx.y);
        let k = u32(t);
        let fx = gx.x - f32(i);
        let fy = gx.y - f32(j);
        let fs = t - f32(k);
        var v = 0.0;
        for (var corner = 0u; corner < 8u; corner = corner + 1u) {{
            let a = corner & 1u;
            let b = (corner >> 1u) & 1u;
            let cc = (corner >> 2u) & 1u;
            var wx = 1.0 - fx; if (a == 1u) {{ wx = fx; }}
            var wy = 1.0 - fy; if (b == 1u) {{ wy = fy; }}
            var wz = 1.0 - fs; if (cc == 1u) {{ wz = fs; }}
            v = v + wx * wy * wz * P[{dist}u + ((li * {n}u + i + a) * {n}u + j + b) * {ns}u + k + cc];
        }}
        let ci = min(u32((p.x + {R}) / {_f(sec.bake_cell)}), {nc - 1}u);
        let cj = min(u32((p.y + {R}) / {_f(sec.bake_cell)}), {nc - 1}u);
        let ck = u32(floor(clamp(s, 0.0, 1.0) * {_f(ns - 1)} + 0.5));
        let speed = P[{spd}u + (ci * {nc}u + cj) * {ns}u + ck];
        let err = {_f(sec._bake_h * 1.71)} + 0.5 * speed * {_f(sec.bake_ds)};
        return vec3<f32>(v - err, v + err, speed);
    }}
    let d = dg - c;
    let near = min(abs(d), max(length(p) - {_f(0.92 * sec.radius)} - abs(c), 0.0));
    if (d > 0.0) {{ return vec3<f32>(near, d, 0.0); }}
    return vec3<f32>(d, sign(d) * near, 0.0);
}}
fn {g}_band(pp: vec2<f32>, s: f32) -> f32 {{
    let f = {g}_eval(pp, s);
    let rate = f.z + {_f(abs(spec.twist))} * length(pp) * f.y;
    let gxy = max(f.y, 1e-6);
    let dg = f.x / gxy;
    var band = -1e9;
    var lo_b = -1e9;
    var hi_b = -1e9;
    var speed = 0.0;"""]
        if sol.has_lo:
            out.append(f"""    band = max(band, {_f(sol.lo)} - dg);
    {{ let r = {g}_ld(pp, s, {sol.lo_i}u, {_f(sec.bake_levels[sol.lo_i])}, dg);
      lo_b = max(lo_b, -r.y); hi_b = max(hi_b, -r.x); speed = max(speed, r.z); }}""")
        if sol.has_hi:
            out.append(f"""    band = max(band, dg - {_f(sol.hi)});
    {{ let r = {g}_ld(pp, s, {sol.hi_i}u, {_f(sec.bake_levels[sol.hi_i])}, dg);
      lo_b = max(lo_b, r.x); hi_b = max(hi_b, r.y); speed = max(speed, r.z); }}""")
        inv = spec.inv_len
        cap = min(sec.bake_cell, sec.bake_ds / max(inv, 1e-9))
        out.append(f"""    let cap = {_f(cap)};
    let lean = (max(speed, rate / gxy) + {_f(abs(spec.twist))} * (length(pp) + cap)) * {L};
    let k = 1.0 / sqrt(1.0 + lean * lean);
    if (lo_b > 0.0) {{ return min(lo_b, cap) * k; }}
    if (hi_b < 0.0) {{ return -min(-hi_b, cap) * k; }}
    return min(max(band * {_f(_NEAR_SAFETY)}, max(lo_b, -{_f(_NEAR_CAP)})), min(hi_b, {_f(_NEAR_CAP)})) * k;
}}
""")
        return "\n".join(out)


def _register():
    from ..evolving_section import (ChainSection, DiscSplittingSection, FingeringSection, MazeSection,
                                  SplittingSection, TransitionSection)
    _GENS[SplittingSection] = _Splitting
    _GENS[DiscSplittingSection] = _Disc
    _GENS[MazeSection] = _Maze
    _GENS[TransitionSection] = _Transition
    _GENS[ChainSection] = _Chain
    _GENS[FingeringSection] = _Fingering


_register()
