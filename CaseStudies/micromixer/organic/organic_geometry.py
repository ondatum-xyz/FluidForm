"""The case study's research-scale geometry (100 um deep, the optimiser's radii; moved here from
Examples/Advanced/example_organic_mixer.py, which is now the printable chip). FluidForm organic micromixer: two branching trees sized for two fluids of different viscosity and volume.

Fluid A (water-like, 1.2 mPa s) and fluid B (a thicker reagent, 4.0 mPa s) are wanted in the ratio 1 : 3. Each is
split by a tree of round tubes (A: a planar fractal, three smooth forks into 8 leaves; B: nine leaves, see below). Both inlets are on the left, side
by side; each trunk then eases onto its own layer, A below and B above. Near the end every leaf flattens from a round
tube into a rectangular slot as wide as its fluid's share of the flow, and the 16 slots meet the flat mixing channel
edge to edge as alternating stripes. B's whole slots sit between A's and half a B slot closes each wall, so the
stripe pattern is mirror-symmetric at the walls and mixes as evenly as an infinite one (wall_tree.py sizes that tree:
nine leaves, the end two at half flow). The channel narrows after the stripes form, which thins them and mixes the two in a
few millimetres, then opens into the outlet port. At one shared pressure the volumes delivered are set by the trees'
resistances, so the radii are not Murray's: B's tree is much wider, A's is fine, and the optimiser
(CaseStudies/micromixer/organic) found the radii that deliver exactly 1 : 3.

    * Sample (orange) - the lower tree, 8 fine leaves.
    * Reagent (blue)  - the upper tree, 9 leaves (the end two at half flow), wider tubes (it is thicker and three times the volume).
    * Mixed (violet)  - the flat channel and the outlet.

Every dimension is in mm and to scale except the layer gap, which is stretched (the layers are 0.5 mm apart here;
the flow channel itself is 0.1 mm deep).

Each part is a `CustomSDF`: its formula is written once in WGSL (the renderer) and once in NumPy (everything else),
with the design's numbers baked into the text as constants.

Run:
    python CaseStudies/micromixer/organic/organic_geometry.py              # interactive
    python CaseStudies/micromixer/organic/organic_geometry.py --render out.png [--quick]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from fluidform.custom_sdf import CustomSDF                           # noqa: E402
from fluidform.geometry_object import Material                       # noqa: E402
from fluidform.scene_renderer import Camera, Scene                   # noqa: E402

DESIGN = ROOT / "CaseStudies" / "micromixer" / "organic" / "organic_design.json"
LAYER = 0.4       # distance of each tree's plane from the mixing plane, mm (stretched)
OUT_R = 0.30      # outlet / inlet port tube radius, mm
LD = 0.7          # run over which each leaf eases down (or up) into the mixing plane, mm
NSEG = 14         # segments in that curve
TR = 0.7          # run over which each leaf tube turns into a rectangular slot matching the channel, mm
LO = 1.2          # run over which the narrow channel end opens out into the outlet port, mm
ZS = 0.9          # A and B enter side by side, each this far off the axis, mm
BLEND = 1.3       # fillet at every fork, as a multiple of the branch radius it leaves
WALL = 0.01       # wall left between neighbouring A and B slots at the channel face, mm


def load_design():
    d = json.loads(DESIGN.read_text())
    return d


class PlanarTree:
    """A flat fractal tree (the shape of `fluidform.fractal_manifold.PlanarFractal`) with the optimiser's
    diameters instead of Murray's: a stem, then `levels` forks in one plane into 2**levels parallel leaves.
    Frame: a along the flow from the root, b across, c through the plane."""

    def __init__(self, diam, width, leaf_length, stem_length, branch_angle_deg, blend=BLEND):
        self.levels = K = len(diam) - 1
        self.width, self.leaf_length, self.stem_length, self.blend = float(width), float(leaf_length), \
            float(stem_length), float(blend)
        cot = 1.0 / math.tan(math.radians(branch_angle_deg))
        self.dv = [width / 2.0 ** (k + 2) for k in range(K)]
        self.dx = [d * cot for d in self.dv]
        self.trunk_radius = diam[0] / 2.0
        self.radii = [diam[1 + k] / 2.0 for k in range(K)]
        self.leaf_radius = diam[-1] / 2.0

    @property
    def fork_length(self):
        """How far the forks take the tree along a (root to the leaves' start)."""
        return float(sum(self.dx))

    def leaf_positions(self):
        """Leaf centres across b, sorted."""
        v = np.zeros(1)
        for k in range(self.levels):
            v = np.concatenate([v + self.dv[k], v - self.dv[k]])
        return np.sort(v)


def make_tree(diam, span, leaf_len, stem, angle, blend=BLEND):
    """The tree for diam = [stem, level 0 .. leaf] diameters."""
    # the optimiser's leaf length is the whole leaf; the last LD of it is the curve into the channel (about 10% longer)
    leaf_len = max(leaf_len - 1.1 * LD - TR, 0.05)
    return PlanarTree(diam, span, leaf_len, stem, angle, blend)


# ═══════════════════════════════════════════════════════════════════════════
#  The formula: NumPy here, WGSL text below (the same steps, line for line)
# ═══════════════════════════════════════════════════════════════════════════

def _norm(*c):
    return np.sqrt(sum(v * v for v in c))


def _smin(a, b, k):
    """Cubic smooth min (a fillet over ~k); never more than min(a, b)."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * h * k / 6.0


def _ss(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _capsule(x, y, z, a, b, r):
    """Capsule from a to b (3-tuples, each entry a scalar or an array) of radius r."""
    bx, by, bz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    px, py, pz = x - a[0], y - a[1], z - a[2]
    h = np.clip((px * bx + py * by + pz * bz) / (bx * bx + by * by + bz * bz), 0.0, 1.0)
    return _norm(px - bx * h, py - by * h, pz - bz * h) - r


def _rrect(u, v, hw, hh, cr):
    """Rounded rectangle in the (u, v) section: half-sizes hw, hh, corner radius cr."""
    qu = np.abs(u) - (hw - cr)
    qv = np.abs(v) - (hh - cr)
    return _norm(np.maximum(qu, 0.0), np.maximum(qv, 0.0)) + np.minimum(np.maximum(qu, qv), 0.0) - cr


_A, _B, _M = range(3)


def _f(v):
    """A WGSL f32 literal."""
    return f"({float(v)!r})"


_WGSL_COMMON = """
fn PFX_smin(a: f32, c: f32, kk: f32) -> f32 {
    let h = max(kk - abs(a - c), 0.0) / kk;
    return min(a, c) - h * h * h * kk / 6.0;
}
fn PFX_ss(t: f32) -> f32 {
    let u = clamp(t, 0.0, 1.0);
    return u * u * (3.0 - 2.0 * u);
}
fn PFX_cap(p: vec3<f32>, a: vec3<f32>, c: vec3<f32>, r: f32) -> f32 {
    let ca = c - a;
    let h = clamp(dot(p - a, ca) / dot(ca, ca), 0.0, 1.0);
    return length(p - a - ca * h) - r;
}
fn PFX_rrect(u: f32, v: f32, hw: f32, hh: f32, cr: f32) -> f32 {
    let qu = abs(u) - (hw - cr);
    let qv = abs(v) - (hh - cr);
    return length(vec2<f32>(max(qu, 0.0), max(qv, 0.0))) + min(max(qu, qv), 0.0) - cr;
}
"""


class MixerPart(CustomSDF):
    """The sample tree (_A), the reagent tree (_B) or the mixed channel (_M), in the chip frame: x along the flow,
    y up, the mixing plane at y = 0, the sample's layer at y = -LAYER and the reagent's at y = +LAYER."""

    LIPSCHITZ = 1.0

    def __init__(self, part, design, tree=None, **kwargs):
        super().__init__(**kwargs)
        g = design
        self.part, self.tree = part, tree
        lam, span = g["lam_mm"], g["lam_mm"] * 2 ** g["K"]
        self.xj = 0.0                                   # the leaves reach the channel here
        bt = g["b_tree"] if part == _B else None
        self.bt = bt
        fork = bt["fork_mm"] if bt else (tree.fork_length if tree is not None else 0.0)
        leaf_len = tree.leaf_length if tree is not None else 0.0
        self.x_root = -(fork + leaf_len + LD + TR) if tree is not None else 0.0
        self.stem_len = g["stem_mm"][0]
        self.segs, self.seg_k = [], []
        if bt:
            # the root's branches start back inside the stem, so the centre leaf has no blunt nose of its own
            self.segs = [(a0 - (0.35 if abs(a0) < 1e-9 else 0.0), z0, a1 + (leaf_len if abs(a1 - fork) < 1e-9 else 0.0), z1, r)
                         for a0, z0, a1, z1, r in bt["segs"]]
            # fillet at each fork, as wide as the branch it leaves: each segment blends into the one it grows from
            r_in = {(round(a1, 6), round(z1, 6)): r for a0, z0, a1, z1, r in bt["segs"]}
            self.seg_k = [BLEND * r_in.get((round(a0, 6), round(z0, 6)), bt["stem_r_mm"]) for a0, z0, a1, z1, r in bt["segs"]]
        self.stem_r = float(bt["stem_r_mm"]) if bt else 0.0
        self.trunk_r = float(bt["stem_r_mm"]) if bt else (float(tree.trunk_radius) if tree is not None else 0.0)
        self.y_plane = {_A: -LAYER, _B: +LAYER}.get(part, 0.0)
        self.side = {_A: -1.0, _B: 1.0}.get(part, 0.0)
        self.W, self.Wn = g["W_mix_mm"], g["W_narrow_mm"]
        self.Lt, self.L = g["L_taper_mm"], g["L_taper_mm"] + g["L_straight_mm"]
        self.slope = (self.Wn - self.W) / (2.0 * self.Lt)
        self.depth = g["depth_mm"]
        self.k_blend = 0.18
        # each leaf: where it meets the channel, its tube radius and its slot's half-width (a slot is its fluid's
        # share of the flow wide: A the fraction f of the pitch, B's whole slots the rest, B's end slots half that)
        if bt:
            self.leaf_z = list(bt["leaf_z_mm"])
            self.leaf_r = list(bt["leaf_r_mm"])
            self.leaf_hw = [0.5 * w - 0.5 * WALL for w in bt["slot_w_mm"]]
        elif tree is not None:
            n = 2 ** g["K"]
            self.leaf_z = [float(v) for v in tree.leaf_positions()]
            self.leaf_r = [float(tree.leaf_radius)] * n
            self.leaf_hw = [0.5 * g["f"] * lam - 0.5 * WALL] * n
        else:
            self.leaf_z, self.leaf_r, self.leaf_hw = [], [], []
        self.leaf_x = -LD - TR                               # where the straight leaves end and the curve starts
        ymax = LAYER + 0.6
        zmax = max(0.5 * span, ZS + OUT_R) + 0.6
        if part == _M:
            self.bounds_min = (-0.2, -0.6, -0.5 * self.W - 0.3)
            self.bounds_max = (self.L + LO + 1.4, 0.6, 0.5 * self.W + 0.3)
        else:
            # the inlet port's rounded end reaches its radius past the port
            port_r = max(self.trunk_r, OUT_R)
            self.bounds_min = (self.x_root - self.stem_len - 1.0 - port_r - 0.1, -ymax, -zmax)
            self.bounds_max = (self.xj + 0.6, ymax, zmax)
        self.HELPERS = _WGSL_COMMON + self.wgsl_fn("")
        self.WGSL = "return PFX_part(p);"

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    # ── NumPy ──────────────────────────────────────────────────────────────

    def _channel(self, x, y, z):
        """The flat mixing channel: a rounded slab, narrowing from W to Wn after the leaves, then the outlet tube."""
        x = x - self.xj
        inside = (x > 0.0) & (x < self.Lt)
        hw = np.where(x > 0.0, np.where(inside, self.W / 2.0 + self.slope * x, self.Wn / 2.0), self.W / 2.0)
        s = np.where(inside, self.slope, 0.0)
        d_side = (np.abs(z) - hw) / np.sqrt(1.0 + s * s)
        d_y = np.abs(y) - self.depth / 2.0
        d_x = np.maximum(-x, x - self.L)
        slab = _norm(np.maximum(d_x, 0.0), np.maximum(d_side, 0.0), np.maximum(d_y, 0.0)) + \
            np.minimum(np.maximum(d_x, np.maximum(d_side, d_y)), 0.0)
        # the narrow channel end opens smoothly into the round outlet port (same rounded-rectangle morph as the leaves)
        xr = x - self.L
        u = _ss(xr / LO)
        ohw = self.Wn / 2.0 + (OUT_R - self.Wn / 2.0) * u
        ohh = self.depth / 2.0 + (OUT_R - self.depth / 2.0) * u
        ocr = np.minimum(0.012 + (OUT_R - 0.012) * u, np.minimum(ohw, ohh))
        dm = np.maximum(_rrect(z, y, ohw, ohh, ocr), np.maximum(-xr, xr - (LO + 1.0)))
        return np.minimum(slab, dm)

    def _ftree(self, a, b, c):
        """The sample tree, folded across each fork's mirror plane (PlanarFractal.channel)."""
        t = self.tree
        b = np.abs(b)
        d = np.full_like(a, 1e9)
        if t.stem_length > 0.0:
            d = _capsule(a, b, c, (-t.stem_length, 0.0, 0.0), (0.0, 0.0, 0.0), t.trunk_radius)
        for dx, dv, r in zip(t.dx, t.dv, t.radii):
            d = _smin(d, _capsule(a, b, c, (0.0, 0.0, 0.0), (dx, dv, 0.0), r), t.blend * r)
            a, b = a - dx, np.abs(b - dv)           # into the kept child's frame, folded across its own axis
        dl = _norm(a - np.clip(a, 0.0, t.leaf_length), b, c) - t.leaf_radius
        return _smin(d, dl, t.blend * t.leaf_radius)

    def _btree(self, a, b, c):
        """The reagent tree: a stem, then a three-way split into nine leaves (the end two at half flow), as capsules
        smoothly unioned."""
        d = _capsule(a, b, c, (-self.stem_len, 0.0, 0.0), (0.0, 0.0, 0.0), self.stem_r)
        for (a0, z0, a1, z1, r), k in zip(self.segs, self.seg_k):
            d = _smin(d, _capsule(a, b, c, (a0, z0, 0.0), (a1, z1, 0.0), r), k)
        return d

    def _tree_part(self, x, y, z):
        # The inlet ports sit side by side in the mixing plane; along the stem the trunk eases onto its own layer
        # (sample below, reagent above) and onto the tree's axis, where the forks start.
        f = _ss((x - (self.x_root - self.stem_len + 0.5)) / (self.stem_len - 0.7))
        zc0 = self.side * ZS * (1.0 - f)
        a, b, c = x - self.x_root, z - zc0, y - self.y_plane * f
        d = 0.9 * (self._btree(a, b, c) if self.bt else self._ftree(a, b, c))   # 0.9: the bend is not Euclidean
        # each leaf eases (smoothstep) from its layer into the mixing plane and enters the channel flat; the
        # curve is shared, so find the nearest leaf and use its position, radius and slot
        j = np.argmin(np.abs(z[:, None] - np.array(self.leaf_z)[None, :]), axis=1)
        zc, lr, lhw = (np.array(v)[j] for v in (self.leaf_z, self.leaf_r, self.leaf_hw))
        dc = np.full_like(x, 1e9)
        for i in range(NSEG):
            t0, t1 = i / NSEG, (i + 1) / NSEG
            s0, s1 = _ss(t0), _ss(t1)
            dc = np.minimum(dc, _capsule(x, y, z, (self.leaf_x + LD * t0, self.y_plane * (1.0 - s0), zc),
                                         (self.leaf_x + LD * t1, self.y_plane * (1.0 - s1), zc), lr))
        # the last stretch: round tube -> rounded rectangle, ending flush on the channel's inlet face
        u = _ss((x + TR) / TR)
        hw = lr + (lhw - lr) * u
        hh = lr + (0.5 * self.depth - lr) * u
        cr = np.minimum(lr + (0.012 - lr) * u, np.minimum(hw, hh))
        dm = np.maximum(_rrect(z - zc, y, hw, hh, cr), np.maximum(-TR - x, x - self.xj))
        d = _smin(d, np.minimum(dc, dm), self.k_blend * lr)
        # a flared port at the stem's start
        x0 = self.x_root - self.stem_len
        port = _capsule(x, y, z, (x0, 0.0, self.side * ZS), (x0 - 1.0, 0.0, self.side * ZS), max(self.trunk_r, OUT_R))
        return _smin(d, port, 0.3)

    def sdf_xyz(self, x, y, z):
        return self._channel(x, y, z) if self.part == _M else self._tree_part(x, y, z)

    def sdf_numpy(self, p, k):
        return self.sdf_xyz(p[:, 0], p[:, 1], p[:, 2])

    # ── WGSL ───────────────────────────────────────────────────────────────

    def wgsl_fn(self, tag):
        """WGSL for `fn PFX_part<tag>(p: vec3<f32>) -> f32`, the same formula with the numbers baked in."""
        F = _f
        if self.part == _M:
            body = f"""
    let x = p.x - {F(self.xj)};
    var hw = {F(self.W / 2.0)};
    var s = 0.0;
    if (x > 0.0) {{
        if (x < {F(self.Lt)}) {{
            hw = {F(self.W / 2.0)} + {F(self.slope)} * x;
            s = {F(self.slope)};
        }} else {{
            hw = {F(self.Wn / 2.0)};
        }}
    }}
    let d_side = (abs(p.z) - hw) / sqrt(1.0 + s * s);
    let d_y = abs(p.y) - {F(self.depth / 2.0)};
    let d_x = max(-x, x - {F(self.L)});
    let slab = length(vec3<f32>(max(d_x, 0.0), max(d_side, 0.0), max(d_y, 0.0))) + min(max(d_x, max(d_side, d_y)), 0.0);
    let xr = x - {F(self.L)};
    let u = PFX_ss(xr / {F(LO)});
    let ohw = {F(self.Wn / 2.0)} + {F(OUT_R - self.Wn / 2.0)} * u;
    let ohh = {F(self.depth / 2.0)} + {F(OUT_R - self.depth / 2.0)} * u;
    let ocr = min({F(0.012)} + {F(OUT_R - 0.012)} * u, min(ohw, ohh));
    let dm = max(PFX_rrect(p.z, p.y, ohw, ohh, ocr), max(-xr, xr - {F(LO + 1.0)}));
    return min(slab, dm);"""
            return f"fn PFX_part{tag}(p: vec3<f32>) -> f32 {{{body}\n}}\n"

        # the tree, in its frame q = (a, b, c)
        if self.bt:
            tree = [f"    var d = PFX_cap(q, vec3<f32>({F(-self.stem_len)}, 0.0, 0.0), vec3<f32>(0.0), {F(self.stem_r)});"]
            for (a0, z0, a1, z1, r), k in zip(self.segs, self.seg_k):
                tree.append(f"    d = PFX_smin(d, PFX_cap(q, vec3<f32>({F(a0)}, {F(z0)}, 0.0), "
                            f"vec3<f32>({F(a1)}, {F(z1)}, 0.0), {F(r)}), {F(k)});")
        else:
            t = self.tree
            tree = ["    var r = vec3<f32>(q.x, abs(q.y), q.z);", "    var d = 1e9;"]
            if t.stem_length > 0.0:
                tree.append(f"    d = PFX_cap(r, vec3<f32>({F(-t.stem_length)}, 0.0, 0.0), vec3<f32>(0.0), "
                            f"{F(t.trunk_radius)});")
            for dx, dv, rad in zip(t.dx, t.dv, t.radii):
                tree.append(f"    d = PFX_smin(d, PFX_cap(r, vec3<f32>(0.0), vec3<f32>({F(dx)}, {F(dv)}, 0.0), "
                            f"{F(rad)}), {F(t.blend * rad)});")
                tree.append(f"    r = vec3<f32>(r.x - {F(dx)}, abs(r.y - {F(dv)}), r.z);")
            tree.append(f"    let dl = length(vec3<f32>(r.x - clamp(r.x, 0.0, {F(t.leaf_length)}), r.y, r.z)) - "
                        f"{F(t.leaf_radius)};")
            tree.append(f"    d = PFX_smin(d, dl, {F(t.blend * t.leaf_radius)});")
        tree.append("    return d;")
        fn_tree = f"fn PFX_tree{tag}(q: vec3<f32>) -> f32 {{\n" + "\n".join(tree) + "\n}\n"

        # nearest leaf: strictly closer wins, so ties go to the first, as in NumPy's argmin
        pick = [f"    var zc = {F(self.leaf_z[0])};", f"    var lr = {F(self.leaf_r[0])};",
                f"    var lhw = {F(self.leaf_hw[0])};", f"    var best = abs(p.z - {F(self.leaf_z[0])});"]
        for zj, rj, hj in list(zip(self.leaf_z, self.leaf_r, self.leaf_hw))[1:]:
            pick.append(f"    if (abs(p.z - {F(zj)}) < best) {{ best = abs(p.z - {F(zj)}); zc = {F(zj)}; "
                        f"lr = {F(rj)}; lhw = {F(hj)}; }}")
        x0 = self.x_root - self.stem_len
        yp = self.y_plane
        body = f"""
    let f = PFX_ss((p.x - {F(x0 + 0.5)}) / {F(self.stem_len - 0.7)});
    let zc0 = {F(self.side * ZS)} * (1.0 - f);
    var d = 0.9 * PFX_tree{tag}(vec3<f32>(p.x - {F(self.x_root)}, p.z - zc0, p.y - {F(yp)} * f));
{chr(10).join(pick)}
    var dc = 1e9;
    for (var i = 0; i < {NSEG}; i = i + 1) {{
        let t0 = f32(i) / {F(NSEG)};
        let t1 = f32(i + 1) / {F(NSEG)};
        let s0 = PFX_ss(t0);
        let s1 = PFX_ss(t1);
        dc = min(dc, PFX_cap(p, vec3<f32>({F(self.leaf_x)} + {F(LD)} * t0, {F(yp)} * (1.0 - s0), zc),
                             vec3<f32>({F(self.leaf_x)} + {F(LD)} * t1, {F(yp)} * (1.0 - s1), zc), lr));
    }}
    let u = PFX_ss((p.x + {F(TR)}) / {F(TR)});
    let hw = lr + (lhw - lr) * u;
    let hh = lr + ({F(0.5 * self.depth)} - lr) * u;
    let cr = min(lr + ({F(0.012)} - lr) * u, min(hw, hh));
    let dm = max(PFX_rrect(p.z - zc, p.y, hw, hh, cr), max({F(-TR)} - p.x, p.x - {F(self.xj)}));
    d = PFX_smin(d, min(dc, dm), {F(self.k_blend)} * lr);
    let port = PFX_cap(p, vec3<f32>({F(x0)}, 0.0, {F(self.side * ZS)}), vec3<f32>({F(x0 - 1.0)}, 0.0, {F(self.side * ZS)}),
                       {F(max(self.trunk_r, OUT_R))});
    return PFX_smin(d, port, 0.3);"""
        return fn_tree + f"fn PFX_part{tag}(p: vec3<f32>) -> f32 {{{body}\n}}\n"


class ChipBody(CustomSDF):
    """The clear chip the channels are cut into: a rounded block with the three fluid parts subtracted (and a hair
    more, so the glass and the fluid don't share a surface). The ports and the outlet tube run out through its ends."""

    LIPSCHITZ = 1.0

    def __init__(self, parts, g, **kwargs):
        super().__init__(**kwargs)
        self.pa, self.pb, self.pm = parts
        L = g["L_taper_mm"] + g["L_straight_mm"]
        x0 = min(self.pa.x_root, self.pb.x_root) - self.pa.stem_len - 0.25
        x1 = L + LO + 0.55
        self.c = np.array([0.5 * (x0 + x1), 0.0, 0.0])
        self.h = np.array([0.5 * (x1 - x0), LAYER + 0.42, 0.5 * g["W_mix_mm"] + 0.55])
        self.r = 0.12
        self.gap = 0.004
        self.bounds_min = tuple(float(v) for v in (self.c - self.h - 0.05))
        self.bounds_max = tuple(float(v) for v in (self.c + self.h + 0.05))
        F = _f
        c, hr = self.c, self.h - self.r
        self.HELPERS = _WGSL_COMMON + self.pa.wgsl_fn("A") + self.pb.wgsl_fn("B") + self.pm.wgsl_fn("M")
        self.WGSL = f"""
    let q = abs(p - vec3<f32>({F(c[0])}, {F(c[1])}, {F(c[2])})) - vec3<f32>({F(hr[0])}, {F(hr[1])}, {F(hr[2])});
    let box = length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - {F(self.r)};
    let fluid = min(PFX_partA(p), min(PFX_partB(p), PFX_partM(p)));
    return max(box, -(fluid - {F(self.gap)}));"""

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    def sdf_numpy(self, p, k):
        q = np.abs(p - self.c) - (self.h - self.r)
        box = np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0) - self.r
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        fluid = np.minimum(self.pa.sdf_xyz(x, y, z), np.minimum(self.pb.sdf_xyz(x, y, z), self.pm.sdf_xyz(x, y, z)))
        return np.maximum(box, -(fluid - self.gap))


def build_objects(design=None, body=False):
    g = design or load_design()
    span = g["lam_mm"] * 2 ** g["K"]
    angle = g["angle_deg"]
    ta = make_tree(g["a_diam_mm"], span, g["leaf_len_mm"], g["stem_mm"][0], angle)
    tb = make_tree(g["b_diam_mm"], span, g["leaf_len_mm"], g["stem_mm"][1], angle)
    sample = MixerPart(_A, g, ta, name="Sample")
    reagent = MixerPart(_B, g, tb, name="Reagent")
    mixed = MixerPart(_M, g, None, name="Mixed")

    def mat(color, emis=0.05, alpha=1.0, rough=0.1):
        m = Material(color=ti.Vector(list(color)), alpha=alpha, metallic=0.0, roughness=rough, ior=1.4)
        m.emissivity = emis
        m.radiance = [0.35 * float(c) for c in color]
        return m

    sample.material = mat((0.92, 0.38, 0.08))
    reagent.material = mat((0.08, 0.28, 0.92))
    mixed.material = mat((0.55, 0.32, 0.85), emis=0.03, alpha=0.6, rough=0.04)
    objs = [sample, reagent, mixed]
    if body:
        chip = ChipBody(objs, g, name="Chip")
        # clear printed resin: a glass with a pale tint and a faint milky glow at every surface, so the block reads
        # as a slightly cloudy solid rather than vanishing
        chip.material = Material(color=ti.Vector([0.9, 0.92, 0.94]), alpha=0.1, metallic=0.0, roughness=0.0, ior=1.5)
        chip.material.emissivity = 0.01
        chip.material.radiance = [0.55, 0.58, 0.62]
        objs.append(chip)
    return objs, g


def build_scene(*, res=(1280, 720), headless=False, show_controls=False):
    objs, g = build_objects()
    L = g["L_taper_mm"] + g["L_straight_mm"]
    x_lo = -(3.0 + 0.9 + g["lam_mm"] * 8 * 0.5)
    cx = 0.5 * (x_lo + L)
    cam = Camera(pos=(cx - 2.0, 7.5, 9.0), target=(cx, 0.0, 0.0))
    return Scene(name="Organic Micromixer", res=res, camera=cam, objects=objs, show_controls=show_controls,
                 rt_enabled=False, headless=headless)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--render")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.render:
        sys.path.insert(0, str(ROOT / "CaseStudies" / "micromixer" / "organic"))
        import render_organic
        render_organic.main(a.render, quick=a.quick)
    else:
        build_scene(show_controls=True).start()
