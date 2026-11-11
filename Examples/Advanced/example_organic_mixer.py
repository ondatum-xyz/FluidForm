"""FluidForm organic micromixer: two branching trees sized for two fluids of different viscosity and volume.

Fluid A (water-like, 1.2 mPa s) and fluid B (a thicker reagent, 4.0 mPa s) are wanted in the ratio 1 : 3. Each is
split by a tree of round tubes (a `PlanarFractal`: three smooth forks into 8 leaves). Both inlets are on the left, side
by side; each trunk then eases onto its own layer, A below and B above. Near the end every leaf flattens from a round
tube into a rectangular slot as wide as its fluid's share of the flow, and the 16 slots meet the flat mixing channel
edge to edge as alternating stripes. The channel narrows after the stripes form, which thins them and mixes the two in a
few millimetres, then opens into the outlet port. At one shared pressure the volumes delivered are set by the trees'
resistances, so the radii are not Murray's: B's tree is much wider, A's is fine, and the optimiser
(CaseStudies/micromixer/organic) found the radii that deliver exactly 1 : 3.

    * Sample (orange) - the lower tree, 8 fine leaves.
    * Reagent (blue)  - the upper tree, 8 leaves, wider tubes (it is thicker and three times the volume).
    * Mixed (violet)  - the flat channel and the outlet.

Every dimension is in mm and to scale except the layer gap, which is stretched (the layers are 0.5 mm apart here;
the flow channel itself is 0.1 mm deep).

Run:
    python Examples/Advanced/example_organic_mixer.py              # interactive
    python Examples/Advanced/example_organic_mixer.py --render out.png [--quick]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import taichi as ti

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.setrecursionlimit(20000)

from fluidform.fractal_manifold import PlanarFractal, _smin          # noqa: E402
from fluidform.geometry_object import GeometryObject, Material       # noqa: E402
from fluidform.scene_renderer import Camera, Scene                   # noqa: E402

DESIGN = ROOT / "CaseStudies" / "micromixer" / "organic" / "organic_design.json"
LAYER = 0.5       # distance of each tree's plane from the mixing plane, mm (stretched)
OUT_R = 0.30      # outlet / inlet port tube radius, mm
LD = 1.0          # run over which each leaf eases down (or up) into the mixing plane, mm
NSEG = 14         # segments in that curve
TR = 0.4          # run over which each leaf tube turns into a rectangular slot matching the channel, mm
LO = 1.2          # run over which the narrow channel end opens out into the outlet port, mm
ZS = 0.9          # A and B enter side by side, each this far off the axis, mm
WALL = 0.01       # wall left between neighbouring A and B slots at the channel face, mm


def load_design():
    d = json.loads(DESIGN.read_text())
    return d


def make_tree(diam, span, leaf_len, stem, angle, blend=1.0):
    """A PlanarFractal with the optimiser's diameters instead of Murray's: diam = [stem, level 0 .. leaf]."""
    K = len(diam) - 1
    # the optimiser's leaf length is the whole leaf; the last LD of it is the curve into the channel (about 10% longer)
    leaf_len = max(leaf_len - 1.1 * LD - TR, 0.05)
    tree = PlanarFractal(levels=K, width=span, leaf_radius=0.01, branch_angle_deg=angle, leaf_length=leaf_len,
                         stem_length=stem, blend=blend)
    tree.trunk_radius = diam[0] / 2.0
    tree.radii = [diam[1 + k] / 2.0 for k in range(K)]
    tree.leaf_radius = diam[-1] / 2.0
    rows = np.array([[tree.dx[k], tree.dv[k], tree.radii[k]] for k in range(K)], np.float32)
    tree._lv.from_numpy(rows)
    return tree


@ti.func
def _capsule(p, a, b, r):
    ba = b - a
    h = ti.math.clamp((p - a).dot(ba) / ba.dot(ba), 0.0, 1.0)
    return (p - a - ba * h).norm() - r


_A, _B, _M = range(3)


@ti.data_oriented
class MixerPart(GeometryObject):
    """The sample tree (_A), the reagent tree (_B) or the mixed channel (_M), in the chip frame: x along the flow,
    y up, the mixing plane at y = 0, the sample's layer at y = -LAYER and the reagent's at y = +LAYER."""

    direct_sdf = True

    def __init__(self, part, design, tree=None, **kwargs):
        super().__init__(**kwargs)
        g = design
        self.part, self.tree = part, tree
        lam, span = g["lam_mm"], g["lam_mm"] * 2 ** g["K"]
        self.xj = 0.0                                   # the leaves reach the channel here
        self.x_root = -(tree.fork_length + tree.leaf_length + LD + TR) if tree is not None else 0.0
        self.stem_len = g["stem_mm"][0]
        # slots tile the channel edge from wall to wall: A's slot opens each pitch at the -z wall, B's closes it at +z
        fa = g["f"]
        self.shift = {_A: -(1.0 - fa) * lam / 2.0, _B: fa * lam / 2.0}.get(part, 0.0)
        self.y_plane = {_A: -LAYER, _B: +LAYER}.get(part, 0.0)
        self.side = {_A: -1.0, _B: 1.0}.get(part, 0.0)
        # each fluid's slot takes its share of the pitch: A the fraction f, B the rest (centres stay half a pitch apart)
        share = g["f"] if part == _A else 1.0 - g["f"]
        self.slot_hw = 0.5 * share * lam - 0.5 * WALL
        self.W, self.Wn = g["W_mix_mm"], g["W_narrow_mm"]
        self.Lt, self.L = g["L_taper_mm"], g["L_taper_mm"] + g["L_straight_mm"]
        self.slope = (self.Wn - self.W) / (2.0 * self.Lt)
        self.depth = g["depth_mm"]
        self.k_blend = 0.18
        leaves = (tree.leaf_positions() + self.shift) if tree is not None else np.zeros(0)
        self.leaf_z = [float(v) for v in leaves]
        self.leaf_r = float(tree.leaf_radius) if tree is not None else 0.0
        self.leaf_x = -LD - TR                               # where the straight leaves end and the curve starts
        self.lam = lam
        self.n_leaf = 2 ** g["K"]
        ymax = LAYER + 0.6
        zmax = max(0.5 * span, ZS + OUT_R) + 0.6
        if part == _M:
            self.bounds_min = (-0.2, -0.6, -0.5 * self.W - 0.3)
            self.bounds_max = (self.L + LO + 1.4, 0.6, 0.5 * self.W + 0.3)
        else:
            self.bounds_min = (self.x_root - self.stem_len - 1.0, -ymax, -zmax)
            self.bounds_max = (self.xj + 0.6, ymax, zmax)

    def aabb_hint(self):
        return self.bounds_min, self.bounds_max

    @ti.func
    def _channel(self, p: ti.math.vec3) -> ti.f32:
        """The flat mixing channel: a rounded slab, narrowing from W to Wn after the leaves, then the outlet tube."""
        x = p.x - self.xj
        hw = self.W / 2.0
        s = 0.0
        if x > 0.0:
            if x < self.Lt:
                hw = self.W / 2.0 + self.slope * x
                s = self.slope
            else:
                hw = self.Wn / 2.0
        d_side = (ti.abs(p.z) - hw) / ti.sqrt(1.0 + s * s)
        d_y = ti.abs(p.y) - self.depth / 2.0
        d_x = ti.max(-x, x - self.L)
        q = ti.Vector([ti.max(d_x, 0.0), ti.max(d_side, 0.0), ti.max(d_y, 0.0)])
        slab = q.norm() + ti.min(ti.max(d_x, ti.max(d_side, d_y)), 0.0)
        # the narrow channel end opens smoothly into the round outlet port (same rounded-rectangle morph as the leaves)
        xr = x - self.L
        u = ti.math.clamp(xr / LO, 0.0, 1.0)
        u = u * u * (3.0 - 2.0 * u)
        ohw = self.Wn / 2.0 + (OUT_R - self.Wn / 2.0) * u
        ohh = self.depth / 2.0 + (OUT_R - self.depth / 2.0) * u
        ocr = ti.min(0.012 + (OUT_R - 0.012) * u, ti.min(ohw, ohh))
        oz = ti.abs(p.z) - (ohw - ocr)
        oy = ti.abs(p.y) - (ohh - ocr)
        dm = ti.Vector([ti.max(oz, 0.0), ti.max(oy, 0.0)]).norm() + ti.min(ti.max(oz, oy), 0.0) - ocr
        dm = ti.max(dm, ti.max(-xr, xr - (LO + 1.0)))
        return ti.min(slab, dm)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        d = 0.0
        if ti.static(self.part == _M):
            d = self._channel(p)
        else:
            # PlanarFractal frame: a along the flow from the root, b across (z), c through the layer (y)
            # The inlet ports sit side by side in the mixing plane; along the stem the trunk eases onto its own layer
            # (sample below, reagent above) and onto the tree's axis, where the forks start.
            f = ti.math.clamp((p.x - (self.x_root - self.stem_len + 0.5)) / (self.stem_len - 0.7), 0.0, 1.0)
            f = f * f * (3.0 - 2.0 * f)
            zc0 = self.shift * f + self.side * ZS * (1.0 - f)
            q = ti.Vector([p.x - self.x_root, p.z - zc0, p.y - self.y_plane * f])
            d = 0.9 * self.tree.channel(q)           # 0.9: the bend makes the field slightly non-Euclidean
            # each leaf eases (smoothstep) from its layer into the mixing plane and enters the channel flat; the
            # leaves are evenly spaced, so one curve is repeated across z
            i = ti.math.clamp(ti.round((p.z - self.shift) / self.lam + 0.5 * (self.n_leaf - 1)), 0.0,
                              float(self.n_leaf - 1))
            zc = self.shift + (i - 0.5 * (self.n_leaf - 1)) * self.lam
            dc = 1e9
            for j in ti.static(range(NSEG)):
                t0 = j / NSEG
                t1 = (j + 1) / NSEG
                s0 = t0 * t0 * (3.0 - 2.0 * t0)
                s1 = t1 * t1 * (3.0 - 2.0 * t1)
                a = ti.Vector([self.leaf_x + LD * t0, self.y_plane * (1.0 - s0), zc])
                b = ti.Vector([self.leaf_x + LD * t1, self.y_plane * (1.0 - s1), zc])
                dc = ti.min(dc, _capsule(p, a, b, self.leaf_r))
            # the last stretch: round tube -> rounded rectangle, ending flush on the channel's inlet face
            u = ti.math.clamp((p.x + TR) / TR, 0.0, 1.0)
            u = u * u * (3.0 - 2.0 * u)
            hw = self.leaf_r + (self.slot_hw - self.leaf_r) * u
            hh = self.leaf_r + (0.5 * self.depth - self.leaf_r) * u
            cr = ti.min(self.leaf_r + (0.012 - self.leaf_r) * u, ti.min(hw, hh))
            qz = ti.abs(p.z - zc) - (hw - cr)
            qy = ti.abs(p.y) - (hh - cr)
            dm = ti.Vector([ti.max(qz, 0.0), ti.max(qy, 0.0)]).norm() + ti.min(ti.max(qz, qy), 0.0) - cr
            dm = ti.max(dm, ti.max(-TR - p.x, p.x - self.xj))
            dc = ti.min(dc, dm)
            d = _smin(d, dc, self.k_blend * self.leaf_r)
            # a flared port at the stem's start
            port0 = ti.Vector([self.x_root - self.stem_len, 0.0, self.side * ZS])
            port1 = ti.Vector([self.x_root - self.stem_len - 1.0, 0.0, self.side * ZS])
            d = _smin(d, _capsule(p, port0, port1, ti.max(self.tree.trunk_radius, OUT_R)), 0.3)
        return d


def lamella_texture():
    pass


def build_objects(design=None):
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
    return [sample, reagent, mixed], g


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
