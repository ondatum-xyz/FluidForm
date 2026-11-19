"""Interactive FluidForm fractal micromixer: a mock diagnostic cartridge.

Two fluids (a sample and a reagent) are mixed by *lamination*. Each is fed
through its own fractal distributor, an inlet that splits in two, and in two
again, five times over, into a bank of 32 tubes. The two banks face each other across a thin
chamber, their tubes staggered so every sample jet has reagent jets for
neighbours. The streams meet side by side, spread through the chamber and
leave through one outlet.

    * Sample (red)    — enters the top port, branches down through its
                        fractal tree into 32 jets.
    * Reagent (blue)  — enters the bottom port, branches up through a second
                        tree into 32 jets between the sample's.
    * Mixed (violet)  — the lamination chamber and the outlet channel.
    * Cartridge       — one clear printed body round everything, with luer-
                        style collars on the three ports. The front half (+Z)
                        is cut away so the trees show.

Why a fractal distributor
-------------------------
The trees are `fluidform.fractal_manifold` (see that module for the maths).
Every path from a port to a jet has the same length and radii, so each of the
32 jets carries the same flow with no manifold to balance, and the sample and
reagent arrive in the same proportion across the whole chamber: the ratio at
the outlet is the ratio at the ports. Branch radii follow Murray's law, so
the tree's pressure drop is the lowest of any that holds its channel volume.
It's an *illustrative* model, not a validated device: the numbers printed at
startup (`mixing_estimate`) are first-order and say plainly how far from a
working micromixer the enlarged geometry is.

Printing
--------
Stands as it is, upright. The branches descend at 45° (the self-supporting
limit); the chamber is a flat 1.6 mm slot and bridges its short span; the
outlet is a horizontal bore, whose crown is the one place a printer has to
bridge a round hole (a 3 mm one).

Run:
    python Examples/Advanced/example_fractal_mixer.py

Against the first version (4 levels, a 3 mm slot, a 14 mm outlet) the cartridge
is about a quarter smaller in each direction and has twice the jets at about
two thirds the pitch: the lamination half-width falls from 3.1 to 1.5 mm, so
diffusive mixing is ~4x faster and the chamber's residence time a third.
"""

import math
from dataclasses import dataclass

import numpy as np
import taichi as ti

from fluidform.custom_sdf import CustomSDF
from fluidform.fractal_manifold import FractalManifold, FractalTreeSpec
from fluidform.geometry_object import GeometryObject, Material
from fluidform.scene_renderer import BuildVolume, Camera, Scene

# ── Materials ────────────────────────────────────────────────────────────────
SAMPLE_GLASS = dict(color=(0.88, 0.10, 0.18), ior=1.33)
REAGENT_GLASS = dict(color=(0.08, 0.30, 0.92), ior=1.33)
MIXED_GLASS = dict(color=(0.55, 0.15, 0.85), ior=1.33)
BODY_GLASS = dict(color=(0.80, 0.86, 0.90), ior=1.45, alpha=0.18)


def _glass(color, ior, alpha=0.3) -> Material:
    return Material(color=ti.Vector(list(color)), alpha=alpha, metallic=0.0, roughness=0.0, ior=ior)


# ── Design ───────────────────────────────────────────────────────────────────

@dataclass
class MixerDesign:
    """Every dimension (mm) in the chip frame: the chamber's mid-plane is
    y = 0, the sample comes in from +Y, the reagent from -Y, the mixed
    stream leaves along +X."""
    tree: FractalTreeSpec     # each reagent's distributor (not mirrored)
    gap: float                # chamber height
    overlap: float            # how far the jets reach into the chamber
    offset: tuple             # (x, z) of the reagent tree; the sample's is the negative
    top_y: float              # port end faces: +top_y (sample), -top_y (reagent)
    hx: float                 # chamber half-length along X (the jets' span)
    hz: float                 # chamber half-width along Z
    out_len: float            # the outlet channel's length beyond the chamber
    out_r: float              # outlet bore radius
    out_x: float              # outlet end face
    wall: float               # body wall round the chamber and trees
    collar_r: float           # luer collar radius
    collar_len: float         # how far the collars stand proud
    body_hx: float            # body half-extents
    body_hy: float
    body_hz: float
    body_x0: float            # body's -X face (it is not centred: the outlet is +X)
    body_x1: float
    corner_r: float


def design(levels: int = 5, inlet_diameter: float = 5.0, width: float = 24.0, gap: float = 1.6,
           wall: float = 3.0, out_diameter: float = 3.0, out_len: float = 8.0,
           branch_angle_deg: float = 45.0, collar_r: float = 4.2, collar_len: float = 5.0) -> MixerDesign:
    tree = FractalTreeSpec(levels=levels, inlet_diameter=inlet_diameter, width=width,
                           branch_angle_deg=branch_angle_deg, tube_length=8.0, inlet_length=7.0,
                           blend=0.5, mirror=False)
    if tree.tube_pitch[0] <= 0 or tree.tube_pitch[1] <= 0:
        raise ValueError("the staggered banks need at least two levels (a grid, not a row)")
    px, pz = tree.tube_pitch
    # Each bank is the other's, shifted half a pitch each way; centred about
    # the chamber by offsetting each by a quarter.
    ox, oz = 0.25 * px, 0.25 * pz
    hx_t, hz_t = tree.half_extent
    r_t = tree.tube_radius
    hx = hx_t + ox + r_t + 1.5
    hz = hz_t + oz + r_t + 1.5
    overlap = 0.3
    top_y = 0.5 * gap - overlap + tree.end_y
    out_r = 0.5 * out_diameter
    out_x = hx + out_len
    return MixerDesign(tree=tree, gap=gap, overlap=overlap, offset=(ox, oz), top_y=top_y,
                       hx=hx, hz=hz, out_len=out_len, out_r=out_r, out_x=out_x, wall=wall,
                       collar_r=collar_r, collar_len=collar_len,
                       body_hx=hx + wall, body_hy=top_y, body_hz=hz + wall,
                       body_x0=-(hx + wall), body_x1=out_x, corner_r=wall)


# ── First-order mixing estimate ──────────────────────────────────────────────
# Water-like fluids at 20 °C; D is a small molecule's diffusivity in water.
WATER_20C = dict(mu=1.002e-3, rho=998.0)
D_SMALL_MOLECULE = 1.0e-9     # m²/s


def mixing_estimate(geo: MixerDesign, flow_ml_min: float = 1.0, diffusivity: float = D_SMALL_MOLECULE,
                    fluid=WATER_20C) -> dict:
    """First-order numbers at `flow_ml_min` of each fluid (not a CFD result).

    Mixing is by diffusion across the lamination width ``w`` (half the
    distance between a sample jet and the reagent jet beside it): ``t_mix ~
    w² / (2 D)``. The chamber's residence time is its volume over the total
    flow. ``w_for_1s`` is the lamination width that would mix in a second,
    and ``scale`` how much smaller than this model that is.
    """
    tree = geo.tree
    Q = flow_ml_min * 1e-6 / 60.0                       # m³/s of each fluid
    n = tree.tube_count
    r = tree.tube_radius * 1e-3
    v = Q / n / (math.pi * r * r)
    re_tube = fluid["rho"] * v * 2.0 * r / fluid["mu"]
    px, pz = tree.tube_pitch
    w = 0.5 * math.hypot(0.5 * px, 0.5 * pz) * 1e-3     # jet-to-jet half-distance
    t_mix = w * w / (2.0 * diffusivity)
    area_xz = (2.0 * geo.hx) * (2.0 * geo.hz)
    volume = area_xz * geo.gap * 1e-9                   # m³ (the plan is close to a rectangle)
    t_res = volume / (2.0 * Q)
    w_1s = math.sqrt(2.0 * diffusivity * 1.0)
    return dict(re_tube=re_tube, v_tube_mm_s=v * 1e3, w_mm=w * 1e3, t_mix_s=t_mix, t_res_s=t_res,
                w_for_1s_um=w_1s * 1e6, scale=w / w_1s, tubes=n)


# ── Geometry ─────────────────────────────────────────────────────────────────
# The chamber and the cartridge block are CustomSDFs (WGSL plus NumPy); the
# cartridge is the block minus the two trees and the chamber, so the parts
# tile space without overlapping.

_HELPERS = """
fn PFX_slab(x: f32, lo: f32, hi: f32) -> f32 { return abs(x - 0.5 * (lo + hi)) - 0.5 * (hi - lo); }
fn PFX_capped(r: f32, a: f32) -> f32 { return min(max(r, a), 0.0) + length(vec2<f32>(max(r, 0.0), max(a, 0.0))); }
fn PFX_rbox(q0: vec3<f32>, h: vec3<f32>, r: f32) -> f32 {
    let q = abs(q0) - h + r;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}"""


def _slab(x, lo, hi):
    return np.abs(x - 0.5 * (lo + hi)) - 0.5 * (hi - lo)


def _capped(r, a):
    return np.minimum(np.maximum(r, a), 0.0) + np.hypot(np.maximum(r, 0.0), np.maximum(a, 0.0))


def _rbox(q0, h, r):
    q = np.abs(q0) - h + r
    return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0) - r


class Chamber(CustomSDF):
    """The lamination slot (a convex plan tapering onto the outlet) and the outlet bore."""
    HELPERS = _HELPERS
    EXACT = False
    WGSL = """
var plan = -1e9;
for (var i = 0u; i < 6u; i++) { plan = max(plan, k[4u + 3u * i] * p.x + k[5u + 3u * i] * p.z - k[6u + 3u * i]); }
let slot = max(plan, abs(p.y) - 0.5 * k[0]);
return min(slot, PFX_capped(length(p.yz) - k[1], PFX_slab(p.x, k[2] - 1.0, k[3])));"""

    def __init__(self, geo: MixerDesign, **kw):
        super().__init__(**kw)
        g = geo
        taper = g.out_len * 0.55
        dz = g.hz - g.out_r
        n = math.hypot(dz, taper)
        c = (dz * g.hx + taper * g.hz) / n
        # Plan as edge half-planes (nx, nz, c): inside where nx x + nz z <= c.
        self.plan = [(-1.0, 0.0, g.hx), (0.0, 1.0, g.hz), (0.0, -1.0, g.hz),
                     (dz / n, taper / n, c), (dz / n, -taper / n, c), (1.0, 0.0, g.hx + taper)]
        self.gap, self.out_r, self.x_end, self.out_x = g.gap, g.out_r, g.hx + taper, g.out_x
        self.hz = g.hz

    def sdf_params(self):
        return (self.gap, self.out_r, self.x_end, self.out_x, *(v for e in self.plan for v in e))

    def sdf_numpy(self, p, k):
        plan = np.full(len(p), -1e9)
        for i in range(6):
            plan = np.maximum(plan, k[4 + 3 * i] * p[:, 0] + k[5 + 3 * i] * p[:, 2] - k[6 + 3 * i])
        slot = np.maximum(plan, np.abs(p[:, 1]) - 0.5 * k[0])
        return np.minimum(slot, _capped(np.hypot(p[:, 1], p[:, 2]) - k[1], _slab(p[:, 0], k[2] - 1.0, k[3])))

    def sdf_bounds(self):
        return ((-self.hx_ - 1.0, -0.5 * self.gap - 1.0, -self.hz - 1.0),
                (self.out_x + 0.5, 0.5 * self.gap + 1.0, self.hz + 1.0))

    @property
    def hx_(self):
        return self.plan[0][2]


class Block(CustomSDF):
    """The cartridge's rounded block, the three luer collars and the three port bores
    (the front half cut away when ``cutaway``)."""
    HELPERS = _HELPERS
    WGSL = """
let cr = k[5]; let cl = k[6]; let ty = k[7]; let ox = k[8]; let oz = k[9];
let block = PFX_rbox(vec3<f32>(p.x - 0.5 * (k[0] + k[1]), p.y, p.z), vec3<f32>(0.5 * (k[1] - k[0]), k[2], k[3]), k[4]);
let c1 = PFX_capped(length(vec2<f32>(p.x + ox, p.z + oz)) - cr, PFX_slab(p.y, ty - 6.0, ty + cl));
let c2 = PFX_capped(length(vec2<f32>(p.x - ox, p.z - oz)) - cr, PFX_slab(p.y, -ty - cl, -ty + 6.0));
let c3 = PFX_capped(length(p.yz) - cr, PFX_slab(p.x, k[1] - 6.0, k[1] + cl));
var solid = min(block, min(c1, min(c2, c3)));
if (k[14] > 0.5) { solid = max(solid, p.z); }
let top = ty + cl + 0.5;
let pa = PFX_capped(length(vec2<f32>(p.x + ox, p.z + oz)) - k[10], PFX_slab(p.y, 0.0, top));
let pb = PFX_capped(length(vec2<f32>(p.x - ox, p.z - oz)) - k[10], PFX_slab(p.y, -top, 0.0));
let pc = PFX_capped(length(p.yz) - k[11], PFX_slab(p.x, k[12] - 1.0, k[13] + cl + 0.5));
return max(solid, -min(pa, min(pb, pc)));"""

    def __init__(self, geo: MixerDesign, cutaway: bool = True, **kw):
        super().__init__(**kw)
        g = geo
        self.geo, self.cutaway = g, cutaway
        self.x_end = g.hx + g.out_len * 0.55

    def sdf_params(self):
        g = self.geo
        return (g.body_x0, g.body_x1, g.body_hy, g.body_hz, g.corner_r, g.collar_r, g.collar_len, g.top_y,
                g.offset[0], g.offset[1], g.tree.stem_radius, g.out_r, self.x_end, g.out_x, float(self.cutaway))

    def sdf_numpy(self, p, k):
        x0, x1, by, bz, rc, cr, cl, ty, ox, oz, bore, out_r, x_end, out_x, cut = k
        block = _rbox(np.stack([p[:, 0] - 0.5 * (x0 + x1), p[:, 1], p[:, 2]], 1),
                      np.array([0.5 * (x1 - x0), by, bz]), rc)
        c1 = _capped(np.hypot(p[:, 0] + ox, p[:, 2] + oz) - cr, _slab(p[:, 1], ty - 6.0, ty + cl))
        c2 = _capped(np.hypot(p[:, 0] - ox, p[:, 2] - oz) - cr, _slab(p[:, 1], -ty - cl, -ty + 6.0))
        c3 = _capped(np.hypot(p[:, 1], p[:, 2]) - cr, _slab(p[:, 0], x1 - 6.0, x1 + cl))
        solid = np.minimum(block, np.minimum(c1, np.minimum(c2, c3)))
        if cut > 0.5:
            solid = np.maximum(solid, p[:, 2])
        top = ty + cl + 0.5
        a = _capped(np.hypot(p[:, 0] + ox, p[:, 2] + oz) - bore, _slab(p[:, 1], 0.0, top))
        b = _capped(np.hypot(p[:, 0] - ox, p[:, 2] - oz) - bore, _slab(p[:, 1], -top, 0.0))
        c = _capped(np.hypot(p[:, 1], p[:, 2]) - out_r, _slab(p[:, 0], x_end - 1.0, out_x + cl + 0.5))
        return np.maximum(solid, -np.minimum(a, np.minimum(b, c)))

    def sdf_bounds(self):
        g = self.geo
        return ((g.body_x0 - 1.0, -g.top_y - g.collar_len - 1.0, -g.body_hz - 1.0),
                (g.body_x1 + g.collar_len + 1.0, g.top_y + g.collar_len + 1.0, g.body_hz + 1.0))


# ── Assembly ─────────────────────────────────────────────────────────────────

def build_mixer_objects(cutaway: bool = True, **params):
    """Sample, reagent, mixed fluid and cartridge body. Keyword arguments go
    to `design()`."""
    geo = design(**params)
    g, tree = geo, geo.tree
    ox, oz = g.offset
    # The chamber's mid-plane is y = 0. Each bank's jets end 0.3 mm inside it.
    top = 0.5 * g.gap - g.overlap
    n = tree.tube_count
    sample = FractalManifold(center=ti.Vector([-ox, top, -oz]), spec=tree, name="Sample",
                             info={"role": f"Sample: fractal distributor, {n} jets"})
    reagent = FractalManifold(center=ti.Vector([ox, -top, oz]), orientation=ti.Vector([1.0, 0.0, 0.0, 0.0]),
                              spec=tree, name="Reagent", info={"role": f"Reagent: fractal distributor, {n} jets"})
    mixed = Chamber(g, name="Mixed fluid", info={"role": "Lamination chamber and outlet"})
    body = Block(g, cutaway, name="Cartridge", info={"role": "Printed cartridge body"})
    for fluid in (sample, reagent, mixed):
        body.subtraction(fluid, k=0)
    sample.material = _glass(**SAMPLE_GLASS)
    reagent.material = _glass(**REAGENT_GLASS)
    mixed.material = _glass(**MIXED_GLASS)
    body.material = _glass(**BODY_GLASS)
    for o in (sample, reagent, mixed):
        o.printed = False
    return [sample, reagent, mixed, body], geo


def print_design(geo: MixerDesign) -> None:
    tree = geo.tree
    print(tree.summary())
    est = mixing_estimate(geo)
    print(f"  Mixer: two {tree.tube_count}-jet banks, {2 * geo.hx:.0f} x {2 * geo.hz:.0f} x {geo.gap:g} mm "
          f"chamber, body {geo.body_x1 - geo.body_x0:.0f} x {2 * geo.body_hy:.0f} x {2 * geo.body_hz:.0f} mm")
    print(f"  Every port-to-jet path is {tree.path_length():.1f} mm, so each jet carries 1/{tree.tube_count} of its fluid.")
    print(f"  At 1 mL/min of each fluid (water, first-order estimate):\n"
          f"    jet velocity {est['v_tube_mm_s']:.2f} mm/s, Re {est['re_tube']:.2f}\n"
          f"    lamination half-width {est['w_mm']:.2f} mm -> diffusive mixing ~{est['t_mix_s']:.0f} s "
          f"(chamber residence {est['t_res_s']:.0f} s)\n"
          f"    mixing in 1 s needs ~{est['w_for_1s_um']:.0f} um lamination: this model is "
          f"~{est['scale']:.0f}x too big to mix, which is the point of a model.")


def build_mixer_scene(*, res=(1280, 720), show_controls=False, headless=False, theme="Classic",
                      **params) -> Scene:
    objects, geo = build_mixer_objects(**params)
    print_design(geo)
    H = 2.0 * (geo.top_y + geo.collar_len)
    span = geo.body_x1 - geo.body_x0 + 2.0 * geo.collar_len
    build_volume = BuildVolume(center=[0.5 * (geo.body_x0 + geo.body_x1), 0.0, 0.0],
                               size=[span + 10.0, H + 6.0, 2.0 * geo.body_hz + 10.0],
                               shape="box", self_supporting_angle_deg=45.0)
    cx = 0.5 * (geo.body_x0 + geo.body_x1)
    camera = Camera(pos=(cx + 0.7 * H, 0.45 * H, 1.75 * H), target=(cx, 0.03 * H, 0.0))
    return Scene(name="Fractal Micromixer", res=res, camera=camera, build_volume=build_volume,
                 theme=theme, show_controls=show_controls, objects=objects, rt_enabled=False,
                 headless=headless)


if __name__ == "__main__":
    build_mixer_scene(show_controls=True).start()
