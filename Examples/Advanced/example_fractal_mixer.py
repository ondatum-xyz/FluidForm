"""Interactive FluidForm fractal micromixer: a mock diagnostic cartridge.

Two fluids (a sample and a reagent) are mixed by *lamination*. Each is fed
through its own fractal distributor, an inlet that splits in two, and in two
again, into a bank of 16 tubes. The two banks face each other across a thin
chamber, their tubes staggered so every sample jet has reagent jets for
neighbours. The streams meet side by side, spread through the chamber and
leave through one outlet.

    * Sample (red)    — enters the top port, branches down through its
                        fractal tree into 16 jets.
    * Reagent (blue)  — enters the bottom port, branches up through a second
                        tree into 16 jets between the sample's.
    * Mixed (violet)  — the lamination chamber and the outlet channel.
    * Cartridge       — one clear printed body round everything, with luer-
                        style collars on the three ports. The front half (+Z)
                        is cut away so the trees show.

Why a fractal distributor
-------------------------
The trees are `fluidform.fractal_manifold` (see that module for the maths).
Every path from a port to a jet has the same length and radii, so each of the
16 jets carries the same flow with no manifold to balance, and the sample and
reagent arrive in the same proportion across the whole chamber: the ratio at
the outlet is the ratio at the ports. Branch radii follow Murray's law, so
the tree's pressure drop is the lowest of any that holds its channel volume.
It's an *illustrative* model, not a validated device: the numbers printed at
startup (`mixing_estimate`) are first-order and say plainly how far from a
working micromixer the enlarged geometry is.

Printing
--------
Stands as it is, upright. The branches descend at 45° (the self-supporting
limit); the chamber is a flat 3 mm slot and bridges its short span; the
outlet is a horizontal bore, whose crown is the one place a printer has to
bridge a round hole (a 3 mm one).

Run:
    python Examples/Advanced/example_fractal_mixer.py

Startup: about 6.5 s on a cold kernel cache, about 1 s once cached; about
23 ms a frame at 1280x720 in Direct mode.
"""

import math
from dataclasses import dataclass

import numpy as np
import taichi as ti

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


def design(levels: int = 4, inlet_diameter: float = 5.0, width: float = 30.0, gap: float = 3.0,
           wall: float = 3.0, out_diameter: float = 3.0, out_len: float = 14.0,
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

@ti.func
def _slab(x: ti.f32, lo: ti.f32, hi: ti.f32) -> ti.f32:
    return ti.abs(x - 0.5 * (lo + hi)) - 0.5 * (hi - lo)


@ti.func
def _capped(d_radial: ti.f32, d_axial: ti.f32) -> ti.f32:
    return (ti.min(ti.max(d_radial, d_axial), 0.0)
            + ti.Vector([ti.max(d_radial, 0.0), ti.max(d_axial, 0.0)]).norm())


@ti.func
def _rbox(x: ti.f32, y: ti.f32, z: ti.f32, hx: ti.f32, hy: ti.f32, hz: ti.f32, r: ti.f32) -> ti.f32:
    q = ti.Vector([ti.abs(x) - hx + r, ti.abs(y) - hy + r, ti.abs(z) - hz + r])
    return ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm() \
        + ti.min(ti.max(q.x, ti.max(q.y, q.z)), 0.0) - r


_CHAMBER, _BODY = range(2)


@ti.data_oriented
class MixerPart(GeometryObject):
    """The mixed fluid (chamber and outlet) or the cartridge body. The body
    is everything inside its rounded block and collars that isn't a channel
    (the two trees, the chamber, the outlet or the port bores), so the parts
    tile space without overlapping."""

    direct_sdf = True

    def __init__(self, part: int, sample: FractalManifold, reagent: FractalManifold,
                 geo: MixerDesign, **kwargs):
        super().__init__(**kwargs)
        self.part, self.sample, self.reagent, self.geo = part, sample, reagent, geo
        g = geo
        self.gap, self.hx, self.hz = g.gap, g.hx, g.hz
        self.out_r, self.out_x = g.out_r, g.out_x
        # Plan of the chamber: the rectangle, then a taper onto the outlet.
        # As edge half-planes (nx, nz, c): inside where nx x + nz z <= c.
        taper = g.out_len * 0.55
        x1 = g.hx + taper
        dz = g.hz - g.out_r
        n = math.hypot(dz, taper)
        self.plan = [(-1.0, 0.0, g.hx), (0.0, 1.0, g.hz), (0.0, -1.0, g.hz),
                     (dz / n, taper / n, (dz * g.hx + taper * g.hz) / n),
                     (dz / n, -taper / n, (dz * g.hx + taper * g.hz) / n),
                     (1.0, 0.0, x1)]
        self.x_taper_end = x1
        self.wall = g.wall
        self.bx0, self.bx1 = g.body_x0, g.body_x1
        self.by, self.bz = g.body_hy, g.body_hz
        self.rc = g.corner_r
        self.collar_r, self.collar_len = g.collar_r, g.collar_len
        self.top_y = g.top_y
        self.ox, self.oz = g.offset
        self.stem_r = g.tree.stem_radius
        self.bore_r = g.tree.stem_radius
        if part == _CHAMBER:
            self.bounds_min = (-g.hx - 1.0, -0.5 * g.gap - 1.0, -g.hz - 1.0)
            self.bounds_max = (g.out_x + 0.5, 0.5 * g.gap + 1.0, g.hz + 1.0)
        else:
            self.bounds_min = (g.body_x0 - 1.0, -g.top_y - g.collar_len - 1.0, -g.body_hz - 1.0)
            self.bounds_max = (g.body_x1 + g.collar_len + 1.0, g.top_y + g.collar_len + 1.0, g.body_hz + 1.0)

    def aabb_hint(self):
        return self.bounds_min, self.bounds_max

    @ti.func
    def _chamber(self, p: ti.math.vec3) -> ti.f32:
        # Convex plan polygon as the max of its edge half-planes, extruded.
        plan = -1e9
        for i in ti.static(range(len(self.plan))):
            e = ti.static(self.plan[i])
            plan = ti.max(plan, e[0] * p.x + e[1] * p.z - e[2])
        slot = ti.max(plan, ti.abs(p.y) - 0.5 * self.gap)
        # The outlet bore, from inside the taper out through the body wall.
        rad = ti.Vector([p.y, p.z]).norm() - self.out_r
        bore = _capped(rad, _slab(p.x, self.x_taper_end - 1.0, self.out_x))
        return ti.min(slot, bore)

    @ti.func
    def _ports(self, p: ti.math.vec3) -> ti.f32:
        """The three ports' bores, out through their collars."""
        top = self.top_y + self.collar_len + 0.5
        a = _capped(ti.Vector([p.x + self.ox, p.z + self.oz]).norm() - self.bore_r,
                    _slab(p.y, 0.0, top))
        b = _capped(ti.Vector([p.x - self.ox, p.z - self.oz]).norm() - self.bore_r,
                    _slab(p.y, -top, 0.0))
        c = _capped(ti.Vector([p.y, p.z]).norm() - self.out_r,
                    _slab(p.x, self.x_taper_end - 1.0, self.out_x + self.collar_len + 0.5))
        return ti.min(a, ti.min(b, c))

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        d = 0.0
        if ti.static(self.part == _CHAMBER):
            d = self._chamber(p)
        else:
            cx = 0.5 * (self.bx0 + self.bx1)
            block = _rbox(p.x - cx, p.y, p.z, 0.5 * (self.bx1 - self.bx0), self.by, self.bz, self.rc)
            collars = ti.min(
                _capped(ti.Vector([p.x + self.ox, p.z + self.oz]).norm() - self.collar_r,
                        _slab(p.y, self.top_y - 6.0, self.top_y + self.collar_len)),
                ti.min(_capped(ti.Vector([p.x - self.ox, p.z - self.oz]).norm() - self.collar_r,
                               _slab(p.y, -self.top_y - self.collar_len, -self.top_y + 6.0)),
                       _capped(ti.Vector([p.y, p.z]).norm() - self.collar_r,
                               _slab(p.x, self.bx1 - 6.0, self.bx1 + self.collar_len))))
            solid = ti.min(block, collars)
            fluid = ti.min(ti.min(self.sample.SDF(p), self.reagent.SDF(p)), self._chamber(p))
            cut = ti.min(fluid, self._ports(p))
            if ti.static(self.geo_cutaway):
                solid = ti.max(solid, p.z)      # keep the back half
            d = ti.max(solid, -cut)
        return d

    geo_cutaway = 1


# ── Assembly ─────────────────────────────────────────────────────────────────

def build_mixer_objects(cutaway: bool = True, **params):
    """Sample, reagent, mixed fluid and cartridge body. Keyword arguments go
    to `design()`."""
    geo = design(**params)
    g, tree = geo, geo.tree
    ox, oz = g.offset
    # The chamber's mid-plane is y = 0. Each bank's jets end 0.3 mm inside it.
    top = 0.5 * g.gap - g.overlap
    sample = FractalManifold(center=ti.Vector([-ox, top, -oz]), spec=tree, name="Sample",
                             info={"role": "Sample: fractal distributor, 16 jets"})
    reagent = FractalManifold(center=ti.Vector([ox, -top, oz]), orientation=ti.Vector([1.0, 0.0, 0.0, 0.0]),
                              spec=tree, name="Reagent", info={"role": "Reagent: fractal distributor, 16 jets"})
    mixed = MixerPart(_CHAMBER, sample, reagent, geo, name="Mixed fluid",
                      info={"role": "Lamination chamber and outlet"})
    body = MixerPart(_BODY, sample, reagent, geo, name="Cartridge", info={"role": "Printed cartridge body"})
    body.geo_cutaway = 1 if cutaway else 0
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
