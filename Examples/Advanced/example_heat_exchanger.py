"""Interactive FluidForm gyroid (TPMS) heat exchanger.

A counterflow heat exchanger whose core is one graded gyroid minimal surface.
A balanced TPMS splits space into two interpenetrating, never-touching
labyrinths, one on either side of the surface. Thicken the surface into a
thin wall and you get two separate fluid networks with a huge shared wetted
area between them. That's why gyroid cores are used in additively
manufactured heat exchangers.

    * Hot circuit (red)   — enters axially at the left, leaves axially at
                            the right, through the `field < -t` labyrinth.
    * Cold circuit (blue) — enters through a tangential port on top of the
                            right-hand plenum, at the front, and leaves
                            through a tangential port on top of the left-hand
                            plenum, at the back: seen from above, the two
                            sit diagonally opposite. It uses the
                            `field > +t` labyrinth and runs against the hot
                            stream: counterflow. Each tangential port drops
                            into a cold header: an open channel in a pointed
                            collar round its plenum (a volute), so the cold
                            stream swirls round and feeds the core's cold
                            channels all the way round, not just those under
                            the port.
    * Wall (copper glass) — the `|field| <= t` membrane between them: the
                            printed heat-transfer surface.
    * Housing (copper)    — a watertight waisted-barrel shell with swollen
                            end plenums, each ringed by its cold header's
                            collar (45° flanks meeting in a rounded ridge,
                            filleted onto the barrel), and port
                            fittings (a short boss ending in a hex nut). Underneath, it's a
                            printable cradle: the barrel, domes and hot-port
                            collars have teardrop undersides whose 50° keels
                            widen into saddle feet under the plenums, joined
                            by a thin rib under the waist.
    * Mounting plate      — a frame the feet stand on: a rounded rim round
                            two lightening windows, with a beam along each
                            bolt line under the feet. At each corner a
                            raised boss, counterbored so an M5 socket-head
                            cap screw sits flush, and a gusset rising from
                            the boss into the plenum's keel. The holes sit
                            outside the body's widest point, so it bolts
                            down from above with nothing underneath.
    By default the housing is cut in half lengthways so the core shows
    through (the mounting plate stays whole). The cut is a closed solid
    face, not an open rim.

The part prints the way it stands: the mounting plate on the bed, both cold
ports pointing up. Every downward-facing exterior surface is at least
`self_supporting_deg + 5°` from horizontal. The open cold headers have no
gyroid wall inside to prop them; their ceilings are at `self_supporting_deg`
exactly. The only downward-facing flats are short internal bridges: the hot
bores' truncated teardrop roofs, a thin ring round each cold port's mouth,
and the gyroid's own channel ceilings, where the wall caps a channel.

One scalar field drives all three core parts. Because the hot, cold and
wall domains are thresholds of the same field, they always tile the core
exactly, whatever the field does, so the two fluids can never mix:

    field = mix(gyroid(cell_size), gyroid(2 * cell_size), grade) + ownership

* grade — 0 in the bulk of the core, easing to 1 around each cold port's
  header. There the lattice doubles its cell size, a sparser,
  lower-resistance zone that spreads the incoming cold stream across the
  plenum's cross-section before it reaches the fine heat-transfer cells.
* ownership — a smooth bias that pushes the field fully positive (cold)
  inside each cold port's bore and header, and fully negative
  (hot) around each hot port mouth. Each port therefore opens into its own
  fluid only. The other labyrinth is capped off by the wall there, so each
  port works as a manifold. The ports' bores are joined to the core with
  smooth fillets, sized from the port radius, so they merge into it without
  a seam.
* skin — within `skin_band` of the core's surface the gyroid fades to wall,
  a thin skin against the housing.

No closed cells. Clipping a blended, biased gyroid to the core can leave a
pocket of one fluid with no way to its port: it would trap unfused powder
and be dead volume to the flow. The skin fills the slivers at the surface.
For the rest, the builder scans the field at 0.2 mm when it builds the part,
finds every pocket of either fluid that can't reach its own port, and plugs
each one with wall (`_seal_closed_cells`, about a second; needs scipy).
The tests' H15 checks the printed solid for sealed pockets independently.

The core, wall and housing are small `direct_sdf` primitives defined here.
They are evaluated analytically (no baked grid) and don't need the scene's
one-boolean-op-per-object CSG slot at all.

Run:
    python Examples/Advanced/example_heat_exchanger.py

Startup: about 8 s on a cold kernel cache, about 2.4 s once cached (each
start rescans the core for closed cells); Ray Trace mode compiles
separately on first toggle.

`main.py` at the repo root is a shim that re-exports this module, so
`import main` / `from main import build_heat_exchanger_scene` keep working.
"""

import importlib.util
import math
from dataclasses import dataclass

import numpy as np
import taichi as ti

# NOT called at import time: this module is also imported by
# Renders/generate_renders.py, which must make its own `ti.init()` call
# before any Taichi-touching import. Callers that only import the builder
# functions must call `ti.init(...)` themselves first.
from fluidform.geometry_object import GeometryObject, Material
from fluidform.scene_renderer import BuildVolume, Camera, Scene

# ── Materials ────────────────────────────────────────────────────────────────
# The fluids are red (hot) and blue (cold) glass, either side of a
# copper-coated glass wall. The housing and its port fittings are copper.
#
# IORs are deliberately low. The renderer treats every object boundary as
# glass-to-air, so each of the hundreds of fluid/wall interfaces in the core
# would bend light like a full glass surface and scramble the lattice into
# noise. A water-like fluid IOR and a near-1 wall keep the lattice legible
# through the glass.
HOT_GLASS = dict(color=(0.85, 0.08, 0.08), ior=1.33)
COLD_GLASS = dict(color=(0.08, 0.22, 0.90), ior=1.33)
# Copper-coated glass: `metallic` is the coat's coverage. A tint alone
# barely shows on a wall this thin (few bounces, and an IOR near 1 reflects
# ~0.5%), so the copper comes mostly from the coat's tinted reflections;
# 0.35 keeps the core see-through.
WALL_GLASS = dict(color=(0.88, 0.46, 0.26), ior=1.15, metallic=0.35)
# Polished copper. Richer and glossier than MaterialsLibrary().copper (an
# aged, matte finish), which the path tracer's bright studio lighting washes
# out to a pale peach.
COPPER = dict(color=(0.86, 0.45, 0.28), roughness=0.3)


def _glass(color, ior, metallic=0.0) -> Material:
    # Any alpha < 0.99 selects the path tracer's dielectric BSDF; the tint
    # is applied once per exit. On glass, `metallic` is the coverage of a
    # thin metal coat whose reflections take `color` (see the glass branch
    # of render_raytrace_sample).
    return Material(color=ti.Vector(list(color)), alpha=0.3, metallic=metallic,
                    roughness=0.0, ior=ior)


# Normalised axial position of the plenums (the core's widest point) as a
# fraction of the core half-length. The cold ports sit over them.
_PLENUM_U = 0.62

# Printed slopes are designed this much steeper than the build volume's
# self-supporting angle, so none of them sits right on the threshold.
_OVERHANG_MARGIN_DEG = 5.0
_COS30 = 0.8660254


@dataclass(frozen=True)
class _Spec:
    """Every derived dimension, in mm, in local coordinates (flow axis =
    local X, +Y = up = the build direction, origin at the core centre).
    World position = local + (0, y0, 0)."""

    half_len: float     # core half-length (plenum dome tip to tip)
    plenum_r: float     # core inner radius at the plenums
    waist_r: float      # core inner radius at the centre waist
    hot_r: float        # hot port bore radius
    cold_r: float       # cold port bore radius
    wall: float         # housing wall thickness
    xp: float           # |x| of the plenums / cold ports
    # Printed overhangs: every downward-facing exterior slope is at least
    # `print_angle` from horizontal (radians).
    print_angle: float
    # Port fittings: a boss of `fit_wall` round each bore, then a hex nut
    # whose inner face is chamfered down to the boss. The nut ends it.
    fit_wall: float
    hot_nut_apothem: float
    hot_nut_half: float
    hot_nut_mid: float  # |x| of the hot nut's middle
    hot_chamfer: float  # hot nut chamfer slope: radius gained per mm axially
    collar_end: float   # |x| where the hot-port fittings (nut's outer face) end
    hot_pipe_end: float  # |x| where the hot fluid pipes end
    hot_roof: float     # y of the flat top of the hot bores' teardrop roof
    cold_nut_apothem: float
    cold_nut_half: float
    cold_nut_mid: float  # y of the cold nut's middle
    cold_chamfer: float  # cold nut chamfer slope: radius gained per mm axially
    boss_blend: float   # fillet width where each port's boss or collar meets the body
    header_h: float     # how far each cold header collar stands proud of the core
    header_angle: float  # the header flanks' angle from horizontal (radians)
    reach: float        # outer radius of the headers' ridges (the plenums' widest)
    cold_z: float       # |z| offset of the tangential cold ports (+z inlet, -z outlet)
    cold_mouth_y: float  # y where a cold port's axis meets the core wall
    boss_end: float     # y where the cold-port fittings (nut's top face) end
    flare_y: float      # y of the apex of the cone that props each cold boss
    cold_pipe_end: float  # y where the cold fluid pipes end
    # Mounting plate: its top face is `base_top`, its underside the print
    # bed. The saddle feet stand on it.
    base_top: float
    flange_t: float
    spine_half: float   # spine half-width in z (it runs |x| <= collar_end)
    rib_half: float     # keel rib half-width in z
    bolt_x: float       # |x| of the bolt holes
    bolt_z: float       # |z| of the bolt holes
    bolt_r: float       # bolt clearance-hole radius
    cbore_r: float      # counterbore radius (socket-head cap screw head)
    boss_r: float       # raised boss round each bolt hole
    boss_h: float       # boss height above the plate (= counterbore depth)
    plate_hx: float     # plate half-extents; its corners are the bosses',
    plate_hz: float     # concentric, so `plate_round` is their radius
    plate_round: float
    gusset_t: float     # gusset thickness (x)
    period: float       # fine gyroid period (bulk of the core)
    level: float        # wall half-thickness, in gyroid level-set units
    edge_round: float   # fluid channel edge rounding at the core surface (mm)
    skin_band: float    # the gyroid fades to wall over this depth inside the core's surface (mm)
    cutaway: bool

    @property
    def y0(self) -> float:
        # Stand the part on the underside of its base flange, on the print bed.
        return self.flange_t - self.base_top


def _spec(length, diameter, waist_ratio, hot_port_ratio, cold_port_ratio,
          cell_size, wall_level, housing_wall, edge_round, skin_band, cutaway,
          bolt_hole_d, bolt_pitch, flange_thickness, self_supporting_deg) -> _Spec:
    half_len = length / 2.0
    plenum_r = diameter / 2.0
    hot_r = plenum_r * hot_port_ratio
    cold_r = plenum_r * cold_port_ratio
    wall = housing_wall
    xp = half_len * _PLENUM_U
    angle = math.radians(self_supporting_deg + _OVERHANG_MARGIN_DEG)
    steep = math.tan(angle)  # rise per unit run of a slope at `angle`
    # Fittings: a short thick-walled boss out of the housing, ending in a
    # hex nut, like a compression / union fitting, sized off each port's
    # bore. The nut's flats stand 1.2 walls proud of the boss. Its outer
    # face is the fitting's end; its inner face (towards the body) is
    # chamfered down to the boss. The chamfer is as shallow as printing
    # allows: on the hot nuts (axis horizontal) its underside is a cone
    # generator, which needs radius/axial >= tan(angle); on the cold nuts
    # (axis vertical) the underside chamfer itself is the overhang, which
    # needs radius/axial <= 1/tan(angle). Each nut is as long as its
    # chamfer plus a band of full hex of 0.35 bore radii. Between nut and
    # body the boss shows for half a bore radius.
    fit_wall = 1.6 * wall
    # Cold headers: round each plenum a ring collar stands `header_h` proud
    # of the core, an open channel that the cold port feeds and that feeds
    # the core's cold labyrinth all round. Its section is pointed: straight
    # flanks at `header_angle` from horizontal (where the collar runs over
    # the top of the core), meeting in a ridge, so the header's ceilings
    # print unsupported wherever they are round the ring. The flanks sit
    # right at the self-supporting angle, no margin, to keep the ridge as
    # blunt as printing allows. Outside, the ridge is rounded off. The
    # header is just deep enough for the cold bore to drop into it.
    header_h = 1.25 * cold_r
    header_angle = math.radians(self_supporting_deg)
    # The plenums' outer reach: the header's ridge, where the housing's
    # offset flanks meet (a wall-thick offset of a point between flanks at
    # header_angle lies wall / cos(header_angle) further out; rounding the
    # ridge only pulls it in).
    reach = plenum_r + header_h + wall / math.cos(header_angle)
    # Each port's boss (cold) or collar (hot) is blended into the body with
    # a fillet, sized off the cold bore.
    boss_blend = 0.75 * cold_r
    # Tangential: the port's axis sits on the header's root, the core's
    # surface, so the bore drops down the side of the plenum half into the
    # header and half into the core. It's pulled in only if the boss would
    # otherwise stand proud of the header's ridge: its outer face stays
    # half a fillet inside it. (Where the two run nearly parallel, a smooth
    # union bulges by (k/6)(1 - gap/k)³; this gap keeps that under a
    # fiftieth of the fillet, flush to print tolerance.)
    cold_z = min(plenum_r, reach - (cold_r + fit_wall) - 0.5 * boss_blend)

    def nut(port_r, slope):
        boss_r = port_r + fit_wall
        apothem = boss_r + 1.2 * wall
        chamfer_len = (apothem / _COS30 - boss_r) / slope
        return apothem, 0.5 * (chamfer_len + 0.35 * port_r)

    hot_apothem, hot_half = nut(hot_r, steep)
    cold_apothem, cold_half = nut(cold_r, 1.0 / steep)
    # Hot nut: starts half a bore radius past the dome's outer end face.
    collar_end = half_len + wall + 0.5 * hot_r + 2.0 * hot_half
    # Cold nut: starts half a bore radius above the highest point of the
    # plenum under its boss (the boss's inboard edge, under the header's
    # ridge).
    boss_top_of_plenum = math.sqrt(max(reach ** 2 - (cold_z - cold_r - fit_wall) ** 2, 0.0))
    boss_end = boss_top_of_plenum + 0.5 * cold_r + 2.0 * cold_half

    # Base: its top sits two walls under the headers' ridges; the body's
    # teardrop keel is truncated there into a saddle foot.
    base_top = -(reach + 2.0 * wall)
    # Foot half-width at the base under the header (the keel's widest).
    foot_half = (reach + base_top * math.cos(angle)) / math.sin(angle)
    # Mounting plate: a rounded rectangle under the whole body, with a bolt
    # hole in each corner, in line with the plenums' saddle feet. Each hole
    # is in a raised boss, counterbored so a socket-head cap screw's head
    # (about 1.7 x the hole) sits flush with the boss top. By default the
    # holes sit far enough out that the heads clear the headers' ridges
    # (the body's widest point) by 2.5 mm: bolts go in from above, straight
    # down past the body.
    bolt_r = bolt_hole_d / 2.0
    cbore_r = 1.7 * bolt_r
    boss_r = cbore_r + 1.25 * wall
    if bolt_pitch is None:
        bolt_pitch = (2.0 * xp, 2.0 * (reach + cbore_r + 2.5))
    corner = boss_r + 2.0
    return _Spec(
        half_len=half_len,
        plenum_r=plenum_r,
        waist_r=plenum_r * waist_ratio,
        hot_r=hot_r,
        cold_r=cold_r,
        wall=wall,
        xp=xp,
        print_angle=angle,
        fit_wall=fit_wall,
        hot_nut_apothem=hot_apothem,
        hot_nut_half=hot_half,
        hot_nut_mid=collar_end - hot_half,
        hot_chamfer=steep,
        collar_end=collar_end,
        hot_pipe_end=collar_end + hot_r * 1.8,
        # Keep a full wall of collar over the roof's flat.
        hot_roof=hot_r + fit_wall - wall,
        cold_nut_apothem=cold_apothem,
        cold_nut_half=cold_half,
        cold_nut_mid=boss_end - cold_half,
        cold_chamfer=1.0 / steep,
        boss_blend=boss_blend,
        header_h=header_h,
        header_angle=header_angle,
        reach=reach,
        cold_z=cold_z,
        cold_mouth_y=math.sqrt(max(plenum_r ** 2 - cold_z ** 2, 0.0)),
        boss_end=boss_end,
        # The prop cone reaches the header's ridge at the equator, so it's
        # buried in the body until the boss clears it.
        flare_y=-(reach - cold_z) * steep,
        cold_pipe_end=boss_end + cold_r * 1.5,
        base_top=base_top,
        flange_t=flange_thickness,
        spine_half=foot_half + wall,
        rib_half=0.75 * wall,
        bolt_x=bolt_pitch[0] / 2.0,
        bolt_z=bolt_pitch[1] / 2.0,
        bolt_r=bolt_r,
        cbore_r=cbore_r,
        boss_r=boss_r,
        boss_h=bolt_hole_d,
        plate_hx=bolt_pitch[0] / 2.0 + corner,
        plate_hz=bolt_pitch[1] / 2.0 + corner,
        plate_round=corner,
        gusset_t=2.0 * wall,
        period=cell_size,
        level=wall_level,
        edge_round=edge_round,
        skin_band=skin_band,
        cutaway=cutaway,
    )


# ── Analytic heat-exchanger parts ────────────────────────────────────────────

_HOT, _COLD, _WALL, _HOUSING = range(4)


@ti.func
def _smoothstep(e0: ti.f32, e1: ti.f32, x: ti.f32) -> ti.f32:
    t = ti.math.clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@ti.func
def _smooth_max(a: ti.f32, b: ti.f32, k: ti.f32) -> ti.f32:
    """Cubic smooth max: max(a, b) with its crease rounded over ~k. Like
    `_smooth_min`, curvature-continuous."""
    h = ti.max(k - ti.abs(a - b), 0.0) / k
    return ti.max(a, b) + h * h * h * k / 6.0


@ti.func
def _smooth_min(a: ti.f32, b: ti.f32, k: ti.f32) -> ti.f32:
    """Cubic smooth min: a union filleted over ~k. It's never more than
    min(a, b), so it only ever adds material near the joint. Cubic, so the
    fillet meets both surfaces with matching curvature, not just slope: on
    polished copper a slope-only (quadratic) fillet shows a kink in the
    reflections where it starts."""
    h = ti.max(k - ti.abs(a - b), 0.0) / k
    return ti.min(a, b) - h * h * h * k / 6.0


@ti.func
def _teardrop_r(y: ti.f32, z: ti.f32, c: ti.f32, s: ti.f32) -> ti.f32:
    """Teardrop "radius" in a (y, z) cross-section: plain distance from the
    axis above, but below the tangent points at angle `acos(c)` off the
    bottom (c, s = cos, sin of it) it's the distance along the tangent
    lines' normal. `_teardrop_r <= R` is a disc of radius R with a V keel of
    faces at that angle from horizontal hanging under it, apex R / c below
    the axis. Lipschitz 1, like a radius. Pass -y for a pointed roof."""
    r = ti.Vector([y, z]).norm()
    t = r
    if -y > r * c:
        t = ti.abs(z) * s - y * c
    return t


@ti.func
def _capped_cylinder(d_radial: ti.f32, d_axial: ti.f32) -> ti.f32:
    """Exact SDF of a finite cylinder from its two slab distances."""
    return (ti.min(ti.max(d_radial, d_axial), 0.0)
            + ti.Vector([ti.max(d_radial, 0.0), ti.max(d_axial, 0.0)]).norm())


@ti.func
def _slab(x: ti.f32, lo: ti.f32, hi: ti.f32) -> ti.f32:
    """Signed distance to the slab lo <= x <= hi."""
    return ti.abs(x - 0.5 * (lo + hi)) - 0.5 * (hi - lo)


@ti.func
def _hex_prism(u: ti.f32, v: ti.f32, axial: ti.f32, apothem: ti.f32, half_len: ti.f32) -> ti.f32:
    """SDF of a hexagonal prism (a nut) from its cross-section coordinates
    (u, v), its axial offset from the prism's middle, its apothem (half the
    width across flats) and half its length. The flats face ±v; corners
    point along ±u."""
    k = ti.Vector([-0.8660254, 0.5, 0.57735])
    c = ti.abs(ti.Vector([u, v]))
    c -= 2.0 * ti.min(k.x * c.x + k.y * c.y, 0.0) * ti.Vector([k.x, k.y])
    edge = ti.math.clamp(c.x, -k.z * apothem, k.z * apothem)
    d_r = (c - ti.Vector([edge, apothem])).norm() * ti.math.sign(c.y - apothem)
    return _capped_cylinder(d_r, ti.abs(axial) - half_len)


@ti.func
def _nut_chamfer(r: ti.f32, axial: ti.f32, half_len: ti.f32, boss_r: ti.f32, slope: ti.f32) -> ti.f32:
    """The cone that chamfers a nut's inner face (axial = -half_len; axial
    grows outward, away from the body) down to its boss: radius `boss_r`
    at that face, growing by `slope` per unit outward."""
    return (r - boss_r - (axial + half_len) * slope) / ti.sqrt(1.0 + slope * slope)


@ti.func
def _chamfered_nut(u: ti.f32, v: ti.f32, axial: ti.f32, apothem: ti.f32, half_len: ti.f32,
                   boss_r: ti.f32, slope: ti.f32) -> ti.f32:
    """A `_hex_prism` nut whose inner face is chamfered down to its boss
    by `_nut_chamfer`. Its outer face stays flat: it's the fitting's end."""
    r = ti.Vector([u, v]).norm()
    return ti.max(_hex_prism(u, v, axial, apothem, half_len),
                  _nut_chamfer(r, axial, half_len, boss_r, slope))


@ti.data_oriented
class _Seal:
    """Plugs that fill the core's closed cells with wall.

    The core's two fluids are thresholds of one blended, biased gyroid
    field, clipped to the core. That can leave a pocket of one fluid with
    no way to its own port: a sealed cell, which would trap unfused powder
    and be dead volume to the flow. Which pockets appear depends on every
    dimension, so they're found at build time (`_seal_closed_cells`) and
    each is plugged: inside a sphere round it, that fluid's side of the
    field is capped at the wall level, easing off over `band` outside it.
    The other fluid is untouched.

    The plugs are runtime data (a small Taichi field), shared by the four
    parts, so the scan can re-check the sealed field without recompiling.
    """

    MAX = 32

    def __init__(self, level: float, band: float = 2.0):
        self.level, self.band = level, band
        self.sphere = ti.Vector.field(4, ti.f32, shape=self.MAX)   # centre (local), radius
        self.sign = ti.field(ti.f32, shape=self.MAX)               # +1 a cold pocket, -1 a hot one
        self.count = ti.field(ti.i32, shape=())
        self.plugs: list[tuple[float, float, float, float, float]] = []

    def set(self, plugs):
        if len(plugs) > self.MAX:
            raise RuntimeError(f"{len(plugs)} sealed cells to plug; at most {self.MAX}")
        self.plugs = list(plugs)
        sph = np.zeros((self.MAX, 4), np.float32)
        sgn = np.zeros(self.MAX, np.float32)
        for i, (x, y, z, r, sign) in enumerate(self.plugs):
            sph[i], sgn[i] = (x, y, z, r), sign
        self.sphere.from_numpy(sph)
        self.sign.from_numpy(sgn)
        self.count[None] = len(self.plugs)

    def lipschitz(self, bias: float) -> float:
        return 1.5 * bias / self.band

    @ti.func
    def apply(self, q: ti.math.vec3, val: ti.f32) -> ti.f32:
        bias = 1.6 + self.level
        for i in range(self.count[None]):
            c = self.sphere[i]
            d = (q - ti.Vector([c.x, c.y, c.z])).norm() - c.w
            # sign +1: min(val, cap); sign -1: max(val, -cap). Branch-free,
            # since this is inlined wherever the field is.
            sg = self.sign[i]
            val = sg * ti.min(sg * val, self.level + bias * _smoothstep(0.0, self.band, d))
        return val


@ti.kernel
def _scan_core(part: ti.template(), nx: int, ny: int, nz: int, x0: float, y0: float, z0: float,
               h: float, out: ti.types.ndarray(dtype=ti.u8, ndim=3)):
    """Classify voxel centres (local frame) of the core's space: bit 1 hot,
    bit 2 cold, bit 4 inside a port's pinned ownership zone (which the
    port opens into). 0 is wall, housing or outside the core. The wall and
    housing are grown by 0.05 mm, as in the tests' closed-cell check, so
    space can't slip through a thin stretch of wall between voxels."""
    grow = 0.05
    for i, j, k in ti.ndrange(nx, ny, nz):
        q = ti.Vector([x0 + (i + 0.5) * h, y0 + (j + 0.5) * h, z0 + (k + 0.5) * h])
        env = part._envelope(q)
        code = ti.u8(0)
        if env < -0.02 - grow:   # the wall stops 0.02 short of the housing
            v = part._field(q, env)
            if (ti.abs(v) - part.level) * part.inv_lipschitz < grow:
                code = ti.u8(0)
            elif v < 0.0:
                code = ti.u8(1)
                d_hot = (ti.Vector([ti.abs(q.x), q.y, q.z]) - ti.Vector([part.half_len, 0.0, 0.0])).norm()
                if d_hot < part.hot_own_in:
                    code |= ti.u8(4)
            else:
                code = ti.u8(2)
                if part._cold_zone(q) <= 0.0:
                    code |= ti.u8(4)
        out[i, j, k] = code


def _seal_closed_cells(part: "HeatExchangerPart", seal: _Seal, h: float = 0.2, rounds: int = 3):
    """Find the core's sealed cells and plug them (see _Seal). A pocket of
    one fluid is sealed if no path through that fluid reaches its port's
    ownership zone. Re-scans after plugging, in case a plug cut a pocket
    off a neighbour. Returns the plugs, as (x, y, z, radius, sign)."""
    from scipy import ndimage
    lo = np.array([-(part.half_len + 1.0), -(part.reach + 1.0), -(part.reach + 1.0)])
    n = np.ceil(-2.0 * lo / h).astype(int)
    grid = np.zeros(n, np.uint8)
    plugs = []
    for _ in range(rounds):
        _scan_core(part, int(n[0]), int(n[1]), int(n[2]), *map(float, lo), h, grid)
        # One labelling for both fluids: grown apart by the wall, hot and
        # cold voxels never touch, so every region is one fluid.
        fluid = grid & 3
        lab, count = ndimage.label(fluid, structure=np.ones((3, 3, 3)))
        reached = np.zeros(count + 1, bool)
        reached[np.unique(lab[(grid & 4) != 0])] = True
        found = []
        for c, box in enumerate(ndimage.find_objects(lab), start=1):
            if reached[c] or box is None:
                continue
            idx = np.argwhere(lab[box] == c) + [sl.start for sl in box]
            pts = lo + (idx + 0.5) * h
            centre = pts.mean(0)
            r = float(np.linalg.norm(pts - centre, axis=1).max()) + h
            sign = 1.0 if fluid[tuple(idx[0])] == 2 else -1.0
            found.append((*map(float, centre), r, sign))
        if not found:
            return plugs
        plugs += found
        seal.set(plugs)
    raise RuntimeError(f"closed cells left after {rounds} rounds of sealing")


@ti.data_oriented
class HeatExchangerPart(GeometryObject):
    """One part of the gyroid heat exchanger: hot fluid, cold fluid, wall or
    housing, selected by `part`.

    `direct_sdf = True` opts into the renderer's direct `.SDF(p)` dispatch
    (see `SceneRenderer._is_grid_backed`). Every dimension is a plain Python
    float, so it's folded into the kernel as a compile-time constant.
    """

    direct_sdf = True

    def __init__(self, part: int, spec: _Spec, ref_shell: bool = False, mount: bool = True,
                 seal: "_Seal | None" = None, **kwargs):
        super().__init__(**kwargs)
        s = spec
        self.part = part
        # Plugs that fill sealed pockets of the core with wall (see _Seal).
        self.seal = seal
        self.sealed = seal is not None
        self.spec = spec
        # Measurement aid: the housing as a plain round shell on its
        # mounting plate, with no keels, saddle feet or rib. What's left out
        # is the printing support (see Tests/measure_hx_support.py); the
        # plate is there to bolt the part down, so it isn't counted.
        # `mount=False` also drops the plate, so the difference between the
        # two reference shells is the mount's own volume.
        self.ref_shell = 1 if ref_shell else 0
        self.mount = 1 if mount else 0
        self.y0 = s.y0
        self.center = ti.Vector([0.0, s.y0, 0.0])

        # Geometry constants, copied flat for the @ti.func bodies.
        self.half_len, self.plenum_r, self.waist_r = s.half_len, s.plenum_r, s.waist_r
        self.hot_r, self.cold_r, self.wall = s.hot_r, s.cold_r, s.wall
        self.xp, self.collar_end, self.hot_pipe_end = s.xp, s.collar_end, s.hot_pipe_end
        self.cold_z, self.cold_mouth_y = s.cold_z, s.cold_mouth_y
        self.boss_end, self.cold_pipe_end = s.boss_end, s.cold_pipe_end
        self.level, self.cutaway = s.level, 1 if s.cutaway else 0
        self.edge_round = max(s.edge_round, 1e-3)
        self.skin_band = float(s.skin_band)
        # Fittings.
        self.hot_boss_r, self.cold_boss_r = s.hot_r + s.fit_wall, s.cold_r + s.fit_wall
        self.hot_nut_apothem, self.hot_nut_half = s.hot_nut_apothem, s.hot_nut_half
        self.hot_nut_mid, self.hot_chamfer = s.hot_nut_mid, s.hot_chamfer
        self.cold_nut_apothem, self.cold_nut_half = s.cold_nut_apothem, s.cold_nut_half
        self.cold_nut_mid, self.cold_chamfer = s.cold_nut_mid, s.cold_chamfer
        self.hot_roof, self.flare_y = s.hot_roof, s.flare_y
        self.boss_blend = s.boss_blend
        # Printed overhang angle: its cos / sin for the teardrop keels, and
        # 1/tan for the cold bosses' prop cones.
        self.keel_c, self.keel_s = math.cos(s.print_angle), math.sin(s.print_angle)
        self.flare_k = 1.0 / math.tan(s.print_angle)
        # Base flange.
        self.base_top, self.flange_t = s.base_top, s.flange_t
        self.spine_half, self.rib_half = s.spine_half, s.rib_half
        self.bolt_x, self.bolt_z, self.bolt_r = s.bolt_x, s.bolt_z, s.bolt_r
        self.cbore_r, self.boss_r, self.boss_h = s.cbore_r, s.boss_r, s.boss_h
        self.plate_hx, self.plate_hz, self.plate_round = s.plate_hx, s.plate_hz, s.plate_round
        self.gusset_t = s.gusset_t
        self.gusset_rise = math.tan(s.print_angle)
        # Lightening windows: the plate is a frame, a rim round two windows
        # (one each side of the rib) between the beams that carry the bolt
        # lines. The saddle feet stand on those beams: they land 10 mm
        # either side of x = +-xp, so the windows stop short of them, or the
        # feet would hang over a hole.
        self.win_hx = s.bolt_x - s.boss_r - 4.0
        self.win_z0, self.win_z1 = s.rib_half + 3.0, s.plate_hz - 8.0
        self.win_round = 5.0
        # Each hot nut's keel (faces through its lower side corners) is
        # trimmed by the nut's chamfer cone, except in a pad one wall thick
        # at the nut's outer face, where it's left whole down to its apex.
        # Trimmed there too, its bottom would be a shallow arc of the cone,
        # wider than the rib: a flat edge hanging off the rib's sides.
        self.nut_pad = s.hot_nut_half - s.wall
        a = s.hot_nut_apothem
        nut_apex = -(a * self.keel_s + 0.5 * a / _COS30 * self.keel_c) / self.keel_c
        # The rib's end: its underside leaves the bed at `foot_end`, the end
        # of the flange's spine, and rises at the print angle to the hot
        # fitting's lowest point, at its outer end: the pad's apex, or the
        # collar keel's if that's lower.
        self.rib_rise = math.tan(s.print_angle)
        fitting_low = min(-self.hot_boss_r / self.keel_c, nut_apex)
        self.foot_end = s.collar_end - (fitting_low - (s.base_top - s.flange_t)) / self.rib_rise

        # Mouth fillets: each port's bore blends into the core over a
        # fraction of its radius.
        self.cold_blend, self.hot_blend = 0.4 * s.cold_r, 0.4 * s.hot_r

        # Core envelope: sin² ramp from the waist out to the plenums, then
        # an elliptical dome from the plenum down onto the hot port.
        self.dome_a = s.half_len - s.xp
        self.dome_b = s.plenum_r - s.hot_r
        slope = (s.plenum_r - s.waist_r) * math.pi / (2.0 * s.xp)
        self.mid_lipschitz = 1.0 / math.sqrt(1.0 + slope * slope)

        # Cold headers: in the profile plane (|x| - xp, rho - plenum_r) a
        # rhombus with tips on the rho axis, tip half-angle 90° -
        # header_angle, so its flanks are at header_angle from horizontal
        # where the header runs over the top (and under the bottom) of the
        # core. Its outer half stands proud of the core; the inner half is
        # inside it. Outside, the header is filleted onto the barrel and
        # domes over `header_blend` (wide, so the collar flows into them),
        # and its ridge is rounded over `header_round`.
        self.header_h, self.reach = s.header_h, s.reach
        self.header_cos, self.header_sin = math.sin(s.header_angle), math.cos(s.header_angle)
        self.header_blend = 1.5 * s.header_h
        self.header_round = s.header_h
        # Inside, where each header's cavity meets the core's, the edge is
        # filleted over this. Any wider and the fillet's upper half (over
        # the open header, with no gyroid wall under it) flattens past the
        # print angle: 0.5 cold_r fails the self-supporting check, 0.4
        # passes, so 0.35 keeps a margin.
        self.join_round = 0.35 * s.cold_r

        # Cold ownership. The full-cold zone is each cold port's bore, down
        # to the equator, and each header, plus a thin layer of the core
        # under it (`header_dip`) so the header opens straight onto the
        # core's cold channels all round. The header is open channel: its
        # ceilings are its own flanks, at the print angle.
        self.bore_own_r = 1.35 * s.cold_r
        self.header_dip = 0.3 * s.cold_r
        self.cold_fade = 0.75 * s.cold_r
        # The zone's own corners and edges (the header rhombus, where it meets
        # the dip cylinder, where the bores join it) are rounded over this.
        # The bias fades out across the zone's distance field, so any crease
        # in that field becomes a crease in the cold fluid's surface where the
        # manifold meets the lattice. Rounded, it can only grow by k/6.
        self.zone_round = 0.5 * s.cold_r

        # Graded gyroid: fine cells in the bulk, twice the size around the
        # cold ownership zones, blended over [grade_in, grade_out] from them.
        self.freq = 2.0 * math.pi / s.period
        self.grade_in, self.grade_out = 0.25 * s.plenum_r, 0.7 * s.plenum_r

        # Ownership bias. BIAS > max|gyroid| (1.5) + level, so inside the
        # full zones the field is pinned fully to one fluid. The hot zone
        # holds the hot pipe's end, roof and mouth fillet included.
        self.bias = 1.6 + s.level
        self.hot_own_in, self.hot_own_out = 1.3 * s.hot_r, 2.3 * s.hot_r

        # Field → distance scale: a conservative Lipschitz bound. Gyroid
        # gradient ≤ ~2·freq; each smoothstep term adds its peak slope
        # (1.5 / width) times its amplitude.
        lip = (2.0 * self.freq
               + 1.5 * 3.0 / (self.grade_out - self.grade_in)
               + 1.5 * self.bias / self.cold_fade
               + 1.5 * self.bias / (self.hot_own_out - self.hot_own_in)
               + (1.5 * 1.5 / self.skin_band if self.skin_band > 0.0 else 0.0))
        # A seal plug caps the field (min / max), so it can only raise the
        # bound to its own slope.
        if seal is not None:
            lip = max(lip, seal.lipschitz(self.bias))
        self.inv_lipschitz = 1.0 / lip

        # Local-frame AABB for the BVH (re-offset by `center` there). The
        # cold ports sit one each side in z, so the box is symmetric in z.
        core_r = s.reach
        cold_reach = s.cold_z + s.cold_nut_apothem / _COS30 + 0.5
        if part == _HOUSING:
            rz = max(core_r, s.hot_nut_apothem, s.plate_hz, s.spine_half, cold_reach)
            self.bounds_min = (-max(s.collar_end, s.plate_hx) - 0.5,
                               s.base_top - s.flange_t - 0.5, -rz - 0.5)
            self.bounds_max = (-self.bounds_min[0], s.boss_end + 0.5, rz + 0.5)
        else:
            top = s.cold_pipe_end if part == _COLD else core_r
            self.bounds_min = (-s.hot_pipe_end, -core_r, -core_r)
            self.bounds_max = (s.hot_pipe_end, top, core_r)

    # --- building blocks -------------------------------------------------

    @ti.func
    def _header(self, ax: ti.f32, rho: ti.f32, smooth: ti.f32) -> ti.f32:
        """Signed distance to a cold header's rhombic section (see __init__),
        from the axial distance |x| and a radius `rho`.

        With smooth = 0 it's crisp (the cavity: its apex stays pointed). With
        smooth = 1 it's for the outer skin: the ridge is rounded over
        `header_round`, and the flanks move out by the depth the rounding
        takes off, so the rounding only adds to the wall there. The
        section's side corners (on the core's surface, inside the body)
        are rounded too, so they can't crease the wide outer fillet.
        """
        a = (ax - self.xp) * self.header_cos
        b = (rho - self.plenum_r) * self.header_sin
        flanks = ti.abs(a)
        sides = ti.abs(b)
        if smooth > 0.0:
            flanks = _smooth_max(a, -a, self.header_round) - self.header_round / 6.0
            sides = _smooth_max(b, -b, self.header_blend)
        return flanks + sides - self.header_h * self.header_sin

    @ti.func
    def _profile(self, ax: ti.f32, rho: ti.f32) -> ti.f32:
        """Signed distance (conservative) to the inner surface of the core
        and its cold headers, from the axial distance |x| and a radius
        `rho`. Inside, each header meets the core over a small fillet
        (`join_round`), so the manifold flows into the lattice instead of
        meeting it at a sharp edge. It stays small: a wide one would blend
        the header's print-angle flanks down into the core's ceiling through
        slopes too shallow to print, with no gyroid wall under them."""
        return _smooth_min(self._core_profile(ax, rho), self._header(ax, rho, 0.0), self.join_round)

    @ti.func
    def _outer_profile(self, ax: ti.f32, rho: ti.f32) -> ti.f32:
        """As `_profile`, but with each header filleted onto the barrel and
        its ridge rounded: the housing's outer skin is this minus a wall.
        The fillet only adds material to the concave outer corner, so the
        wall there is never thinner than a wall, and nor does rounding the
        ridge thin it (see `_header`). Round the top, both face up; round
        the bottom, they're inside the keel.
        (Inside, the header's apex stays pointed: rounded, it'd be a flat
        ceiling.)"""
        return _smooth_min(self._core_profile(ax, rho), self._header(ax, rho, 1.0),
                           self.header_blend)

    @ti.func
    def _core_profile(self, ax: ti.f32, rho: ti.f32) -> ti.f32:
        """Signed distance (conservative) to the core's inner surface."""
        d = 0.0
        if ax <= self.xp:
            s = ti.sin(0.5 * ti.math.pi * ax / self.xp)
            r = self.waist_r + (self.plenum_r - self.waist_r) * s * s
            d = (rho - r) * self.mid_lipschitz
        else:
            # Quarter-ellipse dome centred on (x = xp, rho = hot_r). Clamping
            # rho at hot_r extends it into a flat end face across the port.
            e = ti.Vector([(ax - self.xp) / self.dome_a,
                           ti.max(rho - self.hot_r, 0.0) / self.dome_b])
            d = (e.norm() - 1.0) * ti.min(self.dome_a, self.dome_b)
        return d

    @ti.func
    def _envelope(self, q: ti.math.vec3) -> ti.f32:
        return self._profile(ti.abs(q.x), ti.Vector([q.y, q.z]).norm())

    @ti.func
    def _keel_r(self, y: ti.f32, z: ti.f32) -> ti.f32:
        """Teardrop radius with a printable keel underneath."""
        return _teardrop_r(y, z, self.keel_c, self.keel_s)

    @ti.func
    def _keel_outer(self, y: ti.f32, z: ti.f32) -> ti.f32:
        """The housing's outer teardrop radius (a plain radius in the
        reference shell)."""
        d = 0.0
        if ti.static(self.ref_shell):
            d = ti.sqrt(y * y + z * z)
        else:
            d = self._keel_r(y, z)
        return d

    @ti.func
    def _cold_local(self, q: ti.math.vec3, side: ti.f32) -> ti.math.vec3:
        """`q` in one cold port's frame: origin on its axis at y = 0, with
        its tangential offset along +z. side = 1 is the front-right inlet;
        side = -1 the back-left outlet.

        Seen from above, the two cold ports sit diagonally opposite: the
        outlet is the inlet turned 180° about the vertical (Y) axis. So one
        port's formulas serve both, evaluated in each port's frame and
        combined with min. (Not by folding space onto one port: a fold
        switching sides at x = 0 would measure the far port from points
        nearer the other one, overestimating the distance.)
        """
        return ti.Vector([side * q.x - self.xp, q.y, side * q.z - self.cold_z])

    @ti.func
    def _cold_port_at(self, u: ti.math.vec3, radius: ti.f32, y_lo: ti.f32, y_hi: ti.f32) -> ti.f32:
        return _capped_cylinder(ti.Vector([u.x, u.z]).norm() - radius, _slab(u.y, y_lo, y_hi))

    @ti.func
    def _cold_port(self, q: ti.math.vec3, radius: ti.f32, y_lo: ti.f32, y_hi: ti.f32) -> ti.f32:
        return ti.min(self._cold_port_at(self._cold_local(q, 1.0), radius, y_lo, y_hi),
                      self._cold_port_at(self._cold_local(q, -1.0), radius, y_lo, y_hi))

    @ti.func
    def _hot_port(self, q: ti.math.vec3, radius: ti.f32, x_lo: ti.f32, x_hi: ti.f32) -> ti.f32:
        d_r = ti.Vector([q.y, q.z]).norm() - radius
        return _capped_cylinder(d_r, _slab(ti.abs(q.x), x_lo, x_hi))

    @ti.func
    def _hot_bore(self, q: ti.math.vec3, radius: ti.f32, roof: ti.f32, x_lo: ti.f32, x_hi: ti.f32) -> ti.f32:
        """A hot port bore with a printable truncated-teardrop roof."""
        d_r = ti.max(self._keel_r(-q.y, q.z) - radius, q.y - roof)
        return _capped_cylinder(d_r, _slab(ti.abs(q.x), x_lo, x_hi))

    @ti.func
    def _hot_nut(self, q: ti.math.vec3) -> ti.f32:
        # u = y: a corner points straight down. A hex's faces either side
        # of a corner are only 30° from horizontal, so below its two side
        # corners the nut carries a keel of print-angle faces, which lands
        # on the rib. The inner chamfer cone, steep enough to print on this
        # horizontal axis, trims the keel like the rest of the nut, except
        # in a pad at the outer end (see `nut_pad`), where the keel runs
        # whole down to its apex on the rib. The outer end is flat, flush
        # with the nut's outer face.
        u, v, axial = q.y, q.z, ti.abs(q.x) - self.hot_nut_mid
        a = self.hot_nut_apothem
        side_y = -0.5 * a / _COS30  # height of the two lower side corners
        keel = ti.max(ti.max(ti.abs(v) * self.keel_s - u * self.keel_c
                             - (a * self.keel_s - side_y * self.keel_c), u - side_y),
                      ti.abs(axial) - self.hot_nut_half)
        nut = _chamfered_nut(u, v, axial, a, self.hot_nut_half, self.hot_boss_r, self.hot_chamfer)
        cone = _nut_chamfer(ti.Vector([u, v]).norm(), axial, self.hot_nut_half,
                            self.hot_boss_r, self.hot_chamfer)
        return ti.min(nut, ti.max(keel, ti.min(cone, self.nut_pad - axial)))

    @ti.func
    def _cold_nut(self, q: ti.math.vec3) -> ti.f32:
        d = 1e9
        for k in ti.static(range(2)):
            u = self._cold_local(q, 1.0 - 2.0 * k)
            d = ti.min(d, _chamfered_nut(u.x, u.z, u.y - self.cold_nut_mid, self.cold_nut_apothem,
                                         self.cold_nut_half, self.cold_boss_r, self.cold_chamfer))
        return d

    @ti.func
    def _cold_boss(self, q: ti.math.vec3) -> ti.f32:
        """The cold ports' bosses, each propped from below by a cone at the
        print angle that grows out of the plenum wall: the tangential boss
        overhangs the plenum, so a flat-bottomed one would need support."""
        d = 1e9
        for k in ti.static(range(2)):
            u = self._cold_local(q, 1.0 - 2.0 * k)
            r = ti.Vector([u.x, u.z]).norm()
            cone = (r - (u.y - self.flare_y) * self.flare_k) / ti.sqrt(1.0 + self.flare_k * self.flare_k)
            # The crease where the boss meets its prop cone is rounded off.
            d = ti.min(d, ti.max(_smooth_max(r - self.cold_boss_r, cone, self.boss_blend),
                                 u.y - self.boss_end))
        return d

    @ti.func
    def _flange(self, q: ti.math.vec3, body: ti.f32) -> ti.f32:
        """The mounting plate: a rounded rectangle on the bed with two
        lightening windows, a counterbored boss at each corner, and a
        gusset from each boss up into its plenum's keel. Everything is
        filleted together. The underside is the print bed; every other
        face is vertical or faces up, so it prints without support.
        `body` is the housing's outer solid: the gussets stop a wall inside
        it, so they never reach the cavity (and, in the cutaway, stand under
        the cut keel as webs)."""
        ax, az = ti.abs(q.x), ti.abs(q.z)
        bed, top = self.base_top - self.flange_t, self.base_top
        # Plate: a rounded rectangle whose corners are concentric with the
        # bolt holes, with its top edge chamfered.
        c = ti.Vector([ti.max(ax - self.plate_hx + self.plate_round, 0.0),
                       ti.max(az - self.plate_hz + self.plate_round, 0.0)])
        plan = c.norm() - self.plate_round + ti.min(
            ti.max(ax - self.plate_hx, az - self.plate_hz) + self.plate_round, 0.0)
        plate = _capped_cylinder(plan, _slab(q.y, bed, top))
        plate = ti.max(plate, (plan + q.y - top + 1.0) * 0.7071)
        # Lightening windows (see __init__).
        r = self.win_round
        wz = ti.abs(az - 0.5 * (self.win_z0 + self.win_z1)) - 0.5 * (self.win_z1 - self.win_z0)
        e = ti.Vector([ti.max(ax - self.win_hx + r, 0.0), ti.max(wz + r, 0.0)])
        plate = ti.max(plate, r - e.norm() - ti.min(ti.max(ax - self.win_hx, wz) + r, 0.0))
        # Bosses, and gussets in their plane (x = +-bolt_x) running in to
        # the body: each starts at its boss's inner edge (buried a wall into
        # it, so it stays clear of the screw head and the driver), and its
        # top edge rises inward from the boss top at the print angle until
        # it's buried in the keel.
        r_bolt = ti.Vector([ax - self.bolt_x, az - self.bolt_z]).norm()
        boss = _capped_cylinder(r_bolt - self.boss_r, _slab(q.y, bed, top + self.boss_h))
        z0 = self.bolt_z - self.boss_r
        gusset = ti.max(ti.max(ti.abs(ax - self.bolt_x) - 0.5 * self.gusset_t, az - z0 - self.wall),
                        _slab(q.y, bed, top + 30.0))
        gusset = ti.max(gusset, (q.y - top - self.boss_h - (z0 - az) * self.gusset_rise)
                        / ti.sqrt(1.0 + self.gusset_rise * self.gusset_rise))
        gusset = ti.max(gusset, -body - self.wall)
        d = _smooth_min(_smooth_min(plate, boss, self.wall), gusset, self.wall)
        d = ti.max(d, bed - q.y)  # the fillets mustn't reach under the bed
        # Bolt hole through, and the counterbore down to the plate top.
        hole = ti.min(r_bolt - self.bolt_r, ti.max(r_bolt - self.cbore_r, top - q.y))
        return ti.max(d, -hole)

    @ti.func
    def _rib(self, q: ti.math.vec3) -> ti.f32:
        """A rib under the keels from end to end: where a keel's apex is
        above the base (the waist, domes, collars and nuts) it carries it
        down to the flange, and through it to the bed. Its top is buried
        inside the part. From `foot_end`, the end of the flange's spine,
        its underside rises at the print angle to meet the hot fitting's
        lowest point at its end."""
        ax, az = ti.abs(q.x), ti.abs(q.z)
        bed = self.base_top - self.flange_t
        rib = ti.max(ti.max(az - self.rib_half, ax - self.collar_end), _slab(q.y, bed, 0.0))
        rib = ti.max(rib, (bed + (ax - self.foot_end) * self.rib_rise - q.y)
                     / ti.sqrt(1.0 + self.rib_rise * self.rib_rise))
        return rib

    @ti.func
    def _gyroid(self, q: ti.math.vec3, freq: ti.f32) -> ti.f32:
        s = q * freq
        return (ti.sin(s.x) * ti.cos(s.y) + ti.sin(s.y) * ti.cos(s.z)
                + ti.sin(s.z) * ti.cos(s.x))

    @ti.func
    def _cold_zone(self, q: ti.math.vec3) -> ti.f32:
        """Conservative distance outside the full-cold ownership zones: each
        cold bore (down to the equator) and each header, dipping a little
        into the core under it.

        Every max/min/abs here is a rounded one: the ownership bias fades
        out over this field, so a crease in it shows up as a crease in the
        cold fluid where the manifold meets the lattice. Each rounded max
        has its overshoot (at most k/6) taken off, so every rounding only
        grows the zone. The full-cold zone still covers the whole header
        and bore, so a hot channel can never open into the manifold.
        """
        k = self.zone_round
        c = k / 6.0
        rho = ti.Vector([q.y, q.z]).norm()
        a = (ti.abs(q.x) - self.xp) * self.header_cos
        b = (rho - self.plenum_r) * self.header_sin
        header = (_smooth_max(a, -a, k) - c) + (_smooth_max(b, -b, k) - c) - self.header_h * self.header_sin
        d_ring = _smooth_max(header, self.plenum_r - self.header_dip - rho, k) - c
        d_bore = 1e9
        for i in ti.static(range(2)):
            u = self._cold_local(q, 1.0 - 2.0 * i)
            d_bore = _smooth_min(d_bore, ti.Vector([u.x, ti.max(-u.y, 0.0), u.z]).norm() - self.bore_own_r, k)
        return ti.max(_smooth_min(d_ring, d_bore, k), 0.0)

    @ti.func
    def _field(self, q: ti.math.vec3, env: ti.f32) -> ti.f32:
        """The partition field: < -level hot, > +level cold, else wall.
        `env` is the distance to the core's surface (negative inside)."""
        d_cold = self._cold_zone(q)
        d_hot = (ti.Vector([ti.abs(q.x), q.y, q.z])
                 - ti.Vector([self.half_len, 0.0, 0.0])).norm()

        grade = 1.0 - _smoothstep(self.grade_in, self.grade_out, d_cold)
        val = ti.math.mix(self._gyroid(q, self.freq), self._gyroid(q, 0.5 * self.freq), grade)
        if ti.static(self.skin_band > 0.0):
            # A wall skin against the housing: the gyroid fades to zero
            # (wall) over `skin_band` inside the core's surface. Clipping a
            # gyroid to the core cuts off slivers of channel whose way into
            # the labyrinth runs outside the core: sealed pockets that would
            # trap powder. The skin fills them with wall. The ownership
            # biases below still pin the ports' mouths and the headers to
            # their fluids, right up to the surface.
            val *= _smoothstep(0.0, self.skin_band, -env)
        val += self.bias * (1.0 - _smoothstep(0.0, self.cold_fade, d_cold))
        val -= self.bias * (1.0 - _smoothstep(self.hot_own_in, self.hot_own_out, d_hot))
        if ti.static(self.sealed):
            val = self.seal.apply(q, val)
        return val

    # --- the part itself -------------------------------------------------

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p - self.center
        env = self._envelope(q)
        d = 0.0
        if ti.static(self.part == _HOUSING):
            # The core plus both ports' bores, each filleted into it. The
            # cold bores run down to the equator, where their outer wall
            # meets the plenum wall tangentially.
            cavity = _smooth_min(
                _smooth_min(env, self._cold_port(q, self.cold_r, 0.0, self.boss_end + 1.0),
                            self.cold_blend),
                self._hot_bore(q, self.hot_r, self.hot_roof, 0.0, self.collar_end + 1.0),
                self.hot_blend)
            # Barrel, domes and hot collars all get a teardrop keel; the
            # barrel's is cut off at the base, where it forms the saddle
            # feet under the plenums.
            ax = ti.abs(q.x)
            keel = self._keel_outer(q.y, q.z)
            body = self._outer_profile(ax, keel) - self.wall
            if ti.static(not self.ref_shell):
                body = ti.max(body, self.base_top - self.flange_t - q.y)
            collar = _capped_cylinder(keel - self.hot_boss_r, _slab(ax, 0.0, self.collar_end))
            # Every port's boss or collar is filleted into the body, by the
            # same small radius.
            body = _smooth_min(_smooth_min(body, self._cold_boss(q), self.boss_blend),
                               collar, self.boss_blend)
            fittings = ti.min(self._hot_nut(q), self._cold_nut(q))
            solid = ti.min(body, fittings)
            if ti.static(not self.ref_shell):
                solid = ti.min(solid, self._rib(q))
            d = ti.max(solid, -cavity)
            flange = self._flange(q, body)
            if ti.static(self.cutaway):
                # Keep the -Z half (away from the camera). The tangential
                # cold ports sit off the cut, one in each half, so their
                # fittings are instead sectioned through their own axis:
                # inside a column around each one, the section steps out to
                # the port's axis (z = +cold_z, the front inlet, whose back
                # half is kept) or back to it (z = -cold_z, the rear outlet,
                # whose front half is cut away to show its bore).
                col_r = self.cold_nut_apothem / _COS30 + 1.0
                col_lo, col_hi = self.cold_mouth_y - self.cold_boss_r - 1.0, self.boss_end + 1.0
                front = self._cold_port_at(self._cold_local(q, 1.0), col_r, col_lo, col_hi)
                back = self._cold_port_at(self._cold_local(q, -1.0), col_r, col_lo, col_hi)
                keep = ti.min(q.z, ti.max(q.z - self.cold_z, front))
                keep = ti.max(keep, -ti.max(back, -self.cold_z - q.z))
                d = ti.max(d, keep)
            # The mounting plate stays whole even in the cutaway: it's under
            # everything, so it hides nothing, and it shows the part
            # standing on its full bolt-down base, gussets and all.
            # Filleted onto the body; the fillet mustn't reach into the
            # cavity or under the bed.
            if ti.static(self.mount):
                d = ti.max(_smooth_min(d, flange, self.wall), -cavity)
            d = ti.max(d, self.base_top - self.flange_t - q.y)
        else:
            v = self._field(q, env)
            # Fluids stop a hair short of the housing so their surfaces
            # don't z-fight with its inner wall, and their channel edges are
            # rounded inward there (cosmetic: the glass wall stays flush
            # with the housing, so the seal is unchanged). This gives the
            # core its sculpted look instead of a flat cut.
            env_f = env + 0.02
            if ti.static(self.part == _HOT):
                d = _smooth_max((v + self.level) * self.inv_lipschitz, env_f, self.edge_round)
                # A round pipe from the dome's end face (within the hot
                # ownership zone) out through the fitting. It sits in the
                # bore's round part; the bore's teardrop roof above it is
                # only there for printing.
                pipe = self._hot_port(q, self.hot_r * 0.98, self.half_len - 0.05 * self.hot_r,
                                      self.hot_pipe_end)
                d = _smooth_min(d, pipe, self.hot_blend)
            elif ti.static(self.part == _COLD):
                d = _smooth_max((self.level - v) * self.inv_lipschitz, env_f, self.edge_round)
                d = _smooth_min(d, self._cold_port(q, self.cold_r * 0.98, 0.0, self.cold_pipe_end),
                                self.cold_blend)
            else:  # wall
                d = ti.max((ti.abs(v) - self.level) * self.inv_lipschitz, env_f)
        return d


def build_heat_exchanger_objects(
    length: float = 100.0,
    diameter: float = 48.0,
    waist_ratio: float = 0.72,
    hot_port_ratio: float = 0.36,
    cold_port_ratio: float = 0.24,
    cell_size: float = 7.0,
    wall_level: float = 0.3,
    housing_wall: float = 2.0,
    edge_round: float = 1.2,
    skin_band: float = 1.5,
    seal_closed_cells: bool = True,
    bolt_hole_d: float = 5.5,
    bolt_pitch: tuple[float, float] | None = None,
    flange_thickness: float = 5.0,
    self_supporting_deg: float = 45.0,
    show_wall: bool = True,
    cutaway: bool = True,
):
    """Build the graded gyroid core, its wall, the housing and the ports.

    All dimensions are in mm.

    Parameters
    ----------
    length          : core length along the flow axis (X), dome tip to dome
                      tip, excluding the hot-port collars.
    diameter        : core inner diameter at the plenums (the widest point).
    waist_ratio     : core diameter at the centre waist / `diameter`.
    hot_port_ratio  : axial hot-port diameter / `diameter`.
    cold_port_ratio : tangential cold-port diameter / `diameter`.
    cell_size       : gyroid unit-cell period in mm in the heat-transfer
                      bulk. Around the cold ports it grades up to twice this.
                      Smaller cells give more wetted area and a higher
                      pressure drop.
    wall_level      : half-thickness of the separating wall, in gyroid
                      level-set units (the level set spans about ±1.5). The
                      default 0.3 gives roughly a 0.6 mm wall at a 7 mm
                      cell: printable, and thicker than the renderer's bake
                      voxel.
    housing_wall    : housing wall thickness in mm.
    edge_round      : how far (mm) the fluid channels' edges round inward
                      where they meet the core surface. Purely cosmetic.
    skin_band       : depth (mm) over which the gyroid fades to solid wall
                      inside the core's surface, against the housing. It
                      fills the slivers of channel that clipping the
                      gyroid to the core would otherwise seal off (trapped
                      powder; see the tests' H15). 0 turns it off.
    seal_closed_cells: scan the core's field at build time for pockets of
                      either fluid that can't reach their port, and plug
                      each with wall (see `_Seal`). Needs scipy.
    bolt_hole_d     : mounting-bolt clearance hole diameter. The default
                      5.5 mm is M5 clearance. Each hole is counterbored
                      (Ø 1.7 x the hole) through a raised boss as tall as
                      the hole is wide, so a socket-head cap screw's head
                      sits flush with the boss top.
    bolt_pitch      : (along X, along Z) centre-to-centre spacing of the four
                      bolt holes, at the mounting plate's corners. Default:
                      in line with the plenums' saddle feet, and far enough
                      out that the screw heads clear the headers' ridges (the
                      body's widest point) by 2.5 mm, so they go in from
                      above.
    flange_thickness: thickness of the mounting plate.
    self_supporting_deg: the printer's self-supporting overhang angle from
                      horizontal. Exterior slopes are designed 5° steeper.
    show_wall       : include the gyroid wall, rendered as copper-coated glass.
    cutaway         : cut the housing in half lengthways (the -Z half stays)
                      so the core is visible.

    The flow axis is world X. The part stands on its base flange, on the
    print bed at Y = 0, with both cold ports pointing up (+Y).
    """
    spec = _spec(length, diameter, waist_ratio, hot_port_ratio, cold_port_ratio,
                 cell_size, wall_level, housing_wall, edge_round, skin_band, cutaway,
                 bolt_hole_d, bolt_pitch, flange_thickness, self_supporting_deg)

    # Seal the core's closed cells: find them by a scan of the field, and
    # plug each with wall. Needs scipy (to label the scan); without it the
    # core is left as it is.
    seal = None
    if seal_closed_cells:
        if importlib.util.find_spec("scipy") is None:
            print("[heat exchanger] scipy not installed: closed cells in the core are left unsealed")
        else:
            seal = _Seal(spec.level)
            seal.set([])
            _seal_closed_cells(HeatExchangerPart(_WALL, spec, seal=seal), seal)

    hot = HeatExchangerPart(_HOT, spec, seal=seal, name="Hot fluid", info={"role": "Hot circuit"})
    hot.material = _glass(**HOT_GLASS)
    cold = HeatExchangerPart(_COLD, spec, seal=seal, name="Cold fluid", info={"role": "Cold circuit"})
    cold.material = _glass(**COLD_GLASS)
    # The fluids aren't printed: leave them out of the overhang check
    # (Render tab > Printability), which then shows the housing and wall.
    hot.printed = cold.printed = False
    housing = HeatExchangerPart(_HOUSING, spec, seal=seal, name="Housing", info={"role": "Housing"})
    housing.material = Material(color=ti.Vector(list(COPPER["color"])), alpha=1.0,
                                metallic=1.0, roughness=COPPER["roughness"], ior=1.45)
    objects = [hot, cold, housing]

    if show_wall:
        wall = HeatExchangerPart(_WALL, spec, seal=seal, name="Gyroid wall",
                                 info={"role": "Heat-transfer surface"})
        wall.material = _glass(**WALL_GLASS)
        objects.append(wall)
    return objects


def build_heat_exchanger_scene(
    *,
    name: str = "Gyroid Heat Exchanger",
    res: tuple[int, int] = (1280, 720),
    theme: str = "Classic",  # FluidForm's light-background theme. "Light" is not a
                             # registered theme name and silently no-ops (see
                             # `Scene.set_theme`), leaving the background uninitialized.
    show_controls: bool = False,
    headless: bool = False,
    **geometry,
) -> Scene:
    """Create the scene for the interactive example or a render.

    Extra keyword arguments are forwarded to `build_heat_exchanger_objects`.
    """
    objects = build_heat_exchanger_objects(**geometry)
    part = objects[0]
    y0 = part.y0
    span = part.hot_pipe_end
    top = y0 + part.cold_pipe_end
    housing = next(o for o in objects if o.part == _HOUSING)

    build_volume = BuildVolume(
        center=[0.0, top * 0.5 + 1.0, 0.0],
        size=[span * 2.2, top + 4.0, max((part.plenum_r + part.wall) * 3.0,
                                         2.0 * housing.bounds_max[2] + 4.0)],
        shape="box",
        # self_supporting_deg is a slope from horizontal; the build volume
        # takes the steepest overhang from vertical.
        self_supporting_angle_deg=90.0 - geometry.get("self_supporting_deg", 45.0),
    )
    # Three-quarter view from the cut-away side and well above, looking
    # down into the core: it takes in both cold ports and the whole
    # mounting plate, with its front bolt bosses.
    camera = Camera(
        pos=(span * 1.12, y0 + span * 1.30, span * 2.08),
        target=(0.0, y0 - 10.0, 0.0),
    )
    return Scene(
        name=name,
        res=res,
        camera=camera,
        build_volume=build_volume,
        theme=theme,
        show_controls=show_controls,
        objects=objects,
        rt_enabled=False,
        headless=headless,
    )


if __name__ == "__main__":
    import fluidform
    fluidform.init()   # this module's Taichi fields are made before any FluidForm object
    renderer = build_heat_exchanger_scene(show_controls=True)
    renderer.start()
