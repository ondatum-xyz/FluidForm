"""
Advanced: Printed SCARA Arm Link (Additive-Manufacturing Showcase)
==================================================================
The inner link of a SCARA arm, from the shoulder axis to the elbow axis,
printed in AlSi10Mg by laser powder-bed fusion (LPBF). It replaces a link
built from 6061-T6 stock with the same interfaces: two hub rings milled
from bar, joined by a 50 x 30 x 3 rectangular tube.

The interfaces:
  - The axes are 200 mm apart and 56 mm deep.
  - The shoulder actuator's output flange bolts to the bottom face. It
    locates in a 42 H7 pilot bore and uses 8 x M4 on a 56 mm circle.
  - The elbow actuator's housing bolts to the same face. It locates in a
    32 H7 bore and uses 6 x M4 on a 44 mm circle.
  - Both flanges are on one face, so one face-milling setup finishes both.

A SCARA's joint axes are vertical. The link prints the way it is mounted,
standing on its bottom face, and gravity loads it along the axes.

Inside the part:
  - The beam is a house-shaped tube that tapers from 44 mm wide at the
    shoulder to 32 mm at the elbow. It has a flat base plate on the bed
    (3.5 mm as printed, 3.0 after facing), vertical sides and a 50 deg
    gable roof.
  - The sides and roof are a sandwich, 6 mm thick: two 1.5 mm skins round a
    graded BCC lattice.
  - The inside of the tube is the cable channel, which opens into both
    hollow bores. Through each hub it narrows to a 13.6 mm slot that passes
    between the bolt holes.
  - The hubs are sandwich rings as well. Solid bosses carry the tapped holes.

Against the stock-built link (`baseline()`), the report (`print_report`)
compares mass, vertical sag at the elbow, twist and in-plane stiffness. The
numbers come from the reduced-order model under "Numbers and assumptions".
With the defaults:

                      printed   stock
    mass (g)              425     753     1.8x lighter
    sag (N/mm)           4907    4599     1.07x
    twist (Nm/deg)        456     428     1.07x
    in-plane (N/mm)      3163    2097     1.51x
    yield safety           17      30

so the printed link has 1.9x the sag stiffness per gram.

It prints with no support anywhere: no printed face, inside or out, hangs out
further than 45 deg from vertical.
  - The base plate stands on the bed along its whole length.
  - The cable channel, and the lattice band round it, are roofed at 50 deg
    and floored by the base plate.
  - The hub cavities are roofed by 50 deg cones under the top face.
  - The tapped holes end in 50 deg cones, not flat.
  - The lattice is a BCC strut lattice stretched 2:1 in the build direction,
    so every strut climbs at 54.7 deg.

There are no islands: every layer stands on the one below it. A 3 mm drain
on each side of each hub goes down through the base, between the lattice's
floor nodes, so loose powder pours out and no pocket is sealed.

What it shows about the library
-------------------------------
  - `BuildVolume` with `self_supporting_angle_deg`, and the overhang overlay
    (`scene.show_overhang`). Open it with `--printed` to see the as-built
    part: nothing outside the bed contact turns red.
  - Four objects, one per material. Each is a `CustomSDF`, written once in
    WGSL for the renderer and once in NumPy, with a declared Lipschitz bound:
      * the skin: the outer solid minus its holes and minus the lattice cavity
      * the core: the graded lattice, clipped to the cavity
      * two unprinted reference parts on the finished link: the actuators
        and the cable loom
  - The same parts as built (`machined=False`) and as finished
    (`machined=True`, with the face and bores machined).
  - Load-graded infill in closed form: the struts are 1.0 mm across at the
    shoulder, where the bending moment is largest, and 0.8 mm at the elbow.
  - References with `printed = False`: left out of the overhang check and of
    `with scene.printed_only():`.

Numbers and assumptions
-----------------------
Check every value from a standard against that standard before cutting
metal: they are rounded here.

    interfaces  Shoulder: 42 H7 pilot bore (+0/+25 um), 8 x M4 on a 56 mm
                circle. Elbow: 32 H7 (+0/+25 um), 6 x M4 on a 44 mm circle.
                The axes are 200 mm apart and the link is 56 mm deep.
    threads     M4 tapped into printed 3.3 mm tap-drill holes, 8 mm (2 D)
                engagement, each in a solid boss. ISO 4762 8.8 screws:
                VDI 2230 preload 4.5 kN (mu_G 0.12, 90 % of yield).
    machining   The bores print 0.3 mm undersize and are bored to H7. The
                bottom face prints 0.5 mm proud and is face-milled flat to
                the datum, both flanges in one setup.
    load        Gravity load at the elbow, along the axes: 100 N (a 3 kg
                payload, the outer link and the elbow actuator, with
                margin). An elbow moment of 25 Nm from the outer link's
                reach, taken as bending or as twist, whichever is worse.
                50 N in-plane, from acceleration.
    materials   Printed AlSi10Mg (LPBF, stress relieved): rho 2.67 g/cm^3,
                E 70 GPa, Rp0.2 180 MPa, R_m 330 MPa. Baseline 6061-T6:
                rho 2.70, E 68.9 GPa, Rp0.2 276 MPa, R_m 310 MPa.
    printing    LPBF. The self-supporting limit is 45 deg from vertical, and
                every designed slope is at least 5 deg inside it. Minimum
                wall 0.4 mm, minimum strut 0.5 mm (skins 1.5, struts 0.8 to
                1.0).
    model       Both links are cantilevers. The shoulder hub is clamped,
                the elbow hub is rigid, and the load is applied at the elbow
                axis. The span between the hubs is integrated as a
                Timoshenko beam:
                  - Printed: the section is sampled from the SDFs every few
                    mm. The skins count in full. The lattice band counts
                    with the Gibson-Ashby modulus, E*/E = C (rho*)^2. C is
                    0.3, below the open-cell foam value of 1, because
                    printed strut lattices measure under it (Gibson & Ashby,
                    "Cellular Solids", 2nd ed., 1997, ch. 5). rho* is
                    measured from the geometry. Torsion is by Bredt's
                    formula: one closed cell, the side and roof skins in
                    series with the base plate.
                  - Baseline: the tube, with the joints taken as rigid. This
                    is generous to the baseline: real bonded or bolted
                    joints are softer.
                  - Checks:
                      * the peak stress at the root, with the bending stress
                        and the twist shear taken together (von Mises)
                      * the face sheets' wrinkling stress (Allen, "Analysis
                        and Design of Structural Sandwich Panels", 1969:
                        sigma_wr = 0.5 (E_f E_c G_c)^(1/3), G_c = 3/8 E_c)
                      * the pressure under the screw heads

Key parameters (make_spec)
--------------------------
  span          shoulder axis to elbow axis (mm)
  depth         the link's depth along the axes (finished)
  half_width    the beam's half-width (Z) at the shoulder and at the elbow
  hubs          (outer radius, bore radius, bolt-circle radius, bolt count)
                for the shoulder and the elbow
  skin          each skin of the sandwich; `wall` is the sandwich's whole
                thickness
  lattice_cell  the lattice's cell across (it is twice that tall)
  strut_r       strut radius at the shoulder and at the elbow
  machined      face and bores as finished (True) or as built (False)
  cutaway       cut away the near half of the elbow end to show the core

Run:
    python Examples/Advanced/example_am_showcase.py             # finished, cut away, with references
    python Examples/Advanced/example_am_showcase.py --printed   # as built, with the overhang overlay
    python Examples/Advanced/example_am_showcase.py --report    # the comparison only
    python Examples/Advanced/example_am_showcase.py --render link.png
"""

import math
import sys
from dataclasses import dataclass

import numpy as np

from fluidform import BuildVolume, Camera, CustomSDF, Material, Scene

# ── Numbers (see "Numbers and assumptions") ──────────────────────────────────

# Interfaces: (finished bore radius, H7 band in um)
SHOULDER_BORE, ELBOW_BORE = 21.0, 16.0
BORE_H7_UM = 25.0                        # H7 band for 30-50 mm
# M4 tapped holes and ISO 4762 screws
M4_TAP_DRILL = 3.3
M4_ENGAGE = 8.0
M4_DW, M4_CLEAR = 6.5, 4.5               # head bearing face, clearance in the flange
M4_PRELOAD = 4500.0                      # N, VDI 2230, 8.8, mu_G 0.12, 90 %
BOSS_WALL = 2.0                          # solid metal round each tapped hole
# Machining
FACE_STOCK = 0.5                         # face-milled off the bottom
BORE_STOCK = 0.3                         # radial, bored to H7
# Load
DESIGN_LOAD_V = 100.0                    # N, along the axes, at the elbow
DESIGN_MOMENT = 25.0                     # Nm at the elbow, bending or twist
DESIGN_LOAD_H = 50.0                     # N, in-plane, at the elbow
# Materials: (rho g/cm^3, E MPa, Rp0.2 MPa, R_m MPa)
ALSI10MG = (2.67, 70.0e3, 180.0, 330.0)
AL6061_T6 = (2.70, 68.9e3, 276.0, 310.0)
NU = 0.33
GIBSON_ASHBY_C = 0.3
# Printing
PRINT_LIMIT_DEG = 45.0                   # from vertical (BuildVolume's convention)
OVERHANG_MARGIN_DEG = 5.0
MIN_WALL, MIN_STRUT = 0.4, 0.5           # mm, LPBF AlSi10Mg
DRAIN_R = 1.5

# ── Materials (render) ───────────────────────────────────────────────────────
# Pale grey skin and blue lattice (one print, coloured apart so the core
# reads), dark anodised actuators, a pale cable loom. No reds: the overhang
# overlay paints in red.
SKIN = Material(color=(0.80, 0.82, 0.84), alpha=1.0, metallic=0.0,
                roughness=0.6, ior=1.45)
LATTICE = Material(color=(0.30, 0.56, 0.85), alpha=1.0, metallic=0.0,
                   roughness=0.5, ior=1.45)
ANODISED = Material(color=(0.16, 0.17, 0.19), alpha=1.0, metallic=1.0,
                    roughness=0.35, ior=1.45)
CABLE = Material(color=(0.92, 0.78, 0.30), alpha=1.0, metallic=0.0,
                 roughness=0.7, ior=1.45)

# From the cut-away side, above the elbow end.
CAMERA_POS = (215.0, 150.0, 210.0)


# ── Spec ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Spec:
    """Every derived dimension in mm. X along the link (the shoulder axis at
    x = 0, the elbow axis at x = L), Y up: the joint axes and the build
    direction. The bed is at y = 0 and the finished face at y = y0. Z is
    across the link."""

    y0: float            # finished bottom face (datum)
    top: float           # top face
    L: float
    cp: float            # cos / sin of the print angle (keel, roof, cones)
    sp: float
    w_s: float           # beam half-width at the shoulder and at the elbow
    w_e: float
    kw: float            # dw/dx
    nk: float            # 1 / sqrt(1 + kw^2)
    ro_s: float          # hub outer radii
    ro_e: float
    seat_s: float        # finished bore radii
    seat_e: float
    bore_s: float        # printed bore radii (undersize)
    bore_e: float
    rm_s: float          # mid-radius of each hub's cavity (its roof's ridge)
    rm_e: float
    rb_s: float          # bolt-circle radii and counts
    rb_e: float
    n_s: int
    n_e: int
    tap_r: float
    tap_top: float       # full-diameter end of each tapped hole
    tap_apex: float      # apex of its 50 deg cone
    boss_r: float
    boss_top: float
    slot: float          # the channel's half-width through each hub, between the bolt holes
    skin: float
    wall: float
    base: float          # the solid base plate's top: every cavity's floor
    drain_xs: float      # drains at (drain_xs, +-drain_zs) and (L + drain_xe, +-drain_ze);
    drain_zs: float      # none if drain_r is 0
    drain_xe: float
    drain_ze: float
    drain_r: float
    cell: float          # lattice cell across; 2x tall
    strut_s: float       # strut radius at the shoulder and at the elbow
    strut_e: float
    fillet: float
    x_cut: float         # cutaway: z > 0 beyond x_cut
    machined: bool
    cutaway: bool

    def w(self, x):
        """The beam's half-width at x."""
        return self.w_s + self.kw * x

    @property
    def depth(self):
        return self.top - self.y0

    @property
    def x_min(self):
        return -self.ro_s

    @property
    def x_max(self):
        return self.L + self.ro_e

    @property
    def z_max(self):
        return max(self.ro_s, self.ro_e)


def _drain_site(ro, seat, rb, n, cell, side, skin):
    """A drain column for one hub: on the lattice's body-centre columns
    ((i + 1/2) cell, (k + 1/2) cell) from the shoulder axis, so it cuts no
    strut where the struts leave the floor; inside the hub's cavity, on the
    side away from the beam, clear of the bosses.
    Returns (dx, dz) from the hub's axis, or None."""
    best = None
    for i in range(int(ro / cell) + 2):
        for k in range(int(ro / cell) + 2):
            dx, dz = side * (i + 0.5) * cell, (k + 0.5) * cell
            r = math.hypot(dx, dz)
            if not (seat + skin + DRAIN_R + 0.5 <= r <= ro - skin - DRAIN_R - 0.5):
                continue
            if side * dx < 0.0:
                continue
            boss = min(math.hypot(dx - rb * math.cos(a), dz - rb * math.sin(a))
                       for a in (math.pi / n + 2 * math.pi * j / n for j in range(n)))
            if boss < 0.5 * M4_TAP_DRILL + BOSS_WALL + DRAIN_R + 0.5:
                continue
            key = (abs(dz - 0.5 * (seat + ro)), dz)   # nearest the cavity's middle
            if best is None or key < best[0]:
                best = (key, dx, dz)
    return None if best is None else best[1:]


def make_spec(span=200.0, depth=56.0, half_width=(22.0, 16.0), base=3.5,
              hubs=((34.0, SHOULDER_BORE, 28.0, 8), (28.0, ELBOW_BORE, 22.0, 6)),
              skin=1.5, wall=6.0, lattice_cell=5.0, strut_r=(0.5, 0.4),
              drains=True, machined=False, cutaway=False) -> Spec:
    y0 = FACE_STOCK
    top = y0 + depth
    pa = math.radians(90.0 - PRINT_LIMIT_DEG + OVERHANG_MARGIN_DEG)
    cp, sp = math.cos(pa), math.sin(pa)
    w_s, w_e = half_width
    if max(w_s, w_e) * sp / cp + wall / cp > top - base - 5.0:
        raise ValueError("the roof would come down past the sides: deepen the link or narrow the beam")
    (ro_s, seat_s, rb_s, n_s), (ro_e, seat_e, rb_e, n_e) = hubs
    for w, ro, seat in ((w_s, ro_s, seat_s), (w_e, ro_e, seat_e)):
        if w >= ro - 2.0:
            raise ValueError("the beam is wider than its hub")
        if w - wall >= seat - BORE_STOCK:
            raise ValueError("the cable channel would run past the bore")
    slot = CABLE_Z[-1] + CABLE_R + 0.6
    tap_r = 0.5 * M4_TAP_DRILL
    boss_r = tap_r + BOSS_WALL
    for ro, seat, rb in ((ro_s, seat_s, rb_s), (ro_e, seat_e, rb_e)):
        if rb - boss_r < seat + skin + 0.4 or rb + boss_r > ro - skin - 0.4:
            raise ValueError("the bolt circle's bosses don't fit between the bore and the rim")
    for rb, n, side in ((rb_s, n_s, 1.0), (rb_e, n_e, -1.0)):
        for k in range(int(n)):
            a = math.pi / n + 2.0 * math.pi * k / n
            if side * math.cos(a) > 0.0 and abs(rb * math.sin(a)) - boss_r < slot:
                raise ValueError("a bolt hole's boss would break into the cable slot through its hub")
    tap_top = y0 + M4_ENGAGE
    tap_apex = tap_top + tap_r * sp / cp
    if base < y0 + 2.0 * skin:
        raise ValueError("the base plate must keep two skins' metal after facing")
    sites = [_drain_site(ro, seat, rb, n, lattice_cell, side, skin)
             for (ro, seat, rb, n), side in (((ro_s, seat_s, rb_s, n_s), -1.0), ((ro_e, seat_e, rb_e, n_e), 1.0))]
    if drains and None in sites:
        raise ValueError("no room for powder drains between the lattice nodes")
    if abs(span / lattice_cell - round(span / lattice_cell)) > 1e-9:
        raise ValueError("the span must be a whole number of lattice cells (the drains sit between nodes)")
    (dxs, dzs), (dxe, dze) = sites if drains else ((0.0, 0.0), (0.0, 0.0))
    return Spec(
        y0=y0, top=top, L=span, cp=cp, sp=sp, w_s=w_s, w_e=w_e, kw=(w_e - w_s) / span,
        nk=1.0 / math.sqrt(1.0 + ((w_e - w_s) / span) ** 2),
        ro_s=ro_s, ro_e=ro_e, seat_s=seat_s, seat_e=seat_e,
        bore_s=seat_s - BORE_STOCK, bore_e=seat_e - BORE_STOCK,
        rm_s=0.5 * (seat_s + ro_s), rm_e=0.5 * (seat_e + ro_e),
        rb_s=rb_s, rb_e=rb_e, n_s=int(n_s), n_e=int(n_e),
        tap_r=tap_r, tap_top=tap_top, tap_apex=tap_apex, boss_r=boss_r, boss_top=tap_apex + 1.0,
        slot=slot, skin=skin, wall=wall, base=base,
        drain_xs=dxs, drain_zs=dzs, drain_xe=dxe, drain_ze=dze, drain_r=DRAIN_R if drains else 0.0,
        cell=lattice_cell, strut_s=strut_r[0], strut_e=strut_r[1], fillet=4.0,
        x_cut=0.62 * span, machined=bool(machined), cutaway=bool(cutaway))


# ── SDF pieces, NumPy (each mirrored in WGSL below) ──────────────────────────

def _hyp(u, v):
    return np.sqrt(u * u + v * v)


def _smin(a, b, k):
    """Cubic smooth union: a fillet of size ~k, only in concave corners.
    Its gradient is a convex blend of the two, so it is 1-Lipschitz and a
    fillet's slope lies between the two faces it joins."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * h * k / 6.0


def _ring(dr, h, half_h):
    """Exact distance to a solid of revolution with a rectangular section."""
    qx, qy = dr, np.abs(h) - half_h
    return np.minimum(np.maximum(qx, qy), 0.0) + _hyp(np.maximum(qx, 0.0), np.maximum(qy, 0.0))


def _xyz(p):
    p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
    return p[:, 0], p[:, 1], p[:, 2]


def walls(p, s: Spec):
    """The beam's sides and roof, unbounded along X and below: vertical
    sides at +-w(x) and a roof falling at 50 deg from the ridge on the top
    face. Exact inside (a max of planes), so offsetting it is exact too."""
    x, y, z = _xyz(p)
    az = np.abs(z)
    roof = az * s.sp + (y - s.top) * s.cp
    side = (az - s.w(x)) * s.nk
    return np.maximum(roof, side)


def _hub_r(p, s: Spec):
    x, _, z = _xyz(p)
    return _hyp(x, z), _hyp(x - s.L, z)


def outer(p, s: Spec):
    """The part's outer solid, as built, before any holes: beam and hubs,
    filleted, between the bed and the top face."""
    x, y, _ = _xyz(p)
    r_s, r_e = _hub_r(p, s)
    beam = np.maximum(np.maximum(walls(p, s), -x), x - s.L)
    slab = np.maximum(-y, y - s.top)
    hubs = np.maximum(np.minimum(r_s - s.ro_s, r_e - s.ro_e), slab)
    return np.maximum(_smin(beam, hubs, s.fillet), slab)


def channel(p, s: Spec):
    """The cable channel: the beam shrunk by the wall, over the base plate,
    from axis to axis (it opens into both bores). Through each hub it
    narrows to a slot `slot` either side of the centre line, which passes
    between the bolt holes."""
    x, y, z = _xyz(p)
    r_s, r_e = _hub_r(p, s)
    d = np.maximum(np.maximum(walls(p, s) + s.wall, s.base - y), np.maximum(-x, x - s.L))
    return np.maximum(d, np.minimum(np.abs(z) - s.slot, np.maximum(s.ro_s - r_s, s.ro_e - r_e)))


def _fold(dx, z, n):
    """Polar fold into one of n sectors, the holes at the sectors' centres
    (pi / n + k 2 pi / n). Returns (along, across) the sector's centre line."""
    r = _hyp(dx, z)
    w = 2.0 * math.pi / n
    a = np.arctan2(z, dx)
    f = a - w * np.floor(a / w) - 0.5 * w
    return r * np.cos(f), r * np.sin(f)


def _tap_holes(p, s: Spec, rad, top_cone):
    """Distance to each hub's bolt-circle holes of radius `rad`, from below
    the bed up to tap_top. Above that, `top_cone` caps them with a 50 deg
    cone (the tapped holes); otherwise they stop flat at `boss_top` (the bosses)."""
    x, y, z = _xyz(p)
    out = []
    for dx, rb, n in ((x, s.rb_s, s.n_s), (x - s.L, s.rb_e, s.n_e)):
        u, v = _fold(dx, z, n)
        r = _hyp(u - rb, v)
        cap = (y - s.tap_apex) * s.cp + r * s.sp if top_cone else y - s.boss_top
        out.append(np.maximum(r - rad, cap))
    return np.minimum(*out)


def tapped_holes(p, s: Spec):
    return _tap_holes(p, s, s.tap_r, True)


def bosses(p, s: Spec):
    return _tap_holes(p, s, s.boss_r, False)


def bores(p, s: Spec):
    """The pilot bores, through: printed undersize, bored to H7."""
    r_s, r_e = _hub_r(p, s)
    if s.machined:
        return np.minimum(r_s - s.seat_s, r_e - s.seat_e)
    return np.minimum(r_s - s.bore_s, r_e - s.bore_e)


def drains(p, s: Spec):
    """Powder drains: vertical holes up from the bed through each hub's
    bottom skin, 0.5 mm into its cavity, between the lattice's floor nodes."""
    x, y, z = _xyz(p)
    if s.drain_r <= 0.0:
        return np.full_like(x, 1e9)
    az = np.abs(z)
    d = np.minimum(_hyp(x - s.drain_xs, az - s.drain_zs), _hyp(x - s.L - s.drain_xe, az - s.drain_ze))
    return np.maximum(d - s.drain_r, y - (s.base + 0.5))


def holes(p, s: Spec):
    return np.minimum(np.minimum(np.minimum(bores(p, s), channel(p, s)), tapped_holes(p, s)), drains(p, s))


def cavity(p, s: Spec):
    """Where the lattice goes.
      - In the beam: the band between the two skins of the sides and roof,
        outside both hubs.
      - In each hub: the ring between the bore's skin and the rim's skin,
        under a 50 deg cone that ridges at the top skin.
    All of it over the base plate, a skin's width off the channel where it
    runs through the hubs, and off the bosses."""
    x, y, z = _xyz(p)
    r_s, r_e = _hub_r(p, s)
    h = walls(p, s)
    band = np.maximum(np.maximum(h + s.skin, -(h + s.wall - s.skin)), np.maximum(-x, x - s.L))
    band = np.maximum(band, np.maximum(s.ro_s - s.skin - r_s, s.ro_e - s.skin - r_e))
    hub = []
    for r, ro, seat, rm in ((r_s, s.ro_s, s.seat_s, s.rm_s), (r_e, s.ro_e, s.seat_e, s.rm_e)):
        ring = np.maximum(seat + s.skin - r, r - (ro - s.skin))
        roof = (y - (s.top - s.skin)) * s.cp + np.abs(r - rm) * s.sp
        hub.append(np.maximum(ring, roof))
    d = np.maximum(np.minimum(band, np.minimum(*hub)), s.base - y)
    d = np.maximum(d, s.skin - channel(p, s))
    return np.maximum(d, -bosses(p, s))


def strut_radius(p, s: Spec):
    """Strut radius: strut_s at the shoulder, falling linearly to strut_e at
    the elbow, as the bending moment does."""
    x, _, _ = _xyz(p)
    t = np.clip(x / s.L, 0.0, 1.0)
    return s.strut_s + (s.strut_e - s.strut_s) * t


def lattice(p, s: Spec):
    """A body-centred strut lattice, cell `cell` across and 2 x `cell` tall,
    nodes on the hub floors. Folded into one octant of a cell, the only
    strut is the half-diagonal from the node at the origin to the corner, so
    the distance is to one segment (exact: the cell's mirror planes are the
    lattice's). Every strut climbs at atan(2 / sqrt 2) = 54.7 deg."""
    x, y, z = _xyz(p)
    e = np.array([0.5 * s.cell, s.cell, 0.5 * s.cell])
    q = np.stack([x, y - s.base, z], 1)
    f = q - np.floor(q / (2.0 * e) + 0.5) * (2.0 * e)
    a = np.abs(f)
    t = np.clip((a * e).sum(1) / (e @ e), 0.0, 1.0)
    d = np.linalg.norm(a - t[:, None] * e, axis=1)
    return d - strut_radius(p, s)


def _finish(d, p, s: Spec):
    x, y, z = _xyz(p)
    if s.machined:
        d = np.maximum(d, s.y0 - y)
    if s.cutaway:
        d = np.maximum(d, np.minimum(z, x - s.x_cut))
    return d


def skin_sdf(p, s: Spec):
    d = np.maximum(np.maximum(outer(p, s), -holes(p, s)), -cavity(p, s))
    return _finish(d, p, s)


def core_sdf(p, s: Spec):
    # Grown 0.3 mm into the skin, so the two bond with no seam.
    d = np.maximum(np.maximum(cavity(p, s) - 0.3, lattice(p, s)), -holes(p, s))
    return _finish(d, p, s)


def part_sdf(p, s: Spec):
    """The printed part: skin and core together."""
    return np.minimum(skin_sdf(p, s), core_sdf(p, s))


# ── The same in WGSL ─────────────────────────────────────────────────────────

_WGSL_COMMON = """
fn PFX_smin(a: f32, b: f32, kk: f32) -> f32 {
    let h = max(kk - abs(a - b), 0.0) / kk;
    return min(a, b) - h * h * h * kk / 6.0;
}
fn PFX_walls(p: vec3<f32>) -> f32 {
    let az = abs(p.z);
    let roof = az * PFX_sp + (p.y - PFX_top) * PFX_cp;
    let side = (az - (PFX_w_s + PFX_kw * p.x)) * PFX_nk;
    return max(roof, side);
}
fn PFX_outer(p: vec3<f32>) -> f32 {
    let r_s = length(p.xz);
    let r_e = length(vec2<f32>(p.x - PFX_L, p.z));
    let beam = max(max(PFX_walls(p), -p.x), p.x - PFX_L);
    let slab = max(-p.y, p.y - PFX_top);
    let hubs = max(min(r_s - PFX_ro_s, r_e - PFX_ro_e), slab);
    return max(PFX_smin(beam, hubs, PFX_fillet), slab);
}
fn PFX_channel(p: vec3<f32>) -> f32 {
    let d = max(max(PFX_walls(p) + PFX_wall, PFX_base - p.y), max(-p.x, p.x - PFX_L));
    let hubs = max(PFX_ro_s - length(p.xz), PFX_ro_e - length(vec2<f32>(p.x - PFX_L, p.z)));
    return max(d, min(abs(p.z) - PFX_slot, hubs));
}
fn PFX_hole(dx: f32, p: vec3<f32>, rb: f32, n: f32, rad: f32, cone: bool) -> f32 {
    let r0 = length(vec2<f32>(dx, p.z));
    let w = 6.283185307179586 / n;
    let a = atan2(p.z, dx);
    let f = a - w * floor(a / w) - 0.5 * w;
    let r = length(vec2<f32>(r0 * cos(f) - rb, r0 * sin(f)));
    var cap = p.y - PFX_boss_top;
    if (cone) {
        cap = (p.y - PFX_tap_apex) * PFX_cp + r * PFX_sp;
    }
    return max(r - rad, cap);
}
fn PFX_taps(p: vec3<f32>, rad: f32, cone: bool) -> f32 {
    return min(PFX_hole(p.x, p, PFX_rb_s, PFX_n_s, rad, cone),
               PFX_hole(p.x - PFX_L, p, PFX_rb_e, PFX_n_e, rad, cone));
}
fn PFX_bores(p: vec3<f32>) -> f32 {
    let r_s = length(p.xz);
    let r_e = length(vec2<f32>(p.x - PFX_L, p.z));
    return min(r_s - PFX_bore_s, r_e - PFX_bore_e);
}
fn PFX_holes(p: vec3<f32>) -> f32 {
    return min(min(min(PFX_bores(p), PFX_channel(p)), PFX_taps(p, PFX_tap_r, true)), PFX_drains(p));
}
fn PFX_cavity(p: vec3<f32>) -> f32 {
    let r_s = length(p.xz);
    let r_e = length(vec2<f32>(p.x - PFX_L, p.z));
    let h = PFX_walls(p);
    var band = max(max(h + PFX_skin, -(h + PFX_wall - PFX_skin)), max(-p.x, p.x - PFX_L));
    band = max(band, max(PFX_ro_s - PFX_skin - r_s, PFX_ro_e - PFX_skin - r_e));
    let ring_s = max(PFX_seat_s + PFX_skin - r_s, r_s - (PFX_ro_s - PFX_skin));
    let roof_s = (p.y - (PFX_top - PFX_skin)) * PFX_cp + abs(r_s - PFX_rm_s) * PFX_sp;
    let hub_s = max(ring_s, roof_s);
    let ring_e = max(PFX_seat_e + PFX_skin - r_e, r_e - (PFX_ro_e - PFX_skin));
    let roof_e = (p.y - (PFX_top - PFX_skin)) * PFX_cp + abs(r_e - PFX_rm_e) * PFX_sp;
    let hub_e = max(ring_e, roof_e);
    var d = max(min(band, min(hub_s, hub_e)), PFX_base - p.y);
    d = max(d, PFX_skin - PFX_channel(p));
    return max(d, -PFX_taps(p, PFX_boss_r, false));
}
fn PFX_lattice(p: vec3<f32>) -> f32 {
    let e = vec3<f32>(0.5 * PFX_cell, PFX_cell, 0.5 * PFX_cell);
    let q = vec3<f32>(p.x, p.y - PFX_base, p.z);
    let f = q - floor(q / (2.0 * e) + vec3<f32>(0.5)) * (2.0 * e);
    let a = abs(f);
    let t = clamp(dot(a, e) / dot(e, e), 0.0, 1.0);
    let r = PFX_strut_s + (PFX_strut_e - PFX_strut_s) * clamp(p.x / PFX_L, 0.0, 1.0);
    return length(a - t * e) - r;
}
"""

_WGSL_RING = """
fn PFX_ring(dr: f32, h: f32, half_h: f32) -> f32 {
    let q = vec2<f32>(dr, abs(h) - half_h);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0)));
}
"""


def _consts(values):
    """WGSL constants for a dict of Python floats."""
    return "".join(f"const PFX_{k}: f32 = {float(v)!r};\n" for k, v in values.items())


def _spec_consts(s: Spec):
    keys = ("y0", "top", "L", "cp", "sp", "w_s", "kw", "nk", "ro_s", "ro_e", "rm_s", "rm_e",
            "seat_s", "seat_e", "rb_s", "rb_e", "n_s", "n_e", "tap_r", "tap_apex", "boss_r", "boss_top",
            "slot", "skin", "wall", "base", "drain_xs", "drain_zs", "drain_xe", "drain_ze",
            "drain_r", "cell", "strut_s", "strut_e", "fillet", "x_cut")
    v = {k: getattr(s, k) for k in keys}
    v["bore_s"] = s.seat_s if s.machined else s.bore_s
    v["bore_e"] = s.seat_e if s.machined else s.bore_e
    drains = ("let az = abs(p.z);\n"
              "    let d = min(length(vec2<f32>(p.x - PFX_drain_xs, az - PFX_drain_zs)),\n"
              "                length(vec2<f32>(p.x - PFX_L - PFX_drain_xe, az - PFX_drain_ze)));\n"
              "    return max(d - PFX_drain_r, p.y - (PFX_base + 0.5));" if s.drain_r > 0.0 else "return 1e9;")
    drains = f"fn PFX_drains(p: vec3<f32>) -> f32 {{\n    {drains}\n}}\n"
    return _consts(v) + drains + _WGSL_COMMON


def _wgsl_finish(s: Spec):
    return (("\n    d = max(d, PFX_y0 - p.y);" if s.machined else "")
            + ("\n    d = max(d, min(p.z, p.x - PFX_x_cut));" if s.cutaway else "") + "\n    return d;")


class LinkSkin(CustomSDF):
    """The printed link minus its lattice: the outer solid with the bores,
    channel, tapped holes and drains cut, hollowed by the lattice cavity."""

    LIPSCHITZ = 1.05     # max/min of 1-Lipschitz pieces (measured 1.00 in the tests)

    def __init__(self, spec: Spec, **kwargs):
        super().__init__(**kwargs)
        self.spec = spec
        self.HELPERS = _spec_consts(spec)
        self.WGSL = "var d = max(max(PFX_outer(p), -PFX_holes(p)), -PFX_cavity(p));" + _wgsl_finish(spec)

    def sdf_bounds(self):
        s = self.spec
        return (s.x_min - 0.5, -0.5, -s.z_max - 0.5), (s.x_max + 0.5, s.top + 0.5, s.z_max + 0.5)

    def sdf_numpy(self, p, k):
        return skin_sdf(p, self.spec)


class LinkCore(CustomSDF):
    """The lattice in the beam's wall and the hubs, graded from the shoulder."""

    LIPSCHITZ = 1.1      # 1 + the radius grading's slope (measured in the tests)

    def __init__(self, spec: Spec, **kwargs):
        super().__init__(**kwargs)
        self.spec = spec
        self.HELPERS = _spec_consts(spec)
        self.WGSL = ("var d = max(max(PFX_cavity(p) - 0.3, PFX_lattice(p)), -PFX_holes(p));"
                     + _wgsl_finish(spec))

    def sdf_bounds(self):
        s = self.spec
        zm = s.z_max - s.skin + 0.5
        return ((s.x_min + s.skin - 0.5, s.base - 0.5, -zm),
                (s.x_max - s.skin + 0.5, s.top - s.skin + 0.5, zm))

    def sdf_numpy(self, p, k):
        return core_sdf(p, self.spec)


# ── Reference parts (not printed) ────────────────────────────────────────────

ACT_LEN = (42.0, 34.0)                   # shoulder and elbow actuator bodies under the face
SPIGOT = (6.0, 3.0)                      # spigot length into the pilot bore, its wall


class Actuators(CustomSDF):
    """The two actuators, under the finished face: hollow-shaft bodies with
    their spigots in the pilot bores. Drawn on the finished part only (as
    built, the face has stock on it)."""

    LIPSCHITZ = 1.0
    EXACT = False

    def __init__(self, spec: Spec, **kwargs):
        super().__init__(**kwargs)
        s = spec
        self.s = s
        self.cutaway = s.cutaway
        self.bounds = ((s.x_min - 0.5, s.y0 - max(ACT_LEN) - 0.5, -s.z_max - 0.5),
                       (s.x_max + 0.5, s.y0 + SPIGOT[0] + 0.5, s.z_max + 0.5))
        self.HELPERS = _consts(dict(L=s.L, y0=s.y0, ro_s=s.ro_s, ro_e=s.ro_e, seat_s=s.seat_s, seat_e=s.seat_e,
                                    len_s=ACT_LEN[0], len_e=ACT_LEN[1], sp_l=SPIGOT[0], sp_t=SPIGOT[1],
                                    x_cut=s.x_cut)) + _WGSL_RING
        self.WGSL = """let r_s = length(p.xz);
    let r_e = length(vec2<f32>(p.x - PFX_L, p.z));
    let body_s = PFX_ring(abs(r_s - 0.5 * (PFX_ro_s + PFX_seat_s - PFX_sp_t)) - 0.5 * (PFX_ro_s - PFX_seat_s + PFX_sp_t),
                          p.y - (PFX_y0 - 0.5 * PFX_len_s), 0.5 * PFX_len_s);
    let body_e = PFX_ring(abs(r_e - 0.5 * (PFX_ro_e + PFX_seat_e - PFX_sp_t)) - 0.5 * (PFX_ro_e - PFX_seat_e + PFX_sp_t),
                          p.y - (PFX_y0 - 0.5 * PFX_len_e), 0.5 * PFX_len_e);
    let spig_s = PFX_ring(abs(r_s - (PFX_seat_s - 0.5 * PFX_sp_t)) - 0.5 * PFX_sp_t, p.y - (PFX_y0 + 0.5 * PFX_sp_l), 0.5 * PFX_sp_l);
    let spig_e = PFX_ring(abs(r_e - (PFX_seat_e - 0.5 * PFX_sp_t)) - 0.5 * PFX_sp_t, p.y - (PFX_y0 + 0.5 * PFX_sp_l), 0.5 * PFX_sp_l);
    var d = min(min(body_s, body_e), min(spig_s, spig_e));""" + \
            ("\n    d = max(d, min(p.z, p.x - PFX_x_cut));" if self.cutaway else "") + "\n    return d;"

    def sdf_bounds(self):
        return self.bounds

    def sdf_numpy(self, p, k):
        s = self.s
        x, y, z = _xyz(p)
        r_s, r_e = _hyp(x, z), _hyp(x - s.L, z)
        out = []
        for r, ro, seat, ln in ((r_s, s.ro_s, s.seat_s, ACT_LEN[0]), (r_e, s.ro_e, s.seat_e, ACT_LEN[1])):
            body = _ring(np.abs(r - 0.5 * (ro + seat - SPIGOT[1])) - 0.5 * (ro - seat + SPIGOT[1]),
                         y - (s.y0 - 0.5 * ln), 0.5 * ln)
            spig = _ring(np.abs(r - (seat - 0.5 * SPIGOT[1])) - 0.5 * SPIGOT[1],
                         y - (s.y0 + 0.5 * SPIGOT[0]), 0.5 * SPIGOT[0])
            out.append(np.minimum(body, spig))
        d = np.minimum(*out)
        return np.maximum(d, np.minimum(z, x - s.x_cut)) if self.cutaway else d


CABLE_R, CABLE_Z = 2.0, (-4.2, 0.0, 4.2)


class CableLoom(CustomSDF):
    """Three cables up the shoulder's hollow shaft, along the channel and
    down the elbow's: capsules along a three-segment path."""

    LIPSCHITZ = 1.0

    def __init__(self, spec: Spec, **kwargs):
        super().__init__(**kwargs)
        s = spec
        self.s = s
        self.xa, self.xb = 8.0, s.L - 8.0
        self.ym = 0.5 * (s.y0 + s.top)
        self.yb = s.y0 - max(ACT_LEN) + 2.0
        r = CABLE_R + 0.5
        self.bounds = ((self.xa - r, self.yb - r, CABLE_Z[0] - r), (self.xb + r, self.ym + r, CABLE_Z[-1] + r))
        self.HELPERS = _consts(dict(xa=self.xa, xb=self.xb, ym=self.ym, yb=self.yb, cr=CABLE_R,
                                    pitch=CABLE_Z[1] - CABLE_Z[0]))
        self.WGSL = """let zz = abs(p.z) - PFX_pitch * clamp(round(abs(p.z) / PFX_pitch), 0.0, 1.0);
    let ya = clamp(p.y, PFX_yb, PFX_ym);
    let va = length(vec3<f32>(p.x - PFX_xa, p.y - ya, zz));
    let vb = length(vec3<f32>(p.x - PFX_xb, p.y - ya, zz));
    let xh = clamp(p.x, PFX_xa, PFX_xb);
    let hz = length(vec3<f32>(p.x - xh, p.y - PFX_ym, zz));
    return min(min(va, vb), hz) - PFX_cr;"""

    def sdf_bounds(self):
        return self.bounds

    def sdf_numpy(self, p, k):
        x, y, z = _xyz(p)
        pitch = CABLE_Z[1] - CABLE_Z[0]
        az = np.abs(z)
        zz = az - pitch * np.clip(np.round(az / pitch), 0.0, 1.0)
        ya = np.clip(y, self.yb, self.ym)
        va = np.sqrt((x - self.xa) ** 2 + (y - ya) ** 2 + zz ** 2)
        vb = np.sqrt((x - self.xb) ** 2 + (y - ya) ** 2 + zz ** 2)
        xh = np.clip(x, self.xa, self.xb)
        hz = np.sqrt((x - xh) ** 2 + (y - self.ym) ** 2 + zz ** 2)
        return np.minimum(np.minimum(va, vb), hz) - CABLE_R


# ── Builders ─────────────────────────────────────────────────────────────────

def build_link_objects(references: bool = True, **spec_kw):
    """The skin, the core and, on the finished part with `references`, the
    actuators and the cable loom (as built, nothing is mounted yet).
    Returns (objects, spec)."""
    spec = make_spec(**spec_kw)
    skin = LinkSkin(spec, name="Link skin", info={"role": "Printed skin (AlSi10Mg)"})
    skin.material = SKIN
    core = LinkCore(spec, name="Lattice core", info={"role": "Printed lattice"})
    core.material = LATTICE
    objects = [skin, core]
    if references and spec.machined:
        act = Actuators(spec, name="Shoulder and elbow actuators")
        act.material = ANODISED
        loom = CableLoom(spec, name="Cable loom")
        loom.material = CABLE
        for r in (act, loom):
            # Not part of the print: skipped by the overhang overlay and by
            # `with scene.printed_only():` (mesh export, printability checks).
            r.printed = False
            objects.append(r)
    return objects, spec


def build_scene(*, headless: bool = False, res: tuple = (1280, 720), show_controls: bool = True,
                overhang: bool | None = None, machined: bool = True, cutaway: bool = True,
                references: bool = True, **spec_kw) -> Scene:
    """The scene: finished and cut away by default; `machined=False` for the
    part as built, with the overhang overlay on."""
    objects, spec = build_link_objects(references=references, machined=machined, cutaway=cutaway, **spec_kw)
    show = (not machined) if overhang is None else overhang
    # The build plate only with the overhang overlay (it needs one): the
    # finished link is shown as mounted, its actuators under the face.
    build_volume = BuildVolume(center=[0.5 * spec.L, 60.0, 0.0], size=[300.0, 120.0, 120.0],
                               self_supporting_angle_deg=PRINT_LIMIT_DEG, layer_height=0.03) if show else None
    camera = Camera(pos=CAMERA_POS, target=(0.55 * spec.L, 0.3 * spec.top - (0.0 if show else 12.0), 0.0))
    scene = Scene(name="Printed SCARA Arm Link", res=res, camera=camera, build_volume=build_volume,
                  theme="Classic", show_controls=show_controls, objects=objects, headless=headless)
    # Overhang overlay: printed faces past the limit get painted. As built,
    # nothing but the bed contact should be.
    scene.show_overhang = show
    scene.overhang_overlay_alpha = 0.6
    return scene


# ── Reduced-order structural model ───────────────────────────────────────────

@dataclass
class Section:
    E: float
    A: float          # E-weighted (stiffness) area, in the skin's material
    I_v: float        # for bending along the axes (Y), E-weighted
    I_h: float        # for bending in-plane (Z), E-weighted
    As: float         # shear area
    J: float          # torsion constant
    c_v: float        # extreme fibres
    c_h: float
    A_m: float        # the outer skin's enclosed area and thickness, for
    t: float          # its twist shear (Bredt)
    J_share: float    # the outer skin's share of J


def _poly(pts):
    """Area and perimeter of a closed polygon."""
    pts = np.asarray(pts, float)
    x, y = pts[:, 0], pts[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    return 0.5 * abs(np.sum(x * yn - xn * y)), float(np.sum(np.hypot(xn - x, yn - y)))


def wall_cell(s: Spec, w: float):
    """Bredt's single cell for the beam: area enclosed by the wall's
    mid-line, and the integral of ds / t round it (the sides and roof are
    two skins, the base is solid)."""
    tb = s.base - s.y0
    d = 0.5 * s.wall
    wz = w - d
    y_b = s.y0 + 0.5 * tb
    y_s = s.top - (wz * s.sp + d) / s.cp
    pts = [(-wz, y_b), (wz, y_b), (wz, y_s), (0.0, s.top - d / s.cp), (-wz, y_s)]
    A, per = _poly(pts)
    return A, (per - 2.0 * wz) / (2.0 * s.skin) + 2.0 * wz / tb


def section_at(s: Spec, x: float, core_density: float, h: float = 0.08) -> Section:
    """The beam's section at station x, sampled from the finished SDFs: the
    skins in full, the lattice band at the Gibson-Ashby modulus."""
    fin = Spec(**{**s.__dict__, "machined": True, "cutaway": False})
    E = ALSI10MG[1]
    w = fin.w(x)
    ys = np.arange(fin.y0 + 0.5 * h, fin.top, h)
    zs = np.arange(-w - 1.0 + 0.5 * h, w + 1.0, h)
    Y, Z = np.meshgrid(ys, zs, indexing="ij")
    P = np.stack([np.full(Y.size, x), Y.ravel(), Z.ravel()], 1)
    sk = skin_sdf(P, fin) < 0.0
    band = (cavity(P, fin) < 0.0) & ~sk
    wt = sk + band * GIBSON_ASHBY_C * core_density ** 2
    dA = h * h
    A = wt.sum() * dA
    yc = (wt * P[:, 1]).sum() * dA / A
    zc = (wt * P[:, 2]).sum() * dA / A
    I_v = (wt * (P[:, 1] - yc) ** 2).sum() * dA
    I_h = (wt * (P[:, 2] - zc) ** 2).sum() * dA
    A_m, ds_t = wall_cell(fin, w)
    # Vertical shear goes down the sides (both skins of each).
    sides = 2.0 * 2.0 * fin.skin * (fin.top - fin.base - (w * fin.sp + fin.wall) / fin.cp)
    return Section(E, A, I_v, I_h, max(sides, 1e-6), 4.0 * A_m ** 2 / ds_t,
                   c_v=max(yc - fin.y0, fin.top - yc), c_h=w, A_m=A_m, t=2.0 * fin.skin, J_share=1.0)


def box_section(E, h, b, t) -> Section:
    """A rectangular tube h (along the axes) x b (in-plane), wall t."""
    hi, bi = h - 2.0 * t, b - 2.0 * t
    A = h * b - hi * bi
    A_m = (h - t) * (b - t)
    J = 4.0 * A_m ** 2 * t / (2.0 * (h - t + b - t))
    return Section(E, A, (b * h ** 3 - bi * hi ** 3) / 12.0, (h * b ** 3 - hi * bi ** 3) / 12.0,
                   2.0 * t * h, J, 0.5 * h, 0.5 * b, A_m, t, 1.0)


def cantilever(sections, xs, L):
    """Tip compliances of a cantilever clamped at xs[0], rigid past xs[-1],
    loaded at x = L: Timoshenko bending (along the axes and in-plane) by the
    trapezium rule over the sections, and twist. Returns the stiffnesses
    (k_v N/mm, k_h N/mm, k_t Nmm/rad)."""
    xs = np.asarray(xs, float)
    G = sections[0].E / (2.0 * (1.0 + NU))
    f_v = np.array([(L - x) ** 2 / (sc.E * sc.I_v) + 1.0 / (G * sc.As) for x, sc in zip(xs, sections)])
    f_h = np.array([(L - x) ** 2 / (sc.E * sc.I_h) + 1.0 / (G * sc.As) for x, sc in zip(xs, sections)])
    f_t = np.array([1.0 / (G * sc.J) for sc in sections])
    trap = lambda f: float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(xs)))
    return 1.0 / trap(f_v), 1.0 / trap(f_h), 1.0 / trap(f_t)


def _root_stress(sec: Section, arm: float, mat):
    """Worst stress at the root: the vertical load and the elbow moment as
    bending, with the elbow moment as twist on top (von Mises), or the
    in-plane load. Returns (sigma_vm MPa, sigma_bending MPa)."""
    M_v = DESIGN_LOAD_V * arm + DESIGN_MOMENT * 1e3
    s_v = M_v * sec.c_v / sec.I_v
    tau = DESIGN_MOMENT * 1e3 * sec.J_share / (2.0 * sec.A_m * sec.t)
    s_h = DESIGN_LOAD_H * arm * sec.c_h / sec.I_h
    return max(math.sqrt(s_v ** 2 + 3.0 * tau ** 2), s_h + s_v), s_v


# Baseline: built from 6061-T6 stock. Two hub rings milled from bar, as deep
# as the link, with the same bores and tapped holes, bolted to a 50 x 30 x 3
# rectangular tube between the hubs (the joints taken as rigid).
BASE_TUBE = (50.0, 30.0, 3.0)            # along the axes, in-plane, wall


def baseline(s: Spec | None = None) -> dict:
    """The stock-built link's mass and stiffness."""
    s = s or make_spec()
    rho, E = AL6061_T6[0], AL6061_T6[1]
    th, tb, tt = BASE_TUBE
    sec = box_section(E, th, tb, tt)
    x0, x1 = s.ro_s, s.L - s.ro_e
    taps = math.pi * (0.5 * M4_TAP_DRILL) ** 2 * M4_ENGAGE * (s.n_s + s.n_e)
    hubs = math.pi * ((s.ro_s ** 2 - s.seat_s ** 2) + (s.ro_e ** 2 - s.seat_e ** 2)) * s.depth - taps
    vol = hubs + sec.A * (x1 - x0)
    k_v, k_h, k_t = cantilever([sec, sec], [x0, x1], s.L)
    sig, sig_b = _root_stress(sec, s.L - x0, AL6061_T6)
    return {"k_v": k_v, "k_h": k_h, "k_t": k_t, "sigma": sig, "sigma_bending": sig_b,
            "volume_cm3": vol / 1000.0, "mass_g": vol / 1000.0 * rho, "section": sec, "material": AL6061_T6}


def measure(s: Spec | None = None, samples: int = 400_000, backend: str = "numpy", seed: int = 1) -> dict:
    """Volume of the finished printed part and the lattice's relative
    density, by sampling the SDFs (stratified on a jittered grid)."""
    s = s or make_spec()
    fin = Spec(**{**s.__dict__, "machined": True, "cutaway": False})
    skin, core = LinkSkin(fin), LinkCore(fin)
    rng = np.random.default_rng(seed)
    lo, hi = map(np.asarray, skin.sdf_bounds())
    ext = hi - lo
    n = ext / np.prod(ext) ** (1 / 3) * samples ** (1 / 3)
    n = np.maximum(np.round(n).astype(int), 8)
    g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    P = lo + (g + rng.random(g.shape)) / n * ext

    def ev(obj, Q):
        if backend == "numpy":
            return obj.sdf_numpy(Q, ())
        return np.asarray(obj.evaluate(Q, backend=backend), np.float64)

    solid = np.minimum(ev(skin, P), ev(core, P)) < 0.0
    vol = float(solid.mean() * np.prod(ext)) / 1000.0
    # Relative density, inside the cavity clear of the bonded seam.
    clo, chi = map(np.asarray, core.sdf_bounds())
    Q = clo + rng.random((samples, 3)) * (chi - clo)
    Q = Q[cavity(Q, fin) < -0.4]
    rho_rel = float((ev(core, Q) < 0.0).mean())
    return {"volume_cm3": vol, "mass_g": vol * ALSI10MG[0], "core_density": rho_rel}


def printed_stiffness(s: Spec, core_density: float, stations: int = 21):
    xs = np.linspace(s.ro_s, s.L - s.ro_e, stations)
    secs = [section_at(s, float(x), core_density) for x in xs]
    return cantilever(secs, xs, s.L), secs


def compare(s: Spec | None = None, samples: int = 400_000, backend: str = "numpy") -> dict:
    """The printed link against the stock-built one."""
    s = s or make_spec()
    m = measure(s, samples, backend)
    (k_v, k_h, k_t), secs = printed_stiffness(s, m["core_density"])
    root = secs[0]
    sig, sig_b = _root_stress(root, s.L - s.ro_s, ALSI10MG)
    E_f = ALSI10MG[1]
    E_c = GIBSON_ASHBY_C * m["core_density"] ** 2 * E_f
    p = dict(m, k_v=k_v, k_h=k_h, k_t=k_t, sigma=sig, sigma_bending=sig_b, section=root,
             wrinkling_mpa=0.5 * (E_f * E_c * 0.375 * E_c) ** (1.0 / 3.0), material=ALSI10MG)
    b = baseline(s)
    a_head = 0.25 * math.pi * (M4_DW ** 2 - M4_CLEAR ** 2)
    for r, mat in ((p, ALSI10MG), (b, AL6061_T6)):
        r["sag_um"] = 1e3 * DESIGN_LOAD_V / r["k_v"]
        r["twist_mdeg"] = 1e3 * math.degrees(DESIGN_MOMENT * 1e3 / r["k_t"])
        r["safety_yield"] = mat[2] / r["sigma"]
        r["head_pressure"] = M4_PRELOAD / a_head
        r["head_pressure_limit"] = 0.9 * mat[3]
        r["k_v_per_g"] = r["k_v"] / r["mass_g"]
    return {"printed": p, "baseline": b, "mass_ratio": b["mass_g"] / p["mass_g"],
            "k_v_ratio": p["k_v"] / b["k_v"], "k_h_ratio": p["k_h"] / b["k_h"], "k_t_ratio": p["k_t"] / b["k_t"],
            "specific_ratio": p["k_v_per_g"] / b["k_v_per_g"]}


def print_report(cmp: dict | None = None, s: Spec | None = None) -> dict:
    s = s or make_spec()
    cmp = cmp or compare(s)
    p, b = cmp["printed"], cmp["baseline"]
    print("  Printed SCARA link (LPBF AlSi10Mg) vs stock-built 6061-T6 link, "
          f"{s.L:.0f} mm between axes, {s.depth:.0f} mm deep")
    print(f"    {'':30s}{'printed':>12s}{'stock':>12s}")
    rows = [("mass (g)", p["mass_g"], b["mass_g"], "{:.0f}"),
            ("sag stiffness k_v (N/mm)", p["k_v"], b["k_v"], "{:.0f}"),
            ("in-plane stiffness k_h (N/mm)", p["k_h"], b["k_h"], "{:.0f}"),
            ("twist stiffness (Nm/deg)", p["k_t"] * 1e-3 * math.pi / 180, b["k_t"] * 1e-3 * math.pi / 180,
             "{:.0f}"),
            ("k_v per gram (N/mm/g)", p["k_v_per_g"], b["k_v_per_g"], "{:.1f}"),
            (f"sag at {DESIGN_LOAD_V:.0f} N (um)", p["sag_um"], b["sag_um"], "{:.0f}"),
            (f"twist at {DESIGN_MOMENT:.0f} Nm (mdeg)", p["twist_mdeg"], b["twist_mdeg"], "{:.0f}"),
            ("peak stress (MPa)", p["sigma"], b["sigma"], "{:.1f}"),
            ("yield safety", p["safety_yield"], b["safety_yield"], "{:.0f}"),
            ("head pressure (MPa)", p["head_pressure"], b["head_pressure"], "{:.0f}")]
    for name, a, c, fmt in rows:
        print(f"    {name:30s}{fmt.format(a):>12s}{fmt.format(c):>12s}")
    print(f"    {'  limit 0.9 R_m':30s}{p['head_pressure_limit']:>12.0f}{b['head_pressure_limit']:>12.0f}")
    print(f"    lattice relative density {p['core_density']:.2f}; face wrinkling {p['wrinkling_mpa']:.0f} MPa "
          f"against {p['sigma_bending']:.1f} MPa bending")
    print(f"  {cmp['mass_ratio']:.1f}x lighter; {cmp['k_v_ratio']:.2f}x the sag stiffness, "
          f"{cmp['k_t_ratio']:.2f}x the twist stiffness, {cmp['k_h_ratio']:.2f}x in-plane: "
          f"{cmp['specific_ratio']:.1f}x the sag stiffness per gram")
    return cmp


def _backend():
    try:
        from fluidform.ir import wgsl_run
        return "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        return "numpy"


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--report" in args:
        print_report(compare(backend=_backend()))
    elif "--render" in args:
        path = args[args.index("--render") + 1]
        scene = build_scene(headless=True, res=(1280, 720), show_controls=False, overhang=False)
        scene.render_mode = "full"                  # glossy anodising and the lattice's shadows
        scene.save_image(path, samples=256)
        print(f"  wrote {path}")
    else:
        print_report(compare(backend=_backend()))
        build_scene(machined="--printed" not in args, cutaway="--printed" not in args).start()
