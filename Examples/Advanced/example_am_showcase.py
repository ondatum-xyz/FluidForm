"""
Advanced: Printed SCARA Arm Link (Additive-Manufacturing Showcase)
==================================================================
The inner link of a SCARA arm, from the shoulder axis to the elbow axis,
printed in AlSi10Mg by laser powder-bed fusion (LPBF). It is compared with
the link a machinist would mill from 6061-T6 plate to the same interfaces:
pocketed hubs joined by an I-section, sized to be as stiff.

The interfaces:
  - The axes are 200 mm apart and the link is 56 mm deep.
  - The shoulder actuator's output flange bolts to the bottom face. It
    locates in a 42 H7 pilot bore and uses 8 x M4 on a 56 mm circle.
  - The elbow actuator's housing bolts to the same face. It locates in a
    32 H7 bore and uses 6 x M4 on a 44 mm circle.
  - Both flanges are on one face, so one face-milling setup finishes both.

The part is a hollow bone:
  - The shaft is a thin-walled tube (2.1 mm at the shoulder, 1.9 at the
    elbow), a rounded rectangle in section. It is as deep as the link where
    it meets the hubs and slims by 5 mm at mid-span. In width it necks into
    both hubs and swells between them. A web down its middle splits it into
    two cells.
  - Each hub is a slim tube round its bore, with a flange on the bottom face
    for the actuator's bolts. The shaft runs into both hubs through large
    blends, and the hubs' edges are rounded.
  - The cables run inside: up the shoulder's hollow shaft, through a port
    into one cell, along it, and out through a port into the elbow's.
  - Nothing goes through the walls. The part is closed, so it keeps the
    twist stiffness of a tube (an open frame of struts keeps a fraction).

It prints standing on end, the shoulder hub on the bed and the elbow at the
top, with no support anywhere: no printed face, inside or out, hangs out
further than 45 deg from vertical.
  - The shaft's walls and web are near vertical.
  - Under each hub, and under each flange, the round turns into a keel of
    two 50 deg faces (a teardrop). The elbow hub's keels end on the web, so
    they never hang free.
  - The cells are floored by the shoulder hub's top and roofed by the elbow
    hub's keel.
  - The bores print with a pointed roof of 50 deg faces and are bored round
    after. The tapped holes are drilled after.
  - The ports are vertical. They drain the cells' powder into the bores,
    which are open at both ends, so no pocket is sealed.

Against the milled link (`baseline()`), the report (`print_report`)
compares mass, stiffness, inertia about the shoulder axis and the first sag
mode. The numbers come from the reduced-order model under "Numbers and
assumptions". With the defaults:

                               printed   milled
    mass (g)                       475      472     a tie
    inertia about shoulder (g m^2) 7.6      7.0     a tie
    twist (Nm/deg)                 457      469     as sized
      if the hubs let it warp      457       12     37x
    sag (N/mm)                    4682     8956     the milled is stiffer
    first sag mode (Hz)            107      148
    yield safety                    29        5

Printing does not make this link lighter. Its hubs are fixed by the
interfaces (237 g of them, pocketed, in either link), and an I-section
milled into them, sized by twist, matches the printed tube's mass. No
baseline milled fairly reaches the 2x the examples aim for, so this one
says what the print buys instead:
  - A closed section. The I-section's twist stiffness comes almost all from
    its hubs holding its flanges flat (warping restraint); if the joints
    give, it keeps 3 % of it. The printed tube's twist is its own, and
    under the design loads its peak stress is an eighth of the
    I-section's (6 MPa against 52, mostly the I-section's twist shear).
  - The cables inside, out of the way and protected, with no clips or
    covers to add.
The stock-built link it first replaced, two hub rings bolted to a tube,
weighs 753 g (1.6x).

What it shows about the library
-------------------------------
  - `BuildVolume` with `self_supporting_angle_deg`, and the overhang overlay
    (`scene.show_overhang`). Open it with `--printed` to see the part as
    built, standing on the bed: no face outside the bed contact turns red
    (only the hairline where each bore's two roof faces meet, a crease).
  - `CustomSDF` parts, each written once in WGSL for the renderer and once in
    NumPy, with a declared Lipschitz bound: the printed link, and two
    unprinted reference parts on the finished link (the actuators and the
    cable bundle).
  - The same part as built (`machined=False`, in the print's frame) and as
    finished (`machined=True`, face milled, bores bored, holes drilled), and
    shown mounted (`mounted=True`): one rotation of the frame, in the SDF.
  - References with `printed = False`: left out of the overhang check and of
    `with scene.printed_only():`.

Numbers and assumptions
-----------------------
Check every value from a standard against that standard before cutting
metal: they are rounded here.

    interfaces  Shoulder: 42 H7 pilot bore (+0/+25 um), 8 x M4 on a 56 mm
                circle. Elbow: 32 H7 (+0/+25 um), 6 x M4 on a 44 mm circle.
                The axes are 200 mm apart and the link is 56 mm deep.
    threads     M4, drilled 3.3 mm (118 deg point) and tapped after the
                print, 8 mm (2 D) engagement in the flanges. ISO 4762 8.8
                screws: VDI 2230 preload 4.5 kN (mu_G 0.12, 90 % of yield).
    machining   The bores print with a pointed roof inside the bore's
                circle, 0.3 mm undersize, and are bored to H7. The bottom
                face prints 0.5 mm proud and is face-milled flat to the
                datum, both flanges in one setup.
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
                wall 0.4 mm (walls 1.6 to 2.2, web 1.5).
    model       Both links are cantilevers. The shoulder hub is clamped,
                the elbow hub is rigid, and the load is applied at the elbow
                axis. The span between the hubs is integrated as a
                Timoshenko beam:
                  - Printed: the section is sampled from the SDF every few
                    mm, blends included, for area and bending. The hubs
                    count as rigid only inside their tubes. Torsion is by
                    Bredt's formula round the outer wall's mid-line: by
                    symmetry the web carries no twist shear.
                  - Baseline: milled from plate in one piece, so the joints
                    are rigid. Each hub pocketed to the printed hub's tube
                    over its bolt flange; the I-section the lightest on a
                    0.5 mm grid (walls at least 3 mm, flanges no wider than
                    the elbow's bolt flange) as stiff as the printed link.
                    Its twist is Vlasov's, with both ends held against
                    warping by the hubs (St Venant alone is also reported).
                    Fillets are left out: generous to the baseline.
                  - Checks:
                      * the peak stress at the root, with the bending stress
                        and the twist shear taken together (von Mises)
                      * the buckling stress of the widest flat panel, simply
                        supported (k = 4), against the bending stress
                      * the pressure under the screw heads

Key parameters (make_spec)
--------------------------
  span          shoulder axis to elbow axis (mm)
  depth         the link's depth along the axes (finished)
  half_width    the shaft's half-width at the shoulder and at the elbow
  swell         how far it swells past a straight taper between them (mm)
  slim          how far its depth slims at mid-span, each side (mm)
  wall          the shaft's wall at the shoulder and at the elbow
  hubs          (tube radius, flange radius, bore radius, bolt-circle
                radius, bolt count) for the shoulder and the elbow
  machined      face, bores and holes as finished (True) or as built (False)
  mounted       in the arm's frame (True) or the print's (False)
  cutaway       cut a window in the shaft to show a cell and the cables

Run:
    python Examples/Advanced/example_am_showcase.py             # finished and mounted, cut away, with references
    python Examples/Advanced/example_am_showcase.py --printed   # as built, with the overhang overlay
    python Examples/Advanced/example_am_showcase.py --report    # the comparison only
    python Examples/Advanced/example_am_showcase.py --render link.png [--quick]
"""

import math
import sys
from dataclasses import dataclass

import numpy as np

from fluidform import BuildVolume, Camera, CustomSDF, Material, Scene

# ── Numbers (see "Numbers and assumptions") ──────────────────────────────────

# Interfaces: finished bore radii, H7 band in um
SHOULDER_BORE, ELBOW_BORE = 21.0, 16.0
BORE_H7_UM = 25.0                        # H7 band for 30-50 mm
# M4 tapped holes and ISO 4762 screws
M4_TAP_DRILL = 3.3
M4_ENGAGE = 8.0
DRILL_POINT_DEG = 118.0
M4_DW, M4_CLEAR = 6.5, 4.5               # head bearing face, clearance in the actuator's flange
M4_PRELOAD = 4500.0                      # N, VDI 2230, 8.8, mu_G 0.12, 90 %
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
# Printing
PRINT_LIMIT_DEG = 45.0                   # from vertical (BuildVolume's convention)
OVERHANG_MARGIN_DEG = 5.0
MIN_WALL = 0.4                           # mm, LPBF AlSi10Mg
# Cables
CABLE_R = 3.5                            # the bundle
PORT_R = 4.5                             # the ports it runs through

# ── Materials (render) ───────────────────────────────────────────────────────
# Bead-blasted grey metal, dark anodised actuators, a pale cable bundle. No
# reds: the overhang overlay paints in red.
SKIN = Material(color=(0.80, 0.82, 0.84), alpha=1.0, metallic=0.0,
                roughness=0.55, ior=1.45)
ANODISED = Material(color=(0.16, 0.17, 0.19), alpha=1.0, metallic=1.0,
                    roughness=0.35, ior=1.45)
CABLE = Material(color=(0.92, 0.78, 0.30), alpha=1.0, metallic=0.0,
                 roughness=0.7, ior=1.45)

# The render: the link anodised (AlSi10Mg takes a dark, even bronze, not
# the bright colours of wrought alloy), the actuators as quiet glass.
ANODISED_LINK = Material(color=(0.27, 0.20, 0.13), alpha=1.0, metallic=0.9,
                         roughness=0.4, ior=1.45)
GLASS_REF = Material(color=(0.70, 0.74, 0.80), alpha=0.18, metallic=0.0,
                     roughness=0.05, ior=1.15)

# Mounted: from the cut-away side, above. As built: three-quarter, standing.
CAMERA_MOUNTED = ((150.0, 175.0, 235.0), (98.0, -8.0, 0.0))
CAMERA_PRINTED = ((300.0, 250.0, 330.0), (0.0, 122.0, 0.0))


# ── Spec ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Spec:
    """Every derived dimension in mm, in the print's frame: X across the
    link (in-plane), Y up (the build direction, along the link), Z along the
    joint axes. The bed is at y = 0. The shoulder axis is at (0, ys), the
    elbow axis at (0, ye). The bottom face (the actuators' side) is at
    z = z0 finished, z = zs as built; the top face at z = z1.

    Mounted (`mounted`), the SDF reads the arm's frame instead: X along the
    link from the shoulder axis, Y up the axes (the bottom face at Y = z0),
    Z across. p_print = (Z, X + ys, Y), a rotation."""

    L: float
    ys: float
    ye: float
    z0: float
    zs: float
    z1: float
    cp: float            # cos / sin of the print angle (50 deg from horizontal)
    sp: float
    a_s: float           # shaft half-width (X) at the shoulder and the elbow,
    a_e: float           # and how far it swells past the straight taper
    sw: float
    t_s: float           # shaft wall at the shoulder and the elbow
    t_e: float
    rc: float            # the shaft's corner radius, as a fraction of its half-width
    b: float             # shaft half-depth (Z) at the hubs, its centre, and
    zc: float            # how far it slims at mid-span, each side
    dz: float
    tw: float            # web
    ro_s: float          # hub tubes' outer radii
    ro_e: float
    rf_s: float          # flanges' outer radii
    rf_e: float
    zf: float            # the flanges' top face
    r_rim: float         # round on the hubs' top edges
    r_end: float         # round on the shaft's ends, inside the hubs
    k_fl: float          # fillet from each flange into its tube
    seat_s: float        # finished bore radii
    seat_e: float
    bore_s: float        # printed bore radii (undersize)
    bore_e: float
    rb_s: float          # bolt-circle radii and counts
    rb_e: float
    n_s: int
    n_e: int
    tap_r: float
    tap_apex: float      # apex of each drilled hole's point
    tap_c: float         # cos / sin of the point's half-angle
    tap_s: float
    t_h: float           # the hubs' wall round the cells
    fillet: float
    port_x: float        # ports at x = +-port_x, z = 0, radius port_r (0: none)
    port_r: float
    port_s: float        # top of the shoulder's ports, bottom of the elbow's
    port_e: float
    cut_x: float         # cutaway: x > cut_x for cut_lo < y < cut_hi
    cut_lo: float
    cut_hi: float
    machined: bool
    cutaway: bool
    mounted: bool

    def u(self, y):
        return np.clip((np.asarray(y, float) - self.ys) / self.L, 0.0, 1.0)

    def half_width(self, y):
        """The shaft's half-width at height y: a straight taper that swells
        most two thirds of the way up, necking into both hubs."""
        u = self.u(y)
        return self.a_s + (self.a_e - self.a_s) * u + 6.75 * self.sw * u * u * (1.0 - u)

    def half_depth(self, y):
        """The shaft's half-depth at height y: full at the hubs, slimmest at
        mid-span, flat where it meets them."""
        u = self.u(y)
        return self.b - 16.0 * self.dz * u * u * (1.0 - u) * (1.0 - u)

    def wall(self, y):
        return self.t_s + (self.t_e - self.t_s) * self.u(y)

    @property
    def depth(self):
        return self.z1 - self.z0

    @property
    def r_max(self):
        return max(self.rf_s, self.rf_e)

    def print_bounds(self):
        """The part's box in the print's frame."""
        r = self.r_max
        return (-r - 0.5, -0.5, self.zs - 0.5), (r + 0.5, self.ye + self.rf_e + 0.5, self.z1 + 0.5)


def make_spec(span=200.0, depth=56.0, axis_height=30.0, half_width=(21.0, 16.0), swell=2.0,
              slim=2.5, wall=(2.1, 1.9), web=1.5, corner=0.85,
              hubs=((25.0, 34.0, SHOULDER_BORE, 28.0, 8), (20.0, 28.0, ELBOW_BORE, 22.0, 6)),
              flange=10.5, hub_wall=2.0, fillet=18.0, rim=3.0, ports=True,
              machined=False, cutaway=False, mounted=False) -> Spec:
    pa = math.radians(90.0 - PRINT_LIMIT_DEG + OVERHANG_MARGIN_DEG)
    cp, sp = math.cos(pa), math.sin(pa)
    z0, z1 = -0.5 * depth, 0.5 * depth
    zs = z0 - FACE_STOCK
    ys, ye = axis_height, axis_height + span
    (ro_s, rf_s, seat_s, rb_s, n_s), (ro_e, rf_e, seat_e, rb_e, n_e) = hubs
    a_s, a_e = half_width
    t_s, t_e = wall
    us = np.linspace(0.0, 1.0, 201)
    a = a_s + (a_e - a_s) * us + 6.75 * swell * us * us * (1.0 - us)
    t = t_s + (t_e - t_s) * us
    if min(t_s, t_e, web) < 2.0 * MIN_WALL:
        raise ValueError("a wall is too thin to print")
    if np.any(corner * a < t + 0.5):
        raise ValueError("the shaft's corners must be rounder than its wall is thick")
    b = 0.5 * (z1 - zs)
    if np.any(corner * a > b - 16.0 * slim * us * us * (1.0 - us) ** 2):
        raise ValueError("the shaft's corners are bigger than it is deep")
    if a_s >= ro_s or a_e >= ro_e:
        raise ValueError("the shaft is wider than its hubs' tubes")
    if ys >= rf_s:
        raise ValueError("the shoulder's flange must reach the bed")
    if a_e - t_e >= (ro_e + hub_wall) * sp:
        raise ValueError("the cells would run past the elbow hub's keel")
    for ro, rf, seat, rb in ((ro_s, rf_s, seat_s, rb_s), (ro_e, rf_e, seat_e, rb_e)):
        if ro - seat < 2.0 * hub_wall:
            raise ValueError("a hub's tube is too thin round its bore")
        r_tap = 0.5 * M4_TAP_DRILL
        if rb - r_tap < seat + 2.0 or rb + r_tap > rf - 2.0:
            raise ValueError("the bolt circle doesn't fit on its flange")
    port_x = 0.0
    if ports:
        port_x = 0.5 * web + 0.6 + PORT_R
        if np.any(port_x + PORT_R > a - t - 0.6):
            raise ValueError("the shaft's cells are too narrow for the cable ports")
    tap_r = 0.5 * M4_TAP_DRILL
    half = math.radians(0.5 * DRILL_POINT_DEG)
    # The drill point starts where the full diameter ends, M4_ENGAGE in.
    tap_apex = z0 + M4_ENGAGE + tap_r / math.tan(half)
    if tap_apex > z0 + flange - 1.0:
        raise ValueError("the tapped holes would break through the flanges")
    return Spec(
        L=span, ys=ys, ye=ye, z0=z0, zs=zs, z1=z1, cp=cp, sp=sp,
        a_s=a_s, a_e=a_e, sw=swell, t_s=t_s, t_e=t_e, rc=corner,
        b=b, zc=0.5 * (z1 + zs), dz=slim, tw=web,
        ro_s=ro_s, ro_e=ro_e, rf_s=rf_s, rf_e=rf_e, zf=z0 + flange, r_rim=rim, r_end=8.0, k_fl=6.0,
        seat_s=seat_s, seat_e=seat_e, bore_s=seat_s - BORE_STOCK, bore_e=seat_e - BORE_STOCK,
        rb_s=rb_s, rb_e=rb_e, n_s=int(n_s), n_e=int(n_e),
        tap_r=tap_r, tap_apex=tap_apex, tap_c=math.cos(half), tap_s=math.sin(half),
        t_h=hub_wall, fillet=fillet,
        port_x=port_x, port_r=PORT_R if ports else 0.0,
        port_s=ys + ro_s + hub_wall + 3.0, port_e=ye - (ro_e + hub_wall) / cp - 3.0,
        cut_x=0.5 * web + 1.25, cut_lo=ys + 0.25 * span, cut_hi=ys + 0.72 * span,
        machined=bool(machined), cutaway=bool(cutaway), mounted=bool(mounted))


def finished(s: Spec, **kw) -> Spec:
    """The same spec, machined, in the print's frame, uncut (for measuring)."""
    return Spec(**{**s.__dict__, "machined": True, "cutaway": False, "mounted": False, **kw})


# ── SDF pieces, NumPy (each mirrored in WGSL below) ──────────────────────────
# All in the print's frame.

def _hyp(u, v):
    return np.sqrt(u * u + v * v)


def _smin(a, b, k):
    """Cubic smooth union: a fillet of size ~k, only in concave corners.
    Its gradient is a convex blend of the two, so it is 1-Lipschitz, and a
    fillet between two faces whose normals are at most 90 deg apart slopes
    no steeper than the steeper of them."""
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * h * k / 6.0


def _ring(dr, h, half_h):
    """Exact distance to a solid of revolution with a rectangular section."""
    qx, qy = dr, np.abs(h) - half_h
    return np.minimum(np.maximum(qx, qy), 0.0) + _hyp(np.maximum(qx, 0.0), np.maximum(qy, 0.0))


def _xyz(p):
    p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
    return p[:, 0], p[:, 1], p[:, 2]


def _to_print(p, s: Spec):
    """The print's frame from the frame the SDF reads (see Spec)."""
    p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
    if not s.mounted:
        return p
    return np.stack([p[:, 2], p[:, 0] + s.ys, p[:, 1]], 1)


def _bounds(lo, hi, s: Spec):
    """A print-frame box in the frame the SDF reads."""
    if not s.mounted:
        return tuple(lo), tuple(hi)
    return (lo[1] - s.ys, lo[2], lo[0]), (hi[1] - s.ys, hi[2], hi[0])


def teardrop(qx, qy, r, s: Spec):
    """A disc of radius r whose underside turns into a keel of two 50 deg
    faces, tangent to it, meeting at qy = -r / cp. 1-Lipschitz, exact on
    each face."""
    return np.minimum(_hyp(qx, qy) - r,
                      np.maximum(np.abs(qx) * s.sp - qy * s.cp - r, qy + r * s.cp))


def _rmax(a, b, r):
    """Intersection of two solids whose faces meet square, the edge rounded
    to radius r (exact where the two are exact and orthogonal)."""
    qa, qb = a + r, b + r
    return _hyp(np.maximum(qa, 0.0), np.maximum(qb, 0.0)) + np.minimum(np.maximum(qa, qb), 0.0) - r


def _rrect(x, z, a, b, rc):
    """A rounded rectangle, half-sizes a x b, corner radius rc."""
    qx, qz = np.abs(x) - a + rc, np.abs(z) - b + rc
    return _hyp(np.maximum(qx, 0.0), np.maximum(qz, 0.0)) + np.minimum(np.maximum(qx, qz), 0.0) - rc


def hubs(p, s: Spec, grow=0.0):
    """Both hubs: a teardrop tube through the link's depth round each bore,
    and a wider teardrop flange on the bottom face, filleted into it. The
    top edges are rounded. `grow` offsets them (the cells keep t_h off the
    hubs)."""
    x, y, z = _xyz(p)
    g = grow
    tube = np.minimum(teardrop(x, y - s.ys, s.ro_s + g, s), teardrop(x, y - s.ye, s.ro_e + g, s))
    flange = np.minimum(teardrop(x, y - s.ys, s.rf_s + g, s), teardrop(x, y - s.ye, s.rf_e + g, s))
    tube = np.maximum(_rmax(tube, z - s.z1 - g, s.r_rim + g), s.zs - g - z)
    flange = np.maximum(_rmax(flange, z - s.zf - g, s.r_rim + g), s.zs - g - z)
    return _smin(tube, flange, s.k_fl)


def shaft(p, s: Spec):
    """The shaft's outside, from axis to axis."""
    x, y, z = _xyz(p)
    a = s.half_width(y)
    d = _rrect(x, z - s.zc, a, s.half_depth(y), s.rc * a)
    # Ends rounded, so the blend into the hubs sees no edge.
    return _rmax(d, np.maximum(s.ys - y, y - s.ye), s.r_end)


def outer(p, s: Spec):
    """The outer solid, as built, before any holes: shaft and hubs,
    blended, on the bed. The blend would bulge past the faces where shaft
    and hub nearly touch, so it is held between them."""
    _, y, z = _xyz(p)
    d = np.maximum(_smin(shaft(p, s), hubs(p, s), s.fillet), np.abs(z - s.zc) - s.b)
    return np.maximum(d, -y)


def cavity(p, s: Spec):
    """The two cells: the shaft shrunk by its wall, either side of the web,
    t_h off the hubs (floored by the shoulder hub, roofed by the elbow's
    keel)."""
    x, y, z = _xyz(p)
    a, t = s.half_width(y), s.wall(y)
    d = _rrect(x, z - s.zc, a - t, s.half_depth(y) - t, s.rc * a - t)
    d = np.maximum(d, 0.5 * s.tw - np.abs(x))
    d = np.maximum(d, -hubs(p, s, s.t_h))
    return np.maximum(d, np.maximum(s.ys - y, y - s.ye))


def bores(p, s: Spec):
    """The pilot bores, through. As built, each has a pointed roof of two
    50 deg faces that meet on the bore's circle, 0.3 mm undersize; bored
    round to H7."""
    x, y, _ = _xyz(p)
    out = []
    for yc, seat, r0 in ((s.ys, s.seat_s, s.bore_s), (s.ye, s.seat_e, s.bore_e)):
        r = _hyp(x, y - yc)
        if s.machined:
            out.append(r - seat)
        else:
            out.append(np.maximum(r - r0, np.abs(x) * s.sp + (y - yc - r0) * s.cp))
    return np.minimum(*out)


def ports(p, s: Spec):
    """The cable ports, vertical, one each side of the web: from the shoulder
    bore up into the cells, and from the cells up into the elbow bore."""
    x, y, z = _xyz(p)
    if s.port_r <= 0.0:
        return np.full_like(x, 1e9)
    r = _hyp(np.abs(x) - s.port_x, z) - s.port_r
    sh = np.maximum(r, np.maximum(s.ys - y, y - s.port_s))
    el = np.maximum(r, np.maximum(s.port_e - y, y - s.ye))
    return np.minimum(sh, el)


def taps(p, s: Spec):
    """The drilled holes, up into the flanges from the bottom face, with a
    118 deg drill point. Folded into one sector of each bolt circle: the
    holes are at angle pi / n + k 2 pi / n from +Y."""
    x, y, z = _xyz(p)
    out = []
    for yc, rb, n in ((s.ys, s.rb_s, s.n_s), (s.ye, s.rb_e, s.n_e)):
        dx, dy = x, y - yc
        w = 2.0 * math.pi / n
        a = np.arctan2(dx, dy)
        f = a - w * np.floor(a / w) - 0.5 * w
        r0 = _hyp(dx, dy)
        r = _hyp(r0 * np.cos(f) - rb, r0 * np.sin(f))
        out.append(np.maximum(r - s.tap_r, r * s.tap_c + (z - s.tap_apex) * s.tap_s))
    return np.minimum(*out)


def voids(p, s: Spec):
    """Everything taken out of the outer solid."""
    d = np.minimum(np.minimum(bores(p, s), cavity(p, s)), ports(p, s))
    return np.minimum(d, taps(p, s)) if s.machined else d


def part_sdf(p, s: Spec):
    """The printed part, in the frame the spec reads."""
    q = _to_print(p, s)
    x, y, z = q[:, 0], q[:, 1], q[:, 2]
    d = np.maximum(outer(q, s), -voids(q, s))
    if s.machined:
        d = np.maximum(d, s.z0 - z)
    if s.cutaway:
        d = np.maximum(d, np.minimum(x - s.cut_x, np.minimum(y - s.cut_lo, s.cut_hi - y)))
    return d


# ── The same in WGSL ─────────────────────────────────────────────────────────

_WGSL_COMMON = """
fn PFX_smin(a: f32, b: f32, kk: f32) -> f32 {
    let h = max(kk - abs(a - b), 0.0) / kk;
    return min(a, b) - h * h * h * kk / 6.0;
}
fn PFX_td(q: vec2<f32>, r: f32) -> f32 {
    return min(length(q) - r, max(abs(q.x) * PFX_sp - q.y * PFX_cp - r, q.y + r * PFX_cp));
}
fn PFX_rrect(q: vec2<f32>, a: f32, b: f32, rc: f32) -> f32 {
    let d = abs(q) - vec2<f32>(a - rc, b - rc);
    return length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0) - rc;
}
fn PFX_u(y: f32) -> f32 {
    return clamp((y - PFX_ys) / PFX_L, 0.0, 1.0);
}
fn PFX_half(y: f32) -> f32 {
    let u = PFX_u(y);
    return PFX_a_s + (PFX_a_e - PFX_a_s) * u + 6.75 * PFX_sw * u * u * (1.0 - u);
}
fn PFX_hdep(y: f32) -> f32 {
    let u = PFX_u(y);
    return PFX_b - 16.0 * PFX_dz * u * u * (1.0 - u) * (1.0 - u);
}
fn PFX_rmax(a: f32, b: f32, r: f32) -> f32 {
    let q = vec2<f32>(a + r, b + r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}
fn PFX_hubs(p: vec3<f32>, g: f32) -> f32 {
    let qs = vec2<f32>(p.x, p.y - PFX_ys);
    let qe = vec2<f32>(p.x, p.y - PFX_ye);
    let tube = max(PFX_rmax(min(PFX_td(qs, PFX_ro_s + g), PFX_td(qe, PFX_ro_e + g)), p.z - PFX_z1 - g, PFX_r_rim + g),
                   PFX_zs - g - p.z);
    let fl = max(PFX_rmax(min(PFX_td(qs, PFX_rf_s + g), PFX_td(qe, PFX_rf_e + g)), p.z - PFX_zf - g, PFX_r_rim + g),
                 PFX_zs - g - p.z);
    return PFX_smin(tube, fl, PFX_k_fl);
}
fn PFX_outer(p: vec3<f32>) -> f32 {
    let a = PFX_half(p.y);
    let sh = PFX_rmax(PFX_rrect(vec2<f32>(p.x, p.z - PFX_zc), a, PFX_hdep(p.y), PFX_rc * a),
                      max(PFX_ys - p.y, p.y - PFX_ye), PFX_r_end);
    let d = max(PFX_smin(sh, PFX_hubs(p, 0.0), PFX_fillet), abs(p.z - PFX_zc) - PFX_b);
    return max(d, -p.y);
}
fn PFX_cavity(p: vec3<f32>) -> f32 {
    let a = PFX_half(p.y);
    let t = PFX_t_s + (PFX_t_e - PFX_t_s) * PFX_u(p.y);
    var d = PFX_rrect(vec2<f32>(p.x, p.z - PFX_zc), a - t, PFX_hdep(p.y) - t, PFX_rc * a - t);
    d = max(d, 0.5 * PFX_tw - abs(p.x));
    d = max(d, -PFX_hubs(p, PFX_t_h));
    return max(d, max(PFX_ys - p.y, p.y - PFX_ye));
}
fn PFX_tap(q: vec2<f32>, z: f32, rb: f32, n: f32) -> f32 {
    let w = 6.283185307179586 / n;
    let a = atan2(q.x, q.y);
    let f = a - w * floor(a / w) - 0.5 * w;
    let r0 = length(q);
    let r = length(vec2<f32>(r0 * cos(f) - rb, r0 * sin(f)));
    return max(r - PFX_tap_r, r * PFX_tap_c + (z - PFX_tap_apex) * PFX_tap_s);
}
"""

_WGSL_BORES_BUILT = """
fn PFX_bore(q: vec2<f32>, r0: f32) -> f32 {
    return max(length(q) - r0, abs(q.x) * PFX_sp + (q.y - r0) * PFX_cp);
}
"""

_WGSL_BORES_FINISHED = """
fn PFX_bore(q: vec2<f32>, r0: f32) -> f32 {
    return length(q) - r0;
}
"""

_WGSL_PORTS = """
fn PFX_ports(p: vec3<f32>) -> f32 {
    let r = length(vec2<f32>(abs(p.x) - PFX_port_x, p.z)) - PFX_port_r;
    let sh = max(r, max(PFX_ys - p.y, p.y - PFX_port_s));
    let el = max(r, max(PFX_port_e - p.y, p.y - PFX_ye));
    return min(sh, el);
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


def _wgsl_frame(s: Spec):
    """`q`, the print-frame point, from `p`."""
    return "let q = vec3<f32>(p.z, p.x + PFX_ys, p.y);" if s.mounted else "let q = p;"


def _spec_consts(s: Spec):
    keys = ("L", "ys", "ye", "z0", "zs", "z1", "cp", "sp", "a_s", "a_e", "sw", "t_s", "t_e", "rc",
            "b", "zc", "dz", "tw", "ro_s", "ro_e", "rf_s", "rf_e", "zf", "r_rim", "r_end", "k_fl", "rb_s", "rb_e", "n_s", "n_e",
            "tap_r", "tap_apex", "tap_c", "tap_s", "t_h", "fillet", "port_x", "port_r", "port_s", "port_e",
            "cut_x", "cut_lo", "cut_hi")
    v = {k: getattr(s, k) for k in keys}
    v["r0_s"] = s.seat_s if s.machined else s.bore_s
    v["r0_e"] = s.seat_e if s.machined else s.bore_e
    ports = _WGSL_PORTS if s.port_r > 0.0 else "fn PFX_ports(p: vec3<f32>) -> f32 { return 1e9; }\n"
    return (_consts(v) + _WGSL_COMMON + ports
            + (_WGSL_BORES_FINISHED if s.machined else _WGSL_BORES_BUILT))


def _part_wgsl(s: Spec):
    w = [_wgsl_frame(s),
         "let vb = min(PFX_bore(vec2<f32>(q.x, q.y - PFX_ys), PFX_r0_s), PFX_bore(vec2<f32>(q.x, q.y - PFX_ye), PFX_r0_e));",
         "var v = min(min(vb, PFX_cavity(q)), PFX_ports(q));"]
    if s.machined:
        w.append("v = min(v, min(PFX_tap(vec2<f32>(q.x, q.y - PFX_ys), q.z, PFX_rb_s, PFX_n_s),"
                 " PFX_tap(vec2<f32>(q.x, q.y - PFX_ye), q.z, PFX_rb_e, PFX_n_e)));")
    w.append("var d = max(PFX_outer(q), -v);")
    if s.machined:
        w.append("d = max(d, PFX_z0 - q.z);")
    if s.cutaway:
        w.append("d = max(d, min(q.x - PFX_cut_x, min(q.y - PFX_cut_lo, PFX_cut_hi - q.y)));")
    w.append("return d;")
    return "\n    ".join(w)


class ArmLink(CustomSDF):
    """The printed link: the shaft and hubs, hollowed into two cells, with
    the bores, ports and (finished) drilled holes."""

    # The pieces are 1-Lipschitz except the shaft, whose taper adds a little
    # (sqrt(1 + 1.8 |a'|^2) with |a'| < 0.07); measured in the tests.
    LIPSCHITZ = 1.05

    def __init__(self, spec: Spec, **kwargs):
        super().__init__(**kwargs)
        self.spec = spec
        self.HELPERS = _spec_consts(spec)
        self.WGSL = _part_wgsl(spec)

    def sdf_bounds(self):
        return _bounds(*self.spec.print_bounds(), self.spec)

    def sdf_numpy(self, p, k):
        return part_sdf(p, self.spec)


# ── Reference parts (not printed) ────────────────────────────────────────────

ACT_LEN = (42.0, 34.0)                   # shoulder and elbow actuator bodies under the face
ACT_BORE = 8.0                           # their hollow shafts' radius (the cables pass)
SPIGOT = (6.0, 3.0)                      # spigot length into the pilot bore, its wall


class Actuators(CustomSDF):
    """The two actuators, under the finished face: hollow-shaft bodies as
    wide as the flanges, with their spigots in the pilot bores. Drawn on
    the finished part only (as built, the face has stock on it)."""

    LIPSCHITZ = 1.0
    EXACT = False

    def __init__(self, spec: Spec, **kwargs):
        super().__init__(**kwargs)
        s = self.s = spec
        r = s.r_max + 0.5
        self.bounds = _bounds((-r, s.ys - r, s.z0 - max(ACT_LEN) - 0.5),
                              (r, s.ye + r, s.z0 + SPIGOT[0] + 0.5), s)
        self.HELPERS = _consts(dict(ys=s.ys, ye=s.ye, z0=s.z0, rf_s=s.rf_s, rf_e=s.rf_e,
                                    seat_s=s.seat_s, seat_e=s.seat_e, len_s=ACT_LEN[0], len_e=ACT_LEN[1],
                                    r_in=ACT_BORE, sp_l=SPIGOT[0], sp_t=SPIGOT[1])) + _WGSL_RING
        self.WGSL = _wgsl_frame(s) + """
    let r_s = length(vec2<f32>(q.x, q.y - PFX_ys));
    let r_e = length(vec2<f32>(q.x, q.y - PFX_ye));
    let body_s = PFX_ring(abs(r_s - 0.5 * (PFX_rf_s + PFX_r_in)) - 0.5 * (PFX_rf_s - PFX_r_in),
                          q.z - (PFX_z0 - 0.5 * PFX_len_s), 0.5 * PFX_len_s);
    let body_e = PFX_ring(abs(r_e - 0.5 * (PFX_rf_e + PFX_r_in)) - 0.5 * (PFX_rf_e - PFX_r_in),
                          q.z - (PFX_z0 - 0.5 * PFX_len_e), 0.5 * PFX_len_e);
    let spig_s = PFX_ring(abs(r_s - (PFX_seat_s - 0.5 * PFX_sp_t)) - 0.5 * PFX_sp_t,
                          q.z - (PFX_z0 + 0.5 * PFX_sp_l), 0.5 * PFX_sp_l);
    let spig_e = PFX_ring(abs(r_e - (PFX_seat_e - 0.5 * PFX_sp_t)) - 0.5 * PFX_sp_t,
                          q.z - (PFX_z0 + 0.5 * PFX_sp_l), 0.5 * PFX_sp_l);
    return min(min(body_s, body_e), min(spig_s, spig_e));"""

    def sdf_bounds(self):
        return self.bounds

    def sdf_numpy(self, p, k):
        s = self.s
        x, y, z = _xyz(_to_print(p, s))
        out = []
        for yc, rf, seat, ln in ((s.ys, s.rf_s, s.seat_s, ACT_LEN[0]), (s.ye, s.rf_e, s.seat_e, ACT_LEN[1])):
            r = _hyp(x, y - yc)
            body = _ring(np.abs(r - 0.5 * (rf + ACT_BORE)) - 0.5 * (rf - ACT_BORE), z - (s.z0 - 0.5 * ln), 0.5 * ln)
            spig = _ring(np.abs(r - (seat - 0.5 * SPIGOT[1])) - 0.5 * SPIGOT[1],
                         z - (s.z0 + 0.5 * SPIGOT[0]), 0.5 * SPIGOT[0])
            out.append(np.minimum(body, spig))
        return np.minimum(*out)


def cable_path(s: Spec):
    """The cable bundle's centre line, in the print's frame: out of the
    shoulder actuator's hollow shaft, up the shoulder bore, through a port
    into the +X cell, up it, through a port into the elbow bore and down
    the elbow actuator's shaft."""
    x = s.port_x if s.port_r > 0.0 else 0.5 * s.tw + 0.6 + PORT_R
    return [(0.0, s.ys, s.z0 - ACT_LEN[0] + 2.0), (0.0, s.ys, -4.0), (x, s.ys + 10.0, 0.0),
            (x, s.ye - 10.0, 0.0), (0.0, s.ye, -4.0), (0.0, s.ye, s.z0 - ACT_LEN[1] + 2.0)]


class CableBundle(CustomSDF):
    """The cable bundle: capsules along `cable_path`."""

    LIPSCHITZ = 1.0
    EXACT = True

    def __init__(self, spec: Spec, **kwargs):
        super().__init__(**kwargs)
        s = self.s = spec
        self.pts = np.array(cable_path(s), float)
        r = CABLE_R + 0.5
        self.bounds = _bounds(self.pts.min(0) - r, self.pts.max(0) + r, s)
        vec = lambda v: "vec3<f32>(" + ", ".join(f"{float(c)!r}" for c in v) + ")"
        segs = [f"PFX_seg(q, {vec(a)}, {vec(b)})" for a, b in zip(self.pts[:-1], self.pts[1:])]
        body = segs[0]
        for sg in segs[1:]:
            body = f"min({body}, {sg})"
        self.HELPERS = _consts(dict(ys=s.ys, cr=CABLE_R)) + """
fn PFX_seg(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}
"""
        self.WGSL = _wgsl_frame(s) + f"\n    return {body} - PFX_cr;"

    def sdf_bounds(self):
        return self.bounds

    def sdf_numpy(self, p, k):
        q = _to_print(p, self.s)
        d = np.full(len(q), np.inf)
        for a, b in zip(self.pts[:-1], self.pts[1:]):
            ba = b - a
            h = np.clip(((q - a) * ba).sum(1) / float(ba @ ba), 0.0, 1.0)
            d = np.minimum(d, np.linalg.norm(q - a - h[:, None] * ba, axis=1))
        return d - CABLE_R


# ── Builders ─────────────────────────────────────────────────────────────────

def build_link_objects(references: bool = True, **spec_kw):
    """The printed link and, on the finished part with `references`, the
    actuators and the cable bundle (as built, nothing is mounted yet).
    Returns (objects, spec)."""
    spec = make_spec(**spec_kw)
    link = ArmLink(spec, name="Arm link", info={"role": "Printed (AlSi10Mg)"})
    link.material = SKIN
    objects = [link]
    if references and spec.machined:
        act = Actuators(spec, name="Shoulder and elbow actuators")
        act.material = ANODISED
        cable = CableBundle(spec, name="Cable bundle")
        cable.material = CABLE
        for r in (act, cable):
            # Not part of the print: skipped by the overhang overlay and by
            # `with scene.printed_only():` (mesh export, printability checks).
            r.printed = False
            objects.append(r)
    return objects, spec


def build_scene(*, headless: bool = False, res: tuple = (1280, 720), show_controls: bool = True,
                overhang: bool | None = None, machined: bool = True, cutaway: bool = True,
                references: bool = True, **spec_kw) -> Scene:
    """The scene: finished, mounted and cut away by default; `machined=False`
    for the part as built, standing on the bed, with the overhang overlay."""
    spec_kw.setdefault("mounted", machined)
    objects, spec = build_link_objects(references=references, machined=machined, cutaway=cutaway, **spec_kw)
    show = (not machined) if overhang is None else overhang
    # The build plate only as built (the overlay needs one).
    build_volume = None
    if show:
        h = spec.ye + spec.rf_e + 20.0
        build_volume = BuildVolume(center=[0.0, 0.5 * h, 0.0], size=[130.0, h, 130.0],
                                   self_supporting_angle_deg=PRINT_LIMIT_DEG, layer_height=0.03)
    pos, target = CAMERA_MOUNTED if spec.mounted else CAMERA_PRINTED
    scene = Scene(name="Printed SCARA Arm Link", res=res, camera=Camera(pos=pos, target=target),
                  build_volume=build_volume, theme="Classic", show_controls=show_controls,
                  objects=objects, headless=headless)
    # Overhang overlay: printed faces past the limit get painted. As built,
    # nothing but the bed contact should be.
    scene.show_overhang = show
    scene.overhang_overlay_alpha = 0.6
    return scene


# ── Reduced-order structural model ───────────────────────────────────────────

@dataclass
class Section:
    E: float
    A: float          # area
    I_v: float        # for bending along the axes (sag)
    I_h: float        # for bending in-plane
    As_v: float       # shear areas, along the axes and in-plane
    As_h: float
    J: float          # torsion constant
    c_v: float        # extreme fibres
    c_h: float
    A_m: float        # the outer wall's enclosed area and thickness, for
    t: float          # its twist shear (Bredt)
    J_share: float    # the outer wall's share of J
    panel: float      # the widest flat panel, for buckling


def shaft_cell(s: Spec, y: float):
    """Bredt's cell for the shaft at height y: the outer wall's mid-line
    (a rounded rectangle). Returns (enclosed area, perimeter, wall)."""
    a, b, t = float(s.half_width(y)), float(s.half_depth(y)), float(s.wall(y))
    am, bm, rm = a - 0.5 * t, b - 0.5 * t, s.rc * a - 0.5 * t
    return 4.0 * am * bm - (4.0 - math.pi) * rm * rm, 4.0 * (am + bm) - (8.0 - 2.0 * math.pi) * rm, t


def section_at(s: Spec, y: float, h: float = 0.1) -> Section:
    """The link's section at height y (print frame), sampled from the
    finished SDF for area and bending, blends included; torsion and shear
    from the shaft's walls."""
    fin = finished(s)
    r = fin.r_max + 1.0
    xs = np.arange(-r + 0.5 * h, r, h)
    zs = np.arange(fin.z0 + 0.5 * h, fin.z1, h)
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    P = np.stack([X.ravel(), np.full(X.size, y), Z.ravel()], 1)
    m = part_sdf(P, fin) < 0.0
    dA = h * h
    A = m.sum() * dA
    xc, zc = P[m, 0].mean(), P[m, 2].mean()
    I_v = ((P[m, 2] - zc) ** 2).sum() * dA
    I_h = ((P[m, 0] - xc) ** 2).sum() * dA
    A_m, per, t = shaft_cell(fin, y)
    a, b = float(fin.half_width(y)), float(fin.half_depth(y))
    # Shear: along the axes down the side walls and the web; in-plane along
    # the faces.
    As_v = (2.0 * t + fin.tw) * 2.0 * (b - t)
    As_h = 2.0 * t * 2.0 * (a - t)
    panel = max(2.0 * (b - fin.rc * a), a - fin.rc * a)
    return Section(ALSI10MG[1], A, I_v, I_h, As_v, As_h, 4.0 * A_m ** 2 * t / per,
                   c_v=float(np.abs(P[m, 2] - zc).max()), c_h=float(np.abs(P[m, 0] - xc).max()),
                   A_m=A_m, t=t, J_share=1.0, panel=panel)


def box_section(E, h, b, t) -> Section:
    """A rectangular tube h (along the axes) x b (in-plane), wall t."""
    hi, bi = h - 2.0 * t, b - 2.0 * t
    A = h * b - hi * bi
    A_m = (h - t) * (b - t)
    J = 4.0 * A_m ** 2 * t / (2.0 * (h - t + b - t))
    return Section(E, A, (b * h ** 3 - bi * hi ** 3) / 12.0, (h * b ** 3 - hi * bi ** 3) / 12.0,
                   2.0 * t * h, 2.0 * t * b, J, 0.5 * h, 0.5 * b, A_m, t, 1.0, max(h, b) - 2.0 * t)


def cantilever(sections, xs, L):
    """Tip compliances of a cantilever clamped at xs[0], rigid past xs[-1],
    loaded at x = L: Timoshenko bending (along the axes and in-plane) by the
    trapezium rule over the sections, and twist. Returns the stiffnesses
    (k_v N/mm, k_h N/mm, k_t Nmm/rad)."""
    xs = np.asarray(xs, float)
    G = sections[0].E / (2.0 * (1.0 + NU))
    f_v = np.array([(L - x) ** 2 / (sc.E * sc.I_v) + 1.0 / (G * sc.As_v) for x, sc in zip(xs, sections)])
    f_h = np.array([(L - x) ** 2 / (sc.E * sc.I_h) + 1.0 / (G * sc.As_h) for x, sc in zip(xs, sections)])
    f_t = np.array([1.0 / (G * sc.J) for sc in sections])
    trap = lambda f: float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(xs)))
    return 1.0 / trap(f_v), 1.0 / trap(f_h), 1.0 / trap(f_t)


def _root_stress(sec: Section, arm: float):
    """Worst stress at the root: the vertical load and the elbow moment as
    bending, with the elbow moment as twist on top (von Mises), or the
    in-plane load. Returns (sigma_vm MPa, sigma_bending MPa)."""
    M_v = DESIGN_LOAD_V * arm + DESIGN_MOMENT * 1e3
    s_v = M_v * sec.c_v / sec.I_v
    tau = DESIGN_MOMENT * 1e3 * sec.J_share / (2.0 * sec.A_m * sec.t)
    s_h = DESIGN_LOAD_H * arm * sec.c_h / sec.I_h
    return max(math.sqrt(s_v ** 2 + 3.0 * tau ** 2), s_h + s_v), s_v


def plate_buckling(E, t, w, k=4.0):
    """Buckling stress of a flat panel w wide, t thick, simply supported."""
    return k * math.pi ** 2 * E / (12.0 * (1.0 - NU ** 2)) * (t / w) ** 2


# Baseline: milled from 6061-T6 plate as deep as the link, in one piece with
# the same interfaces: each hub pocketed to a tube round its bore (the
# printed hub's tube) over a bolt flange as thick as the printed one, joined
# by an I-section (flanges on the two faces, a web between) sized at least
# mass to be as stiff as the printed link in sag, in-plane bending and twist.
MILL_MIN_WALL = 3.0                      # mm, walls of a pocket 26 mm deep
MILL_STEP = 0.5                          # mm, the sizing grid
# Stock-built, the link the printed one first replaced: two hub rings
# milled from bar bolted to a 50 x 30 x 3 rectangular tube.
BASE_TUBE = (50.0, 30.0, 3.0)            # along the axes, in-plane, wall


def i_section(E, h, bf, tf, tw) -> Section:
    """An I-section h deep along the axes: flanges bf wide (in-plane) and tf
    thick on the two faces, a web tw thick. Open, so its twist is
    St Venant's J = sum b t^3 / 3; the warping constant is in `Cw`."""
    hw = h - 2.0 * tf
    A = 2.0 * bf * tf + hw * tw
    I_v = (bf * h ** 3 - (bf - tw) * hw ** 3) / 12.0
    I_h = (2.0 * tf * bf ** 3 + hw * tw ** 3) / 12.0
    J = (2.0 * bf * tf ** 3 + hw * tw ** 3) / 3.0
    sec = Section(E, A, I_v, I_h, tw * h, 2.0 * tf * bf * 5.0 / 6.0, J, 0.5 * h, 0.5 * bf,
                  A_m=0.0, t=max(tf, tw), J_share=0.0, panel=0.5 * (bf - tw))
    sec.Cw = tf * bf ** 3 / 12.0 * (h - tf) ** 2 / 2.0
    return sec


def open_twist(sec: Section, L: float, restrained: bool = True) -> float:
    """Twist stiffness (Nmm/rad) of an open section L long. Restrained: the
    hubs it is milled into hold both ends' flanges flat (Vlasov), which
    stiffens a short member many times; free: St Venant alone."""
    G = sec.E / (2.0 * (1.0 + NU))
    if not restrained:
        return G * sec.J / L
    lam = math.sqrt(sec.E * sec.Cw / (G * sec.J))
    return G * sec.J / (L - 2.0 * lam * math.tanh(L / (2.0 * lam)))


def _hub_volumes(s: Spec):
    """Pocketed hubs: the tube round the seat the full depth, the bolt
    flange out to its radius, less the tapped holes. (shoulder, elbow) mm^3."""
    fl = s.zf - s.z0
    tap = math.pi * (0.5 * M4_TAP_DRILL) ** 2 * M4_ENGAGE
    return (math.pi * ((s.ro_s ** 2 - s.seat_s ** 2) * s.depth + (s.rf_s ** 2 - s.ro_s ** 2) * fl) - s.n_s * tap,
            math.pi * ((s.ro_e ** 2 - s.seat_e ** 2) * s.depth + (s.rf_e ** 2 - s.ro_e ** 2) * fl) - s.n_e * tap)


def baseline(s: Spec | None = None, target: tuple | None = None) -> dict:
    """The milled link: the lightest I-section (flanges no wider than the
    elbow's bolt flange, every wall at least MILL_MIN_WALL) that is as stiff
    as `target` (k_v, k_h, k_t; default the printed link's) with the hubs
    rigid and holding its ends against warping."""
    s = s or make_spec()
    if target is None:
        target = printed_stiffness(s)[0]
    rho, E = AL6061_T6[0], AL6061_T6[1]
    x0, x1 = s.rf_s, s.L - s.rf_e
    Ls = x1 - x0
    hub_s, hub_e = _hub_volumes(s)
    best = None
    walls = np.arange(MILL_MIN_WALL, 12.0 + 1e-9, MILL_STEP)
    for bf in np.arange(20.0, 2.0 * s.rf_e + 1e-9, 1.0):
        for tf in walls:
            for tw in walls:
                sec = i_section(E, s.depth, bf, tf, tw)
                vol = hub_s + hub_e + sec.A * Ls
                if best is not None and vol >= best[0]:
                    continue
                k_v, k_h, _ = cantilever([sec, sec], [x0, x1], s.L)
                k_t = open_twist(sec, Ls)
                if k_v >= target[0] and k_h >= target[1] and k_t >= target[2]:
                    best = (vol, sec, (bf, tf, tw), k_v, k_h, k_t)
    vol, sec, dims, k_v, k_h, k_t = best
    # Root stress: the bending as for the printed link, the twist as St
    # Venant shear in the thickest wall (the warping stresses at a
    # restrained end are left out: the margin is wide).
    arm = s.L - x0
    s_v = (DESIGN_LOAD_V * arm + DESIGN_MOMENT * 1e3) * sec.c_v / sec.I_v
    tau = DESIGN_MOMENT * 1e3 * sec.t / sec.J
    s_h = DESIGN_LOAD_H * arm * sec.c_h / sec.I_h
    sig = max(math.sqrt(s_v ** 2 + 3.0 * tau ** 2), s_h + s_v)
    g_mm2 = rho * 1e-3                                   # g per mm^3
    inertia = g_mm2 * (sec.A * (x1 ** 3 - x0 ** 3) / 3.0 + hub_e * s.L ** 2) * 1e-9   # kg m^2
    return {"k_v": k_v, "k_h": k_h, "k_t": k_t, "k_t_free": open_twist(sec, Ls, restrained=False),
            "sigma": sig, "sigma_bending": s_v, "volume_cm3": vol / 1000.0, "mass_g": vol * g_mm2,
            "section": sec, "dims": dims, "inertia": inertia, "material": AL6061_T6}


def stock_baseline(s: Spec | None = None) -> dict:
    """The stock-built link's mass and stiffness (hub rings and a tube)."""
    s = s or make_spec()
    rho, E = AL6061_T6[0], AL6061_T6[1]
    th, tb, tt = BASE_TUBE
    sec = box_section(E, th, tb, tt)
    x0, x1 = s.rf_s, s.L - s.rf_e
    taps_v = math.pi * (0.5 * M4_TAP_DRILL) ** 2 * M4_ENGAGE * (s.n_s + s.n_e)
    hub_v = math.pi * ((s.rf_s ** 2 - s.seat_s ** 2) + (s.rf_e ** 2 - s.seat_e ** 2)) * s.depth - taps_v
    vol = hub_v + sec.A * (x1 - x0)
    k_v, k_h, k_t = cantilever([sec, sec], [x0, x1], s.L)
    return {"k_v": k_v, "k_h": k_h, "k_t": k_t, "mass_g": vol / 1000.0 * rho}


def first_mode(k_v: float, mass_g: float, tip_kg: float | None = None) -> float:
    """First sag mode, Hz: the link's stiffness at the elbow carrying the
    elbow's load as a mass (DESIGN_LOAD_V / g) plus 0.236 of its own."""
    tip = DESIGN_LOAD_V / 9.81 if tip_kg is None else tip_kg
    return math.sqrt(k_v * 1e3 / (tip + 0.236 * mass_g * 1e-3)) / (2.0 * math.pi)


def measure(s: Spec | None = None, samples: int = 400_000, backend: str = "numpy", seed: int = 1) -> dict:
    """Volume and mass of the finished printed part, by sampling its SDF
    (stratified on a jittered grid)."""
    s = s or make_spec()
    link = ArmLink(finished(s))
    rng = np.random.default_rng(seed)
    lo, hi = map(np.asarray, link.sdf_bounds())
    ext = hi - lo
    n = ext / np.prod(ext) ** (1 / 3) * samples ** (1 / 3)
    n = np.maximum(np.round(n).astype(int), 8)
    g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3)
    P = lo + (g + rng.random(g.shape)) / n * ext
    if backend == "numpy":
        d = link.sdf_numpy(P, ())
    else:
        d = np.asarray(link.evaluate(P, backend=backend), np.float64)
    inside = d < 0.0
    vol = float(inside.mean() * np.prod(ext)) / 1000.0
    dm = float(np.prod(ext)) / len(P) * ALSI10MG[0] * 1e-3          # g per sample
    r2 = P[inside, 0] ** 2 + (P[inside, 1] - s.ys) ** 2               # mm^2 from the shoulder axis
    return {"volume_cm3": vol, "mass_g": vol * ALSI10MG[0], "inertia": float(r2.sum()) * dm * 1e-9}


def printed_stiffness(s: Spec, stations: int = 21):
    """The printed link's stiffness: stations from the shoulder's tube to
    the elbow's. Returns ((k_v, k_h, k_t), sections, heights)."""
    ys = np.linspace(s.ys + s.ro_s, s.ye - s.ro_e, stations)
    secs = [section_at(s, float(y)) for y in ys]
    return cantilever(secs, ys, s.ye), secs, ys


def compare(s: Spec | None = None, samples: int = 400_000, backend: str = "numpy") -> dict:
    """The printed link against the stock-built one."""
    s = s or make_spec()
    m = measure(s, samples, backend)
    (k_v, k_h, k_t), secs, ys = printed_stiffness(s)
    root = secs[0]
    sig, sig_b = _root_stress(root, s.ye - ys[0])
    # Buckling: the widest flat panel along the shaft, at its own wall,
    # against the bending stress where it is.
    buckle = min(plate_buckling(sc.E, sc.t, sc.panel) / max(
        (DESIGN_LOAD_V * (s.ye - y) + DESIGN_MOMENT * 1e3) * sc.c_v / sc.I_v, 1e-9)
        for sc, y in zip(secs, ys))
    p = dict(m, k_v=k_v, k_h=k_h, k_t=k_t, sigma=sig, sigma_bending=sig_b, section=root,
             buckling_margin=buckle, material=ALSI10MG)
    b = baseline(s, (k_v, k_h, k_t))
    a_head = 0.25 * math.pi * (M4_DW ** 2 - M4_CLEAR ** 2)
    for r, mat in ((p, ALSI10MG), (b, AL6061_T6)):
        r["sag_um"] = 1e3 * DESIGN_LOAD_V / r["k_v"]
        r["twist_mdeg"] = 1e3 * math.degrees(DESIGN_MOMENT * 1e3 / r["k_t"])
        r["safety_yield"] = mat[2] / r["sigma"]
        r["head_pressure"] = M4_PRELOAD / a_head
        r["head_pressure_limit"] = 0.9 * mat[3]
        r["k_v_per_g"] = r["k_v"] / r["mass_g"]
        r["f1"] = first_mode(r["k_v"], r["mass_g"])
    p["k_t_free"] = p["k_t"]                     # closed: no warping to restrain
    return {"printed": p, "baseline": b, "stock": stock_baseline(s), "mass_ratio": b["mass_g"] / p["mass_g"],
            "inertia_ratio": b["inertia"] / p["inertia"], "f1_ratio": p["f1"] / b["f1"],
            "twist_free_ratio": p["k_t"] / b["k_t_free"],
            "k_v_ratio": p["k_v"] / b["k_v"], "k_h_ratio": p["k_h"] / b["k_h"], "k_t_ratio": p["k_t"] / b["k_t"],
            "specific_ratio": p["k_v_per_g"] / b["k_v_per_g"]}


def print_report(cmp: dict | None = None, s: Spec | None = None) -> dict:
    s = s or make_spec()
    cmp = cmp or compare(s)
    p, b = cmp["printed"], cmp["baseline"]
    bf, tf, tw = b["dims"]
    print("  Printed SCARA link (LPBF AlSi10Mg) vs one milled from 6061-T6 plate, "
          f"{s.L:.0f} mm between axes, {s.depth:.0f} mm deep")
    print(f"    milled: pocketed hubs and an I-section, flanges {bf:.0f} x {tf:.1f}, web {tw:.1f} mm, "
          "sized to the printed link's stiffness")
    print(f"    {'':30s}{'printed':>12s}{'milled':>12s}")
    rows = [("mass (g)", p["mass_g"], b["mass_g"], "{:.0f}"),
            ("sag stiffness k_v (N/mm)", p["k_v"], b["k_v"], "{:.0f}"),
            ("in-plane stiffness k_h (N/mm)", p["k_h"], b["k_h"], "{:.0f}"),
            ("twist stiffness (Nm/deg)", p["k_t"] * 1e-3 * math.pi / 180, b["k_t"] * 1e-3 * math.pi / 180,
             "{:.0f}"),
            ("  if the hubs let it warp", p["k_t_free"] * 1e-3 * math.pi / 180,
             b["k_t_free"] * 1e-3 * math.pi / 180, "{:.0f}"),
            ("inertia about shoulder (g m^2)", p["inertia"] * 1e3, b["inertia"] * 1e3, "{:.2f}"),
            (f"first sag mode, {DESIGN_LOAD_V / 9.81:.0f} kg on it (Hz)", p["f1"], b["f1"], "{:.0f}"),
            ("k_v per gram (N/mm/g)", p["k_v_per_g"], b["k_v_per_g"], "{:.1f}"),
            (f"sag at {DESIGN_LOAD_V:.0f} N (um)", p["sag_um"], b["sag_um"], "{:.0f}"),
            (f"twist at {DESIGN_MOMENT:.0f} Nm (mdeg)", p["twist_mdeg"], b["twist_mdeg"], "{:.0f}"),
            ("peak stress (MPa)", p["sigma"], b["sigma"], "{:.1f}"),
            ("yield safety", p["safety_yield"], b["safety_yield"], "{:.0f}"),
            ("head pressure (MPa)", p["head_pressure"], b["head_pressure"], "{:.0f}")]
    for name, a, c, fmt in rows:
        print(f"    {name:30s}{fmt.format(a):>12s}{fmt.format(c):>12s}")
    print(f"    {'  limit 0.9 R_m':30s}{p['head_pressure_limit']:>12.0f}{b['head_pressure_limit']:>12.0f}")
    print(f"    the widest flat panel buckles at {p['buckling_margin']:.0f}x the bending stress on it")
    print(f"  Mass and inertia are a tie ({p['mass_g']:.0f} g printed, {b['mass_g']:.0f} g milled); the milled link, "
          f"sized by twist, is stiffer in sag (first mode {b['f1']:.0f} Hz against {p['f1']:.0f}).")
    print(f"  What the print buys: a closed section, whose twist stiffness doesn't rest on its ends: the milled "
          f"I-section keeps {1.0 / cmp['twist_free_ratio']:.0%} of its own if the hubs let it warp "
          f"({cmp['twist_free_ratio']:.0f}x less than the printed link), and its twist shear leaves a yield safety "
          f"of {b['safety_yield']:.0f} against {p['safety_yield']:.0f}; and the cables run inside it.")
    print(f"  (The stock-built link it first replaced, hub rings and a tube: {cmp['stock']['mass_g']:.0f} g, "
          f"{cmp['stock']['mass_g'] / p['mass_g']:.1f}x the printed.)")
    return cmp


def _backend():
    try:
        from fluidform.ir import wgsl_run
        return "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        return "numpy"


def render(path, quick=False):
    """A headless path-traced picture of the finished link, mounted and cut
    away so a cell and the cable in it show: anodised, the actuators as
    translucent references, on a dark backdrop."""
    res, spp = ((800, 500), 24) if quick else ((1600, 1000), 256)
    objects, _ = build_link_objects(machined=True, mounted=True, cutaway=True)
    objects[0].material = ANODISED_LINK
    objects[1].material = GLASS_REF
    pos, target = CAMERA_MOUNTED
    scene = Scene(name="Printed SCARA Arm Link", res=res, camera=Camera(pos=pos, target=target),
                  objects=objects, headless=True, build_volume=None, background_color=(0.02, 0.02, 0.03),
                  use_gradient=False)
    scene.show_bbox = False
    scene.show_floor = False
    scene.set_skylight(color=(0.8, 0.85, 0.9), intensity=0.35)
    scene.set_sun_lighting(direction=(0.3, 0.8, 0.5), color=(1.0, 0.97, 0.92), intensity=3.0)
    scene.render_mode = "full"
    scene.save_image(path, samples=spp, bounces=6)
    print(f"  wrote {path}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--report" in args:
        print_report(compare(backend=_backend()))
    elif "--render" in args:
        render(args[args.index("--render") + 1], quick="--quick" in args)
    else:
        print_report(compare(backend=_backend()))
        build_scene(machined="--printed" not in args, cutaway="--printed" not in args).start()
