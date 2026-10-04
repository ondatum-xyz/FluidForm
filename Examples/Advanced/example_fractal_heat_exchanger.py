"""Interactive FluidForm fractal liquid-liquid heat exchanger.

The hot stream enters through one central inlet and splits in two, then in
two again, six times over, into a bank of 64 tubes. A mirror-image
collector recombines them into one outlet. The cold stream fills the shell
around the whole tree and runs the other way. Every channel of the tree,
not just the tube bank, is wetted on both sides, so the branching itself is
heat-transfer surface.

    * Hot circuit (red)   — enters at the top fitting, branches down
                            through the distributor tree, runs down the
                            tube bank, and recombines through the collector
                            tree to the outlet in the base plate.
    * Cold circuit (blue) — enters through the inclined port low on the +X
                            side, rises through the shell around the tubes
                            and branches (counterflow), and leaves through
                            the port high on the -X side.
    * Wall (copper glass) — a constant-thickness skin round the hot tree:
                            the printed heat-transfer surface.
    * Housing (copper)    — a rounded-rectangle shell round the tube bank
                            with a roof over each tree, fittings, and a
                            bolt-down base plate on four columns. By
                            default the front half (+Z) of the housing and
                            the cold fluid is cut away to show the tree.

Why a fractal tree
------------------
The tree is `fluidform.FractalManifold`, an H-tree that descends as it
spreads (see that module for the maths):

* Branch lengths shrink by 2^-1/2 per level, so the tubes land on a uniform
  grid and every inlet-to-tube path has the same length and the same
  radii. The flow splits evenly between all 64 tubes; a conventional header
  starves the far tubes.
* Branch diameters follow Murray's law, d_parent³ = Σ d_child³. For laminar
  flow through a given channel volume, these are the diameters that
  minimise the pressure drop: at 1 L/min of water the default tree's
  estimate is 17 Pa, against 245 Pa for a tree of one uniform diameter and
  the same volume.
* Because the diameters fall more slowly than the flow divides, the total
  cross-section grows down the tree and the flow slows in the tubes: long
  residence time where the area is, low ΔP where the flow is fast.
* In laminar flow (Nu ≈ 3.66), a channel's convective conductance per unit
  length is Nu·k·π, independent of its diameter. So hA scales with total
  channel length, which is what branching multiplies: 4.4 m of channel in
  the default tree, 6.4x the wetted area and 20x the hA of a straight
  12 mm pipe through the same height, for 2.4x its pressure drop.

The startup log prints these numbers for whatever parameters you build it
with (see `design()` for them, and `laminar_estimate`: first-order, junction
losses ignored).

The SDF evaluates the whole network (252 branches, two stems, 64 tubes) as
eight capsules: each level folds space across its mirror plane, so all 2^k
branches of a level are one branch (O(levels), not O(branches)). Each
bifurcation gets a rounded flow divider and each junction a fillet, as real
bifurcations do to cut their minor loss.

Printing
--------
The part prints the way it stands, base plate on the bed and the inlet
up. The roofs over the trees are at `roof_angle_deg` (50° by default:
self-supporting at 45° plus a margin) everywhere: each is a rounded cone
over its ridge line, not a hip roof, whose hip edges would descend at only
atan(tan 50° / sqrt 2) = 40°. The cold ports are inclined at the roof
angle too, with teardrop-crowned bores: a horizontal boss would have a flat
underside, and a round bore a flat crown where it leaves the wall. The
columns are vertical. Inside, the branches descend at `branch_angle_deg`
(45°, the self-supporting limit), so the tree's wall prints as well; each
bifurcation's rounded crotch is a short bridge. The wall is `wall` thick
(0.8 mm by default: two perimeters at a 0.4 mm nozzle).

Run:
    python Examples/Advanced/example_fractal_heat_exchanger.py

Startup: about 18 s on a cold kernel cache, about 2 s once cached; Ray
Trace mode compiles separately on first toggle.
"""

import math
from dataclasses import dataclass

import numpy as np
import taichi as ti

# NOT called at import time (the tests import this module after their own
# `ti.init`); the SceneRenderer import below initialises Taichi if needed.
from fluidform.FractalManifold import FractalManifold, FractalTreeSpec
from fluidform.GeometryObject import GeometryObject, Material
from fluidform.SceneRenderer import BuildVolume, Camera, Scene

# ── Materials ────────────────────────────────────────────────────────────────
# As in example_heat_exchanger.py: red and blue fluid glass, a copper-coated
# glass wall, a polished copper housing. Low IORs keep the many fluid/wall
# interfaces from scrambling the view through the glass.
HOT_GLASS = dict(color=(0.85, 0.08, 0.08), ior=1.33)
COLD_GLASS = dict(color=(0.08, 0.22, 0.90), ior=1.33)
WALL_GLASS = dict(color=(0.88, 0.46, 0.26), ior=1.15, metallic=0.35)
COPPER = dict(color=(0.86, 0.45, 0.28), roughness=0.3)


def _glass(color, ior, metallic=0.0) -> Material:
    return Material(color=ti.Vector(list(color)), alpha=0.3, metallic=metallic,
                    roughness=0.0, ior=ior)


_COLD, _WALL, _HOUSING = range(3)
_COS30 = math.cos(math.radians(30.0))


# ── Flow estimate ────────────────────────────────────────────────────────────
# Water at 20 °C: dynamic viscosity (Pa·s), density (kg/m³), conductivity (W/m·K).
WATER_20C = dict(mu=1.002e-3, rho=998.0, k=0.598)
# Fully developed laminar Nusselt number, round tube, uniform wall temperature.
NU_LAMINAR = 3.66


def laminar_estimate(tree: FractalTreeSpec, flow_lpm: float = 1.0, fluid=WATER_20C) -> dict:
    """First-order hot-side numbers at a total flow rate: Hagen–Poiseuille
    pressure drop (fully developed, junction and entry losses ignored),
    Reynolds numbers, and the convective conductance hA at Nu = 3.66.

    Two references for scale: a tree with one uniform radius and the same
    channel volume (what Murray's law beats), and a straight pipe of the
    inlet's diameter over the same inlet-to-outlet run.
    """
    mu, rho, k_f = fluid["mu"], fluid["rho"], fluid["k"]
    Q = flow_lpm / 60000.0  # m³/s
    gens = tree.generations()

    def dp(radius_of) -> float:
        return sum(g["passes"] * 8.0 * mu * (g["length"] * 1e-3) * (Q * g["share"])
                   / (math.pi * (radius_of(g) * 1e-3) ** 4) for g in gens)

    def reynolds(r_mm: float, share: float) -> float:
        v = Q * share / (math.pi * (r_mm * 1e-3) ** 2)
        return rho * v * 2.0 * r_mm * 1e-3 / mu

    length, volume = tree.channel_length(), tree.channel_volume()
    r_uniform = math.sqrt(volume / (math.pi * length))
    # A channel's hA per unit length is Nu·k/D · πD = Nu·k·π, whatever its
    # diameter: in laminar flow the conductance is set by channel length.
    run = 2.0 * tree.end_y if tree.mirror else tree.end_y
    r_s = tree.stem_radius
    return dict(
        dp_pa=dp(lambda g: g["radius"]),
        dp_uniform_pa=dp(lambda g: r_uniform),
        re_inlet=reynolds(r_s, 1.0),
        re_tube=reynolds(tree.tube_radius, 1.0 / tree.tube_count),
        hA_w_per_k=NU_LAMINAR * k_f * math.pi * length * 1e-3,
        pipe_dp_pa=8.0 * mu * run * 1e-3 * Q / (math.pi * (r_s * 1e-3) ** 4),
        pipe_area_mm2=2.0 * math.pi * r_s * run,
        pipe_hA_w_per_k=NU_LAMINAR * k_f * math.pi * run * 1e-3,
    )


# ── Design ───────────────────────────────────────────────────────────────────

@dataclass
class HXDesign:
    """Every dimension of the exchanger (mm), in its local frame: origin at
    the middle of the tube bank, inlet up +Y. The bed is at y = -end_y."""
    tree: FractalTreeSpec
    wall: float            # tube wall thickness
    shell_wall: float      # housing wall thickness
    gap: float             # cold gap between the outer tubes and the shell
    hx: float              # cavity half-size along X
    hz: float              # cavity half-size along Z
    corner_r: float        # cavity plan corner radius
    roof_c: float          # cos / sin of the roof angle from horizontal
    roof_s: float
    shoulder_y: float      # where the roofs meet the walls, mid-side
    ridge_y: float         # top of the housing's outer roof (the ridge)
    end_y: float           # the fittings' end faces (inlet top, bed bottom)
    boss_r: float          # hot fittings' boss radius
    nut_apothem: float
    nut_half: float
    cold_r: float          # cold port bore radius
    cold_boss_r: float
    cold_mouth_x: float    # where each cold bore starts (just inside the cavity)
    cold_mouth_y: float    # |y| of each cold port's axis at the mouth
    cold_len: float        # cold bore length along its axis
    plate_t: float
    plate_hx: float
    plate_hz: float
    col_x: float           # column plan position
    col_z: float
    col_r: float
    bolt_r: float
    cutaway: bool

    @property
    def shoulder_k(self) -> float:
        """Fillet where each roof meets the walls."""
        return 2.0 * self.shell_wall


def _rect_np(x, z, hx, hz, rc):
    """Rounded-rectangle 2D SDF (NumPy twin of `_rect`)."""
    qx = np.abs(x) - (hx - rc)
    qz = np.abs(z) - (hz - rc)
    out = np.hypot(np.maximum(qx, 0.0), np.maximum(qz, 0.0))
    return out + np.minimum(np.maximum(qx, qz), 0.0) - rc


def _roof_np(x, y, z, hx, hz, shoulder, cot, sin):
    """NumPy twin of `FractalHXPart._roof`."""
    return (_rect_np(x, z, hx, hz, min(hx, hz)) + (np.abs(y) - shoulder) * cot) * sin


def design(levels: int = 6, inlet_diameter: float = 12.0, width: float = 64.0,
           tube_length: float = 40.0, branch_angle_deg: float = 45.0,
           murray_exponent: float = 3.0, blend: float = 0.6, wall: float = 0.8,
           shell_wall: float = 2.0, shell_gap: float = None, roof_angle_deg: float = 50.0,
           fitting_length: float = 18.0, cold_port_diameter: float = None,
           cold_port_length: float = 14.0, cutaway: bool = True) -> HXDesign:
    """Size the exchanger round a fractal tree.

    Parameters
    ----------
    levels           : bifurcation levels; the tube bank has 2**levels tubes.
    inlet_diameter   : hot inlet / outlet bore. Every other channel follows
                       from it by Murray's law.
    width            : centre-to-centre span of the tube grid along X (its
                       span along Z is about width / sqrt(2)).
    tube_length      : length of the straight tube bank.
    branch_angle_deg : the branches' descent from horizontal.
    murray_exponent  : 3 for laminar flow (see FractalTreeSpec).
    blend            : junction rounding, as a fraction of the channel radius.
    wall             : tube wall thickness.
    shell_wall       : housing wall thickness.
    shell_gap        : cold gap between the outer tubes and the shell.
                       Default: the gap between neighbouring tubes, so the
                       cold stream sees the same passage everywhere.
    roof_angle_deg   : slope of the roofs over the trees from horizontal.
    fitting_length   : how far the hot fittings stand proud of the roofs
                       (the bottom one is the stand: base plate included).
    cold_port_diameter : cold port bore. Default: the hot inlet's.
    cold_port_length : cold port length beyond the shell, along its axis.
    cutaway          : cut away the front (+Z) half of the housing and cold
                       fluid to show the tree.
    """
    tree_kw = dict(levels=levels, inlet_diameter=inlet_diameter, width=width,
                   tube_length=tube_length, branch_angle_deg=branch_angle_deg,
                   murray_exponent=murray_exponent, blend=blend)
    tree = FractalTreeSpec(inlet_length=1.0, **tree_kw)  # stem length set below

    clear = tree.min_clearance()
    if clear < 2.0 * wall + 0.4:
        raise ValueError(
            f"Neighbouring channels are {clear:.2f} mm apart, leaving no room for two "
            f"{wall:g} mm walls and a cold passage. Widen the tube grid (width), cut "
            f"the inlet_diameter or use fewer levels.")
    pz = tree.tube_pitch[1] or tree.tube_pitch[0]
    if shell_gap is None:
        shell_gap = max(pz - 2.0 * (tree.tube_radius + wall), 1.0)

    # Cavity plan: the tube grid plus a tube, its wall and the gap, with
    # corners rounded concentric with the corner tubes.
    ex, ez = tree.half_extent
    reach = tree.tube_radius + wall + shell_gap
    hx, hz, rc = ex + reach, ez + reach, reach

    # Roof: a rounded cone over the ridge line (see `_roof`). Raise the
    # shoulder until every branch below the stem, and the tubes, keep their
    # wall and the cold gap clear of it (the roof/wall fillet can eat a
    # further k/6 into the cavity).
    ang = math.radians(roof_angle_deg)
    c, s, t = math.cos(ang), math.sin(ang), math.tan(ang)
    k = 2.0 * shell_wall
    shoulder = tree.leaf_y
    samples = np.linspace(0.0, 1.0, 16)[:, None]
    for seg in tree.segments(collector=False):
        if seg["level"] < 0:
            continue
        pts = seg["a"] * (1.0 - samples) + seg["b"] * samples
        pts = pts[pts[:, 1] >= 0.0]
        need = seg["r"] + wall + shell_gap + k / 6.0
        d = _rect_np(pts[:, 0], pts[:, 2], hx, hz, min(hx, hz))
        shoulder = max(shoulder, float(np.max(pts[:, 1] + (d + need / s) * t)))
    # Outer ridge: where the outer roof (cavity offset by the shell) closes
    # over the narrow (Z) side.
    ridge = shoulder + (min(hx, hz) + shell_wall / s) * t
    end_y = ridge + fitting_length
    tree = FractalTreeSpec(inlet_length=end_y - tree.root_y, **tree_kw)

    r_s = tree.stem_radius
    boss_r = r_s + 2.5
    cold_r = 0.5 * (cold_port_diameter or inlet_diameter)
    cold_boss_r = cold_r * math.sqrt(2.0) + 2.0  # round the bore's teardrop crown
    # Each cold bore runs from just inside the cavity, outward and up at the
    # roof angle. Its boss's lowest edge leaves the side wall at the
    # shoulder, so the inlet's boss merges into the bottom roof.
    cold_mouth_y = shoulder - cold_boss_r / s
    cold_len = (shell_wall + 1.0) / c + cold_port_length

    col_r = 0.35 * r_s + 2.0
    col_x, col_z = 0.75 * hx, 0.75 * hz
    margin = 6.0
    return HXDesign(
        tree=tree, wall=wall, shell_wall=shell_wall, gap=shell_gap,
        hx=hx, hz=hz, corner_r=rc, roof_c=c, roof_s=s,
        shoulder_y=shoulder, ridge_y=ridge, end_y=end_y,
        boss_r=boss_r, nut_apothem=boss_r + 2.5, nut_half=4.0,
        cold_r=cold_r, cold_boss_r=cold_boss_r, cold_mouth_x=hx - 1.0,
        cold_mouth_y=cold_mouth_y, cold_len=cold_len,
        plate_t=5.0, plate_hx=col_x + col_r + margin, plate_hz=col_z + col_r + margin,
        col_x=col_x, col_z=col_z, col_r=col_r, bolt_r=2.75,
        cutaway=cutaway,
    )


# ── SDF helpers ──────────────────────────────────────────────────────────────

@ti.func
def _smooth_min(a: ti.f32, b: ti.f32, k: ti.f32) -> ti.f32:
    h = ti.max(k - ti.abs(a - b), 0.0) / k
    return ti.min(a, b) - h * h * h * k / 6.0


@ti.func
def _smooth_max(a: ti.f32, b: ti.f32, k: ti.f32) -> ti.f32:
    h = ti.max(k - ti.abs(a - b), 0.0) / k
    return ti.max(a, b) + h * h * h * k / 6.0


@ti.func
def _capped_cylinder(d_radial: ti.f32, d_axial: ti.f32) -> ti.f32:
    return (ti.min(ti.max(d_radial, d_axial), 0.0)
            + ti.Vector([ti.max(d_radial, 0.0), ti.max(d_axial, 0.0)]).norm())


@ti.func
def _slab(x: ti.f32, lo: ti.f32, hi: ti.f32) -> ti.f32:
    return ti.abs(x - 0.5 * (lo + hi)) - 0.5 * (hi - lo)


@ti.func
def _teardrop_r(y: ti.f32, z: ti.f32) -> ti.f32:
    """Teardrop "radius" in a cross-section (y up): plain distance from the
    axis below, but above the 45° tangent points it's the distance along
    the tangent lines' normal. `_teardrop_r <= R` is a disc of radius R
    with a pointed 90° roof, apex R * sqrt(2) above the axis. Lipschitz 1."""
    r = ti.Vector([y, z]).norm()
    t = r
    if y > r * 0.70710678:
        t = (ti.abs(z) + y) * 0.70710678
    return t


@ti.func
def _rect(x: ti.f32, z: ti.f32, hx: ti.f32, hz: ti.f32, rc: ti.f32) -> ti.f32:
    """Rounded-rectangle 2D SDF, half-sizes hx, hz, corner radius rc."""
    q = ti.Vector([ti.abs(x) - (hx - rc), ti.abs(z) - (hz - rc)])
    return (ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0)]).norm()
            + ti.min(ti.max(q.x, q.y), 0.0) - rc)


@ti.func
def _hex_prism(u: ti.f32, v: ti.f32, axial: ti.f32, apothem: ti.f32, half_len: ti.f32) -> ti.f32:
    """Hexagonal prism (a nut): cross-section (u, v), axial offset from its
    middle, apothem, half-length."""
    k = ti.Vector([-0.8660254, 0.5, 0.57735])
    c = ti.abs(ti.Vector([u, v]))
    c -= 2.0 * ti.min(k.x * c.x + k.y * c.y, 0.0) * ti.Vector([k.x, k.y])
    edge = ti.math.clamp(c.x, -k.z * apothem, k.z * apothem)
    d_r = (c - ti.Vector([edge, apothem])).norm() * ti.math.sign(c.y - apothem)
    return _capped_cylinder(d_r, ti.abs(axial) - half_len)


@ti.data_oriented
class FractalHXPart(GeometryObject):
    """The cold fluid, the wall or the housing, built round a
    `FractalManifold` (the hot fluid). All three read the tree's distance
    `d`: the wall is 0 <= d <= wall inside the cavity, the cold fluid is the
    rest of the cavity plus its ports, the housing everything outside the
    cavity that isn't hot or cold channel. So the four parts tile space
    without overlapping."""

    direct_sdf = True

    def __init__(self, part: int, tree: FractalManifold, geo: HXDesign, **kwargs):
        super().__init__(**kwargs)
        g = geo
        self.part = part
        self.tree = tree
        self.geo = geo
        self.center = tree.center
        self.wall, self.shell = g.wall, g.shell_wall
        self.hx, self.hz, self.rc = g.hx, g.hz, g.corner_r
        self.roof_c, self.roof_s = g.roof_c, g.roof_s
        self.roof_cot = g.roof_c / g.roof_s
        self.r_ridge = min(g.hx, g.hz)
        self.shoulder, self.shoulder_k = g.shoulder_y, g.shoulder_k
        self.ridge, self.end_y = g.ridge_y, g.end_y
        self.boss_r, self.nut_apothem, self.nut_half = g.boss_r, g.nut_apothem, g.nut_half
        self.nut_mid = g.end_y - g.nut_half
        self.cold_r, self.cold_boss_r = g.cold_r, g.cold_boss_r
        self.mouth_x, self.mouth_y, self.cold_len = g.cold_mouth_x, g.cold_mouth_y, g.cold_len
        self.plate_t, self.plate_hx, self.plate_hz = g.plate_t, g.plate_hx, g.plate_hz
        self.col_x, self.col_z, self.col_r = g.col_x, g.col_z, g.col_r
        self.bolt_r = g.bolt_r
        self.bolt_x, self.bolt_z = g.plate_hx - 5.0, g.plate_hz - 5.0
        self.cutaway = 1 if g.cutaway else 0
        self.blend = 0.4 * g.tree.stem_radius

        # Local-frame AABBs (the BVH offsets them by `center`).
        port_x = g.cold_mouth_x + g.cold_len * g.roof_c + g.cold_boss_r + 1.0
        port_y = g.cold_mouth_y + g.cold_len * g.roof_s + g.cold_boss_r + 1.0
        rx = max(port_x, g.plate_hx) + 1.0
        rz = max(g.hz + g.shell_wall, g.plate_hz, g.nut_apothem / _COS30) + 1.0
        if part == _WALL:
            self.bounds_min = (-g.hx - 1.0, -g.ridge_y - 1.0, -g.hz - 1.0)
            self.bounds_max = (g.hx + 1.0, g.ridge_y + 1.0, g.hz + 1.0)
        else:
            self.bounds_min = (-rx, -g.end_y - 1.0, -rz)
            self.bounds_max = (rx, max(g.end_y, port_y) + 1.0, rz)

    # --- building blocks -------------------------------------------------

    @ti.func
    def _roof(self, q: ti.math.vec3) -> ti.f32:
        """The roofs over the trees (top and bottom): the points within
        (ridge height - |y|) / tan(roof angle) of the ridge line, a rounded
        cone over it. That's the stadium inscribed in the walls' plan
        (half-sizes hx, hz, fully rounded), shrinking at the roof angle
        above the shoulder. Every point of it slopes at exactly the roof
        angle. A hip roof (the walls' own plan shrinking) would have hip
        edges down its corners at only atan(tan(angle) / sqrt(2))."""
        d_core = _rect(q.x, q.z, self.hx, self.hz, self.r_ridge)
        return (d_core + (ti.abs(q.y) - self.shoulder) * self.roof_cot) * self.roof_s

    @ti.func
    def _cavity(self, q: ti.math.vec3) -> ti.f32:
        """The shell's inside: a rounded-rectangle prism under the roofs,
        which meet the walls over a fillet. Below the shoulder, the roof
        cone also sweeps down into the walls' corners."""
        d_rect = _rect(q.x, q.z, self.hx, self.hz, self.rc)
        return _smooth_max(d_rect, self._roof(q), self.shoulder_k)

    @ti.func
    def _cold_axis(self, q: ti.math.vec3, side: ti.f32, teardrop: ti.template()):
        """`q` in a cold port's frame: (along the axis from the mouth,
        radial). side = 1: the inlet, low on +X; side = -1: the outlet,
        high on -X. Both point outward and up at the roof angle.

        With `teardrop`, the radial is `_teardrop_r`'s, with its point up
        (perpendicular to the axis). That's the bores' section: a round
        bore through the side wall leaves a flat-topped arch on the wall's
        inner face, which can't print; this one's crown is pointed, and its
        flanks slope at 63° in the world."""
        u = ti.Vector([side * q.x - self.mouth_x, q.y + side * self.mouth_y, q.z])
        along = u.x * self.roof_c + u.y * self.roof_s
        up = u.y * self.roof_c - u.x * self.roof_s
        radial = 0.0
        if ti.static(teardrop):
            radial = _teardrop_r(up, u.z)
        else:
            radial = ti.Vector([up, u.z]).norm()
        return along, radial

    @ti.func
    def _cold_ports(self, q: ti.math.vec3, radius: ti.f32, lo: ti.f32, teardrop: ti.template()) -> ti.f32:
        d = 1e9
        for i in ti.static(range(2)):
            along, radial = self._cold_axis(q, 1.0 - 2.0 * i, teardrop)
            d = ti.min(d, _capped_cylinder(radial - radius, _slab(along, lo, self.cold_len)))
        return d

    @ti.func
    def _hot_fittings(self, q: ti.math.vec3) -> ti.f32:
        """Inlet boss and nut on top; outlet boss down to the base plate."""
        r = ti.Vector([q.x, q.z]).norm()
        boss = _capped_cylinder(r - self.boss_r, _slab(ti.abs(q.y), self.shoulder, self.end_y))
        nut = _hex_prism(q.x, q.z, q.y - self.nut_mid, self.nut_apothem, self.nut_half)
        # Chamfer the nut's underside down to the boss at the roof angle,
        # so it prints.
        nut = ti.max(nut, (r - self.boss_r - (q.y - (self.nut_mid - self.nut_half)) * self.roof_cot)
                     * self.roof_s)
        return ti.min(boss, nut)

    @ti.func
    def _columns(self, q: ti.math.vec3) -> ti.f32:
        """Four columns from the base plate up into the bottom roof (the
        cavity trims them where they reach it)."""
        ax, az = ti.abs(q.x), ti.abs(q.z)
        return _capped_cylinder(ti.Vector([ax - self.col_x, az - self.col_z]).norm() - self.col_r,
                                _slab(q.y, -self.end_y, 0.0))

    @ti.func
    def _plate(self, q: ti.math.vec3) -> ti.f32:
        """Base plate on the bed, with four bolt holes."""
        bed = -self.end_y
        plate = _capped_cylinder(_rect(q.x, q.z, self.plate_hx, self.plate_hz, 6.0),
                                 _slab(q.y, bed, bed + self.plate_t))
        ax, az = ti.abs(q.x), ti.abs(q.z)
        holes = ti.min(ti.Vector([ax - self.bolt_x, q.z]).norm(),
                       ti.Vector([q.x, az - self.bolt_z]).norm()) - self.bolt_r
        return ti.max(plate, -holes)

    # --- the part itself -------------------------------------------------

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p - self.center
        d_tree = self.tree.channel(q)
        cavity = self._cavity(q)
        d = 0.0
        if ti.static(self.part == _WALL):
            d = ti.max(ti.max(d_tree - self.wall, -d_tree), cavity)
        elif ti.static(self.part == _COLD):
            d = ti.max(cavity, self.wall - d_tree)
            d = ti.min(d, self._cold_ports(q, self.cold_r * 0.98, -2.0, True))
            if ti.static(self.cutaway):
                d = ti.max(d, q.z)
        else:
            body = cavity - self.shell
            body = _smooth_min(body, self._hot_fittings(q), self.blend)
            # Each cold boss starts well inside the cavity (trimmed off
            # below), so its end cap can't poke out under the shell.
            body = _smooth_min(body, self._cold_ports(q, self.cold_boss_r, -2.0 * self.cold_boss_r, False),
                               self.blend)
            body = _smooth_min(body, self._columns(q), self.col_r)
            if ti.static(self.cutaway):
                # Keep the back half. The base plate stays whole.
                body = ti.max(body, q.z)
            body = _smooth_min(body, self._plate(q), self.col_r)
            d = ti.max(body, -cavity)
            d = ti.max(d, -self._cold_ports(q, self.cold_r, -2.0, True))
            d = ti.max(d, -d_tree)
            # Flat on the bed: the fillets round the columns' feet
            # would otherwise bulge below it.
            d = ti.max(d, -self.end_y - q.y)
        return d


# ── Assembly ─────────────────────────────────────────────────────────────────

def build_fractal_hx_objects(show_wall: bool = True, **params):
    """Hot fluid (the FractalManifold), cold fluid, wall and housing.
    Keyword arguments go to `design()`."""
    geo = design(**params)
    center = ti.Vector([0.0, geo.end_y, 0.0])  # bed at world y = 0

    hot = FractalManifold(center=center, spec=geo.tree, name="Hot fluid",
                          info={"role": "Hot circuit: fractal distributor, tubes, collector"})
    hot.material = _glass(**HOT_GLASS)
    cold = FractalHXPart(_COLD, hot, geo, name="Cold fluid", info={"role": "Cold circuit (shell side)"})
    cold.material = _glass(**COLD_GLASS)
    # The fluids aren't printed: keep them out of the overhang check.
    hot.printed = cold.printed = False
    housing = FractalHXPart(_HOUSING, hot, geo, name="Housing", info={"role": "Housing"})
    housing.material = Material(color=ti.Vector(list(COPPER["color"])), alpha=1.0,
                                metallic=1.0, roughness=COPPER["roughness"], ior=1.45)
    objects = [hot, cold, housing]
    if show_wall:
        wall = FractalHXPart(_WALL, hot, geo, name="Tree wall",
                             info={"role": "Heat-transfer surface", "thickness (mm)": geo.wall})
        wall.material = _glass(**WALL_GLASS)
        objects.append(wall)
    return objects, geo


def build_fractal_hx_scene(*, res=(1280, 720), show_controls=False, headless=False,
                           theme="Classic", **params) -> Scene:
    objects, geo = build_fractal_hx_objects(**params)
    tree = geo.tree
    est = laminar_estimate(tree)
    print(tree.summary())
    print(f"  At 1 L/min of water (laminar estimate, junction losses ignored):\n"
          f"    pressure drop  {est['dp_pa']:7.1f} Pa  (uniform-diameter tree of the same volume: "
          f"{est['dp_uniform_pa']:.0f} Pa)\n"
          f"    wetted area    {tree.channel_area() / 100:7.0f} cm² "
          f"({tree.channel_area() / est['pipe_area_mm2']:.1f}x a straight {tree.inlet_diameter:g} mm pipe)\n"
          f"    hA, Nu = 3.66  {est['hA_w_per_k']:7.1f} W/K "
          f"({est['hA_w_per_k'] / est['pipe_hA_w_per_k']:.0f}x the straight pipe)\n"
          f"    Re inlet / tubes  {est['re_inlet']:.0f} / {est['re_tube']:.0f}")
    print(f"  housing {2 * (geo.hx + geo.shell_wall):.0f} x {2 * geo.end_y:.0f} x "
          f"{2 * (geo.hz + geo.shell_wall):.0f} mm (X x height x Z), shell gap {geo.gap:.2f} mm")

    height = 2.0 * geo.end_y
    span = max(objects[2].bounds_max[0], geo.hz) * 2.0
    build_volume = BuildVolume(
        center=[0.0, height * 0.5, 0.0],
        size=[span * 1.3, height + 4.0, span * 1.3],
        shape="box",
        self_supporting_angle_deg=45.0,
    )
    # From the cut-away side and well above, so the branching in Z shows.
    camera = Camera(pos=(height * 0.78, height * 1.62, height * 1.42),
                    target=(0.0, height * 0.44, 0.0))
    return Scene(name="Fractal Heat Exchanger", res=res, camera=camera,
                 build_volume=build_volume, theme=theme, show_controls=show_controls,
                 objects=objects, rt_enabled=False, headless=headless)


if __name__ == "__main__":
    build_fractal_hx_scene(show_controls=True).start()
