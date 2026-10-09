"""Interactive FluidForm scramjet: regenerative fractal heat exchanger and
hydrogen injector (a mock-up).

A rectangular scramjet flowpath, left to right: an inlet ramp that
compresses the air, a constant-area isolator, a gently diverging combustor
and an expansion nozzle. Hydrogen does two jobs, one after the other:

    1. Coolant. Cold hydrogen enters at the combustor's hot downstream end
       (the port on top and below at x = 228) and runs *upstream* through
       a cooling panel set into the top wall and another in the bottom
       wall. Each panel is a fractal heat exchanger: a trunk that forks
       in two, four times over, into 16 parallel channels along the wall,
       and a mirror-image collector that joins them again.
    2. Fuel. The warmed hydrogen leaves each collector, runs up a streamlined
       pylon into the middle of the flow, and into an injector bar across
       the duct: a second planar fractal, forking four times to 16 orifices
       along the bar's blunt trailing edge. It injects parallel to the air.

The wall that is cooled is the one that is hottest, and the heat it picks up
goes into the fuel before it burns (regenerative cooling).

    * Airflow (pale)       — the hot-gas path through the engine.
    * Hydrogen coolant (cyan)  — the two panels, their trunks and the pylon
                             feed pipes.
    * Hydrogen injector (amber) — the fractal manifold inside the bar, its
                             16 orifices open to the airflow.
    * Structure (copper)   — walls, the panel layers, ports, pylons and bar.
                             By default the top half is cut away, through
                             the bar's mid-plane, so the injector's planar
                             tree and the lower panel show.

Why fractal
-----------
`fluidform.FractalManifold.PlanarFractal` (see that module): every path from
the trunk to a leaf has the same length and radii, so each of the 16
channels in a panel carries an equal share of the coolant (no starved
channel at the edge of the wall, where hot spots live) and each of the 16
orifices injects an equal share of the fuel, spread evenly across the
duct. Branch radii follow Murray's law. The panel is as thin as its
leaf channels: the tree is flat.

This is a mock-up at about one fifth of a flight-sized engine, not a
design. The estimate printed at startup (`cooling_estimate`) is first order
(a stated flight condition, a stated wall heat flux, ideal-gas hydrogen
properties; no combustion, no shock structure, no CFD) and shows
whether the hydrogen's heat sink is in the right order of magnitude for the
load. The geometry itself is generic: nothing in it is a performance claim.

Run:
    python Examples/Advanced/example_scramjet_injector.py
    python Examples/Advanced/example_scramjet_injector.py --air   # show the airflow (best in Ray Trace)

Startup: about 6 s on a cold kernel cache, about 1 s once cached; about
22 ms a frame at 1280x720 in Direct mode.
"""

import math
import sys
from dataclasses import dataclass

import numpy as np
import taichi as ti

from fluidform.FractalManifold import PlanarFractal
from fluidform.GeometryObject import GeometryObject, Material
from fluidform.SceneRenderer import BuildVolume, Camera, Scene

# ── Materials ────────────────────────────────────────────────────────────────
COOLANT_GLASS = dict(color=(0.10, 0.70, 0.95), ior=1.33)
INJECTOR_GLASS = dict(color=(1.00, 0.62, 0.05), ior=1.33)
AIR_GLASS = dict(color=(0.85, 0.92, 1.00), ior=1.0, alpha=0.05)
COPPER = dict(color=(0.86, 0.45, 0.28), roughness=0.3)


def _glass(color, ior, alpha=0.3) -> Material:
    return Material(color=ti.Vector(list(color)), alpha=alpha, metallic=0.0, roughness=0.0, ior=ior)


# ── Design ───────────────────────────────────────────────────────────────────

@dataclass
class ScramjetDesign:
    """Every dimension (mm). The flow runs along +X, the duct is symmetric
    about y = 0 and z = 0; the whole model stands `lift` above the bed."""
    width: float                 # duct width (Z)
    length: float
    profile: list                # [(x, half-height)] of the flowpath
    outer: list                  # [(x, half-height)] of the outside
    wall: float                  # hot wall thickness
    panel_t: float               # coolant layer thickness
    side: float                  # side wall thickness
    x_panel0: float              # collector root (upstream end of the panel)
    x_panel1: float              # distributor root (downstream end)
    x_feed: float                # pylon / feed pipe centre
    bar: tuple                   # (x leading edge, x trailing edge, thickness)
    pylon: tuple                 # (chord, thickness)
    feed_r: float
    port_r: float
    collar_r: float
    collar_len: float
    panel: PlanarFractal         # the collector / distributor (same tree both ends)
    bar_tree: PlanarFractal
    lift: float


def _lerp_nodes(nodes, x):
    xs, ys = zip(*nodes)
    return float(np.interp(x, xs, ys))


def design(width: float = 40.0, levels: int = 4, panel_span: float = 36.0, leaf_r: float = 0.8,
           bar_leaf_r: float = 0.6, wall: float = 1.5, skin: float = 1.5, side: float = 3.0) -> ScramjetDesign:
    # Flowpath half-heights: inlet ramp, isolator, combustor, nozzle.
    profile = [(0.0, 20.0), (60.0, 8.0), (110.0, 8.0), (230.0, 11.0), (290.0, 24.0)]
    # Coolant layer: leaf channels with a 0.3 mm skin either side of the
    # widest (trunk) channel, so the trunk fits the layer.
    panel = PlanarFractal(levels=levels, width=panel_span, leaf_radius=leaf_r, branch_angle_deg=40.0,
                          leaf_length=1.0, blend=0.5)
    panel_t = 2.0 * panel.trunk_radius + 0.6
    x0, x1 = 114.0, 228.0
    leaf_len = 0.5 * (x1 - x0) - panel.fork_length + 0.3        # each tree meets the other in the middle
    panel = PlanarFractal(levels=levels, width=panel_span, leaf_radius=leaf_r, branch_angle_deg=40.0,
                          leaf_length=leaf_len, stem_length=0.0, blend=0.5)
    x_feed = 102.0
    # Injector bar: a tree of its own, fed at its root by the pylons, whose
    # leaves open at the bar's blunt base.
    probe = PlanarFractal(levels=levels, width=panel_span, leaf_radius=bar_leaf_r, branch_angle_deg=40.0,
                          leaf_length=1.0, blend=0.5)
    te = x_feed + probe.fork_length + 6.0
    bar_tree = PlanarFractal(levels=levels, width=panel_span, leaf_radius=bar_leaf_r, branch_angle_deg=40.0,
                             leaf_length=te - x_feed - probe.fork_length, blend=0.5)
    bar_t = 2.0 * bar_tree.trunk_radius + 2.4
    # The outside: the flowpath plus a thin skin, thickening over the panel.
    zone = panel_t                                     # extra over the plain wall
    xs = sorted({n[0] for n in profile} | {94.0, 99.0, 241.0, 246.0})

    def extra(x):
        return float(np.interp(x, [94.0, 99.0, 241.0, 246.0], [0.0, zone, zone, 0.0], left=0.0, right=0.0))

    outer = [(x, _lerp_nodes(profile, x) + wall + skin + extra(x)) for x in xs]
    lift = max(h for _, h in outer) + 3.0 + 6.0
    return ScramjetDesign(
        width=width, length=290.0, profile=profile, outer=outer, wall=wall, panel_t=panel_t, side=side,
        x_panel0=x0, x_panel1=x1, x_feed=x_feed, bar=(x_feed - 0.5 * bar_t, te, bar_t),
        pylon=(9.0, 2.0 * bar_tree.trunk_radius + 2.4), feed_r=bar_tree.trunk_radius,
        port_r=panel.trunk_radius, collar_r=panel.trunk_radius + 1.6, collar_len=6.0,
        panel=panel, bar_tree=bar_tree, lift=lift)


def wall_mid(geo: ScramjetDesign, x: float) -> float:
    """Half-height of the coolant layer's mid-plane at x (in the panel zone)."""
    return _lerp_nodes(geo.profile, x) + geo.wall + 0.5 * geo.panel_t


# ── First-order cooling estimate ─────────────────────────────────────────────
# Stoichiometric hydrogen-air fuel/air mass ratio, and hydrogen's heat
# capacity (roughly constant at 14.3 kJ/kg/K over 50-900 K).
H2_STOICH_FA = 0.0292
CP_H2 = 14.3e3     # J/kg/K


def cooling_estimate(geo: ScramjetDesign, mach: float = 6.0, altitude_m: float = 25000.0,
                     equivalence: float = 1.0, heat_flux_mw_m2: float = 1.0,
                     t_in: float = 100.0, t_out: float = 900.0, capture_scale: float = 1.0) -> dict:
    """First-order regenerative-cooling check (not a CFD result).

    Standard-atmosphere air at `altitude_m` (isothermal 216.65 K above 11 km,
    p and rho by the barometric law) at `mach`, captured over the inlet's
    face area. Hydrogen at the equivalence ratio burns with that air; its
    sensible heat from `t_in` to `t_out` is the heat sink; the load is
    `heat_flux_mw_m2` over the two panels' footprints. Returns the flows, the
    sink, the load and their ratio.
    """
    T = 216.65
    p = 22632.1 * math.exp(-9.80665 * (altitude_m - 11000.0) / (287.05 * T))
    rho = p / (287.05 * T)
    V = mach * math.sqrt(1.4 * 287.05 * T)
    a_cap = (geo.width * 1e-3) * (2.0 * geo.profile[0][1] * 1e-3) * capture_scale
    m_air = rho * V * a_cap
    m_h2 = equivalence * H2_STOICH_FA * m_air
    sink = m_h2 * CP_H2 * (t_out - t_in)
    foot = 2.0 * (geo.width * 1e-3) * ((geo.x_panel1 - geo.x_panel0) * 1e-3)
    load = heat_flux_mw_m2 * 1e6 * foot
    n = geo.panel.leaf_count
    return dict(rho=rho, V=V, p=p, m_air=m_air, m_h2=m_h2, sink_kw=sink / 1e3, load_kw=load / 1e3,
                margin=sink / load, footprint_cm2=foot * 1e4, per_channel_g_s=m_h2 / (2 * n) * 1e3,
                per_orifice_g_s=m_h2 / geo.bar_tree.leaf_count * 1e3)


# ── Geometry ─────────────────────────────────────────────────────────────────

@ti.func
def _slab(x: ti.f32, lo: ti.f32, hi: ti.f32) -> ti.f32:
    return ti.abs(x - 0.5 * (lo + hi)) - 0.5 * (hi - lo)


@ti.func
def _capped(d_radial: ti.f32, d_axial: ti.f32) -> ti.f32:
    return (ti.min(ti.max(d_radial, d_axial), 0.0)
            + ti.Vector([ti.max(d_radial, 0.0), ti.max(d_axial, 0.0)]).norm())


@ti.func
def _segment(p: ti.math.vec3, a: ti.math.vec3, b: ti.math.vec3, r: ti.f32) -> ti.f32:
    ab = b - a
    h = ti.math.clamp((p - a).dot(ab) / ti.max(ab.dot(ab), 1e-9), 0.0, 1.0)
    return (p - a - ab * h).norm() - r


_AIR, _COOLANT, _INJECTOR, _STRUCTURE = range(4)
_CUTS = {None: 0, "bar": 1, "panel": 2, "side": 3}


@ti.data_oriented
class ScramjetPart(GeometryObject):
    """One of the four parts, all read off the same channel and flowpath
    fields so that they tile space without overlapping: the airflow is the
    flowpath less the injector bar and pylons; the structure is everything
    else inside the outer envelope, less every channel; the coolant and the
    injector are the channels themselves."""

    direct_sdf = True

    def __init__(self, part: int, geo: ScramjetDesign, cut: str = "bar", **kwargs):
        super().__init__(**kwargs)
        self.part = part
        self.geo = geo
        g = geo
        self.center = ti.Vector([0.0, g.lift, 0.0])
        if cut not in _CUTS:
            raise ValueError(f"cut must be one of {sorted(map(str, _CUTS))}")
        self.cut = _CUTS[cut]
        self.panel, self.bar_tree = g.panel, g.bar_tree
        self.hw = 0.5 * g.width
        self.side = g.side
        self.length = g.length
        self.wall, self.panel_t = g.wall, g.panel_t
        self.x0, self.x1, self.xf = g.x_panel0, g.x_panel1, g.x_feed
        self.bar_le, self.bar_te, self.bar_t = g.bar
        self.pylon_chord, self.pylon_t = g.pylon
        self.feed_r, self.port_r = g.feed_r, g.port_r
        self.collar_r, self.collar_len = g.collar_r, g.collar_len
        self.prof = [(float(x), float(h)) for x, h in g.profile]
        self.outer = [(float(x), float(h)) for x, h in g.outer]
        self.y_port = _lerp_nodes(g.outer, g.x_panel1)
        self.y_feed_mid = wall_mid(g, g.x_feed)
        self.prof_at_feed = _lerp_nodes(g.profile, g.x_feed)
        hmax = max(h for _, h in g.outer)
        R = self.hw + g.side + 1.0
        self.bounds_min = (-1.0, -hmax - g.collar_len - 1.0, -R)
        self.bounds_max = (g.length + 1.0, hmax + g.collar_len + 1.0, R)

    def aabb_hint(self):
        return self.bounds_min, self.bounds_max

    # ── Profiles ───────────────────────────────────────────────────────────

    @ti.func
    def _prof(self, x: ti.f32) -> ti.math.vec2:
        """(h, dh/dx) of the flowpath's piecewise-linear half-height."""
        h = ti.static(self.prof[0][1]) + 0.0 * x
        s = 0.0
        for i in ti.static(range(len(self.prof) - 1)):
            x0, y0 = ti.static(self.prof[i])
            x1, y1 = ti.static(self.prof[i + 1])
            if x >= x0:
                s = ti.static((y1 - y0) / (x1 - x0))
                h = y0 + s * (x - x0)
        return ti.Vector([h, s])

    @ti.func
    def _out(self, x: ti.f32) -> ti.math.vec2:
        """(h, dh/dx) of the outside's half-height."""
        h = ti.static(self.outer[0][1]) + 0.0 * x
        s = 0.0
        for i in ti.static(range(len(self.outer) - 1)):
            x0, y0 = ti.static(self.outer[i])
            x1, y1 = ti.static(self.outer[i + 1])
            if x >= x0:
                s = ti.static((y1 - y0) / (x1 - x0))
                h = y0 + s * (x - x0)
        return ti.Vector([h, s])

    @ti.func
    def _flowpath(self, q: ti.math.vec3) -> ti.f32:
        """The hot-gas path: open at both ends."""
        h = self._prof(q.x)
        d = ti.max((ti.abs(q.y) - h.x) / ti.sqrt(1.0 + h.y * h.y), ti.abs(q.z) - self.hw)
        return ti.max(d, ti.max(-q.x, q.x - self.length))

    @ti.func
    def _envelope(self, q: ti.math.vec3) -> ti.f32:
        h = self._out(q.x)
        d = ti.max((ti.abs(q.y) - h.x) / ti.sqrt(1.0 + h.y * h.y), ti.abs(q.z) - (self.hw + self.side))
        return ti.max(d, ti.max(-q.x, q.x - self.length))

    # ── The injector's solid parts ─────────────────────────────────────────

    @ti.func
    def _bar_solid(self, q: ti.math.vec3) -> ti.f32:
        """Blunt-based bar across the duct, rounded leading edge, running
        into the side walls; plus the two pylons from the bar to the walls."""
        r = 0.5 * self.bar_t
        body = ti.max(ti.max(_slab(q.y, -r, r), _slab(q.z, -(self.hw + 1.0), self.hw + 1.0)),
                      ti.max(self.bar_le + r - q.x, q.x - self.bar_te))
        nose = ti.max(ti.Vector([q.x - (self.bar_le + r), q.y]).norm() - r, ti.abs(q.z) - (self.hw + 1.0))
        bar = ti.min(body, nose)
        # Pylons: a stadium (chord x thickness) standing on x = x_feed, from
        # the bar up to and into the walls.
        half = 0.5 * (self.pylon_chord - self.pylon_t)
        st = ti.Vector([q.x - ti.math.clamp(q.x, self.xf - half, self.xf + half), q.z]).norm() - 0.5 * self.pylon_t
        top = ti.static(self.prof_at_feed) + self.wall + 0.5
        pylon = ti.max(st, ti.abs(q.y) - top)
        return ti.min(bar, pylon)

    # ── Channels ───────────────────────────────────────────────────────────

    @ti.func
    def _panel_channels(self, q: ti.math.vec3) -> ti.f32:
        """Both coolant panels, with the ports and the feed pipes: the tube
        banks, collector at the upstream end, distributor at the downstream."""
        ym = self._prof(ti.math.clamp(q.x, self.x0, self.x1)).x + self.wall + 0.5 * self.panel_t
        c = ti.abs(q.y) - ym
        # Collector: root at x0, growing downstream. Distributor: root at x1,
        # growing upstream.
        dc = self.panel.channel(ti.Vector([q.x - self.x0, q.z, c]))
        dd = self.panel.channel(ti.Vector([self.x1 - q.x, q.z, c]))
        d = ti.min(dc, dd)
        # The collector's trunk runs upstream to the pylon, then down the
        # pylon to the bar's root.
        ymf = self.y_feed_mid
        trunk = _segment(ti.Vector([q.x, ti.abs(q.y), q.z]), ti.Vector([self.xf, ymf, 0.0]),
                         ti.Vector([self.x0, ymf, 0.0]), self.panel.trunk_radius)
        feed = _segment(ti.Vector([q.x, ti.abs(q.y), q.z]), ti.Vector([self.xf, ymf, 0.0]),
                        ti.Vector([self.xf, 0.0, 0.0]), self.feed_r)
        # The coolant port at the distributor's root, out through a collar.
        port = _capped(ti.Vector([q.x - self.x1, q.z]).norm() - self.port_r,
                       _slab(ti.abs(q.y), ym, self.y_port + self.collar_len + 0.5))
        return ti.min(d, ti.min(trunk, ti.min(feed, port)))

    @ti.func
    def _bar_channels(self, q: ti.math.vec3, reach: ti.f32) -> ti.f32:
        """The bar's fractal manifold (root at x_feed, plane y = 0); `reach`
        extends the orifices past the base, to open them."""
        t = self.bar_tree.channel(ti.Vector([q.x - self.xf, q.z, q.y]))
        cap = q.x - (self.bar_te + reach)
        return ti.max(t, cap)

    # ── The four parts ─────────────────────────────────────────────────────

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p - self.center
        d = 0.0
        if ti.static(self.part == _AIR):
            d = ti.max(self._flowpath(q), -self._bar_solid(q))
        elif ti.static(self.part == _COOLANT):
            d = ti.max(self._panel_channels(q), self._envelope(q))
        elif ti.static(self.part == _INJECTOR):
            d = self._bar_channels(q, 0.0)
        else:
            shell = ti.max(self._envelope(q), -self._flowpath(q))
            collars = _capped(ti.Vector([q.x - self.x1, q.z]).norm() - self.collar_r,
                              _slab(ti.abs(q.y), self.y_port - 2.0, self.y_port + self.collar_len))
            solid = ti.min(ti.min(shell, collars), self._bar_solid(q))
            cut = ti.min(self._panel_channels(q), self._bar_channels(q, 0.6))
            d = ti.max(solid, -cut)
        if ti.static(self.cut == 1):
            d = ti.max(d, q.y)           # keep the lower half, cut through the bar's mid-plane
        elif ti.static(self.cut == 2):
            # Keep what's below the lower panel's mid-plane: its channels
            # lie open from above (and the bar and pylons are cut away).
            ym = self._prof(ti.math.clamp(q.x, self.x0, self.x1)).x + self.wall + 0.5 * self.panel_t
            d = ti.max(d, q.y + ym)
        elif ti.static(self.cut == 3):
            d = ti.max(d, q.z)           # keep the back half
        return d


# ── Assembly ─────────────────────────────────────────────────────────────────

def build_scramjet_objects(cut: str = "bar", show_air: bool = True, **params):
    """Airflow, hydrogen coolant, hydrogen injector and structure. ``cut`` is
    the section: "bar" (the top half off, through the injector bar's mid-
    plane), "panel" (off down to the lower cooling panel's mid-plane), "side"
    (the front half off) or None. Other keyword arguments go to `design()`."""
    geo = design(**params)
    air = ScramjetPart(_AIR, geo, cut, name="Airflow", info={"role": "Hot-gas path"})
    cool = ScramjetPart(_COOLANT, geo, cut, name="Hydrogen coolant",
                        info={"role": "Two fractal cooling panels, feed pipes, ports"})
    inj = ScramjetPart(_INJECTOR, geo, cut, name="Hydrogen injector",
                       info={"role": "Planar fractal manifold: 16 orifices"})
    struct = ScramjetPart(_STRUCTURE, geo, cut, name="Structure", info={"role": "Printed engine body"})
    air.material = _glass(**AIR_GLASS)
    cool.material = _glass(**COOLANT_GLASS)
    inj.material = _glass(**INJECTOR_GLASS)
    struct.material = Material(color=ti.Vector(list(COPPER["color"])), alpha=1.0, metallic=1.0,
                               roughness=COPPER["roughness"], ior=1.45)
    for o in (air, cool, inj):
        o.printed = False
    objs = [cool, inj, struct] + ([air] if show_air else [])
    return objs, geo


def print_design(geo: ScramjetDesign) -> None:
    pan, bar = geo.panel, geo.bar_tree
    est = cooling_estimate(geo)
    print(f"Scramjet mock-up: {geo.length:g} mm long, {geo.width:g} mm wide; inlet {2 * geo.profile[0][1]:g} mm "
          f"-> isolator {2 * geo.profile[1][1]:g} -> combustor {2 * geo.profile[3][1]:g} -> nozzle "
          f"{2 * geo.profile[4][1]:g} mm")
    print(f"  Cooling panels (top and bottom): {pan.leaf_count} channels each, {2 * pan.leaf_radius:.1f} mm bore "
          f"at {pan.pitch:.2f} mm pitch, trunk {2 * pan.trunk_radius:.1f} mm, layer {geo.panel_t:.1f} mm, "
          f"every path {pan.path_length():.0f} mm (the same for every channel)")
    print(f"  Injector bar: x {geo.bar[0]:.0f}-{geo.bar[1]:.0f} mm, {geo.bar[2]:.1f} mm thick; "
          f"{bar.leaf_count} orifices of {2 * bar.leaf_radius:.1f} mm at {bar.pitch:.2f} mm pitch across the "
          f"{geo.width:g} mm duct, parallel injection at the base")
    print(f"  First-order cooling check, Mach 6 at 25 km, phi = 1, 1 MW/m² on the panels' footprint:\n"
          f"    air {est['m_air'] * 1e3:.0f} g/s (rho {est['rho']:.3f} kg/m³, {est['V']:.0f} m/s); "
          f"hydrogen {est['m_h2'] * 1e3:.2f} g/s ({est['per_channel_g_s']:.3f} g/s per panel channel, "
          f"{est['per_orifice_g_s']:.3f} g/s per orifice)\n"
          f"    heat sink 100 -> 900 K: {est['sink_kw']:.1f} kW against a load of {est['load_kw']:.1f} kW "
          f"over {est['footprint_cm2']:.0f} cm² -> margin {est['margin']:.1f}x")


def build_scramjet_scene(*, res=(1280, 720), show_controls=False, headless=False, theme="Classic",
                         show_air=False, **params) -> Scene:
    # The airflow is near-clear glass. The default Direct render draws glass
    # almost opaque, so a visible airflow hides the lower panel and the bar's
    # tree; it is off unless asked for (--air), and reads best in Ray Trace.
    objects, geo = build_scramjet_objects(show_air=show_air, **params)
    print_design(geo)
    hmax = max(h for _, h in geo.outer)
    build_volume = BuildVolume(center=[0.5 * geo.length, geo.lift, 0.0],
                               size=[geo.length + 20.0, 2.0 * hmax + 30.0, geo.width + 2 * geo.side + 20.0],
                               shape="box", self_supporting_angle_deg=45.0)
    # The whole flowpath, from in front and above the inlet, looking down into
    # the cut: inlet ramp, the bar's fan of orifices and the lower panel.
    cx = 0.5 * geo.length
    camera = Camera(pos=(cx - 0.35 * geo.length, geo.lift + 0.75 * geo.length, 0.85 * geo.length),
                    target=(cx + 0.05 * geo.length, geo.lift - 5.0, 0.0))
    return Scene(name="Scramjet Fractal Injector", res=res, camera=camera, build_volume=build_volume,
                 theme=theme, show_controls=show_controls, objects=objects, rt_enabled=False,
                 headless=headless)


if __name__ == "__main__":
    build_scramjet_scene(show_controls=True, show_air="--air" in sys.argv).start()
