"""Coral heat exchanger: a complete, printable exchanger round an evolving core.

The core is an `EvolvingSection` (see example_coral_cores.py): its
cross-section grows from something simple at each end into something with
a lot of wall in the middle. This example closes it up into a part you
could print and plumb: a manifold at each end that gives each fluid its
own port, and a housing round everything.

    --core maze       (default) one hot channel grows coral-like branches
                      until it fills the section as a maze, then retracts.
                      Exact distance field; every wall the stated thickness.
    --core labyrinth  two fluids either side of an interface that twists
                      into nested spirals and back.

Why not a budding core (example_coral_cores.py)? To have one simple port at
each end, its channels must re-merge, and printed axis-up, a merge is a
split upside down: as two channels close in, the wall between them has to
appear across the cold gap in mid-air. The maze never joins two separate
things (its branches grow and retract tip-first) and the labyrinth never
changes topology at all, so both print without support (checked layer by
layer in Tests/test_coral_heat_exchanger.py).

Manifolds
---------
The part prints axis-up, standing on its bottom cap, so the two ends are
built differently:

* Bottom: a flat cap on the bed, with each fluid's port as a flush bore
  through it (a face-seal interface to a manifold block). The cap is the
  floor of every fluid region above it, so it needs no support.
* Top: a flat lid over open channels would be an unprintable bridge, so
  each fluid instead rises into its own plenum, a cone at the print angle
  (50°) that narrows onto its port and carries on up as a pipe stub.

Port layouts follow the core's ends:

* "hub" ends (maze): hot is a round channel on the axis and
  cold the annulus round it, so the ports are coaxial: hot up the centre
  pipe, cold up the annulus round it (cold-annulus area = hot-bore area).
  The hot pipe rises through the cold plenum.
* "halves" ends (labyrinth): each fluid has half the disc, so each gets a
  pipe over its own half and its own plenum, the dividing wall rising
  between them.

The housing is defined generically, so any core and port layout works:
every fluid region (core, plenums, pipes) grown by the skin thickness,
minus the fluids. Walls between fluids are never thinner than the core's
wall, the outer shell and pipe walls never thinner than the skin.

Each core is made just long enough that its walls lean at most
`max_lean` (40°) from the axis (see `printable_length`).

Run:
    python Examples/Advanced/example_coral_heat_exchanger.py [--core maze|labyrinth]

Startup: about 30 s on a cold kernel cache, a few seconds once cached.
"""

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parent))
from example_coral_cores import section_report  # noqa: E402

from fluidform.EvolvingSection import EvolvingSection, FingeringSection, MazeSection  # noqa: E402
from fluidform.GeometryObject import GeometryObject, Material  # noqa: E402
from fluidform.SceneRenderer import BuildVolume, Camera, Scene  # noqa: E402


def _glass(color) -> Material:
    return Material(color=ti.Vector(list(color)), alpha=0.3, metallic=0.0, roughness=0.0, ior=1.33)


def _copper() -> Material:
    return Material(color=ti.Vector([0.86, 0.45, 0.28]), alpha=1.0, metallic=1.0, roughness=0.3, ior=1.45)


HOT, COLD = (0.85, 0.08, 0.08), (0.08, 0.22, 0.90)


# ── Cores ────────────────────────────────────────────────────────────────────

def make_core(core: str, wall: float):
    """(section, end layout, hot / wall / cold bands, fixed envelope radius
    or True, hot end radius for hub ends)."""
    if core == "maze":
        sec = MazeSection(radius=24.0, symmetric=True)
        return sec, "hub", (None, 0.0), (0.0, wall), (wall, None), True, sec.hub_r
    if core == "labyrinth":
        sec = FingeringSection(radius=24.0, bake_levels=(-0.5 * wall, 0.5 * wall))
        h = 0.5 * wall
        return sec, "halves", (None, -h), (-h, h), (h, None), True, 0.0
    raise ValueError(f"unknown core {core!r}: maze or labyrinth")


def printable_length(section, band, max_lean=40.0, twist=0.0, minimum=100.0) -> float:
    """The shortest core whose walls lean at most `max_lean` degrees from the
    axis. A wall's lean is how far it moves per mm of axis, which scales as
    1 / length (twist included), so one report at a reference length fixes
    it."""
    ref = 100.0
    rows = section_report(section, band, ref, twist, stations=21, resolution=0.1)
    lean = max(r["lean"] for r in rows)
    need = ref * math.tan(math.radians(lean)) / math.tan(math.radians(max_lean))
    return max(minimum, 10.0 * math.ceil(need / 10.0)), rows


# ── Design ───────────────────────────────────────────────────────────────────

@dataclass
class Port:
    """One fluid's port: a pipe along +Y on axis (ax, az), bore r_in..r_out
    (r_in = 0 for a round bore), fed at the top by a plenum cone that
    reaches `reach` from the axis at the core's end."""
    ax: float
    az: float
    r_in: float
    r_out: float
    reach: float
    cone_top: float = 0.0     # where the plenum cone has narrowed onto the bore


@dataclass
class HXDesign:
    core: str
    kind: str
    section: object
    bands: tuple
    envelope: object
    length: float
    wall: float
    skin: float
    cap: float
    radius: float             # envelope radius at the ends
    r_hot: float = 0.0        # hub ends: the hot channel's radius there
    ports: list = field(default_factory=list)
    top: float = 0.0          # the stubs' end
    rows: list = field(default_factory=list)


def design(core="maze", wall=0.7, skin=1.6, max_lean=40.0, cap=5.0, stub=15.0,
           print_angle_deg=50.0) -> HXDesign:
    sec, kind, hot, wl, cold, env, r_hot = make_core(core, wall)
    if isinstance(sec, MazeSection) and sec.cell - 2.0 * sec.half_w - 2.0 * wall < 0.4:
        raise ValueError("the maze's corridors are too close for two walls and a cold passage")
    length, rows = printable_length(sec, wl, max_lean)
    R = sec.max_radius if env is True else float(env)    # the envelope's radius at the ends
    t = math.tan(math.radians(print_angle_deg))
    if kind == "hub":
        r_in = r_hot + skin
        r_out = math.sqrt(r_in ** 2 + r_hot ** 2)          # cold annulus area = hot bore area
        if r_out + wall > R:
            raise ValueError("the coaxial cold port doesn't fit inside the core's envelope")
        ports = [Port(0.0, 0.0, 0.0, r_hot, r_hot), Port(0.0, 0.0, r_in, r_out, R)]
    else:
        rp = 0.4 * R
        if rp > 0.5 * R - wall:
            raise ValueError("the half-disc ports don't fit")
        far = math.hypot(0.5 * R, R)          # farthest point of a half-disc from its port
        ports = [Port(-0.5 * R, 0.0, 0.0, rp, far), Port(0.5 * R, 0.0, 0.0, rp, far)]
    for pt in ports:
        pt.cone_top = length + max(pt.reach - pt.r_out, 0.0) * t
    top = max(pt.cone_top for pt in ports) + stub
    return HXDesign(core, kind, sec, (hot, wl, cold), env, length, wall, skin, cap, R, r_hot, ports, top, rows)


# ── Parts ────────────────────────────────────────────────────────────────────

_HOT, _COLD, _ENDS = range(3)


@ti.func
def _capped(d_r: ti.f32, d_a: ti.f32) -> ti.f32:
    return ti.min(ti.max(d_r, d_a), 0.0) + ti.Vector([ti.max(d_r, 0.0), ti.max(d_a, 0.0)]).norm()


@ti.func
def _slab(x: ti.f32, lo: ti.f32, hi: ti.f32) -> ti.f32:
    return ti.abs(x - 0.5 * (lo + hi)) - 0.5 * (hi - lo)


@ti.data_oriented
class CoralHXPart(GeometryObject):
    """Hot fluid, cold fluid, or the end housing (caps, plenums, stubs) of
    a coral exchanger. The fluids are the core's bands plus their regions
    beyond the core (`_region`); the end housing is every fluid region
    grown by the skin, minus the fluids. (The core's own wall and skin are
    a plain EvolvingSection.)"""

    direct_sdf = True

    def __init__(self, part, geo: HXDesign, hot_core, cold_core, **kwargs):
        super().__init__(**kwargs)
        self.part = part
        self.hot_core, self.cold_core = hot_core, cold_core
        self.center = ti.Vector([0.0, geo.cap, 0.0])    # the bottom cap stands on y = 0
        self.length, self.cap, self.top = geo.length, geo.cap, geo.top
        self.wall, self.skin = geo.wall, geo.skin
        self.kind = 0 if geo.kind == "hub" else 1
        self.r_hot, self.radius = geo.r_hot, geo.radius
        self.bottom_r = geo.radius + geo.skin
        self.ports = [(p.ax, p.az, p.r_in, p.r_out, p.cone_top) for p in geo.ports]
        ang = math.radians(50.0)
        self.cone_cot, self.cone_sin = 1.0 / math.tan(ang), math.sin(ang)
        R = geo.radius + geo.skin + 1.0
        self.bounds_min = (-R, -geo.cap - 1.0, -R)
        self.bounds_max = (R, geo.top + 1.0, R)

    @ti.func
    def _pipe(self, q: ti.math.vec3, f: ti.template(), lo: ti.f32, hi: ti.f32) -> ti.f32:
        ax, az, r_in, r_out, _ = ti.static(self.ports[f])
        rho = ti.Vector([q.x - ax, q.z - az]).norm()
        d_r = rho - r_out
        if ti.static(r_in > 0.0):
            d_r = ti.max(d_r, r_in - rho)
        return _capped(d_r, _slab(q.y, lo, hi))

    @ti.func
    def _region(self, q: ti.math.vec3, f: ti.template()) -> ti.f32:
        """Fluid f beyond the core: its plenum and pipe at the top, its
        flush bore through the bottom cap."""
        ax, az, _, r_out, cone_top = ti.static(self.ports[f])
        # The core's end section, carried on up. Every core here ends in a
        # plain section (see `design`), so it's written out rather than
        # re-evaluating the core: much less to compile.
        rho0 = ti.Vector([q.x, q.z]).norm()
        ext = 0.0
        if ti.static(self.kind == 0):          # hub: a round hot channel, cold annulus round it
            if ti.static(f == 0):
                ext = rho0 - self.r_hot
            else:
                ext = ti.max(self.r_hot + self.wall - rho0, rho0 - self.radius)
        else:                                   # halves, either side of a wall on x = 0
            if ti.static(f == 0):
                ext = ti.max(q.x + 0.5 * self.wall, rho0 - self.radius)
            else:
                ext = ti.max(0.5 * self.wall - q.x, rho0 - self.radius)
        # ... under a cone narrowing onto the port at the print angle.
        rho = ti.Vector([q.x - ax, q.z - az]).norm()
        cone = (rho - r_out - (cone_top - q.y) * self.cone_cot) * self.cone_sin
        # Overlap the core by half a mm (where it's already its end
        # section): two solids that only touch would leave a seam face.
        plenum = ti.max(ti.max(ext, cone), self.length - 0.5 - q.y)
        top = self._pipe(q, f, self.length - 0.5, self.top)
        bottom = self._pipe(q, f, -self.cap, 0.5)
        return ti.min(plenum, ti.min(top, bottom))

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p - self.center
        d = 0.0
        if ti.static(self.part == _HOT):
            d = ti.min(self.hot_core.SDF(p - self.center), self._region(q, 0))
        elif ti.static(self.part == _COLD):
            # Clear of the hot region by a wall, where the hot pipe rises
            # through the cold plenum.
            cold = ti.max(self._region(q, 1), -(self._region(q, 0) - self.wall))
            d = ti.min(self.cold_core.SDF(p - self.center), cold)
        else:
            u = ti.min(self._region(q, 0), self._region(q, 1))
            # Grown by the skin, but cut off at the stubs' ends (grown, the
            # bores would also get a lid).
            above = ti.max(ti.max(u - self.skin, self.length - q.y), q.y - self.top)
            base = _capped(ti.Vector([q.x, q.z]).norm() - self.bottom_r, _slab(q.y, -self.cap, 0.0))
            d = ti.max(ti.min(above, base), -u)
        return d


def build_coral_hx_objects(core="maze", **params):
    geo = design(core, **params)
    hot_b, wall_b, cold_b = geo.bands
    common = dict(length=geo.length, envelope=geo.envelope)
    hot_core = EvolvingSection(geo.section, band=hot_b, **common)
    cold_core = EvolvingSection(geo.section, band=cold_b, **common)
    core_wall = EvolvingSection(geo.section, band=wall_b, skin=geo.skin, name="Core wall",
                                center=ti.Vector([0.0, geo.cap, 0.0]), **common)
    hot = CoralHXPart(_HOT, geo, hot_core, cold_core, name="Hot fluid")
    cold = CoralHXPart(_COLD, geo, hot_core, cold_core, name="Cold fluid")
    ends = CoralHXPart(_ENDS, geo, hot_core, cold_core, name="Manifolds and caps")
    hot.material, cold.material = _glass(HOT), _glass(COLD)
    core_wall.material, ends.material = _copper(), _copper()
    hot.printed = cold.printed = False
    return [hot, cold, core_wall, ends], geo


def print_design(geo: HXDesign):
    rows = geo.rows
    peak = max(r["hot_perimeter"] for r in rows)
    print(f"Coral heat exchanger, {geo.core} core ({geo.kind} ends)")
    print(f"  core {geo.length:.0f} mm long (walls lean <= 40° from the axis), "
          f"{2 * (geo.radius + geo.skin):.0f} mm across; overall height {geo.top + geo.cap:.0f} mm")
    print(f"  wetted perimeter {rows[0]['hot_perimeter']:.0f} mm at the ends -> {peak:.0f} mm at its peak"
          f" ({peak / max(rows[0]['hot_perimeter'], 1e-9):.1f}x)")
    print(f"  pieces per fluid along the core: hot {sorted({r['hot_pieces'] for r in rows})}, "
          f"cold {sorted({r['cold_pieces'] for r in rows})}")
    names = ("hot", "cold")
    for name, p in zip(names, geo.ports):
        bore = f"annulus {2 * p.r_in:.1f}-{2 * p.r_out:.1f} mm" if p.r_in > 0 else f"bore {2 * p.r_out:.1f} mm"
        print(f"  {name} port at ({p.ax:+.1f}, {p.az:+.1f}): {bore}; plenum cone up to {p.cone_top:.0f} mm")


def build_coral_hx_scene(*, core="maze", res=(1280, 720), show_controls=False, headless=False,
                         theme="Classic", **params) -> Scene:
    objects, geo = build_coral_hx_objects(core, **params)
    print_design(geo)
    H = geo.top + geo.cap
    w = 2.0 * (geo.radius + geo.skin)
    build_volume = BuildVolume(center=[0.0, 0.5 * H, 0.0], size=[w * 2.0, H + 4.0, w * 2.0],
                               shape="box", self_supporting_angle_deg=45.0)
    camera = Camera(pos=(0.7 * H, 1.1 * H, 1.9 * H), target=(0.0, 0.5 * H, 0.0))
    scene = Scene(name="Coral Heat Exchanger", res=res, camera=camera, build_volume=build_volume,
                  theme=theme, show_controls=show_controls, objects=objects, rt_enabled=False,
                  headless=headless)
    # Section view: keep z <= 0 (Slicing tab, slice 0, to turn it off).
    scene.slices[0].data = ti.Vector([0.0, 0.0, 1.0, 0.0])
    scene.slices[0].state = 1
    scene.slices[0].visuals = 0
    return scene


if __name__ == "__main__":
    which = "maze"
    if "--core" in sys.argv:
        which = sys.argv[sys.argv.index("--core") + 1]
    build_coral_hx_scene(core=which, show_controls=True).start()
