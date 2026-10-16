"""Coral vent: a round duct that becomes a rectangular one, with a coral core
inside that changes layout to match.

A vent adapter (a round duct on one end, a rectangular register on the
other) carrying a coral heat-exchanger core. Along the axis, from the
bottom:

    1. A single hot channel (red) enters at the round end and buds, again
       and again, into 64 channels laid out to fill the circle
       (`DiscSplittingSection`: equal-area cells of the disc).
    2. The 64 channels glide sideways, each in a straight line, to the sites
       of a rectangular grid (the budding core's layout,
       `SplittingSection`), while the housing's envelope morphs from the
       circle to a rounded rectangle (`TransitionSection`).
    3. The core ends as a face of 64 channels on a rectangular grid.

The cold fluid (blue, say air) fills the vent round the channels, from the
round inlet to the rectangular outlet; copper walls separate them; the
housing is the skin on the envelope, with a bolted round flange at the
bottom and a bolted rectangular frame at the top. The hot fluid enters
through the side of the housing.

Channels are matched to grid sites by the assignment that minimises the
total squared move (optimal transport), for which straight paths cannot
cross: no two channels collide on the way. The startup report shows it:
pieces per fluid, wall thickness and lean at each station.

Hot inlet: the single hot channel no longer comes in through the bottom
face. It enters through the side of the housing, near the round end: a short
boss on the skin (clear above the round flange, which it never touches), a
pipe across the cold annulus, then a smooth 9 mm-radius turn up into the
trunk that feeds the budding. The bottom face is cold-only. The pipe's
section is a hexagon pointed above and below, so its roof and floor lean at
50° (the house's 45° plus 5°), the trunk's foot is a cone at the same angle,
and a thin web under the pipe stands on the bed (on the flange past the
skin): nothing in the manifold needs support. It takes under 8% of the
round inlet's area.

Printing: axis-up, no support. The budding splits are 2-way with pointed
crotches (self-supporting); the move is lateral and slow, and the core is
170 mm long, so every wall leans at most ~38° from the axis (the budding
takes the first 68% of the length, the glide the last third). It can't
re-merge (that would be an upside-down split), so the hot side is one inlet
and 64 outlets: a distributor, or a heat exchanger whose hot circuit is
collected beyond the top face.

Run:
    python Examples/Advanced/example_coral_vent.py              # the vent
    python Examples/Advanced/example_coral_vent.py --sections   # + filmstrip

Slice 0 cuts the vent lengthwise, through the row of channels nearest the
axis (an 8 x 8 grid has no row on z = 0); drag slice 1 (Slicing tab) up and
down the axis to watch the section turn from round to rectangular.

Startup: about 11 s on a cold kernel cache, about 3 s once cached; about
50 ms a frame at 1280x720 in Direct mode.
"""

import math
import sys
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parent))
import example_coral_cores as cc  # noqa: E402

from fluidform.evolving_section import (DiscSplittingSection, EvolvingSection, SectionStrip,  # noqa: E402
                                       SplittingSection, TransitionSection)
from fluidform.geometry_object import GeometryObject  # noqa: E402
from fluidform.scene_renderer import BuildVolume, Camera, Scene  # noqa: E402

LENGTH = 170.0
BUD = (0.17, 0.68)      # where the budding starts and ends along the axis (the manifold sits in the straight trunk below 0.17)
MORPH = (0.68, 0.98)    # the glide from the disc layout to the rectangular grid
WALL = 0.7
SKIN = 1.6
FLANGE_W = 7.0          # flange width beyond the skin
FLANGE_T = 4.0          # flange thickness
BOLT_R = 1.7            # M3 clearance holes

# The hot inlet manifold: a pipe through the side of the housing (+x) turns
# up into the trunk along a smooth arc. Every downward face is at least
# SIDE_DEG from horizontal (house limit 45° + 5°), so none of it needs
# support: the pipe's section is a hexagon with a pointed roof and floor
# (a teardrop both ways), swept round the bend.
SIDE_DEG = 50.0
_SIN_A, _COS_A, _TAN_A = (f(math.radians(SIDE_DEG)) for f in (math.sin, math.cos, math.tan))
PIPE_R = 2.5            # hot bore half-width (its points reach PIPE_R / cos 50° = 3.9 mm)
BEND_R = 9.0            # radius of the turn, on the pipe's axis
COLLAR_R = 4.5          # the boss round the bore where it leaves the skin
COLLAR_LEN = 3.5        # how far it stands out past the skin (short: clear of the bolt heads)
COLLAR_FLOOR = FLANGE_T + 2.0       # lowest point of the boss: above the round flange, which it never cuts into
RIB_W = 2.0 * WALL      # the web under the pipe, down to the bed
PORT_Y = COLLAR_FLOOR + COLLAR_R / _COS_A            # height of the pipe's axis
ZONE_TOP = PORT_Y + BEND_R + 4.0    # below this height the manifold's own geometry replaces the section's


def vent_section(radius=28.0, rect_width=50.0, levels=6, bud=BUD, morph=MORPH) -> TransitionSection:
    """Budding in a disc of `radius`, then the channels move to the sites of
    a rectangular grid `rect_width` mm across."""
    disc = DiscSplittingSection(levels=levels, radius=radius, start_diameter=8.0, s_start=bud[0], s_end=bud[1])
    rect = SplittingSection(levels=levels, start_diameter=8.0, width=rect_width)
    return TransitionSection(disc, rect, morph_start=morph[0], morph_end=morph[1])


@ti.data_oriented
class VentPart(GeometryObject):
    """One of the vent's three fluids/solids (kind 0 hot, 1 wall + skin,
    2 cold) with the hot inlet manifold built in.

    Above `ZONE_TOP` it is the plain `EvolvingSection` part. Below, where
    the section is one straight channel of radius `trunk_r`, the geometry is
    analytic: a pipe comes in from the +x side at `PORT_Y`, turns up along
    an arc of radius `BEND_R` and ends in the trunk, whose foot is a cone.
    The pipe's section is a hexagon, pointed above and below (`SIDE_DEG`),
    so no face looks down at less than that; the cone does the same where
    the round trunk takes over from it. The wall is the hot shape grown by
    `wall`, with a web under the pipe down to the bed; the cold fluid is
    whatever else is inside the skin, so the bottom face is cold-only and
    the pipe crosses the cold annulus sealed in its wall. Hot, wall and cold
    partition space exactly as the section's parts do.

    The boss stands out only `COLLAR_LEN` past the skin and clear above the
    round flange, which it never touches.
    """

    direct_sdf = True

    def __init__(self, base: EvolvingSection, kind: int, wall: float, skin: float, trunk_r: float, r_env: float,
                 **kwargs):
        super().__init__(**kwargs)
        self.base = base
        self.kind = kind
        self.wall = wall
        self.skin = skin
        self.trunk_r = trunk_r
        self.y_m = PORT_Y                                       # pipe axis height
        self.y_c = PORT_Y + BEND_R                              # where the bend ends and the pipe runs up
        # The trunk's cone foot: the outer cone is as wide as the grown pipe where the bend ends.
        self.y_co = self.y_c - (PIPE_R + wall) * _TAN_A
        self.skin_r = r_env + self.skin
        self.x_end = self.skin_r + COLLAR_LEN
        self.x_ramp = self.skin_r - 0.5                         # where the boss starts to flare (at ~27°)
        self.bounds_min = base.bounds_min
        self.bounds_max = (max(base.bounds_max[0], self.x_end + 1.0), base.bounds_max[1], base.bounds_max[2])
        self.center = base.center

    def aabb_hint(self):
        return self.bounds_min, self.bounds_max

    @ti.func
    def _hex(self, u: ti.f32, v: ti.f32, r: ti.f32) -> ti.f32:
        """Section of the pipe: vertical sides, then flanks at SIDE_DEG up
        to a point (a hexagon), `r` from the axis to the side."""
        au = ti.abs(u)
        return ti.max(au - r, au * _SIN_A + ti.abs(v) * _COS_A - r)

    @ti.func
    def _manifold(self, q: ti.math.vec3, grow: ti.f32) -> ti.f32:
        """Distance to the manifold grown by `grow` (0 hot, wall outer)."""
        rho = ti.Vector([q.x, q.z]).norm()
        # The trunk: round, kept above a cone foot.
        apex = self.y_co
        if grow == 0.0:
            apex = self.y_co + self.wall / _COS_A
        cone = (apex + rho * _TAN_A - q.y) * _COS_A
        d = ti.max(rho - self.trunk_r - grow, cone)
        # The pipe: out along +x at the port's height, round the bend (centre
        # (BEND_R, y_c)), then a stub up the axis. The boss flares at ~27°.
        r = PIPE_R + grow
        if grow > 0.0:
            r = ti.min(COLLAR_R, r + 0.5 * ti.max(q.x - self.x_ramp, 0.0))
        run = ti.max(self._hex(q.z, q.y - self.y_m, r), ti.max(BEND_R - q.x, q.x - self.x_end))
        cx, cy = q.x - BEND_R, q.y - self.y_c
        arc = ti.max(self._hex(q.z, BEND_R - ti.sqrt(cx * cx + cy * cy), r), ti.max(cx, cy))
        stub = ti.max(self._hex(q.z, q.x, r), ti.max(-cy, cy - 2.5))
        return ti.min(d, 0.85 * ti.min(run, ti.min(arc, stub)))

    @ti.func
    def _web(self, q: ti.math.vec3) -> ti.f32:
        """The web under the pipe: a rib RIB_W thick along it, from the bed
        up to its axis line (round the bend, out to the boss). Past the
        skin it stands on the round flange's top face instead, and only as
        wide as the rib: the flange itself is untouched."""
        cx = q.x - BEND_R
        top = self.y_m
        if q.x < BEND_R:
            top = self.y_c - ti.sqrt(ti.max(BEND_R * BEND_R - cx * cx, 0.0))
        floor = -1.0
        if q.x > self.skin_r - 0.5:
            floor = FLANGE_T
        return ti.max(ti.max(ti.abs(q.z) - 0.5 * RIB_W, q.y - top), ti.max(floor - q.y, ti.max(-q.x, q.x - self.x_end)))

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        d = 0.0
        if p.y > ZONE_TOP:
            d = self.base.SDF(p)
        else:
            q = p - self.center
            env = self.base.envelope_distance(q)
            hot = self._manifold(q, 0.0)
            out = ti.min(self._manifold(q, self.wall), self._web(q))
            if ti.static(self.kind == 0):
                d = hot
            elif ti.static(self.kind == 1):
                d = ti.max(ti.min(out, ti.max(env - self.skin, -env)), -hot)
            else:
                d = ti.max(env, -out)
            d = ti.max(d, -q.y)
        return d


@ti.data_oriented
class VentFlange(GeometryObject):
    """A bolted flange round one end of the vent: the band of the end
    section's envelope beyond the skin, `FLANGE_W` wide and `FLANGE_T` thick,
    with a ring of bolt holes. `top=False` is the round end, `top=True` the
    rectangular one."""

    direct_sdf = True

    def __init__(self, section: TransitionSection, length: float, top: bool, holes, **kwargs):
        super().__init__(**kwargs)
        self.section = section
        self.s_end = 1.0 if top else 0.0
        self.y_mid = length - 0.5 * FLANGE_T if top else 0.5 * FLANGE_T
        self.holes = [(float(x), float(z)) for x, z in holes]
        R = section.max_radius + SKIN + FLANGE_W + 1.0
        self.bounds_min = (-R, -1.0, -R)
        self.bounds_max = (R, length + 1.0, R)
        self.center = ti.Vector([0.0, 0.0, 0.0])

    def aabb_hint(self):
        return self.bounds_min, self.bounds_max

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p - self.center
        env = self.section.envelope_dist(ti.Vector([q.x, q.z]), self.s_end).x
        ring = ti.max(env - (SKIN + FLANGE_W), SKIN - 0.5 - env)       # overlaps the skin by half a mm
        d = ti.max(ring, ti.abs(q.y - self.y_mid) - 0.5 * FLANGE_T)
        for i in ti.static(range(len(self.holes))):
            hx, hz = ti.static(self.holes[i])
            d = ti.max(d, BOLT_R - ti.Vector([q.x - hx, q.z - hz]).norm())
        return d


def flange_holes(section: TransitionSection, top: bool):
    """Bolt positions on the flange's centre line: eight round the circle at
    the bottom; four round the rounded corners at the top."""
    mid = SKIN + 0.5 * FLANGE_W
    if not top:
        r = section.R_disc + mid
        return [(r * math.cos(a), r * math.sin(a)) for a in np.linspace(0.0, 2 * math.pi, 8, endpoint=False) + math.pi / 8]
    delta = section._inflation(1.0)
    rc = section.corner + delta
    cx, cz = section.hx - section.corner, section.hz - section.corner
    r = rc + mid
    c45 = math.cos(math.pi / 4)
    return [(sx * (cx + r * c45), sz * (cz + r * c45)) for sx in (1, -1) for sz in (1, -1)]


def build_vent_objects(sections=False, report=True, length=LENGTH, wall=WALL, skin=SKIN, **params):
    """Hot fluid, wall and skin, cold fluid, two flanges (and, with
    `sections`, a filmstrip of the section turning from round to
    rectangular). Keyword arguments go to `vent_section`."""
    sec = vent_section(**params)
    base, band = cc.core_parts(sec, length, wall, skin, False, 0.0)
    parts = []
    for kind, b in enumerate(base):
        o = VentPart(b, kind, wall, skin, sec.disc.r0, sec.R_disc, name=b.name)
        o.material = b.material
        if hasattr(b, "printed"):
            o.printed = b.printed
        o.info["core"] = "Coral vent"
        parts.append(o)
    flanges = []
    for top in (False, True):
        f = VentFlange(sec, length, top, flange_holes(sec, top), name="Top frame" if top else "Round flange",
                       info={"role": "Bolted flange"})
        f.material = cc._copper()
        flanges.append(f)
    objs = parts + flanges
    if sections:
        strip = SectionStrip(sec, count=6, s_first=0.0, s_last=1.0, thickness=1.2, scale=0.4, band=band,
                             skin=skin, center=ti.Vector([0.0, 0.6, 120.0]), name="Sections")
        strip.material = cc._copper()
        objs.append(strip)
    if report:
        rows = cc.section_report(sec, band, length)
        cc.print_report("Coral vent: round core to rectangular core", rows, length)
        worst_lean = max(r["lean"] for r in rows)
        blocked, at = manifold_blockage(parts[2], sec.R_disc)
        print(f"  length {length:g} mm, steepest wall {worst_lean:.0f}° from the axis (limit 40°: 45° + 5°); "
              f"hot inlet through the +x side at y = {PORT_Y:.1f} mm, turning up on a {BEND_R:g} mm radius; "
              f"it and its wall and web take at most {blocked * 100:.1f}% of the round inlet's area (at y = {at:.0f} mm)")
        gap = min(sec.min_gap_py(s) for s in np.linspace(sec.morph_start, 1.0, 101))
        print(f"  {sec.leaf_count} channels move up to {sec.max_move:.1f} mm each, never closer than "
              f"{gap:.2f} mm wall to wall on the way; "
              f"round end {2 * (sec.R_disc + skin):.0f} mm across, rectangular end "
              f"{2 * (sec.hx + sec._inflation(1.0) + skin):.0f} x {2 * (sec.hz + sec._inflation(1.0) + skin):.0f} mm")
    return objs, sec


@ti.kernel
def _free_area(part: ti.template(), y: ti.f32, r: ti.f32, h: ti.f32, n: ti.i32) -> ti.i32:
    free = 0
    for i, k in ti.ndrange(n, n):
        x, z = (i + 0.5) * h - r, (k + 0.5) * h - r
        if x * x + z * z < r * r and part.SDF(ti.Vector([x, y, z])) < 0.0:
            free += 1
    return free


def manifold_blockage(cold: GeometryObject, radius: float, h: float = 0.4, steps: int = 40):
    """The share of the round inlet's area (a disc of `radius`) that is not
    cold fluid, at its worst height below `ZONE_TOP`: the hot pipe, its wall
    and the web under it. Returns (share, height)."""
    n = int(2.0 * radius / h)
    total = math.pi * radius * radius / (h * h)
    worst = (0.0, 0.0)
    for y in np.linspace(0.3, ZONE_TOP, steps):
        share = 1.0 - _free_area(cold, float(y), radius, h, n) / total
        worst = max(worst, (share, float(y)))
    return worst


def section_z(sec) -> float:
    """z of the lengthwise section: the row of channels nearest the axis.

    Not z = 0: the outlet grid has an even number of rows, so z = 0 runs
    between two of them and a cut there shows almost no hot channels.
    """
    return -float(np.abs(sec.cb[:, 1]).min())


def build_vent_scene(*, res=(1280, 720), show_controls=False, headless=False, theme="Classic",
                     sections=False, section_height=None, **params) -> Scene:
    objs, sec = build_vent_objects(sections=sections, **params)
    R = sec.max_radius + SKIN + FLANGE_W
    build_volume = BuildVolume(center=[0.0, 0.5 * LENGTH, 40.0 if sections else 0.0],
                               size=[2 * R + 10.0, LENGTH + 4.0, 2 * R + (140.0 if sections else 10.0)],
                               shape="box", self_supporting_angle_deg=45.0)
    # Three-quarter view from above the outlet, so the face of 64 channels
    # shows as well as the lengthwise section below it.
    camera = Camera(pos=(0.95 * LENGTH, 1.5 * LENGTH, 1.5 * LENGTH), target=(0.0, 0.48 * LENGTH, 0.0))
    scene = Scene(name="Coral Vent", res=res, camera=camera, build_volume=build_volume, theme=theme,
                  show_controls=show_controls, objects=objs, rt_enabled=False, headless=headless)
    if not sections:
        scene.slices[0].data = ti.Vector([0.0, 0.0, 1.0, section_z(sec)])   # keep z <= the channel row
        scene.slices[0].state = 1
        scene.slices[0].visuals = 0
    if section_height is not None:
        scene.slices[1].data = ti.Vector([0.0, 1.0, 0.0, float(section_height)])   # keep y <= h
        scene.slices[1].state = 1
        scene.slices[1].visuals = 0
    return scene


if __name__ == "__main__":
    build_vent_scene(show_controls=True, sections="--sections" in sys.argv).start()
