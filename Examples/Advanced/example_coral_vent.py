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
bottom and a bolted rectangular frame at the top.

Channels are matched to grid sites by the assignment that minimises the
total squared move (optimal transport), for which straight paths cannot
cross: no two channels collide on the way. The startup report shows it:
pieces per fluid, wall thickness and lean at each station.

Printing: axis-up, no support. The budding splits are 2-way with pointed
crotches (self-supporting); the move is lateral and slow, and the core is
long enough that every wall leans at most ~36° from the axis. It can't
re-merge (that would be an upside-down split), so the hot side is one inlet
and 64 outlets: a distributor, or a heat exchanger whose hot circuit is
collected beyond the top face.

Run:
    python Examples/Advanced/example_coral_vent.py              # the vent
    python Examples/Advanced/example_coral_vent.py --sections   # + filmstrip

Slice 0 cuts the vent lengthwise, through the row of channels nearest the
axis (an 8 x 8 grid has no row on z = 0); drag slice 1 (Slicing tab) up and
down the axis to watch the section turn from round to rectangular.

Startup: about 9 s on a cold kernel cache, about 2.5 s once cached; about
32 ms a frame at 1280x720 in Direct mode.
"""

import math
import sys
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parent))
import example_coral_cores as cc  # noqa: E402

from fluidform.EvolvingSection import (DiscSplittingSection, EvolvingSection, SectionStrip,  # noqa: E402
                                       SplittingSection, TransitionSection)
from fluidform.GeometryObject import GeometryObject  # noqa: E402
from fluidform.SceneRenderer import BuildVolume, Camera, Scene  # noqa: E402

LENGTH = 260.0
WALL = 0.7
SKIN = 1.6
FLANGE_W = 7.0          # flange width beyond the skin
FLANGE_T = 4.0          # flange thickness
BOLT_R = 1.7            # M3 clearance holes


def vent_section(radius=28.0, rect_width=50.0, levels=6, morph=(0.45, 0.88)) -> TransitionSection:
    """Budding in a disc of `radius`, then the channels move to the sites of
    a rectangular grid `rect_width` mm across."""
    disc = DiscSplittingSection(levels=levels, radius=radius, start_diameter=8.0, s_start=0.04, s_end=0.40)
    rect = SplittingSection(levels=levels, start_diameter=8.0, width=rect_width)
    return TransitionSection(disc, rect, morph_start=morph[0], morph_end=morph[1])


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
    parts, band = cc.core_parts(sec, length, wall, skin, False, 0.0)
    for o in parts:
        o.info["core"] = "Coral vent"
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
        cc.print_report("Coral vent: round core to rectangular core", cc.section_report(sec, band, length), length)
        gap = min(sec.min_gap_py(s) for s in np.linspace(sec.morph_start, 1.0, 101))
        print(f"  {sec.leaf_count} channels move up to {sec.max_move:.1f} mm each, never closer than "
              f"{gap:.2f} mm wall to wall on the way; "
              f"round end {2 * (sec.R_disc + skin):.0f} mm across, rectangular end "
              f"{2 * (sec.hx + sec._inflation(1.0) + skin):.0f} x {2 * (sec.hz + sec._inflation(1.0) + skin):.0f} mm")
    return objs, sec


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
