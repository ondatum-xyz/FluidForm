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

The parts are `CustomSDF`s, with no Taichi form: each of the three
fluids/solids is the library's section solid above the manifold zone,
joined to the manifold's own formula (WGSL and NumPy) below it; the
flanges are formulas of their own.
"""

import math
import sys
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Basic"))   # example_coral_cores
import example_coral_cores as cc  # noqa: E402

from fluidform.evolving_section import (DiscSplittingSection, EvolvingSection, SectionStrip,  # noqa: E402
                                       SplittingSection, TransitionSection)
from fluidform.custom_sdf import CustomSDF  # noqa: E402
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
SEAM = 1.0              # the two overlap this far each side of ZONE_TOP, where both are the plain trunk


def vent_section(radius=28.0, rect_width=50.0, levels=6, bud=BUD, morph=MORPH) -> TransitionSection:
    """Budding in a disc of `radius`, then the channels move to the sites of
    a rectangular grid `rect_width` mm across."""
    disc = DiscSplittingSection(levels=levels, radius=radius, start_diameter=8.0, s_start=bud[0], s_end=bud[1])
    rect = SplittingSection(levels=levels, start_diameter=8.0, width=rect_width)
    return TransitionSection(disc, rect, morph_start=morph[0], morph_end=morph[1])


def _f(v):
    """A WGSL f32 literal."""
    return f"({float(v)!r})"


def _backend():
    """'wgsl' when a GPU adapter is there, else 'numpy'."""
    try:
        from fluidform.ir import wgsl_run
        return "wgsl" if wgsl_run.available() else "numpy"
    except Exception:
        return "numpy"


# The manifold zone's formula, in WGSL; the NumPy twin is VentPart._lower_numpy.
_MANIFOLD_WGSL = """
// Section of the pipe: vertical sides, then flanks at SIDE_DEG up to a point (a hexagon).
fn PFX_hex(u: f32, v: f32, r: f32) -> f32 {
    let au = abs(u);
    return max(au - r, au * PFX_SIN + abs(v) * PFX_COS - r);
}
// The manifold grown by `grow` (0 hot, the wall's outer face), its trunk's cone foot at `apex`.
fn PFX_manifold(q: vec3<f32>, grow: f32, apex: f32) -> f32 {
    let rho = length(q.xz);
    let cone = (apex + rho * PFX_TAN - q.y) * PFX_COS;
    let d = max(rho - PFX_TRUNK_R - grow, cone);
    var r = PFX_PIPE_R + grow;
    if (grow > 0.0) {
        r = min(PFX_COLLAR_R, r + 0.5 * max(q.x - PFX_X_RAMP, 0.0));
    }
    let run = max(PFX_hex(q.z, q.y - PFX_Y_M, r), max(PFX_BEND_R - q.x, q.x - PFX_X_END));
    let cx = q.x - PFX_BEND_R;
    let cy = q.y - PFX_Y_C;
    let arc = max(PFX_hex(q.z, PFX_BEND_R - sqrt(cx * cx + cy * cy), r), max(cx, cy));
    let stub = max(PFX_hex(q.z, q.x, r), max(-cy, cy - 2.5));
    return min(d, 0.85 * min(run, min(arc, stub)));
}
// The web under the pipe, from the bed (past the skin: the flange's top) up to its axis line.
fn PFX_web(q: vec3<f32>) -> f32 {
    let cx = q.x - PFX_BEND_R;
    var top = PFX_Y_M;
    if (q.x < PFX_BEND_R) {
        top = PFX_Y_C - sqrt(max(PFX_BEND_R * PFX_BEND_R - cx * cx, 0.0));
    }
    var lo = -1.0;
    if (q.x > PFX_SKIN_R - 0.5) {
        lo = PFX_FLANGE_T;
    }
    return max(max(abs(q.z) - 0.5 * PFX_RIB_W, q.y - top), max(lo - q.y, max(-q.x, q.x - PFX_X_END)));
}
"""


class VentPart(CustomSDF):
    """One of the vent's three fluids/solids (kind 0 hot, 1 wall + skin,
    2 cold) with the hot inlet manifold built in.

    Above `ZONE_TOP` it is the plain `EvolvingSection` part. Below, where
    the section is one straight channel of radius `trunk_r` and the
    envelope a circle, the geometry is analytic: a pipe comes in from the
    +x side at `PORT_Y`, turns up along an arc of radius `BEND_R` and ends
    in the trunk, whose foot is a cone. The pipe's section is a hexagon,
    pointed above and below (`SIDE_DEG`), so no face looks down at less
    than that; the cone does the same where the round trunk takes over
    from it. The wall is the hot shape grown by `wall`, with a web under
    the pipe down to the bed; the cold fluid is whatever else is inside the
    skin, so the bottom face is cold-only and the pipe crosses the cold
    annulus sealed in its wall. Hot, wall and cold partition space exactly
    as the section's parts do.

    The boss stands out only `COLLAR_LEN` past the skin and clear above the
    round flange, which it never touches.

    In the IR it is the section solid cut off below `ZONE_TOP`, unioned
    with the manifold zone's formula (a `Custom` node) cut off above it.
    The two overlap by `SEAM` each side, where both are the same straight
    trunk, so no seam shows at the cut.
    """

    def __init__(self, base: EvolvingSection, kind: int, wall: float, skin: float, trunk_r: float, r_env: float,
                 **kwargs):
        super().__init__(center=tuple(float(c) for c in base.center), **kwargs)
        self.base = base
        self.kind = kind
        self.wall = wall
        self.skin = skin
        self.trunk_r = trunk_r
        self.r_env = r_env                                      # the round envelope below ZONE_TOP
        self.y_m = PORT_Y                                       # pipe axis height
        self.y_c = PORT_Y + BEND_R                              # where the bend ends and the pipe runs up
        # The trunk's cone foot: the outer cone is as wide as the grown pipe where the bend ends.
        self.y_co = self.y_c - (PIPE_R + wall) * _TAN_A
        self.skin_r = r_env + self.skin
        self.x_end = self.skin_r + COLLAR_LEN
        self.x_ramp = self.skin_r - 0.5                         # where the boss starts to flare (at ~27°)
        self.bounds_min = base.bounds_min
        self.bounds_max = (max(base.bounds_max[0], self.x_end + 1.0), base.bounds_max[1], base.bounds_max[2])

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    # ── NumPy ──────────────────────────────────────────────────────────────

    @staticmethod
    def _hex(u, v, r):
        au = np.abs(u)
        return np.maximum(au - r, au * _SIN_A + np.abs(v) * _COS_A - r)

    def _manifold(self, x, y, z, grow):
        rho = np.hypot(x, z)
        apex = self.y_co + (self.wall / _COS_A if grow == 0.0 else 0.0)
        cone = (apex + rho * _TAN_A - y) * _COS_A
        d = np.maximum(rho - self.trunk_r - grow, cone)
        r = PIPE_R + grow
        if grow > 0.0:
            r = np.minimum(COLLAR_R, r + 0.5 * np.maximum(x - self.x_ramp, 0.0))
        run = np.maximum(self._hex(z, y - self.y_m, r), np.maximum(BEND_R - x, x - self.x_end))
        cx, cy = x - BEND_R, y - self.y_c
        arc = np.maximum(self._hex(z, BEND_R - np.sqrt(cx * cx + cy * cy), r), np.maximum(cx, cy))
        stub = np.maximum(self._hex(z, x, r), np.maximum(-cy, cy - 2.5))
        return np.minimum(d, 0.85 * np.minimum(run, np.minimum(arc, stub)))

    def _web(self, x, y, z):
        cx = x - BEND_R
        top = np.where(x < BEND_R, self.y_c - np.sqrt(np.maximum(BEND_R * BEND_R - cx * cx, 0.0)), self.y_m)
        lo = np.where(x > self.skin_r - 0.5, FLANGE_T, -1.0)
        return np.maximum(np.maximum(np.abs(z) - 0.5 * RIB_W, y - top),
                          np.maximum(lo - y, np.maximum(-x, x - self.x_end)))

    def _lower_numpy(self, p, k=()):
        """The manifold zone (y < ZONE_TOP), in the local frame."""
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        env = np.hypot(x, z) - self.r_env
        hot = self._manifold(x, y, z, 0.0)
        if self.kind == 0:
            d = hot
        else:
            out = np.minimum(self._manifold(x, y, z, self.wall), self._web(x, y, z))
            if self.kind == 1:
                d = np.maximum(np.minimum(out, np.maximum(env - self.skin, -env)), -hot)
            else:
                d = np.maximum(env, -out)
        return np.maximum(np.maximum(d, -y), y - (ZONE_TOP + SEAM))

    # ── WGSL ───────────────────────────────────────────────────────────────

    def _lower_wgsl(self):
        consts = dict(SIN=_SIN_A, COS=_COS_A, TAN=_TAN_A, TRUNK_R=self.trunk_r, PIPE_R=PIPE_R, COLLAR_R=COLLAR_R,
                      X_RAMP=self.x_ramp, Y_M=self.y_m, Y_C=self.y_c, BEND_R=BEND_R, X_END=self.x_end,
                      SKIN_R=self.skin_r, FLANGE_T=FLANGE_T, RIB_W=RIB_W)
        helpers = "".join(f"const PFX_{k}: f32 = {float(v)!r};\n" for k, v in consts.items()) + _MANIFOLD_WGSL
        F = _f
        if self.kind == 0:
            d = "hot"
        else:
            out = f"min(PFX_manifold(p, {F(self.wall)}, {F(self.y_co)}), PFX_web(p))"
            d = (f"max(min({out}, max(env - {F(self.skin)}, -env)), -hot)" if self.kind == 1
                 else f"max(env, -({out}))")
        body = f"""
    let env = length(p.xz) - {F(self.r_env)};
    let hot = PFX_manifold(p, 0.0, {F(self.y_co + self.wall / _COS_A)});
    let d = {d};
    return max(max(d, -p.y), p.y - {F(ZONE_TOP + SEAM)});"""
        return body, helpers

    # ── The IR ─────────────────────────────────────────────────────────────

    def custom_ir(self):
        from fluidform.ir import nodes as n
        from fluidform.ir.sections import spec_for
        lo, hi = self.bounds_min, self.bounds_max
        upper = n.Intersect(n.SectionSolid(spec_for(self.base)),
                            n.Custom(f"return {_f(ZONE_TOP - SEAM)} - p.y;", lambda p, k: (ZONE_TOP - SEAM) - p[:, 1],
                                     exact=True, lipschitz=1.0))
        body, helpers = self._lower_wgsl()
        lower = n.Custom(body, self._lower_numpy, (), helpers,
                         ((lo[0], -0.5, lo[2]), (hi[0], ZONE_TOP + SEAM + 0.5, hi[2])))
        return n.Union(upper, lower)


class VentFlange(CustomSDF):
    """A bolted flange round one end of the vent: the band of the end
    section's envelope beyond the skin, `FLANGE_W` wide and `FLANGE_T` thick,
    with a ring of bolt holes. `top=False` is the round end, `top=True` the
    rectangular one."""

    EXACT = False

    def __init__(self, section: TransitionSection, length: float, top: bool, holes, **kwargs):
        super().__init__(**kwargs)
        self.section = section
        self.top = bool(top)
        self.y_mid = length - 0.5 * FLANGE_T if top else 0.5 * FLANGE_T
        self.holes = [(float(x), float(z)) for x, z in holes]
        # The end section's envelope: a circle of R_disc at the round end; at the top, where the move is over,
        # the rounded rectangle inflated by the last entry of its table.
        self.delta = float(section._delta_np[-1])
        R = section.max_radius + SKIN + FLANGE_W + 1.0
        self.bounds_min = (-R, self.y_mid - 0.5 * FLANGE_T - 0.5, -R)
        self.bounds_max = (R, self.y_mid + 0.5 * FLANGE_T + 0.5, R)
        F = _f
        s = section
        if self.top:
            env = (f"let qe = abs(p.xz) - vec2<f32>({F(s.hx - s.corner)}, {F(s.hz - s.corner)});\n"
                   f"    let env = length(max(qe, vec2<f32>(0.0))) + min(max(qe.x, qe.y), 0.0) - "
                   f"{F(s.corner)} - {F(self.delta)};")
        else:
            env = f"let env = length(p.xz) - {F(s.R_disc)};"
        holes = "".join(f"\n    d = max(d, {F(BOLT_R)} - length(p.xz - vec2<f32>({F(hx)}, {F(hz)})));"
                        for hx, hz in self.holes)
        self.WGSL = f"""
    {env}
    let ring = max(env - {F(SKIN + FLANGE_W)}, {F(SKIN - 0.5)} - env);
    var d = max(ring, abs(p.y - {F(self.y_mid)}) - {F(0.5 * FLANGE_T)});{holes}
    return d;"""

    def sdf_bounds(self):
        return self.bounds_min, self.bounds_max

    def sdf_numpy(self, p, k):
        s = self.section
        x, y, z = p[:, 0], p[:, 1], p[:, 2]
        if self.top:
            qx, qz = np.abs(x) - (s.hx - s.corner), np.abs(z) - (s.hz - s.corner)
            env = np.hypot(np.maximum(qx, 0.0), np.maximum(qz, 0.0)) + np.minimum(np.maximum(qx, qz), 0.0) \
                - s.corner - self.delta
        else:
            env = np.hypot(x, z) - s.R_disc
        ring = np.maximum(env - (SKIN + FLANGE_W), SKIN - 0.5 - env)       # overlaps the skin by half a mm
        d = np.maximum(ring, np.abs(y - self.y_mid) - 0.5 * FLANGE_T)
        for hx, hz in self.holes:
            d = np.maximum(d, BOLT_R - np.hypot(x - hx, z - hz))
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


def manifold_blockage(cold: GeometryObject, radius: float, h: float = 0.4, steps: int = 40):
    """The share of the round inlet's area (a disc of `radius`) that is not
    cold fluid, at its worst height below `ZONE_TOP`: the hot pipe, its wall
    and the web under it. Returns (share, height)."""
    n = int(2.0 * radius / h)
    xs = (np.arange(n) + 0.5) * h - radius
    X, Z = np.meshgrid(xs, xs, indexing="ij")
    disc = X * X + Z * Z < radius * radius
    total = math.pi * radius * radius / (h * h)
    ys = np.linspace(0.3, ZONE_TOP, steps)
    m = int(disc.sum())
    P = np.column_stack([np.tile(X[disc], steps), np.repeat(ys, m), np.tile(Z[disc], steps)])
    free = (np.asarray(cold.evaluate(P, backend=_backend())) < 0.0).reshape(steps, m).sum(axis=1)
    share = 1.0 - free / total
    i = int(np.argmax(share))
    return float(share[i]), float(ys[i])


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
