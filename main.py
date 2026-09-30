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
                            right-hand plenum and leaves through a tangential
                            port under the left-hand plenum. It uses the
                            `field > +t` labyrinth and runs against the hot
                            stream: counterflow. The tangential entry swirls
                            the cold stream around the plenum, so it spreads
                            around the circumference.
    * Wall (copper glass) — the `|field| <= t` membrane between them: the
                            printed heat-transfer surface.
    * Housing (green)     — a watertight waisted-barrel shell with swollen
                            end plenums, hot-port collars and cold-port
                            bosses. By default it's cut in half lengthways so
                            the core shows through. The cut is a closed solid
                            face, not an open rim.

One scalar field drives all three core parts. Because the hot, cold and
wall domains are thresholds of the same field, they always tile the core
exactly, whatever the field does, so the two fluids can never mix:

    field = mix(gyroid(cell_size), gyroid(2 * cell_size), grade) + ownership

* grade — 0 in the bulk of the core, easing to 1 around each cold port.
  There the lattice doubles its cell size, a sparser, lower-resistance zone
  that spreads the incoming cold stream across the core's cross-section
  before it reaches the fine heat-transfer cells.
* ownership — a smooth bias that pushes the field fully positive (cold)
  around each cold port mouth and fully negative (hot) around each hot port
  mouth. Each port therefore opens into its own fluid only. The other
  labyrinth is capped off by the wall there, so each port works as a manifold.

The core, wall and housing are small `direct_sdf` primitives defined here.
They are evaluated analytically (no baked grid) and don't need the scene's
one-boolean-op-per-object CSG slot at all.

Run:
    python main.py
"""

import math
from dataclasses import dataclass

import taichi as ti

# NOT called at import time: this module is also imported by
# Renders/generate_renders.py, which must make its own `ti.init()` call
# before any Taichi-touching import. Callers that only import the builder
# functions must call `ti.init(...)` themselves first.
from fluidform.GeometryObject import GeometryObject, Material
from fluidform.SceneRenderer import BuildVolume, Camera, Scene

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


@dataclass(frozen=True)
class _Spec:
    """Every derived dimension, in local coordinates (flow axis = local X,
    origin at the core centre). World position = local + (0, y0, 0)."""

    half_len: float     # core half-length (plenum dome tip to tip)
    plenum_r: float     # core inner radius at the plenums
    waist_r: float      # core inner radius at the centre waist
    hot_r: float        # hot port bore radius
    cold_r: float       # cold port bore radius
    wall: float         # housing wall thickness
    xp: float           # |x| of the plenums / cold ports
    collar_end: float   # |x| where the housing's hot-port collars end
    hot_pipe_end: float  # |x| where the hot fluid pipes end
    cold_z: float       # z offset of the tangential cold ports
    cold_mouth_y: float  # |y| where a cold port's axis meets the core wall
    boss_top: float     # |y| where the housing's cold-port bosses end
    cold_pipe_end: float  # |y| where the cold fluid pipes end
    period: float       # fine gyroid period (bulk of the core)
    level: float        # wall half-thickness, in gyroid level-set units
    edge_round: float   # fluid channel edge rounding at the core surface (mm)
    cutaway: bool

    @property
    def y0(self) -> float:
        # Stand the part on the bottom cold pipe's end, on the print bed.
        return self.cold_pipe_end


def _spec(length, diameter, waist_ratio, hot_port_ratio, cold_port_ratio,
          cell_size, wall_level, housing_wall, edge_round, cutaway) -> _Spec:
    half_len = length / 2.0
    plenum_r = diameter / 2.0
    hot_r = plenum_r * hot_port_ratio
    cold_r = plenum_r * cold_port_ratio
    # Tangential: the port's outer bore wall lines up with the plenum's
    # inner wall, so the incoming jet runs along the circumference.
    cold_z = plenum_r - cold_r
    # Port fittings: a thick-walled boss out of the housing ending in a hex
    # nut, like a compression / union fitting, sized off each port's bore.
    boss_top = plenum_r + housing_wall + cold_r * 2.8
    collar_end = half_len + hot_r * 1.9
    return _Spec(
        half_len=half_len,
        plenum_r=plenum_r,
        waist_r=plenum_r * waist_ratio,
        hot_r=hot_r,
        cold_r=cold_r,
        wall=housing_wall,
        xp=half_len * _PLENUM_U,
        collar_end=collar_end,
        hot_pipe_end=collar_end + hot_r * 1.8,
        cold_z=cold_z,
        cold_mouth_y=math.sqrt(max(plenum_r ** 2 - cold_z ** 2, 0.0)),
        boss_top=boss_top,
        cold_pipe_end=boss_top + cold_r * 1.5,
        period=cell_size,
        level=wall_level,
        edge_round=edge_round,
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
    """Polynomial smooth max: max(a, b) with its crease rounded over ~k."""
    h = ti.max(k - ti.abs(a - b), 0.0) / k
    return ti.max(a, b) + h * h * k * 0.25


@ti.func
def _hex_prism(u: ti.f32, v: ti.f32, axial: ti.f32, apothem: ti.f32, half_len: ti.f32) -> ti.f32:
    """SDF of a hexagonal prism (a nut) from its cross-section coordinates
    (u, v), its axial offset from the prism's middle, its apothem (half the
    width across flats) and half its length."""
    k = ti.Vector([-0.8660254, 0.5, 0.57735])
    c = ti.abs(ti.Vector([u, v]))
    c -= 2.0 * ti.min(k.x * c.x + k.y * c.y, 0.0) * ti.Vector([k.x, k.y])
    edge = ti.math.clamp(c.x, -k.z * apothem, k.z * apothem)
    d_r = (c - ti.Vector([edge, apothem])).norm() * ti.math.sign(c.y - apothem)
    return _capped_cylinder(d_r, ti.abs(axial) - half_len)


@ti.func
def _capped_cylinder(d_radial: ti.f32, d_axial: ti.f32) -> ti.f32:
    """Exact SDF of a finite cylinder from its two slab distances."""
    return (ti.min(ti.max(d_radial, d_axial), 0.0)
            + ti.Vector([ti.max(d_radial, 0.0), ti.max(d_axial, 0.0)]).norm())


@ti.data_oriented
class HeatExchangerPart(GeometryObject):
    """One part of the gyroid heat exchanger: hot fluid, cold fluid, wall or
    housing, selected by `part`.

    `direct_sdf = True` opts into the renderer's direct `.SDF(p)` dispatch
    (see `SceneRenderer._is_grid_backed`). Every dimension is a plain Python
    float, so it's folded into the kernel as a compile-time constant.
    """

    direct_sdf = True

    def __init__(self, part: int, spec: _Spec, **kwargs):
        super().__init__(**kwargs)
        s = spec
        self.part = part
        self.center = ti.Vector([0.0, s.y0, 0.0])

        # Geometry constants, copied flat for the @ti.func bodies.
        self.half_len, self.plenum_r, self.waist_r = s.half_len, s.plenum_r, s.waist_r
        self.hot_r, self.cold_r, self.wall = s.hot_r, s.cold_r, s.wall
        self.xp, self.collar_end, self.hot_pipe_end = s.xp, s.collar_end, s.hot_pipe_end
        self.cold_z, self.cold_mouth_y = s.cold_z, s.cold_mouth_y
        self.boss_top, self.cold_pipe_end = s.boss_top, s.cold_pipe_end
        self.level, self.cutaway = s.level, 1 if s.cutaway else 0
        # Fittings: boss wall and hex-nut size per port.
        self.fit_wall = 1.6 * s.wall
        self.hot_nut_apothem = s.hot_r + self.fit_wall + 1.2 * s.wall
        self.hot_nut_half = 0.45 * s.hot_r
        self.cold_nut_apothem = s.cold_r + self.fit_wall + 1.2 * s.wall
        self.cold_nut_half = 0.55 * s.cold_r
        self.edge_round = max(s.edge_round, 1e-3)

        # Core envelope: sin² ramp from the waist out to the plenums, then
        # an elliptical dome from the plenum down onto the hot port.
        self.dome_a = s.half_len - s.xp
        self.dome_b = s.plenum_r - s.hot_r
        slope = (s.plenum_r - s.waist_r) * math.pi / (2.0 * s.xp)
        self.mid_lipschitz = 1.0 / math.sqrt(1.0 + slope * slope)

        # Graded gyroid: fine cells in the bulk, twice the size around the
        # cold ports, blended over [grade_in, grade_out] from the mouth.
        self.freq = 2.0 * math.pi / s.period
        self.grade_in, self.grade_out = 0.45 * s.plenum_r, 1.35 * s.plenum_r

        # Ownership bias. BIAS > max|gyroid| (1.5) + level, so inside the
        # inner radius the field is pinned fully to one fluid.
        self.bias = 1.6 + s.level
        self.cold_own_in, self.cold_own_out = 1.1 * s.cold_r, 2.4 * s.cold_r
        self.hot_own_in, self.hot_own_out = 0.9 * s.hot_r, 2.0 * s.hot_r

        # Field → distance scale: a conservative Lipschitz bound. Gyroid
        # gradient ≤ ~2·freq; each smoothstep term adds its peak slope
        # (1.5 / width) times its amplitude.
        lip = (2.0 * self.freq
               + 1.5 * 3.0 / (self.grade_out - self.grade_in)
               + 1.5 * self.bias / (self.cold_own_out - self.cold_own_in)
               + 1.5 * self.bias / (self.hot_own_out - self.hot_own_in))
        self.inv_lipschitz = 1.0 / lip

        # Local-frame AABB for the BVH (re-offset by `center` there).
        rx = s.hot_pipe_end if part != _HOUSING else s.collar_end
        ry = s.cold_pipe_end if part != _HOUSING else s.boss_top
        # The cold-port nut is the part's furthest reach in Z (its corners
        # sit at apothem / cos 30° from the port axis).
        rz = max(s.plenum_r + s.wall, s.hot_r + 4.0 * s.wall,
                 s.cold_z + (self.cold_nut_apothem / 0.8660254) + 0.5)
        if part == _HOUSING:
            rx += 0.5
            ry += 0.5
        if part in (_HOT, _WALL):
            ry = s.plenum_r + s.wall
        self.bounds_min = (-rx, -ry, -rz)
        self.bounds_max = (rx, ry, rz)

    # --- building blocks -------------------------------------------------

    @ti.func
    def _envelope(self, q: ti.math.vec3) -> ti.f32:
        """Signed distance (conservative) to the core's inner surface."""
        ax = ti.abs(q.x)
        rho = ti.Vector([q.y, q.z]).norm()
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
    def _fold_cold(self, q: ti.math.vec3) -> ti.math.vec3:
        """Map the bottom-left cold outlet onto the top-right cold inlet.

        The two cold ports are point-symmetric about the core's axis in
        (x, y), with the same tangential z offset, so one port's formulas
        serve both.
        """
        f = q
        if q.y < 0.0:
            f = ti.Vector([-q.x, -q.y, q.z])
        return f

    @ti.func
    def _cold_port(self, q: ti.math.vec3, radius: ti.f32, y_lo: ti.f32, y_hi: ti.f32) -> ti.f32:
        f = self._fold_cold(q)
        d_r = ti.Vector([f.x - self.xp, f.z - self.cold_z]).norm() - radius
        d_y = ti.abs(f.y - 0.5 * (y_lo + y_hi)) - 0.5 * (y_hi - y_lo)
        return _capped_cylinder(d_r, d_y)

    @ti.func
    def _hot_port(self, q: ti.math.vec3, radius: ti.f32, x_lo: ti.f32, x_hi: ti.f32) -> ti.f32:
        d_r = ti.Vector([q.y, q.z]).norm() - radius
        d_x = ti.abs(ti.abs(q.x) - 0.5 * (x_lo + x_hi)) - 0.5 * (x_hi - x_lo)
        return _capped_cylinder(d_r, d_x)

    @ti.func
    def _hot_nut(self, q: ti.math.vec3) -> ti.f32:
        mid = self.collar_end - self.hot_nut_half
        return _hex_prism(q.y, q.z, ti.abs(q.x) - mid, self.hot_nut_apothem, self.hot_nut_half)

    @ti.func
    def _cold_nut(self, q: ti.math.vec3) -> ti.f32:
        f = self._fold_cold(q)
        mid = self.boss_top - self.cold_nut_half
        return _hex_prism(f.x - self.xp, f.z - self.cold_z, f.y - mid,
                          self.cold_nut_apothem, self.cold_nut_half)

    @ti.func
    def _gyroid(self, q: ti.math.vec3, freq: ti.f32) -> ti.f32:
        s = q * freq
        return (ti.sin(s.x) * ti.cos(s.y) + ti.sin(s.y) * ti.cos(s.z)
                + ti.sin(s.z) * ti.cos(s.x))

    @ti.func
    def _field(self, q: ti.math.vec3) -> ti.f32:
        """The partition field: < -level hot, > +level cold, else wall."""
        # Distance to the nearer cold mouth, measured to both explicitly.
        # (Not via _fold_cold: that flips x as well as y, so it's
        # discontinuous across y = 0, which is harmless for the port
        # cylinders far from that plane but would tear the field there.)
        d_cold = ti.min(
            (q - ti.Vector([self.xp, self.cold_mouth_y, self.cold_z])).norm(),
            (q - ti.Vector([-self.xp, -self.cold_mouth_y, self.cold_z])).norm())
        d_hot = (ti.Vector([ti.abs(q.x), q.y, q.z])
                 - ti.Vector([self.half_len, 0.0, 0.0])).norm()

        grade = 1.0 - _smoothstep(self.grade_in, self.grade_out, d_cold)
        val = ti.math.mix(self._gyroid(q, self.freq), self._gyroid(q, 0.5 * self.freq), grade)
        val += self.bias * (1.0 - _smoothstep(self.cold_own_in, self.cold_own_out, d_cold))
        val -= self.bias * (1.0 - _smoothstep(self.hot_own_in, self.hot_own_out, d_hot))
        return val

    # --- the part itself -------------------------------------------------

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p - self.center
        env = self._envelope(q)
        d = 0.0
        if ti.static(self.part == _HOUSING):
            cavity = ti.min(env, ti.min(
                self._hot_port(q, self.hot_r, 0.0, self.collar_end + 1.0),
                self._cold_port(q, self.cold_r, self.cold_mouth_y - self.cold_r,
                                self.boss_top + 1.0)))
            fittings = ti.min(
                ti.min(self._hot_port(q, self.hot_r + self.fit_wall, 0.0, self.collar_end),
                       self._hot_nut(q)),
                ti.min(self._cold_port(q, self.cold_r + self.fit_wall,
                                       self.cold_mouth_y - self.cold_r - self.fit_wall,
                                       self.boss_top),
                       self._cold_nut(q)))
            solid = ti.min(env - self.wall, fittings)
            d = ti.max(solid, -cavity)
            if ti.static(self.cutaway):
                # Keep the -Z half (away from the camera). The tangential
                # cold ports sit wholly in the +Z half, so their fittings
                # are instead sectioned through their own axis: inside a
                # column around each one, keep z < cold_z.
                column = self._cold_port(
                    q, self.cold_nut_apothem / 0.8660254 + 1.0,
                    self.cold_mouth_y - self.cold_r - self.fit_wall - 1.0, self.boss_top + 1.0)
                keep = ti.min(q.z, ti.max(q.z - self.cold_z, column))
                d = ti.max(d, keep)
        else:
            v = self._field(q)
            # Fluids stop a hair short of the housing so their surfaces
            # don't z-fight with its inner wall, and their channel edges are
            # rounded inward there (cosmetic: the glass wall stays flush
            # with the housing, so the seal is unchanged). This gives the
            # core its sculpted look instead of a flat cut.
            env_f = env + 0.02
            if ti.static(self.part == _HOT):
                d = _smooth_max((v + self.level) * self.inv_lipschitz, env_f, self.edge_round)
                d = ti.min(d, self._hot_port(q, self.hot_r * 0.98,
                                             self.half_len - self.hot_r, self.hot_pipe_end))
            elif ti.static(self.part == _COLD):
                d = _smooth_max((self.level - v) * self.inv_lipschitz, env_f, self.edge_round)
                d = ti.min(d, self._cold_port(q, self.cold_r * 0.98,
                                              self.cold_mouth_y - self.cold_r, self.cold_pipe_end))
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
    show_wall: bool = True,
    cutaway: bool = True,
):
    """Build the graded gyroid core, its wall, the housing and the ports.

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
    show_wall       : include the gyroid wall, rendered as copper-coated glass.
    cutaway         : cut the housing in half lengthways (the -Z half stays)
                      so the core is visible.

    The flow axis is world X. The part stands on the end of its bottom
    cold pipe, on the print bed at Y = 0.
    """
    spec = _spec(length, diameter, waist_ratio, hot_port_ratio, cold_port_ratio,
                 cell_size, wall_level, housing_wall, edge_round, cutaway)

    hot = HeatExchangerPart(_HOT, spec, name="Hot fluid", info={"role": "Hot circuit"})
    hot.material = _glass(**HOT_GLASS)
    cold = HeatExchangerPart(_COLD, spec, name="Cold fluid", info={"role": "Cold circuit"})
    cold.material = _glass(**COLD_GLASS)
    housing = HeatExchangerPart(_HOUSING, spec, name="Housing", info={"role": "Housing"})
    housing.material = Material(color=ti.Vector(list(COPPER["color"])), alpha=1.0,
                                metallic=1.0, roughness=COPPER["roughness"], ior=1.45)
    objects = [hot, cold, housing]

    if show_wall:
        wall = HeatExchangerPart(_WALL, spec, name="Gyroid wall",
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
    y0 = float(part.center[1])
    span = part.hot_pipe_end

    build_volume = BuildVolume(
        center=[0.0, y0, 0.0],
        size=[span * 2.2, y0 * 2.0 + 4.0, (part.plenum_r + part.wall) * 3.0],
        shape="box",
    )
    # Three-quarter view from the cut-away side, slightly above, looking
    # into the core.
    camera = Camera(
        pos=(span * 0.42, y0 + span * 0.62, span * 1.9),
        target=(0.0, y0 * 1.0, 0.0),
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
    ti.init(arch=ti.gpu, offline_cache=True)
    renderer = build_heat_exchanger_scene(show_controls=True)
    renderer.start()
