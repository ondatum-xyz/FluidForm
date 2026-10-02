"""
Advanced: Conformal-Cooled Mould Core Insert
============================================
An injection-mould core insert of the kind that is printed in tool steel
rather than machined, because its insides can't be drilled:

    * Core (tool steel)    -- a mounting block whose top is the parting plane,
                              with a drafted, rounded core rising out of it:
                              the inside shape of a moulded tray.
    * Conformal channel    -- one continuous cooling channel that spirals up
                              the core's walls and in across its top, held at
                              a constant depth under the moulding surface the
                              whole way. A drilled channel can only run in
                              straight lines; this one keeps the same distance
                              to every bit of plastic, so the part cools evenly.
    * Coolant (blue glass) -- the water inside the channel, risers and
                              galleries, so the circuit reads in the cutaway.
    * Graded lattice       -- the core's interior below the cooling skin is a
                              gyroid lattice, dense just under the skin (it
                              carries injection pressure and heat) and sparse
                              towards the middle (less steel to print).
    * Fittings & dowels    -- brass hose fittings in the side ports and two
      (brass)                 locating dowels in the parting plane.
    * Moulding (plastic)   -- the moulded tray itself, shown ejected above the
                              core, with the flange that the ejector pins push.

Derived geometry
----------------
Nothing in the cooling circuit is hand-placed. The core's cross-section is a
drafted wall, a top fillet and a flat top. Every point is given two
coordinates relative to that profile: its signed depth below the surface `n`
and the arc length `s` along the parallel curve `channel_depth` below it.
The channel is then the tube where `n = -channel_depth` and
`s = s0 + pitch * (turn + angle / 2 pi)`, which gives a spiral that keeps
its depth round the fillet and onto the top. The number of turns comes from
how far in across the top the spiral can go before its loops get too tight.
The inlet and outlet risers sit where the spiral starts and ends, so they
are derived too. The lattice zone is the same depth field pushed deeper,
and the moulding is the same surface thickened outwards.

All parts are `direct_sdf` primitives defined here (like main.py's heat
exchanger): five scene objects, no baked grids, and no use of the
one-CSG-op-per-object slot. A quarter is cut away (+X, +Z) to show the
channel section, the lattice, a riser and a gallery.

Key parameters (build_insert / build_scene keyword arguments, mm)
-----------------------------------------------------------------
    core_half_x, core_half_z, core_corner_r : core plan size and corner radius
    core_height, draft_deg, top_fillet      : core height, wall draft, top fillet
    channel_depth, channel_r, pitch         : channel centre depth, radius, turn pitch
    lattice_period, lattice_dense, lattice_sparse : gyroid cell and density grade
    part_wall, eject_lift                   : moulding wall thickness, display lift
    cutaway                                 : remove the +X/+Z quarter

Run:
    python Examples/Advanced/example_conformal_cooling.py

Startup: the first run compiles the five SDFs into the raster kernel in
about 10 s (longer if other Taichi programs are compiling at the same
time); later runs load from Taichi's offline cache in about 2 s. Ray Trace
mode compiles its own kernel the first time you switch to it.
"""

import math
from dataclasses import dataclass

import taichi as ti

from fluidform.GeometryObject import GeometryObject, Material
from fluidform.SceneRenderer import BuildVolume, Camera, Scene


# ═══════════════════════════════════════════════════════════════════════════
#  Materials
# ═══════════════════════════════════════════════════════════════════════════

def _mat(color, alpha=1.0, metallic=0.0, roughness=0.5, ior=1.45) -> Material:
    return Material(color=ti.Vector(list(color)), alpha=alpha, metallic=metallic,
                    roughness=roughness, ior=ior)


TOOL_STEEL = dict(color=(0.66, 0.67, 0.70), metallic=1.0, roughness=0.28)
# The lattice is the same steel, left as-printed (no machining), so a darker,
# rougher finish tells it apart from the skin in the cutaway.
AS_PRINTED = dict(color=(0.50, 0.47, 0.44), metallic=1.0, roughness=0.6)
# Low IOR so the water doesn't scramble the channel walls seen through it.
COOLANT = dict(color=(0.10, 0.35, 0.95), alpha=0.35, roughness=0.02, ior=1.15)
BRASS = dict(color=(0.86, 0.66, 0.32), metallic=1.0, roughness=0.25)
POLYPROPYLENE = dict(color=(0.95, 0.42, 0.10), roughness=0.45)

_BODY, _LATTICE, _COOLANT, _HARDWARE, _MOULDING = range(5)


# ═══════════════════════════════════════════════════════════════════════════
#  Design: every derived dimension, computed once in Python
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class InsertSpec:
    # Core plan (rounded rectangle at the parting plane) and profile.
    a: float; b: float; rc: float          # plan half-sizes (x, z) and corner radius
    H: float; Ht: float                    # parting-plane y and core-top y
    sin_t: float; cos_t: float             # wall draft
    Rf: float                              # top fillet radius
    wc: float; yc: float                   # fillet centre in the (w, y) profile plane
    L1: float                              # wall length, parting plane -> fillet
    # Channel.
    d: float; r: float; pitch: float
    rho_c: float                           # fillet radius of the channel's own path
    s_top: float                           # channel arc length where it reaches the top
    s0: float; turns: int                  # spiral start and number of turns
    x_in: float; y_in: float               # inlet riser (top of it)
    x_out: float; y_out: float             # outlet riser (top of it)
    y_gal_in: float; y_gal_out: float      # gallery heights
    sleeve_r: float                        # solid sleeve round the outlet riser
    # Block and features.
    A: float; Bz: float; block_r: float
    bolt_x: float; bolt_z: float; bolt_r: float; cbore_r: float; cbore_depth: float
    eject_x: float; eject_z: float; eject_r: float
    dowel_z: float; dowel_r: float; dowel_depth: float; dowel_proud: float
    port_r: float; port_depth: float
    # Lattice.
    cavity_depth: float; cavity_floor: float
    freq: float; level_dense: float; level_sparse: float; grade_depth: float
    # Moulding.
    t: float; lip: float; lift: float
    fillet_k: float
    cutaway: bool


def design_insert(core_half_x=44.0, core_half_z=30.0, core_corner_r=26.0,
                  core_height=36.0, draft_deg=3.0, top_fillet=12.0,
                  channel_depth=7.0, channel_r=2.2, pitch=7.0,
                  lattice_period=6.0, lattice_dense=1.0, lattice_sparse=0.12,
                  part_wall=2.5, eject_lift=55.0, cutaway=True) -> InsertSpec:
    H = 34.0                                   # block height = parting plane
    Ht = H + core_height
    th = math.radians(draft_deg)
    sin_t, cos_t = math.sin(th), math.cos(th)
    Rf, d, r = top_fillet, channel_depth, channel_r
    if Rf - d < 1.5 * r:
        raise ValueError("top_fillet must exceed channel_depth by 1.5 channel radii, "
                         "or the channel can't follow the fillet")

    # Profile plane: w = plan distance outside the core outline (exact rounded
    # rectangle SDF), y = height. The wall is the line w cos + (y - H) sin = 0;
    # the fillet centre sits Rf inside both it and the top.
    yc = Ht - Rf
    wc = (-Rf - (yc - H) * sin_t) / cos_t
    t1w, t1y = wc + Rf * cos_t, yc + Rf * sin_t           # wall/fillet tangent point
    L1 = -t1w * sin_t + (t1y - H) * cos_t                 # along the wall from (0, H)
    rho_c = Rf - d
    s_top = L1 + rho_c * (math.pi / 2.0 - th)

    # Spiral: starts low on the wall, ends where its last loop across the top
    # would get narrower than ~3 radii (either at the plan's short half-width
    # or at its corner radius, whichever is tighter).
    s0 = 1.5 * r + 2.5
    w_min = -min(core_half_z - r - 1.5, core_corner_r - r)
    s_max = s_top + (wc - w_min)
    turns = int((s_max - s0) // pitch)
    s_end = s0 + turns * pitch
    if s_end < s_top:
        raise ValueError("channel never reaches the top; reduce pitch")

    # Spiral start on the wall, end on the top: both on the +X axis (the
    # seam of the spiral's angle), where w = x - a.
    w_in = -s0 * sin_t - d * cos_t
    y_in = H + s0 * cos_t - d * sin_t
    w_out = wc - (s_end - s_top)

    A, Bz = core_half_x + 26.0, core_half_z + 24.0
    return InsertSpec(
        a=core_half_x, b=core_half_z, rc=core_corner_r, H=H, Ht=Ht,
        sin_t=sin_t, cos_t=cos_t, Rf=Rf, wc=wc, yc=yc, L1=L1,
        d=d, r=r, pitch=pitch, rho_c=rho_c, s_top=s_top, s0=s0, turns=turns,
        x_in=core_half_x + w_in, y_in=y_in,
        x_out=core_half_x + w_out, y_out=Ht - d,
        # Inlet gallery runs out to +X, outlet to -X; different heights so
        # neither crosses the other riser.
        y_gal_in=16.0, y_gal_out=8.0,
        sleeve_r=r + 2.5,
        A=A, Bz=Bz, block_r=6.0,
        bolt_x=A - 10.0, bolt_z=Bz - 10.0, bolt_r=4.5, cbore_r=7.5, cbore_depth=9.0,
        # Ejector pins push the moulding's flange, on the core's long sides.
        eject_x=0.4 * (core_half_x - core_corner_r) + 8.0,
        eject_z=core_half_z + 3.5, eject_r=1.5,
        dowel_z=Bz - 10.0, dowel_r=4.0, dowel_depth=12.0, dowel_proud=8.0,
        port_r=5.0, port_depth=8.0,
        cavity_depth=d + r + 2.6, cavity_floor=H - 12.0,
        freq=2.0 * math.pi / lattice_period,
        level_dense=lattice_dense, level_sparse=lattice_sparse,
        grade_depth=0.6 * core_half_z,
        t=part_wall, lip=7.0, lift=eject_lift,
        fillet_k=3.0,
        cutaway=cutaway,
    )


# ═══════════════════════════════════════════════════════════════════════════
#  Small SDF helpers
# ═══════════════════════════════════════════════════════════════════════════

@ti.func
def _smin(a: ti.f32, b: ti.f32, k: ti.f32) -> ti.f32:
    h = ti.max(k - ti.abs(a - b), 0.0) / k
    return ti.min(a, b) - h * h * h * k / 6.0


@ti.func
def _smoothstep(e0: ti.f32, e1: ti.f32, x: ti.f32) -> ti.f32:
    t = ti.math.clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@ti.func
def _round_rect(x: ti.f32, z: ti.f32, hx: ti.f32, hz: ti.f32, rad: ti.f32) -> ti.f32:
    """Exact 2D SDF of a rounded rectangle (inside and out)."""
    q = ti.Vector([ti.abs(x) - hx + rad, ti.abs(z) - hz + rad])
    return ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0)]).norm() + ti.min(ti.max(q.x, q.y), 0.0) - rad


@ti.func
def _cyl(radial: ti.f32, axial: ti.f32, lo: ti.f32, hi: ti.f32) -> ti.f32:
    """Capped cylinder from radial distance and axial coordinate."""
    da = ti.abs(axial - 0.5 * (lo + hi)) - 0.5 * (hi - lo)
    return ti.min(ti.max(radial, da), 0.0) + ti.Vector([ti.max(radial, 0.0), ti.max(da, 0.0)]).norm()


@ti.func
def _hex(u: ti.f32, v: ti.f32, apothem: ti.f32) -> ti.f32:
    """2D regular hexagon SDF, flats facing +-v."""
    k = ti.Vector([-0.8660254, 0.5, 0.57735])
    c = ti.abs(ti.Vector([u, v]))
    c -= 2.0 * ti.min(k.x * c.x + k.y * c.y, 0.0) * ti.Vector([k.x, k.y])
    e = ti.math.clamp(c.x, -k.z * apothem, k.z * apothem)
    return (c - ti.Vector([e, apothem])).norm() * ti.math.sign(c.y - apothem)


# ═══════════════════════════════════════════════════════════════════════════
#  The insert's parts
# ═══════════════════════════════════════════════════════════════════════════

@ti.data_oriented
class CoreInsertPart(GeometryObject):
    """One part of the insert (body, lattice, coolant, hardware or moulding),
    chosen by `part`. Every dimension is a Python float, folded into the
    kernel as a constant; `ti.static(self.part == ...)` compiles only the
    branch this object needs."""

    direct_sdf = True

    def __init__(self, part: int, spec: InsertSpec, **kwargs):
        super().__init__(**kwargs)
        self.part = part
        self.center = ti.Vector([0.0, 0.0, 0.0])
        for k, v in spec.__dict__.items():
            setattr(self, k, float(v) if not isinstance(v, bool) else (1 if v else 0))
        self.turns_i = int(spec.turns)
        self.inv_2pi = 1.0 / (2.0 * math.pi)
        self.theta = math.atan2(spec.sin_t, spec.cos_t)
        # Gyroid gradient <= ~2 freq, plus the slope the density grade adds.
        lip = 2.0 * spec.freq + 1.5 * (spec.level_dense - spec.level_sparse) / spec.grade_depth
        self.lat_scale = 1.0 / lip

        s = spec
        top = s.Ht + 2.0
        if part == _MOULDING:
            self.bounds_min = (-s.a - s.lip - 1.0, s.H + s.lift - 1.0, -s.b - s.lip - 1.0)
            self.bounds_max = (s.a + s.lip + 1.0, s.Ht + s.t + s.lift + 1.0, s.b + s.lip + 1.0)
        elif part == _HARDWARE:
            self.bounds_min = (-s.A - 24.0, 0.0, -s.Bz)
            self.bounds_max = (s.A + 24.0, s.H + s.dowel_proud + 1.0, s.Bz)
        elif part == _BODY:
            self.bounds_min = (-s.A - 1.0, -1.0, -s.Bz - 1.0)
            self.bounds_max = (s.A + 1.0, top, s.Bz + 1.0)
        else:  # lattice / coolant live inside the block (coolant reaches the fittings)
            ext = s.A + 24.0 if part == _COOLANT else s.a + 1.0
            self.bounds_min = (-ext, 0.0, -s.b - 1.0)
            self.bounds_max = (ext, top, s.b + 1.0)

    # --- the core profile ---------------------------------------------------

    @ti.func
    def _profile(self, w: ti.f32, y: ti.f32) -> ti.math.vec2:
        """(n, s) for a point (w, y) of the profile plane: n is the signed
        distance to the core surface (negative inside); s is arc length along
        the channel's path, the parallel curve `d` inside the surface,
        measured from the parting plane. Each point is assigned to the wall,
        fillet or top by which piece's normal it lies on."""
        st, ct = self.sin_t, self.cos_t
        along = -w * st + (y - self.H) * ct          # along the wall from (0, H)
        h_wall = w * ct + (y - self.H) * st
        h_top = y - self.Ht
        n = 0.0
        s = 0.0
        if along <= self.L1:
            n = ti.max(h_wall, h_top)
            s = along
        elif w <= self.wc:
            n = ti.max(h_wall, h_top)
            s = self.s_top + (self.wc - w)
        else:
            dw, dy = w - self.wc, y - self.yc
            n = ti.sqrt(dw * dw + dy * dy) - self.Rf
            ang = ti.math.clamp(ti.atan2(dy, dw), self.theta, 0.5 * math.pi)
            s = self.L1 + self.rho_c * (ang - self.theta)
        return ti.Vector([n, s])

    @ti.func
    def _plan_w(self, p: ti.math.vec3) -> ti.f32:
        return _round_rect(p.x, p.z, self.a, self.b, self.rc)

    @ti.func
    def _spiral(self, p: ti.math.vec3, n: ti.f32, s: ti.f32, radius: ti.f32) -> ti.f32:
        """The conformal channel: a tube round the curve n = -d whose arc
        length climbs one pitch per turn. The angle's seam is the +X axis,
        where the spiral starts (z < 0 side) and ends (z > 0 side)."""
        frac = (ti.atan2(p.z, -p.x) + math.pi) * self.inv_2pi
        f = s - self.s0 - self.pitch * frac
        k = ti.math.clamp(ti.floor(f / self.pitch + 0.5), 0.0, self.turns_i - 1.0)
        g = f - k * self.pitch
        # 0.9: the angle term steepens g a little near the core's middle.
        return 0.9 * (ti.Vector([n + self.d, g]).norm() - radius)

    @ti.func
    def _seg(self, p: ti.math.vec3, a: ti.math.vec3, b: ti.math.vec3, radius: ti.f32) -> ti.f32:
        pa, ba = p - a, b - a
        h = ti.math.clamp(pa.dot(ba) / ba.dot(ba), 0.0, 1.0)
        return (pa - ba * h).norm() - radius

    @ti.func
    def _circuit(self, p: ti.math.vec3, n: ti.f32, s: ti.f32, radius: ti.f32, gal_end: ti.f32) -> ti.f32:
        """Spiral + both risers + both galleries, all of tube `radius`. The
        galleries run out to |x| = gal_end."""
        d = self._spiral(p, n, s, radius)
        d = ti.min(d, self._seg(p, ti.Vector([self.x_in, self.y_gal_in, 0.0]),
                                ti.Vector([self.x_in, self.y_in, 0.0]), radius))
        d = ti.min(d, self._seg(p, ti.Vector([self.x_in, self.y_gal_in, 0.0]),
                                ti.Vector([gal_end, self.y_gal_in, 0.0]), radius))
        d = ti.min(d, self._seg(p, ti.Vector([self.x_out, self.y_gal_out, 0.0]),
                                ti.Vector([self.x_out, self.y_out, 0.0]), radius))
        d = ti.min(d, self._seg(p, ti.Vector([self.x_out, self.y_gal_out, 0.0]),
                                ti.Vector([-gal_end, self.y_gal_out, 0.0]), radius))
        return d

    @ti.func
    def _port_frame(self, p: ti.math.vec3, i: ti.template()):
        """Port i (0 = inlet on +X, 1 = outlet on -X): (axial distance out of
        the face, radial distance from the gallery axis)."""
        sgn = 1.0 - 2.0 * i
        yg = self.y_gal_in * (1 - i) + self.y_gal_out * i
        u = sgn * p.x - self.A
        rad = ti.Vector([p.y - yg, p.z]).norm()
        return u, rad, p.y - yg

    @ti.func
    def _fitting(self, p: ti.math.vec3, i: ti.template()) -> ti.f32:
        """Brass hose fitting: shank in the counterbore, hex, barbed tail,
        drilled through."""
        u, rad, v = self._port_frame(p, i)
        shank = _cyl(rad - (self.port_r - 0.1), u, -self.port_depth, 0.5)
        nut = ti.max(_hex(v, p.z, 7.5), ti.abs(u - 3.5) - 3.5)
        tail = _cyl(rad - 3.6, u, 6.0, 22.0)
        barb = ti.max((rad - (4.9 - 0.3 * (u - 11.0))) * 0.958, ti.abs(u - 13.0) - 2.0)
        barb2 = ti.max((rad - (4.9 - 0.3 * (u - 16.0))) * 0.958, ti.abs(u - 18.0) - 2.0)
        solid = ti.min(ti.min(shank, nut), ti.min(tail, ti.min(barb, barb2)))
        return ti.max(solid, -_cyl(rad - 2.2, u, -self.port_depth - 1.0, 23.0))

    @ti.func
    def _cut(self, p: ti.math.vec3, d: ti.f32) -> ti.f32:
        if ti.static(self.cutaway == 1):
            d = ti.max(d, ti.min(p.x, p.z))     # remove the +X/+Z quarter
        return d

    # --- SDF ------------------------------------------------------------------

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        d = 0.0
        if ti.static(self.part == _MOULDING):
            q = p - ti.Vector([0.0, self.lift, 0.0])
            w = self._plan_w(q)
            ns = self._profile(w, q.y)
            # The mould surface (parting plane + core, root filleted),
            # thickened outwards by the wall, trimmed to a flange.
            surf = _smin(q.y - self.H, ti.max(ns.x, self.H - 4.0 - q.y), self.fillet_k)
            d = ti.max(ti.abs(surf - 0.5 * self.t) - 0.5 * self.t, w - self.lip)
        elif ti.static(self.part == _HARDWARE):
            d = ti.min(self._fitting(p, 0), self._fitting(p, 1))
            # Locating dowels (one each side in z), chamfered top.
            rad = ti.Vector([p.x, ti.abs(p.z) - self.dowel_z]).norm()
            top = self.H + self.dowel_proud
            dowel = _cyl(rad - (self.dowel_r - 0.05), p.y, self.H - self.dowel_depth, top)
            dowel = ti.max(dowel, (rad + p.y - top - self.dowel_r + 1.0) * 0.7071)
            d = ti.min(d, dowel)
        else:
            w = self._plan_w(p)
            ns = self._profile(w, p.y)
            n, s = ns.x, ns.y
            # The cavity the lattice fills: the core's shape pushed
            # `cavity_depth` inside, with a floor below the parting plane, and
            # a solid sleeve left round the outlet riser that crosses it.
            sleeve = ti.Vector([p.x - self.x_out, p.z]).norm() - self.sleeve_r
            cavity = ti.max(ti.max(n + self.cavity_depth, self.cavity_floor - p.y), -sleeve)
            if ti.static(self.part == _LATTICE):
                depth = -(n + self.cavity_depth)
                level = ti.math.mix(self.level_dense, self.level_sparse,
                                    _smoothstep(0.0, self.grade_depth, depth))
                sp = p * self.freq
                g = (ti.sin(sp.x) * ti.cos(sp.y) + ti.sin(sp.y) * ti.cos(sp.z)
                     + ti.sin(sp.z) * ti.cos(sp.x))
                # Overlap the skin slightly so the lattice is fused to it.
                d = ti.max((ti.abs(g) - level) * self.lat_scale, cavity - 0.2)
            elif ti.static(self.part == _COOLANT):
                d = self._circuit(p, n, s, self.r - 0.35, self.A - self.port_depth)
                for i in ti.static(range(2)):
                    u, rad, v = self._port_frame(p, i)
                    d = ti.min(d, _cyl(rad - 1.9, u, -self.port_depth - 0.5, 22.5))
            else:  # body
                block = ti.max(_round_rect(p.x, p.z, self.A, self.Bz, self.block_r),
                               ti.abs(p.y - 0.5 * self.H) - 0.5 * self.H)
                core = ti.max(n, self.H - 4.0 - p.y)
                d = _smin(block, core, self.fillet_k)
                voids = ti.min(cavity, self._circuit(p, n, s, self.r, self.A + 1.0))
                for i in ti.static(range(2)):
                    u, rad, v = self._port_frame(p, i)
                    voids = ti.min(voids, _cyl(rad - self.port_r, u, -self.port_depth, 1.0))
                # Mounting features, folded by symmetry: counterbored bolt
                # holes at the corners, ejector-pin holes under the moulding's
                # flange, dowel holes on the Z axis.
                ax, az = ti.abs(p.x), ti.abs(p.z)
                r_bolt = ti.Vector([ax - self.bolt_x, az - self.bolt_z]).norm()
                bolt = ti.min(r_bolt - self.bolt_r,
                              _cyl(r_bolt - self.cbore_r, p.y, self.H - self.cbore_depth, self.H + 1.0))
                eject = ti.Vector([ax - self.eject_x, az - self.eject_z]).norm() - self.eject_r
                dowel = _cyl(ti.Vector([p.x, az - self.dowel_z]).norm() - self.dowel_r,
                             p.y, self.H - self.dowel_depth, self.H + 1.0)
                voids = ti.min(voids, ti.min(ti.min(bolt, eject), dowel))
                d = ti.max(d, -voids)
        return self._cut(p, d)


# ═══════════════════════════════════════════════════════════════════════════
#  Builders
# ═══════════════════════════════════════════════════════════════════════════

def build_insert(**params):
    """Build the insert's five parts. Keyword arguments go to design_insert().
    Returns (objects, spec)."""
    spec = design_insert(**params)
    parts = [
        (_BODY, "Core insert", TOOL_STEEL, "Tool steel (printed)"),
        (_LATTICE, "Graded gyroid", AS_PRINTED, "Graded lattice infill"),
        (_COOLANT, "Coolant", COOLANT, "Conformal cooling circuit"),
        (_HARDWARE, "Fittings & dowels", BRASS, "Hose fittings, locating dowels"),
        (_MOULDING, "Moulded tray", POLYPROPYLENE, "Moulding (ejected)"),
    ]
    objects = []
    for part, name, mat, role in parts:
        obj = CoreInsertPart(part, spec, name=name, info={"role": role})
        obj.material = _mat(**mat)
        objects.append(obj)
    # Neither the water nor the moulding is printed with the insert.
    objects[2].printed = objects[4].printed = False
    return objects, spec


def build_scene(headless=False, res=(1280, 720), show_controls=True, **params) -> Scene:
    """The insert in a scene, three-quarter view into the cutaway."""
    objects, s = build_insert(**params)
    top = s.Ht + s.t + s.lift
    build_volume = BuildVolume(center=[0.0, top * 0.5 + 2.0, 0.0],
                               size=[2.0 * s.A + 56.0, top + 6.0, 2.0 * s.Bz + 12.0])
    camera = Camera(pos=(2.2 * s.A, 1.0 * top, 3.0 * s.Bz), target=(0.0, 0.44 * top, 0.0))
    print(f"[Conformal cooling] {s.turns}-turn channel, {2 * s.r:.1f} mm bore, "
          f"{s.d:.1f} mm under the surface; inlet x={s.x_in:.1f}, outlet x={s.x_out:.1f}")
    return Scene(name="Conformal-Cooled Core Insert", res=res, camera=camera,
                 build_volume=build_volume, theme="Classic", show_controls=show_controls,
                 objects=objects, headless=headless, rt_enabled=False)


if __name__ == "__main__":
    build_scene().start()
