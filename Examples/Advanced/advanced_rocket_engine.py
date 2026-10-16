"""
Advanced: Rocket Engine — Combustion Chamber and Injector Head
==============================================================
A small liquid rocket engine, built entirely from SDF geometry and shown
with a quarter-section cutaway: an injector head bolted to a regeneratively
cooled copper thrust chamber and bell nozzle.

    * Injector head (aluminium) — an oxidiser dome over a fuel plenum, and a
      face plate carrying 19 coaxial elements (a centre one, rings of 6 and
      12): each oxidiser post runs from the dome through the fuel plenum to
      the face, where the fuel leaves through the annulus around it.
      Threaded AN fuel and oxidiser inlets and an NPT pressure-transducer
      port feed it.
    * Thrust chamber (copper) — a thin liner following a cylindrical chamber,
      convergent cone, throat and 80 % bell, wrapped in a gyroid cooling
      jacket that is densest at the throat, where the heat flux peaks, and
      opens out towards the chamber and the exit.
    * Closeout (stainless) — the outer skin over the jacket, with a coolant
      inlet manifold at the nozzle exit and an outlet manifold under the
      flange (coolant runs up the jacket, counter to the gas).
    * Flange joint — 12 studs with nuts and washers through both flanges,
      and an O-ring in a groove in the head face.

It shows off what SDF geometry makes easy, not how to design an engine: the
dimensions are fixed and merely plausible (a ~1 kN class engine), and
nothing here is computed from combustion or flow physics.

What it demonstrates
--------------------
  - Few objects, much detail: each part is one ``direct_sdf`` object whose
    SDF holds all of its features (plenums, 19 elements by polar domain
    repetition, bolt holes, groove), with the cutaway applied inside it. No
    CSG chains, no per-element objects, and a short cold compile
  - Geometry in the wall's own frame: the liner, jacket and closeout are
    slabs in the signed distance from the nozzle contour, so the lattice
    follows the curved wall through the throat
  - A graded TPMS: the gyroid's sheet thickness is a function of position
  - The Thread primitive in its real role: AN-8 fuel, AN-6 oxidiser and
    AN-8 coolant fittings and a 1/8 NPT port (see Basic/example_threads.py
    for every thread standard side by side)

Run:
    python Examples/Advanced/advanced_rocket_engine.py
    python Examples/Advanced/advanced_rocket_engine.py --exploded   # head lifted off

The geometry lives in build_engine() so Renders/generate_rocket_engine_render.py
can reuse it headlessly.

Startup: about 14 s on a cold kernel cache, about 1.5 s once cached (was
85 s / 39 s before the rewrite into direct-SDF parts); about 30 ms a frame
at 1280x720 in Direct mode.
"""

import math
import sys
import time

import taichi as ti

from fluidform.geometry_object import GeometryObject, Material
from fluidform.primitives import Box, Thread, Torus
from fluidform.scene_renderer import Scene, BuildVolume, Camera
from fluidform.assets.library import MaterialsLibrary


# ═══════════════════════════════════════════════════════════════════════════
#  Dimensions, mm. Fixed and plausible rather than designed.
# ═══════════════════════════════════════════════════════════════════════════

R_THROAT = 9.0
R_CHAMBER = 20.0           # contraction ratio ~5
R_EXIT = 26.0              # expansion ratio ~8
CHAMBER_LENGTH = 25.0      # cylindrical section before the convergent cone

LINER_T = 1.2              # hot-wall liner
JACKET_T = 3.6             # gyroid cooling jacket
CLOSEOUT_T = 1.0           # outer skin over the jacket
GYROID_CELL = 3.2          # lattice period
GYROID_THIN = 0.30         # sheet half-thickness (level-set units) far from the throat ...
GYROID_THICK = 0.75        # ... and at it: densest where the heat flux peaks

FLANGE_R = 36.0            # both flanges
FLANGE_T = 6.0
BOLT_CIRCLE = 31.0
N_BOLTS = 12
BOLT_R = 2.5               # M5 studs
ORING_R = 24.0             # O-ring centreline, in the head face
ORING_CS = 1.0             # O-ring cross-section radius

HEAD_R = 27.0              # injector body over the plenums
FACE_T = 4.0               # face plate
FUEL_PLENUM = (4.0, 9.0)   # y ranges in the head, measured up from the face
MID_PLATE = (9.0, 13.0)
OX_DOME = (13.0, 21.0)
HEAD_TOP = 24.0

# Coaxial elements: a centre one plus rings of 6 and 12.
ELEMENT_RINGS = ((6, 8.0), (12, 16.0))
POST_R_OUT = 1.5           # oxidiser post
POST_R_IN = 0.85           # its bore
FUEL_GAP = 0.65            # fuel annulus around the post at the face
POST_RECESS = 0.6          # posts end this far inside the face

EXPLODE = 28.0             # head lift for the exploded view


# ═══════════════════════════════════════════════════════════════════════════
#  Chamber and bell nozzle contour
# ═══════════════════════════════════════════════════════════════════════════

def bell_profile(r_throat, r_chamber, r_exit, chamber_length,
                 converge_deg=30.0, bell_start_deg=25.0, bell_exit_deg=9.0, bell_fraction=0.8):
    """Inner contour of a chamber and bell nozzle as [(r, z)], chamber to
    exit, with the throat at z = 0 and the flow toward +z.

    The classic shape: a cylindrical chamber, a fillet into a straight
    convergent cone, a tight arc through the throat, then a parabolic bell
    (a quadratic Bezier between the end of the throat arc and the exit lip,
    tangent to both). bell_fraction sets its length against a 15-degree
    cone of the same expansion, as an "80 % bell" does.
    """
    tc = math.radians(converge_deg)
    tn = math.radians(bell_start_deg)
    te = math.radians(bell_exit_deg)

    # Throat, upstream side: arc of radius 1.5 Rt sweeping back to the cone angle.
    r_up = 1.5 * r_throat
    upstream = [(r_throat + r_up * (1.0 - math.cos(a)), -r_up * math.sin(a))
                for a in (tc * (7 - k) / 7 for k in range(8))]      # cone end -> throat
    r1, z1 = upstream[0]

    # Fillet of radius Rt from the cylinder into the cone, placed so its end
    # lies on the cone line through (r1, z1).
    r_fil = r_throat
    z_fil = z1 - r_fil * math.sin(tc) - (r_chamber - r_fil * (1.0 - math.cos(tc)) - r1) / math.tan(tc)
    fillet = [(r_chamber - r_fil * (1.0 - math.cos(b)), z_fil + r_fil * math.sin(b))
              for b in (tc * k / 5 for k in range(6))]                # cylinder end -> cone start

    # Throat, downstream side: arc of radius 0.382 Rt out to the bell's start angle.
    r_dn = 0.382 * r_throat
    downstream = [(r_throat + r_dn * (1.0 - math.cos(c)), r_dn * math.sin(c))
                  for c in (tn * k / 5 for k in range(6))]
    rn, zn = downstream[-1]

    # Bell: quadratic Bezier from N to the exit E, control point Q where
    # their tangents meet.
    expansion = (r_exit / r_throat) ** 2
    ze = bell_fraction * (math.sqrt(expansion) - 1.0) * r_throat / math.tan(math.radians(15.0))
    zq = (r_exit - rn - math.tan(te) * ze + math.tan(tn) * zn) / (math.tan(tn) - math.tan(te))
    rq = rn + math.tan(tn) * (zq - zn)
    bell = []
    for k in range(1, 31):
        t = k / 30
        a, b, c = (1 - t) ** 2, 2 * t * (1 - t), t ** 2
        bell.append((a * rn + b * rq + c * r_exit, a * zn + b * zq + c * ze))

    chamber = [(r_chamber, z_fil - chamber_length)]
    return chamber + fillet + upstream[1:] + downstream[1:] + bell


def wall_table(n=24):
    """The inner contour in world terms, as (y, r) nodes with y running from
    the injector face (y = 0) down to the nozzle exit, resampled to `n`
    points (fewer nodes, a smaller kernel). Dense through the throat, where
    the contour bends hardest."""
    prof = bell_profile(R_THROAT, R_CHAMBER, R_EXIT, CHAMBER_LENGTH)
    z0 = prof[0][1]
    pts = [(-(z - z0), r) for r, z in prof]                  # y descending
    y_top, y_bot = pts[0][0], pts[-1][0]
    y_throat = -(0.0 - z0)

    def r_at(y):
        for (ya, ra), (yb, rb) in zip(pts, pts[1:]):
            if yb <= y <= ya:
                t = (ya - y) / (ya - yb) if ya != yb else 0.0
                return ra + t * (rb - ra)
        return pts[-1][1] if y < y_bot else pts[0][1]

    # Half the nodes within +-12 mm of the throat, the rest spread out.
    ys = set()
    for k in range(n // 2):
        ys.add(y_throat + 12.0 - 24.0 * k / (n // 2 - 1))
    for k in range(n - n // 2):
        ys.add(y_top + (y_bot - y_top) * k / (n - n // 2 - 1))
    ys = sorted((y for y in ys if y_bot <= y <= y_top), reverse=True)
    return [(y, r_at(y)) for y in ys], y_throat


# ═══════════════════════════════════════════════════════════════════════════
#  SDF helpers
# ═══════════════════════════════════════════════════════════════════════════

@ti.func
def _slab(x: ti.f32, lo: ti.f32, hi: ti.f32) -> ti.f32:
    return ti.abs(x - 0.5 * (lo + hi)) - 0.5 * (hi - lo)


@ti.func
def _capped(d_radial: ti.f32, d_axial: ti.f32) -> ti.f32:
    """Exact SDF of the intersection of a radial and an axial slab."""
    return (ti.min(ti.max(d_radial, d_axial), 0.0)
            + ti.Vector([ti.max(d_radial, 0.0), ti.max(d_axial, 0.0)]).norm())


@ti.func
def _polar(q: ti.math.vec3, n: ti.f32) -> ti.math.vec3:
    """Fold q into the sector of n-fold symmetry about +Y centred on +X."""
    r = ti.Vector([q.x, q.z]).norm()
    a = ti.atan2(q.z, q.x)
    sector = 2.0 * math.pi / n
    a = a - ti.floor(a / sector + 0.5) * sector
    return ti.Vector([r * ti.cos(a), q.y, r * ti.sin(a)])


@ti.func
def _hex2(x: ti.f32, z: ti.f32, flats: ti.f32) -> ti.f32:
    """2D hexagon of the given half-width across flats."""
    k = ti.Vector([-0.866025404, 0.5, 0.577350269])
    p = ti.Vector([ti.abs(x), ti.abs(z)])
    p -= 2.0 * ti.min(k.x * p.x + k.y * p.y, 0.0) * ti.Vector([k.x, k.y])
    p -= ti.Vector([ti.math.clamp(p.x, -k.z * flats, k.z * flats), flats])
    return p.norm() * ti.math.sign(p.y)


@ti.func
def _cut(d: ti.f32, q: ti.math.vec3, on: ti.template()) -> ti.f32:
    """Quarter-section cutaway: remove the x > 0, z > 0 quadrant."""
    out = d
    if ti.static(on):
        out = ti.max(d, ti.min(q.x, q.z))
    return out


class _Part(GeometryObject):
    """Common plumbing for the engine's direct-SDF parts."""

    direct_sdf = True

    def __init__(self, half_extent, y_range, cut=True, lift=0.0, **kwargs):
        super().__init__(**kwargs)
        self.cutaway = bool(cut)
        self.center = ti.Vector([0.0, float(lift), 0.0])
        R = float(half_extent) + 1.0
        self.bounds_min = (-R, y_range[0] - 1.0, -R)
        self.bounds_max = (R, y_range[1] + 1.0, R)

    def aabb_hint(self):
        return self.bounds_min, self.bounds_max


# ═══════════════════════════════════════════════════════════════════════════
#  Thrust chamber: liner + graded gyroid jacket + flange, and its closeout
# ═══════════════════════════════════════════════════════════════════════════

@ti.data_oriented
class ChamberWall(_Part):
    """`skin=False`: the copper liner, the gyroid jacket, the chamber flange
    and the exit lip. `skin=True`: the closeout over the jacket and the
    two coolant manifolds."""

    def __init__(self, skin=False, cut=True, **kwargs):
        table, y_throat = wall_table()
        self.table = table
        self.y_throat = y_throat
        self.y_exit = table[-1][0]
        self.skin = bool(skin)
        r_max = max(r for _, r in table) + LINER_T + JACKET_T + CLOSEOUT_T + 8.0
        super().__init__(max(r_max, FLANGE_R), (self.y_exit - 1.0, 0.0), cut, **kwargs)
        self.r_in_manifold = R_EXIT + LINER_T + JACKET_T + CLOSEOUT_T + 2.4
        self.r_out_manifold = R_CHAMBER + LINER_T + JACKET_T + CLOSEOUT_T + 2.4

    @ti.func
    def _wall(self, y: ti.f32) -> ti.math.vec2:
        """(r, dr/dy) of the inner contour at height y."""
        r = ti.static(self.table[0][1]) + 0.0 * y
        s = 0.0
        for i in ti.static(range(len(self.table) - 1)):
            ya, ra = ti.static(self.table[i])
            yb, rb = ti.static(self.table[i + 1])
            if y <= ya:
                s = ti.static((rb - ra) / (yb - ya))
                r = ra + s * (y - ya)
        return ti.Vector([r, s])

    @ti.func
    def _gyroid(self, q: ti.math.vec3) -> ti.f32:
        k = ti.static(2.0 * math.pi / GYROID_CELL)
        g = (ti.sin(k * q.x) * ti.cos(k * q.y) + ti.sin(k * q.y) * ti.cos(k * q.z)
             + ti.sin(k * q.z) * ti.cos(k * q.x))
        # Graded: thickest at the throat, thinning over ~15 mm either side.
        u = (q.y - ti.static(self.y_throat)) / 15.0
        th = ti.static(GYROID_THIN) + ti.static(GYROID_THICK - GYROID_THIN) * ti.exp(-u * u)
        # |grad g| peaks near k*sqrt(2); divide for a Lipschitz-safe distance.
        return (ti.abs(g) - th) / (k * 1.5)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p - self.center
        w = self._wall(q.y)
        r = ti.Vector([q.x, q.z]).norm()
        s = (r - w.x) / ti.sqrt(1.0 + w.y * w.y)       # signed distance off the inner contour
        y_exit = ti.static(self.y_exit)
        t_l = ti.static(LINER_T)
        t_j = ti.static(LINER_T + JACKET_T)
        t_c = ti.static(LINER_T + JACKET_T + CLOSEOUT_T)
        d = 0.0
        if ti.static(not self.skin):
            liner = ti.max(_slab(s, 0.0, t_l), _slab(q.y, y_exit, 0.0))
            jacket = ti.max(ti.max(_slab(s, t_l - 0.2, t_j + 0.2), _slab(q.y, y_exit + 2.0, -FLANGE_T)),
                            self._gyroid(q))
            lip = ti.max(_slab(s, 0.0, t_c), _slab(q.y, y_exit, y_exit + 2.0))
            flange = _capped(_slab(r, ti.static(R_CHAMBER), ti.static(FLANGE_R)), _slab(q.y, -FLANGE_T, 0.0))
            hole = BOLT_R + 0.3 - (_polar(q, ti.static(float(N_BOLTS))) - ti.Vector([BOLT_CIRCLE, q.y, 0.0])).norm()
            d = ti.min(ti.min(liner, jacket), ti.min(lip, ti.max(flange, hole)))
        else:
            skin = ti.max(_slab(s, t_j, t_c), _slab(q.y, y_exit + 2.0, -FLANGE_T))
            # Hollow toroidal manifolds hugging the closeout, open to the jacket.
            mi = ti.Vector([r - ti.static(self.r_in_manifold), q.y - (y_exit + 5.0)]).norm()
            mo = ti.Vector([r - ti.static(self.r_out_manifold), q.y - (-FLANGE_T - 5.0)]).norm()
            manifolds = ti.max(ti.min(mi, mo) - 3.2, -(ti.min(mi, mo) - 2.2))
            manifolds = ti.max(manifolds, -(s - t_j))           # don't fill the jacket
            # Coolant inlet stub off the lower manifold, towards (-x, -z).
            u = -(q.x + q.z) * 0.70710678                       # along the stub
            v = ti.Vector([(q.x - q.z) * 0.70710678, q.y - (y_exit + 5.0)]).norm()
            stub = ti.max(_capped(v - 2.4, _slab(u, ti.static(self.r_in_manifold), ti.static(self.r_in_manifold + 9.0))),
                          -(v - 1.5))
            d = ti.min(skin, ti.min(manifolds, stub))
        return _cut(d, q, self.cutaway)


# ═══════════════════════════════════════════════════════════════════════════
#  Injector head
# ═══════════════════════════════════════════════════════════════════════════

@ti.data_oriented
class InjectorHead(_Part):
    """Head flange, body, oxidiser dome, inlet bosses and the face plate
    with its coaxial elements, as one solid with the plenums and passages
    removed."""

    def __init__(self, cut=True, **kwargs):
        super().__init__(FLANGE_R, (0.0, HEAD_TOP + 14.0), cut, **kwargs)

    @ti.func
    def _element(self, e: ti.math.vec3, cav: ti.template()) -> ti.f32:
        """One coaxial element at the origin of `e`: the post's wall
        (cav=False) or the passages it needs (cav=True)."""
        r = ti.Vector([e.x, e.z]).norm()
        d = 0.0
        if ti.static(cav):
            annulus = _capped(r - (POST_R_OUT + FUEL_GAP), _slab(e.y, -1.0, FACE_T + 0.5))
            bore = _capped(r - POST_R_IN, _slab(e.y, MID_PLATE[0] - 0.5, MID_PLATE[1] + 0.5))
            d = ti.min(annulus, bore)
        else:
            d = _capped(ti.abs(r - 0.5 * (POST_R_IN + POST_R_OUT)) - 0.5 * (POST_R_OUT - POST_R_IN),
                        _slab(e.y, POST_RECESS, MID_PLATE[1]))
        return d

    @ti.func
    def _elements(self, q: ti.math.vec3, cav: ti.template()) -> ti.f32:
        d = self._element(q, cav)
        for i in ti.static(range(len(ELEMENT_RINGS))):
            n, rr = ti.static(ELEMENT_RINGS[i])
            e = _polar(q, ti.static(float(n))) - ti.Vector([rr, 0.0, 0.0])
            d = ti.min(d, self._element(e, cav))
        return d

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p - self.center
        r = ti.Vector([q.x, q.z]).norm()
        # Outside: flange, body, a shallow domed top, three inlet bosses.
        flange = _capped(r - FLANGE_R, _slab(q.y, 0.0, FLANGE_T))
        body = _capped(r - HEAD_R, _slab(q.y, 0.0, HEAD_TOP))
        dome = ti.max((ti.Vector([q.x / HEAD_R, (q.y - HEAD_TOP) / 5.0, q.z / HEAD_R]).norm() - 1.0) * 5.0,
                      HEAD_TOP - q.y)
        ox_boss = _capped(r - 7.0, _slab(q.y, HEAD_TOP, HEAD_TOP + 9.0))
        fy = 0.5 * (FUEL_PLENUM[0] + FUEL_PLENUM[1]) + 1.0
        fuel_boss = _capped(ti.Vector([q.y - fy, q.z]).norm() - 6.5, _slab(-q.x, HEAD_R - 3.0, HEAD_R + 7.0))
        py = 0.5 * (OX_DOME[0] + OX_DOME[1])
        port_boss = _capped(ti.Vector([q.x, q.y - py]).norm() - 5.0, _slab(-q.z, HEAD_R - 3.0, HEAD_R + 5.0))
        solid = ti.min(ti.min(ti.min(flange, body), dome), ti.min(ox_boss, ti.min(fuel_boss, port_boss)))

        # Inside: plenums, inlet bores, element passages, bolt holes, O-ring groove.
        rp = HEAD_R - 3.5
        fuel = _capped(r - rp, _slab(q.y, FUEL_PLENUM[0], FUEL_PLENUM[1]))
        ox = ti.min(_capped(r - rp, _slab(q.y, OX_DOME[0], OX_DOME[1])),
                    ti.max((ti.Vector([q.x / rp, (q.y - OX_DOME[1]) / 2.5, q.z / rp]).norm() - 1.0) * 2.5,
                           OX_DOME[1] - q.y))
        ox_bore = _capped(r - 3.0, _slab(q.y, OX_DOME[1], HEAD_TOP + 10.0))
        fuel_bore = _capped(ti.Vector([q.y - fy, q.z]).norm() - 3.0, _slab(-q.x, rp - 1.0, HEAD_R + 8.0))
        port_bore = _capped(ti.Vector([q.x, q.y - py]).norm() - 2.0, _slab(-q.z, rp - 1.0, HEAD_R + 6.0))
        holes = BOLT_R + 0.3 - (_polar(q, ti.static(float(N_BOLTS))) - ti.Vector([BOLT_CIRCLE, q.y, 0.0])).norm()
        holes = -ti.max(-holes, _slab(q.y, -1.0, FLANGE_T + 1.0))
        groove = _capped(ti.abs(r - ORING_R) - (ORING_CS + 0.15), _slab(q.y, -1.0, 1.5 * ORING_CS))
        cav = ti.min(ti.min(ti.min(fuel, ox), ti.min(ox_bore, fuel_bore)),
                     ti.min(port_bore, ti.min(-holes, groove)))
        cav = ti.min(cav, self._elements(q, True))

        d = ti.max(solid, -cav)
        d = ti.min(d, self._elements(q, False))
        return _cut(d, q, self.cutaway)


# ═══════════════════════════════════════════════════════════════════════════
#  Studs, nuts and washers through both flanges
# ═══════════════════════════════════════════════════════════════════════════

@ti.data_oriented
class FlangeBolts(_Part):
    """N_BOLTS studs with a nut and washer at each end; the top nuts ride
    with the head in the exploded view."""

    def __init__(self, cut=True, lift=0.0, **kwargs):
        self.lift = float(lift)
        y0 = -FLANGE_T - 7.0
        y1 = FLANGE_T + 7.0 + self.lift
        super().__init__(BOLT_CIRCLE + 6.0, (y0, y1), cut, **kwargs)

    @ti.func
    def _nut(self, e: ti.math.vec3, y0: ti.f32) -> ti.f32:
        """Washer (y0..y0+1) then a hex nut (y0+1..y0+5), both upwards."""
        washer = _capped(ti.Vector([e.x, e.z]).norm() - 5.0, _slab(e.y, y0, y0 + 1.0))
        nut = ti.max(_hex2(e.x, e.z, 4.0), _slab(e.y, y0 + 1.0, y0 + 5.0))
        nut = ti.max(nut, (ti.Vector([e.x, e.z]).norm() - 4.4) * 0.7 + ti.abs(e.y - (y0 + 3.0)) - 1.6)  # chamfer
        return ti.min(washer, nut)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p - self.center
        e = _polar(q, ti.static(float(N_BOLTS))) - ti.Vector([BOLT_CIRCLE, 0.0, 0.0])
        rr = ti.Vector([e.x, e.z]).norm()
        # A single-start thread as a shallow helical groove (0.8 mm pitch).
        phase = ti.atan2(e.z, e.x) / (2.0 * math.pi) + e.y / 0.8
        groove = 0.18 * ti.abs(phase - ti.floor(phase + 0.5)) * 2.0
        top = FLANGE_T + 6.5 + ti.static(self.lift)
        stud = _capped(rr - BOLT_R + groove, _slab(e.y, -FLANGE_T - 6.5, top)) * 0.8
        lower = self._nut(ti.Vector([e.x, -e.y, e.z]), FLANGE_T)              # under the chamber flange
        upper = self._nut(e, FLANGE_T + ti.static(self.lift))                  # on the head flange
        d = ti.min(stud, ti.min(lower, upper))
        return _cut(d, q, self.cutaway)


# ═══════════════════════════════════════════════════════════════════════════
#  Fittings: brass hex bodies around the threaded inlets
# ═══════════════════════════════════════════════════════════════════════════

@ti.data_oriented
class Fittings(_Part):
    """Hex bodies of the fuel, oxidiser and coolant fittings and the
    transducer port's hex, each threaded onto a Thread from build_engine().
    Not cut: they sit in the half that stays."""

    def __init__(self, ports, **kwargs):
        # ports: [(origin xyz, unit axis xyz, flats, length)]. Each gets an
        # orthonormal frame (axis, u, w) computed here, so the kernel only
        # does dot products.
        self.ports = []
        for o, a, f, l in ports:
            ref = (0.0, 1.0, 0.0) if abs(a[1]) < 0.9 else (1.0, 0.0, 0.0)
            u = _normalise(_cross(a, ref))
            w = _cross(a, u)
            self.ports.append(tuple(map(float, o)) + tuple(map(float, a)) + tuple(u) + tuple(w)
                              + (float(f), float(l)))
        ext = max(max(abs(v) for v in o) + l for o, a, f, l in ports) + 10.0
        super().__init__(ext, (-ext, ext), False, **kwargs)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p - self.center
        d = 1e9
        for i in ti.static(range(len(self.ports))):
            ox, oy, oz, ax, ay, az, ux, uy, uz, wx, wy, wz, flats, length = ti.static(self.ports[i])
            v = q - ti.Vector([ox, oy, oz])
            t = v.dot(ti.Vector([ax, ay, az]))
            u = ti.Vector([ux, uy, uz])
            w = ti.Vector([wx, wy, wz])
            hexd = ti.max(_hex2(v.dot(u), v.dot(w), flats), _slab(t, 0.0, length))
            bore = ti.Vector([v.dot(u), v.dot(w)]).norm() - flats * 0.45
            d = ti.min(d, ti.max(hexd, -ti.max(bore, _slab(t, -1.0, length + 1.0))))
        return d


# ═══════════════════════════════════════════════════════════════════════════
#  Assembly
# ═══════════════════════════════════════════════════════════════════════════

def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _normalise(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def _quat_y_to(axis):
    """Quaternion rotating +Y onto the unit vector `axis`."""
    ax, ay, az = axis
    # Rotation axis = Y x a, angle = acos(a.y).
    cx, cy, cz = az, 0.0, -ax
    n = math.sqrt(cx * cx + cz * cz)
    ang = math.acos(max(-1.0, min(1.0, ay)))
    if n < 1e-9:
        return (0.0, 0.0, 0.0, 1.0) if ay > 0 else (1.0, 0.0, 0.0, 0.0)
    s = math.sin(ang / 2.0) / n
    return (cx * s, cy * s, cz * s, math.cos(ang / 2.0))


def _brass():
    return Material(color=ti.Vector([0.80, 0.62, 0.30]), alpha=1.0, metallic=1.0, roughness=0.32, ior=1.45)


def _nickel():
    # Electroformed-nickel closeout: darker and less warm than the head.
    return Material(color=ti.Vector([0.40, 0.40, 0.38]), alpha=1.0, metallic=1.0, roughness=0.38, ior=1.45)


def _black_oxide():
    return Material(color=ti.Vector([0.08, 0.08, 0.09]), alpha=1.0, metallic=0.8, roughness=0.42, ior=1.45)


def _rubber():
    return Material(color=ti.Vector([0.03, 0.03, 0.035]), alpha=1.0, metallic=0.0, roughness=0.7, ior=1.45)


def build_engine(exploded=False, cut=True):
    """Build the engine. Returns (objects, build_volume).

    `exploded` lifts the injector head (and what rides on it) EXPLODE mm off
    the chamber; `cut` toggles the quarter-section cutaway.
    """
    mat = MaterialsLibrary()
    lift = EXPLODE if exploded else 0.0

    chamber = ChamberWall(skin=False, cut=cut, name="Thrust chamber",
                          info={"role": "Copper liner, graded gyroid cooling jacket, flange"})
    chamber.material = mat.copper
    closeout = ChamberWall(skin=True, cut=cut, name="Closeout and manifolds",
                           info={"role": "Outer skin, coolant inlet/outlet manifolds"})
    closeout.material = _nickel()
    head = InjectorHead(cut=cut, lift=lift, name="Injector head",
                        info={"role": "Oxidiser dome, fuel plenum, %d coaxial elements"
                                      % (1 + sum(n for n, _ in ELEMENT_RINGS))})
    head.material = mat.stainless_steel
    bolts = FlangeBolts(cut=cut, lift=lift, name="Flange studs",
                        info={"role": f"{N_BOLTS} x M5 studs, nuts, washers"})
    bolts.material = _black_oxide()

    # The O-ring: a stock Torus, cut with one Box shared as the CSG operand.
    oring = Torus(center=ti.Vector([0.0, ORING_CS + lift, 0.0]), tx=ORING_R, ty=ORING_CS,
                  name="O-ring", info={"role": "Face seal"})
    oring.material = _rubber()
    if cut:
        BIG = 400.0
        oring.subtraction(Box(center=ti.Vector([BIG / 2, 0.0, BIG / 2]), bounds=ti.Vector([BIG / 2, BIG, BIG / 2])))

    # Threaded ports: (designation, thread centre, axis, thread length, fitting flats)
    fy = 0.5 * (FUEL_PLENUM[0] + FUEL_PLENUM[1]) + 1.0 + lift
    py = 0.5 * (OX_DOME[0] + OX_DOME[1]) + lift
    y_exit = chamber.y_exit
    c45 = math.sqrt(0.5)
    r_stub = chamber.r_in_manifold + 9.0
    ports = [
        ("AN8", (-(HEAD_R + 7.0 + 7.0), fy, 0.0), (-1.0, 0.0, 0.0), 14.0, 8.5, "Fuel inlet (AN-8)"),
        ("AN6", (0.0, HEAD_TOP + 9.0 + 6.0 + lift, 0.0), (0.0, 1.0, 0.0), 12.0, 7.0, "Oxidiser inlet (AN-6)"),
        ("1/8 NPT", (0.0, py, -(HEAD_R + 5.0 + 4.0)), (0.0, 0.0, -1.0), 8.0, 6.0, "Pressure transducer port (1/8 NPT)"),
        ("AN8", (-(r_stub + 7.0) * c45, y_exit + 5.0, -(r_stub + 7.0) * c45), (-c45, 0.0, -c45), 14.0, 8.5,
         "Coolant inlet (AN-8)"),
    ]
    threads, hexes = [], []
    for desig, centre, axis, length, flats, label in ports:
        t = Thread(desig, length=length, center=ti.Vector(list(centre)),
                   orientation=ti.Vector(list(_quat_y_to(axis))), name=label)
        t.material = _brass()
        threads.append(t)
        # Hex body at the root of the thread, against the boss.
        base = tuple(c - a * (length / 2.0) for c, a in zip(centre, axis))
        hexes.append((base, axis, flats, 5.0))
    fittings = Fittings(hexes, name="Fittings", info={"role": "Brass AN/NPT fitting bodies"})
    fittings.material = _brass()

    objects = [chamber, closeout, head, bolts, oring, fittings] + threads

    y_lo = y_exit - 6.0
    y_hi = HEAD_TOP + 30.0 + lift
    bv = BuildVolume(center=[0.0, 0.5 * (y_lo + y_hi), 0.0],
                     size=[2.0 * (r_stub + 22.0), (y_hi - y_lo) + 10.0, 2.0 * (r_stub + 22.0)])
    return objects, bv


def cutaway_camera(bv):
    """Three-quarter view into the cut quadrant, a little above the flange."""
    cy = float(bv.center_val[1])
    span = max(float(bv.size_val[0]), float(bv.size_val[1]))
    target = (0.0, cy, 0.0)
    return Camera(pos=(span * 1.25, cy + span * 0.42, span * 0.95), target=target)


def run_with_orbit(scene, deg_per_s=6.0):
    """Scene.start(), plus a slow turntable orbit about the engine's axis
    until the first mouse press hands the camera to the user."""
    win, cam = scene.window, scene.camera
    buttons = [getattr(ti.ui, b) for b in ("LMB", "RMB", "MMB") if hasattr(ti.ui, b)]
    scene.precompile()
    orbiting, last = True, time.perf_counter()
    while win.running:
        now = time.perf_counter()
        dt, last = min(now - last, 0.1), now
        if orbiting and any(win.is_pressed(b) for b in buttons):
            orbiting = False
        if orbiting:
            p, t = cam.pos, cam.target
            a = math.radians(deg_per_s) * dt
            dx, dz = p[0] - t[0], p[2] - t[2]
            cam.cam.position(t[0] + dx * math.cos(a) - dz * math.sin(a), p[1],
                             t[2] + dx * math.sin(a) + dz * math.cos(a))
            cam._jumped = True
        cam.update(win, scene.handle_input)
        scene.render()
        scene.show()


if __name__ == "__main__":
    engine_objects, build_volume = build_engine(exploded="--exploded" in sys.argv[1:])

    renderer = Scene(
        name="Rocket Engine — Chamber and Injector Head",
        res=(1280, 720),
        camera=cutaway_camera(build_volume),
        build_volume=build_volume,
        show_controls=True,
        objects=engine_objects,
        theme="Classic",
    )
    if "--no-orbit" in sys.argv[1:]:
        renderer.start()
    else:
        run_with_orbit(renderer)
