"""
Advanced: Nine-Cylinder Radial Engine
=====================================
A classic radial aero engine seen front-on, built from SDF geometry: a
ribbed crankcase and nose case on a prop shaft, nine cylinders around it,
each with a head, rocker boxes and two spark plugs, and a tangle of copper
pipework snaking from every head back round the crankcase to a manifold
ring, plus a looping exhaust stack. It stands on a mounting bracket on a
flat base plate.

The headline is the cooling. Instead of (or beside) cast fins, each barrel
is wrapped in a gyroid lattice jacket graded by position: densest at the
head, where the heat is, opening up towards the crankcase.

    --fins       stacked annular fins on every cylinder (the classic look)
    --compare    lattice on one half of the engine, fins on the other
    (default)    lattice on every cylinder

It shows off what SDF geometry makes easy, not how to design an engine:
the dimensions are merely plausible (roughly a 1/4-scale model of a
~100 hp nine-cylinder), and nothing is computed from thermodynamics.

What it demonstrates
--------------------
  - Polar domain repetition: each part folds space into one 40-degree
    sector, so nine cylinders and eighteen pipes cost what one cylinder
    and two pipes do, in compile time and per sample. Everything in a
    sector stays inside it (pipes keep to +-15 degrees), so the fold is
    exact
  - Data-driven pipe routing: every pipe is a polyline sampled from a
    Catmull-Rom spline through control points generated from the sector's
    geometry (head port, swing towards the gap between cylinders, back
    under the crankcase, into the ring), then swept as a chain of capsules
  - A graded TPMS jacket confined to a shell round each barrel, and fins
    by domain repetition along the barrel axis, switchable at build time
  - Few objects: five direct_sdf parts, one per material group

Run:
    python Examples/Advanced/example_radial_engine.py
    python Examples/Advanced/example_radial_engine.py --compare
    python Examples/Advanced/example_radial_engine.py --fins

build_radial_engine() returns (objects, build_volume) for headless use.

Startup: about 8 s on a cold kernel cache, about 1.3 s once cached (Metal);
about 47 ms a frame at 1280x720 in Direct mode.

Printing: this is a display model. A printable variant would need pipe
walls >= 1.2 mm (the pipes here are solid), lattice sheets >= 0.8 mm, and
a few mm of clearance between pipes and fins so they don't merge at
export resolution; MarchingCubes.export_sdf_to_stl samples cubic voxels,
so at the ~0.3 mm needed to resolve the gyroid the 290 mm engine is
~1000^3 samples and a very large STL.
"""

import math
import sys
import time

import taichi as ti

from fluidform.geometry_object import GeometryObject, Material
from fluidform.scene_renderer import Scene, BuildVolume, Camera
from fluidform.assets.library import MaterialsLibrary


# ═══════════════════════════════════════════════════════════════════════════
#  Dimensions, mm (about a 1/4-scale model). Engine frame: the shaft is the
#  engine's +Y axis, which build maps onto world +Z (towards the camera), so
#  the cylinders radiate in the world XY plane and the view is front-on.
# ═══════════════════════════════════════════════════════════════════════════

N_CYL = 9

CASE_R = 42.0              # crankcase
CASE_HALF = 14.0           # half its axial thickness
NOSE_R = 26.0              # nose (reduction) case, ahead of the crankcase
NOSE_LEN = 18.0

BARREL_R = 12.0            # cylinder barrel, from the crankcase out to the head
BARREL_X = (CASE_R - 4.0, 96.0)
JACKET_R = 20.0            # outer radius of the lattice jacket / fins
JACKET_X = (CASE_R + 5.0, 92.0)
HEAD_X = (90.0, 112.0)     # cylinder head
HEAD_R = 17.0

GYROID_CELL = 3.6
GYROID_THIN = 0.20         # level-set half-thickness at the crankcase end ...
GYROID_THICK = 0.80        # ... and at the head
FIN_PITCH = 3.4
FIN_T = 1.0

PIPE_R = 2.6               # copper pipework
RING_R = CASE_R + 16.0     # manifold ring, behind the crankcase
RING_Y = -CASE_HALF - 14.0
RING_TUBE = 4.2

SHAFT_R = 9.0
SHAFT_LEN = 34.0           # ahead of the nose

BASE_Y = -(HEAD_X[1] + 30.0)   # world y of the base plate's top


# ═══════════════════════════════════════════════════════════════════════════
#  Pipe routing (Python): control points per sector, Catmull-Rom sampled.
#  Local sector frame: x radial (along this cylinder's axis), y along the
#  shaft, z tangential.
# ═══════════════════════════════════════════════════════════════════════════

SECTOR_DEG = 360.0 / N_CYL
PIPE_MAX_DEG = 15.0        # keep every pipe inside +-15 deg of its cylinder


def _catmull_rom(points, per_span=4):
    """Sample a centripetal-ish (uniform) Catmull-Rom spline through points."""
    pts = [points[0]] + list(points) + [points[-1]]
    out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[i + 1], pts[i + 2]
        for k in range(per_span):
            t = k / per_span
            t2, t3 = t * t, t * t * t
            out.append(tuple(0.5 * ((2 * p1[c]) + (-p0[c] + p2[c]) * t
                                    + (2 * p0[c] - 5 * p1[c] + 4 * p2[c] - p3[c]) * t2
                                    + (-p0[c] + 3 * p1[c] - 3 * p2[c] + p3[c]) * t3)
                             for c in range(3)))
    out.append(tuple(points[-1]))
    return out


def _at_angle(r, deg, y):
    """Point at radius r and angle deg (from this cylinder's axis), height y."""
    a = math.radians(deg)
    return (r * math.cos(a), y, r * math.sin(a))


def intake_path():
    """Head rear port -> swing towards the gap -> under the crankcase rim
    -> into the manifold ring. Returns sampled polyline points."""
    x_port = 0.5 * (HEAD_X[0] + HEAD_X[1]) - 4.0
    gap = 0.85 * PIPE_MAX_DEG
    ctrl = [
        (x_port, -(HEAD_R - 1.0), 0.0),                       # in the head's rear face
        (x_port - 2.0, -(JACKET_R + 6.0), 0.0),               # straight out, clear of the jacket
        _at_angle(x_port - 16.0, gap * 0.6, -(JACKET_R + 6.5)),  # S-bend towards the gap
        _at_angle(0.5 * (x_port + RING_R), gap, -(JACKET_R + 4.0)),
        _at_angle(RING_R + 8.0, gap * 0.7, RING_Y + 2.0),      # dive behind the crankcase
        _at_angle(RING_R, gap * 0.35, RING_Y),                 # into the ring
    ]
    return _catmull_rom(ctrl)


def exhaust_path():
    """Head front port -> forward and out -> one loop -> trailing stack."""
    x_port = 0.5 * (HEAD_X[0] + HEAD_X[1]) - 2.0
    s = -0.8 * PIPE_MAX_DEG
    ctrl = [
        (x_port, HEAD_R - 1.0, 0.0),
        (x_port + 4.0, HEAD_R + 7.0, 0.0),
        _at_angle(x_port + 14.0, s * 0.4, HEAD_R + 13.0),
        _at_angle(x_port + 18.0, s * 0.9, HEAD_R + 4.0),       # loop back on itself ...
        _at_angle(x_port + 10.0, s, HEAD_R + 2.0),
        _at_angle(x_port + 6.0, s * 0.8, HEAD_R + 12.0),       # ... and over the top
        _at_angle(x_port + 16.0, s * 0.3, HEAD_R + 22.0),      # stack trails forward
    ]
    return _catmull_rom(ctrl)


def _segments(path):
    return [tuple(map(float, a)) + tuple(map(float, b)) for a, b in zip(path, path[1:])]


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
def _smin(a: ti.f32, b: ti.f32, k: ti.f32) -> ti.f32:
    h = ti.max(k - ti.abs(a - b), 0.0) / k
    return ti.min(a, b) - h * h * k * 0.25


@ti.func
def _fold(q: ti.math.vec3, n: ti.f32) -> ti.math.vec4:
    """Fold q into the sector of n-fold symmetry about +Y centred on +X.
    Returns (folded xyz, sector index 0..n-1)."""
    r = ti.Vector([q.x, q.z]).norm()
    a = ti.atan2(q.z, q.x)
    sector = 2.0 * math.pi / n
    k = ti.floor(a / sector + 0.5)
    a = a - k * sector
    idx = k - ti.floor(k / n) * n
    return ti.Vector([r * ti.cos(a), q.y, r * ti.sin(a), idx])


@ti.func
def _segment(p: ti.math.vec3, a: ti.math.vec3, b: ti.math.vec3) -> ti.f32:
    ab = b - a
    h = ti.math.clamp((p - a).dot(ab) / ti.max(ab.dot(ab), 1e-9), 0.0, 1.0)
    return (p - a - ab * h).norm()


@ti.func
def _engine(p: ti.math.vec3) -> ti.math.vec3:
    """World -> engine frame: world +Z (towards the camera) is the shaft (+Y)."""
    return ti.Vector([p.x, p.z, -p.y])


class _Part(GeometryObject):
    """Common plumbing: centred at the origin, bounded by the whole engine."""

    direct_sdf = True

    def __init__(self, bmin, bmax, **kwargs):
        super().__init__(**kwargs)
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.bounds_min = tuple(float(v) for v in bmin)
        self.bounds_max = tuple(float(v) for v in bmax)

    def aabb_hint(self):
        return self.bounds_min, self.bounds_max


R_ALL = HEAD_X[1] + 30.0          # covers heads, plugs and exhaust stacks
_ENGINE_BOX = ((-R_ALL, -R_ALL, RING_Y - RING_TUBE - 4.0), (R_ALL, R_ALL, NOSE_LEN + CASE_HALF + SHAFT_LEN + 4.0))


# ═══════════════════════════════════════════════════════════════════════════
#  Castings: crankcase, nose case, cylinders (lattice or fins), heads
# ═══════════════════════════════════════════════════════════════════════════

COOLING = {"lattice": 0, "fins": 1, "compare": 2}


@ti.data_oriented
class Castings(_Part):
    """Crankcase with pockets and mounting pads, nose case, and the nine
    cylinders with heads and rocker boxes. `cooling` picks the barrel's
    jacket: lattice, fins, or compare (lattice on sectors 0-4, fins on 5-8)."""

    def __init__(self, cooling="lattice", **kwargs):
        if cooling not in COOLING:
            raise ValueError(f"cooling must be one of {sorted(COOLING)}")
        self.cooling = COOLING[cooling]
        super().__init__(*_ENGINE_BOX, **kwargs)

    @ti.func
    def _lattice(self, c: ti.math.vec3) -> ti.f32:
        k = ti.static(2.0 * math.pi / GYROID_CELL)
        g = (ti.sin(k * c.x) * ti.cos(k * c.y) + ti.sin(k * c.y) * ti.cos(k * c.z)
             + ti.sin(k * c.z) * ti.cos(k * c.x))
        # Graded along the barrel: densest at the head, where the heat is.
        u = ti.math.clamp((c.x - JACKET_X[0]) / (JACKET_X[1] - JACKET_X[0]), 0.0, 1.0)
        u = u * u * (3.0 - 2.0 * u)
        th = ti.static(GYROID_THIN) + ti.static(GYROID_THICK - GYROID_THIN) * u
        return (ti.abs(g) - th) / (k * 1.5)

    @ti.func
    def _fins(self, c: ti.math.vec3, rr: ti.f32) -> ti.f32:
        x = c.x - JACKET_X[0]
        cell = x - FIN_PITCH * ti.floor(x / FIN_PITCH + 0.5)
        # Fins taper slightly towards the crankcase, as cast fins do.
        u = ti.math.clamp((c.x - JACKET_X[0]) / (JACKET_X[1] - JACKET_X[0]), 0.0, 1.0)
        return ti.max(ti.abs(cell) - 0.5 * FIN_T, rr - (JACKET_R - 3.0 + 3.0 * u))

    @ti.func
    def _cylinder(self, c: ti.math.vec3, idx: ti.f32) -> ti.f32:
        rr = ti.Vector([c.y, c.z]).norm()           # distance from this cylinder's axis
        # The jacket can't be wider than the sector near the crankcase, or the
        # fold would slice it flat where it meets its neighbour's sector.
        r_jacket = ti.min(ti.static(JACKET_R), c.x * ti.static(math.tan(math.radians(SECTOR_DEG / 2.0))) - 1.5)
        barrel = _capped(rr - BARREL_R, _slab(c.x, BARREL_X[0], BARREL_X[1]))
        band = _capped(_slab(rr, BARREL_R - 0.5, r_jacket), _slab(c.x, JACKET_X[0], JACKET_X[1]))
        jacket = 0.0
        if ti.static(self.cooling == 0):
            jacket = ti.max(band, self._lattice(c))
        elif ti.static(self.cooling == 1):
            jacket = ti.max(band, self._fins(c, rr))
        else:
            # Compare: lattice on sectors 0-4, fins on 5-8.
            jacket = ti.max(band, ti.select(idx < 4.5, self._lattice(c), self._fins(c, rr)))
        # Head: a rounded drum with a domed top, plus two rocker boxes.
        head = _capped(rr - HEAD_R, _slab(c.x, HEAD_X[0], HEAD_X[1] - 4.0))
        dome = ti.Vector([(c.x - (HEAD_X[1] - 4.0)) / 6.0, c.y / HEAD_R, c.z / HEAD_R]).norm() - 1.0
        dome = ti.max(dome * 6.0, HEAD_X[1] - 4.0 - c.x)
        head = _smin(head, dome, 2.0)
        rockers = 1e9
        for s in ti.static((-1.0, 1.0)):
            e = c - ti.Vector([HEAD_X[1] - 6.0, 4.0, s * 9.0])
            box = ti.Vector([ti.max(ti.abs(e.x) - 5.0, 0.0), ti.max(ti.abs(e.y) - 9.0, 0.0),
                             ti.max(ti.abs(e.z) - 3.5, 0.0)]).norm() - 1.2
            rockers = ti.min(rockers, box)
        # Mounting pad where the barrel meets the crankcase.
        pad = _capped(rr - (BARREL_R + 4.0), _slab(c.x, CASE_R - 6.0, CASE_R + 3.0))
        return ti.min(ti.min(barrel, jacket), ti.min(_smin(head, rockers, 1.5), pad))

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = _engine(p - self.center)
        f = _fold(q, ti.static(float(N_CYL)))
        c = ti.Vector([f.x, f.y, f.z])
        r = ti.Vector([q.x, q.z]).norm()
        # Crankcase: a rounded disc with a recessed pocket between each pair
        # of cylinders, and a ribbed rear cover.
        case = _capped(r - CASE_R, ti.abs(q.y) - CASE_HALF) - 2.0
        a_off = ti.static(math.radians(SECTOR_DEG / 2.0))
        pocket_c = ti.Vector([(CASE_R - 2.0) * ti.cos(a_off), 0.0, (CASE_R - 2.0) * ti.sin(a_off)])
        pocket = (c - pocket_c).norm() - 7.0
        case = ti.max(case, -pocket)
        rib = ti.max(_capped(ti.abs(c.z) - 1.2, _slab(c.x, 10.0, CASE_R - 6.0)), _slab(q.y, -CASE_HALF - 5.0, 0.0))
        cover = _capped(r - (CASE_R - 8.0), _slab(q.y, -CASE_HALF - 4.0, -CASE_HALF + 1.0))
        nose = _capped(r - NOSE_R + 0.2 * (q.y - CASE_HALF), _slab(q.y, 0.0, CASE_HALF + NOSE_LEN)) - 1.5
        body = _smin(_smin(case, nose, 4.0), ti.min(cover, rib), 2.0)
        return ti.min(body, self._cylinder(c, f.w))


# ═══════════════════════════════════════════════════════════════════════════
#  Copper pipework: intake runners, exhaust loops, manifold ring
# ═══════════════════════════════════════════════════════════════════════════

@ti.data_oriented
class Pipework(_Part):
    """Per sector: an intake runner from the head back to the manifold ring
    and a looping exhaust stack, both capsule chains along the paths from
    intake_path()/exhaust_path(), with collars at the joints."""

    def __init__(self, **kwargs):
        self.intake = _segments(intake_path())
        self.exhaust = _segments(exhaust_path())
        self.collars = []
        for path in (intake_path(), exhaust_path()):
            for a, b in ((path[0], path[1]), (path[-1], path[-2])):
                d = [b[i] - a[i] for i in range(3)]
                n = math.sqrt(sum(v * v for v in d))
                self.collars.append(tuple(a) + tuple(a[i] + d[i] / n * 3.0 for i in range(3)))
        super().__init__(*_ENGINE_BOX, **kwargs)

    @ti.func
    def _chain(self, c: ti.math.vec3, segs: ti.template()) -> ti.f32:
        d = 1e9
        for i in ti.static(range(len(segs))):
            ax, ay, az, bx, by, bz = ti.static(segs[i])
            d = ti.min(d, _segment(c, ti.Vector([ax, ay, az]), ti.Vector([bx, by, bz])))
        return d

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = _engine(p - self.center)
        f = _fold(q, ti.static(float(N_CYL)))
        c = ti.Vector([f.x, f.y, f.z])
        pipes = ti.min(self._chain(c, self.intake), self._chain(c, self.exhaust)) - PIPE_R
        collars = self._chain(c, self.collars) - (PIPE_R + 0.9)
        # The manifold ring is not folded: one torus round the shaft.
        r = ti.Vector([q.x, q.z]).norm()
        ring = ti.Vector([r - RING_R, q.y - RING_Y]).norm() - RING_TUBE
        return ti.min(ti.min(pipes, collars), ring)


# ═══════════════════════════════════════════════════════════════════════════
#  Steel: prop shaft and hub, spark plugs, crankcase bolts
# ═══════════════════════════════════════════════════════════════════════════

@ti.data_oriented
class SteelParts(_Part):
    def __init__(self, **kwargs):
        super().__init__(*_ENGINE_BOX, **kwargs)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = _engine(p - self.center)
        r = ti.Vector([q.x, q.z]).norm()
        y0 = CASE_HALF + NOSE_LEN
        shaft = _capped(r - SHAFT_R, _slab(q.y, y0 - 2.0, y0 + SHAFT_LEN))
        hub = _capped(r - 2.2 * SHAFT_R, _slab(q.y, y0 + SHAFT_LEN - 9.0, y0 + SHAFT_LEN - 4.0))
        f = _fold(q, ti.static(float(N_CYL)))
        c = ti.Vector([f.x, f.y, f.z])
        # Two spark plugs per head, on the front face, angled outwards.
        plugs = 1e9
        for s in ti.static((-1.0, 1.0)):
            base = ti.Vector([HEAD_X[0] + 6.0, HEAD_R - 2.0, s * 7.0])
            tip = base + ti.Vector([4.0, 9.0, s * 3.0])
            body = _segment(c, base, tip) - 1.6
            hexn = _segment(c, base + (tip - base) * 0.35, base + (tip - base) * 0.55) - 2.6
            plugs = ti.min(plugs, ti.min(body, hexn))
        # Crankcase through-bolts: a ring of 18 heads on the front face.
        f2 = _fold(q, 18.0)
        bolt = _capped(ti.Vector([f2.x - (CASE_R - 6.0), f2.z]).norm() - 2.0,
                       _slab(q.y, CASE_HALF - 1.0, CASE_HALF + 2.5))
        hub_bolts = _capped(ti.Vector([f.x - 1.5 * SHAFT_R, f.z]).norm() - 1.6,
                            _slab(q.y, y0 + SHAFT_LEN - 10.0, y0 + SHAFT_LEN - 2.0))
        return ti.min(ti.min(shaft, hub), ti.min(plugs, ti.min(bolt, hub_bolts)))


# ═══════════════════════════════════════════════════════════════════════════
#  Base plate and mounting bracket (world frame, not folded)
# ═══════════════════════════════════════════════════════════════════════════

@ti.data_oriented
class Stand(_Part):
    """A flat base plate and an A-frame bracket up to the rear cover."""

    def __init__(self, **kwargs):
        w = HEAD_X[1] + 40.0
        super().__init__((-w, BASE_Y - 8.0, -110.0), (w, 10.0, 30.0), **kwargs)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        q = p - self.center
        e = ti.Vector([ti.abs(q.x) - (HEAD_X[1] + 30.0), ti.abs(q.y - (BASE_Y - 4.0)) - 4.0,
                       ti.abs(q.z + 40.0) - 60.0])
        plate = ti.min(ti.max(e.x, ti.max(e.y, e.z)), 0.0) + ti.Vector(
            [ti.max(e.x, 0.0), ti.max(e.y, 0.0), ti.max(e.z, 0.0)]).norm() - 2.0
        # Bracket: two legs from the plate up to a ring behind the crankcase.
        zb = -(CASE_HALF + 7.0)
        legs = 1e9
        for s in ti.static((-1.0, 1.0)):
            legs = ti.min(legs, _segment(q, ti.Vector([s * 0.0, 0.0, zb]),
                                         ti.Vector([s * 48.0, BASE_Y, zb - 10.0])) - 5.0)
        ring = ti.Vector([ti.Vector([q.x, q.y]).norm() - 22.0, q.z - zb]).norm() - 4.5
        foot = ti.Vector([ti.max(ti.abs(q.x) - 60.0, 0.0), ti.max(ti.abs(q.y - BASE_Y) - 3.0, 0.0),
                          ti.max(ti.abs(q.z - (zb - 10.0)) - 9.0, 0.0)]).norm() - 1.0
        return ti.min(plate, _smin(ti.min(legs, ring), foot, 3.0))


# ═══════════════════════════════════════════════════════════════════════════
#  Assembly
# ═══════════════════════════════════════════════════════════════════════════

def _castings_black():
    return Material(color=ti.Vector([0.045, 0.045, 0.05]), alpha=1.0, metallic=0.35, roughness=0.55, ior=1.45)


def build_radial_engine(cooling="lattice"):
    """Build the engine. Returns (objects, build_volume).

    `cooling` is "lattice" (graded gyroid jacket), "fins" or "compare".
    """
    mat = MaterialsLibrary()
    castings = Castings(cooling, name="Castings",
                        info={"role": f"Crankcase, nose case, {N_CYL} cylinders ({cooling} cooling)"})
    castings.material = _castings_black()
    pipes = Pipework(name="Pipework", info={"role": f"{2 * N_CYL} runners and stacks, manifold ring"})
    pipes.material = mat.copper
    steel = SteelParts(name="Steel", info={"role": "Prop shaft and hub, spark plugs, bolts"})
    steel.material = mat.stainless_steel
    stand = Stand(name="Stand", info={"role": "Base plate and mounting bracket"})
    stand.material = mat.aluminum
    objects = [castings, pipes, steel, stand]
    bv = BuildVolume(center=[0.0, 0.5 * (BASE_Y - 8.0 + R_ALL), -20.0],
                     size=[2.0 * R_ALL, R_ALL - BASE_Y + 16.0, 150.0])
    return objects, bv


def front_camera(bv):
    """Front-on, slightly above and to one side, as in a museum photo."""
    span = float(bv.size_val[0])
    return Camera(pos=(span * 0.42, span * 0.30, span * 1.75), target=(0.0, -14.0, 0.0))


def run_with_orbit(scene, deg_per_s=5.0, swing_deg=35.0):
    """Scene.start(), plus a slow side-to-side swing about the vertical until
    the first mouse press hands the camera to the user."""
    win, cam = scene.window, scene.camera
    buttons = [getattr(ti.ui, b) for b in ("LMB", "RMB", "MMB") if hasattr(ti.ui, b)]
    scene.precompile()
    t0 = cam.target
    p0 = cam.pos
    dx0, dz0 = p0[0] - t0[0], p0[2] - t0[2]
    orbiting, start = True, time.perf_counter()
    while win.running:
        if orbiting and any(win.is_pressed(b) for b in buttons):
            orbiting = False
        if orbiting:
            el = time.perf_counter() - start
            a = math.radians(swing_deg) * math.sin(math.radians(deg_per_s) * el / math.radians(swing_deg))
            cam.cam.position(t0[0] + dx0 * math.cos(a) - dz0 * math.sin(a), p0[1],
                             t0[2] + dx0 * math.sin(a) + dz0 * math.cos(a))
            cam._jumped = True
        cam.update(win, scene.handle_input)
        scene.render()
        scene.show()


if __name__ == "__main__":
    args = sys.argv[1:]
    mode = "fins" if "--fins" in args else "compare" if "--compare" in args else "lattice"
    engine_objects, build_volume = build_radial_engine(mode)
    renderer = Scene(
        name=f"Nine-Cylinder Radial Engine ({mode})",
        res=(1280, 720),
        camera=front_camera(build_volume),
        show_controls=True,
        objects=engine_objects,
        theme="Classic",
    )
    if "--no-orbit" in args:
        renderer.start()
    else:
        run_with_orbit(renderer)
