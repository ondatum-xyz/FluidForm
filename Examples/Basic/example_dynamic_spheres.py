"""
Dynamic Scene — Solid vs Gyroidal Spheres, Merging
===================================================
A solid gold sphere (below) and a gyroid-infilled sphere (above) slide toward
each other along Y, fuse into ONE smoothly blended body in the middle, then
part again.

Three scene objects:

  solid_sphere   — solid gold sphere
  gyroid_sphere  — gyroid-infilled sphere (Gyroid intersected with a sphere)
  bridge         — a custom SDF object that is *only the blend* between the
                   two: a smooth union of slightly shrunken copies of both
                   spheres.  It sits just inside their surfaces, so it is
                   invisible while they are apart and appears only as the
                   fillet / neck once they come within BLEND_K of each other.

(A gyroid sphere is already a composed CSG object, and the GPU scene format
can't chain a second boolean onto it — so the blend is its own object rather
than a union() call on the spheres.)

The bridge reads the sphere centres from a Taichi field, so animating them
needs no recompile.

Controls (standard):
  LMB drag  — orbit camera
  Scroll    — zoom
  O         — toggle auto-orbit
  R         — switch to Ray Trace mode

Run:
    python Examples/Basic/example_dynamic_spheres.py

Startup: about 6 s on a cold kernel cache, about 1 s once cached.
"""

import math
import taichi as ti

from fluidform.GeometryObject import GeometryObject
from fluidform.Infills import Gyroid
from fluidform.Primitives import Sphere
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# ── Geometry parameters ────────────────────────────────────────────────────────
RADIUS      = 12.0      # sphere radius
FAR_H       = 20.0      # half-separation along Y when fully apart
MERGE_H     = 0.45 * RADIUS   # half-separation at full merge (spheres overlap)
Y_MID       = RADIUS + FAR_H  # height of the merge point (lowest sphere rests at y=RADIUS)
BLEND_K     = 6.0       # smooth-union radius: larger = thicker, more organic neck
GYROID_PERIOD    = 8.0  # gyroid cell size (~3 cells across the sphere)
# Skeletal gyroid level set spans roughly +-1.5, so thickness must stay well
# below that: at >= 1.5 the lattice fills all space and the intersection
# degenerates into a plain solid sphere.
GYROID_THICKNESS = 0.6  # strut thickness

# ── Solid sphere (gold) ────────────────────────────────────────────────────────
solid_sphere = Sphere(center=ti.Vector([0.0, Y_MID - FAR_H, 0.0]), radius=RADIUS)
solid_sphere.material = mat.gold

# ── Gyroid-infilled sphere ─────────────────────────────────────────────────────
gyroid_center = ti.Vector([0.0, Y_MID + FAR_H, 0.0])
gyroid_shell  = Sphere(center=gyroid_center, radius=RADIUS)
lattice       = Gyroid(
    period=GYROID_PERIOD,
    thickness=GYROID_THICKNESS,
    center=gyroid_center,
    lattice_type='skeletal',
)
gyroid_sphere = gyroid_shell.intersection(lattice)
gyroid_sphere.material = mat.stainless_steel


# ── Blend bridge ───────────────────────────────────────────────────────────────
@ti.data_oriented
class BlendBridge(GeometryObject):
    """Smooth union of a solid sphere (A) and a gyroid-filled sphere (B).

    Both spheres are shrunk by `inset` so the bridge stays just inside the
    real spheres' surfaces and only shows where the smooth union adds
    material beyond them (the neck).
    """

    # Evaluate through this class's own @ti.func SDF (type_id 33).
    direct_sdf = True

    def __init__(self, radius, period, thickness, blend_k, bounds, inset=0.05, **kwargs):
        super().__init__(**kwargs)
        # World-space SDF: identity transform, bounds given in world space.
        self.center = ti.Vector([0.0, 0.0, 0.0])
        self.bounds_min, self.bounds_max = bounds
        self.radius = radius - inset
        self.freq = 2.0 * math.pi / period
        self.thickness = thickness
        self.blend_k = blend_k
        # centres[0] = solid sphere, centres[1] = gyroid sphere
        self.centres = ti.Vector.field(3, dtype=ti.f32, shape=2)

    def set_centres(self, a, b):
        self.centres[0] = a
        self.centres[1] = b

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        ca = self.centres[0]
        cb = self.centres[1]

        d_solid = (p - ca).norm() - self.radius

        # Same gyroid as `lattice` above, locked to sphere B's centre.
        d_ball = (p - cb).norm() - self.radius
        sp = (p - cb) * self.freq
        val = (ti.sin(sp.x) * ti.cos(sp.y) + ti.sin(sp.y) * ti.cos(sp.z)
               + ti.sin(sp.z) * ti.cos(sp.x))
        d_lat = 0.5 * (ti.abs(val) - self.thickness) / self.freq
        d_gyroid = self.smooth_intersection(d_ball, d_lat, 0.1)

        return self.smooth_union(d_solid, d_gyroid, self.blend_k)


_ext = RADIUS + BLEND_K
bridge = BlendBridge(
    RADIUS, GYROID_PERIOD, GYROID_THICKNESS, BLEND_K,
    bounds=((-_ext, 0.0, -_ext), (_ext, Y_MID + FAR_H + RADIUS + BLEND_K, _ext)),
)
bridge.material = mat.gold

# ── Scene ──────────────────────────────────────────────────────────────────────
bv = BuildVolume(center=[0, 35, 0], size=[60, 70, 60])

scene = Scene(
    name         = "Dynamic Spheres",
    res          = (1280, 720),
    build_volume = bv,
    objects      = [solid_sphere, gyroid_sphere, bridge],
    show_controls= True,
)

# The blend isn't a true distance bound near the lattice, so trace unrelaxed
# (the over-relaxed march can tunnel through thin walls).
scene.relaxed_tracing = False

scene.precompile()

# ── Animation loop ─────────────────────────────────────────────────────────────
t = 0.0
SPEED = 0.4   # cycles are 2*pi / SPEED seconds long

import time as _time
prev = _time.perf_counter()

while scene.window.running:
    now = _time.perf_counter()
    dt  = min(now - prev, 1.0 / 30.0)
    prev = now
    t += dt * SPEED

    # 1 = fully apart, 0 = fully merged; starts apart.
    phase = 0.5 + 0.5 * math.cos(t)
    h = MERGE_H + (FAR_H - MERGE_H) * phase

    solid_c  = ti.Vector([0.0, Y_MID - h, 0.0])
    gyroid_c = ti.Vector([0.0, Y_MID + h, 0.0])

    solid_sphere.center  = solid_c
    gyroid_sphere.center = gyroid_c
    # Keep the gyroid lattice origin locked to its sphere centre so the
    # internal pattern moves with the shell
    lattice.center = gyroid_c
    bridge.set_centres(solid_c, gyroid_c)

    # Push updated positions to the GPU and rebuild the BVH
    scene.sync_objects_to_gpu()

    scene.render()
    scene.show()
