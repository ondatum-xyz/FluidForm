"""
Dynamic Scene — Solid vs Gyroidal Spheres
==========================================
Two spheres orbit a common centre in real time, demonstrating dynamic scene
updates on every frame:

  LEFT sphere  — solid gold, continuously rendered as-is
  RIGHT sphere — gyroid-infilled (Gyroid intersected with a sphere),
                 the internal lattice channels are visible as it rotates

The spheres travel in opposite arcs so they sweep past each other, giving
a clear side-by-side visual comparison of solid vs lattice geometry.

Dynamic updates work by modifying object center attributes directly and
calling scene.sync_objects_to_gpu() before each render.  The BVH is
rebuilt automatically whenever objects move.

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

from fluidform.Infills import Gyroid
from fluidform.Primitives import Sphere
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# ── Geometry parameters ────────────────────────────────────────────────────────
RADIUS      = 12.0      # sphere radius
ORBIT_R     = 18.0      # orbit radius from scene centre
GYROID_PERIOD    = 10.0 # gyroid cell size
GYROID_THICKNESS = 1.8  # strut thickness

# ── Solid sphere (gold) ────────────────────────────────────────────────────────
solid_sphere = Sphere(center=ti.Vector([ORBIT_R, RADIUS, 0.0]), radius=RADIUS)
solid_sphere.material = mat.gold

# ── Gyroid-infilled sphere ─────────────────────────────────────────────────────
gyroid_center = ti.Vector([-ORBIT_R, RADIUS, 0.0])
gyroid_shell  = Sphere(center=gyroid_center, radius=RADIUS)
lattice       = Gyroid(
    period=GYROID_PERIOD,
    thickness=GYROID_THICKNESS,
    center=gyroid_center,
    lattice_type='skeletal',
)
gyroid_sphere = gyroid_shell.intersection(lattice)
gyroid_sphere.material = mat.stainless_steel

# ── Scene ──────────────────────────────────────────────────────────────────────
bv = BuildVolume(center=[0, RADIUS, 0], size=[80, 40, 80])

scene = Scene(
    name         = "Dynamic Spheres",
    res          = (1280, 720),
    build_volume = bv,
    objects      = [solid_sphere, gyroid_sphere],
    show_controls= True,
)

scene.precompile()

# ── Animation loop ─────────────────────────────────────────────────────────────
t = 0.0
SPEED = 0.4   # radians per second

import time as _time
prev = _time.perf_counter()

while scene.window.running:
    now = _time.perf_counter()
    dt  = min(now - prev, 1.0 / 30.0)
    prev = now
    t += dt * SPEED

    # Orbit the solid sphere clockwise, gyroid sphere counter-clockwise
    sx =  ORBIT_R * math.cos(t)
    sz =  ORBIT_R * math.sin(t)
    gx = -ORBIT_R * math.cos(t)
    gz = -ORBIT_R * math.sin(t)

    solid_sphere.center  = ti.Vector([sx,  RADIUS, sz])
    gyroid_sphere.center = ti.Vector([gx,  RADIUS, gz])

    # Keep the gyroid lattice origin locked to its sphere centre so the
    # internal pattern moves with the shell
    lattice.center = ti.Vector([gx, RADIUS, gz])

    # Push updated positions to the GPU and rebuild the BVH
    scene.sync_objects_to_gpu()

    scene.render()
    scene.show()
