"""
Surface Noise
=============
`surface_roughen(scale, magnitude, octaves)` displaces a shape's surface
with fractal (fBm) noise: a cast, sand-blasted or weathered finish, with no
texture maps and no extra geometry. It wraps the object's SDF in place and
returns the object, so it stacks with other modifiers.

  scale      noise frequency: higher = finer grain
  magnitude  displacement depth, in mm
  octaves    layers of ever finer detail on top of each other

Layout (2 rows, back to front):

  Back row  — the same sphere five ways: plain · gentle · deep · fine grain
              · one octave (smooth lumps only)
  Front row — on parts: a sand-cast block · a fine-grained bar
              · a twisted, then roughened, pillar (modifiers stack)

The noise only ever pushes the surface inward, so roughening also shrinks
a shape slightly. Keep magnitudes moderate: deep noise stretches the
distance field and the ray marcher can overstep. On glass, a little
roughening reads as frosted glass in Ray Trace mode.

Run:
    python Examples/Basic/example_noise.py

Startup: about 8 s on a cold kernel cache, about 1 s once cached.
"""

import taichi as ti

from fluidform.primitives import Box, Sphere, Cylinder
from fluidform.scene_renderer import Scene, BuildVolume, Camera
from fluidform.assets.library import MaterialsLibrary

mat = MaterialsLibrary()

# ── Back row — one sphere, five settings ────────────────────────────────────
R = 5.0
settings = [
    None,                                         # untouched, for reference
    dict(scale=0.4, magnitude=0.4, octaves=4),    # gentle, broad bumps
    dict(scale=0.4, magnitude=1.2, octaves=4),    # same pattern, deeper
    dict(scale=1.5, magnitude=0.3, octaves=4),    # fine grain (cast, sand-blasted)
    dict(scale=0.4, magnitude=1.2, octaves=1),    # one octave: smooth lumps only
]
back = []
for x, s in zip([-32.0, -16.0, 0.0, 16.0, 32.0], settings):
    ball = Sphere(center=ti.Vector([x, R, -12.0]), radius=R)
    if s:
        ball.surface_roughen(**s)
    ball.material = mat.copper
    back.append(ball)

# ── Front row — on parts ────────────────────────────────────────────────────
# A sand-cast block: fine grain, shallow.
block = Box(center=ti.Vector([-24.0, 4.0, 14.0]), bounds=ti.Vector([7.0, 4.0, 5.0]))
block.surface_roughen(scale=1.2, magnitude=0.25, octaves=4)
block.material = mat.aluminum

# A bar with a finer, rougher finish, lying on the plate.
bar = Cylinder(center=ti.Vector([0.0, 3.0, 14.0]), radius=3.0, height=16.0,
               orientation=ti.Vector([0.0, 0.0, 0.7071, 0.7071]))     # axis along x
bar.surface_roughen(scale=2.5, magnitude=0.15, octaves=3)
bar.material = mat.stainless_steel

# Modifiers stack, applied in order: twist the pillar about its own vertical
# axis (see example_transforms.py), then roughen the twisted surface.
pillar = Box(center=ti.Vector([24.0, 8.0, 14.0]), bounds=ti.Vector([3.0, 8.0, 3.0]))
pillar.apply_twist(0.12, axis=1).surface_roughen(scale=0.8, magnitude=0.3)
pillar.material = mat.bronze
front = [block, bar, pillar]

# ── Scene ───────────────────────────────────────────────────────────────────
scene = Scene(
    name="Surface Noise",
    res=(1280, 720),
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[84.0, 20.0, 44.0], shape='box'),
    camera=Camera(pos=(0.0, 60.0, 64.0), target=(0.0, 1.0, 3.0)),
    show_controls=True,
    objects=back + front,
)

scene.start()
