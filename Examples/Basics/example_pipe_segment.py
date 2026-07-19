"""
ShapeKernel — Base Pipe Segment Showcase
==========================================
FluidForm equivalent of Ex_BasePipeSegmentShowCase.cs

ShapeKernel's BasePipeSegment sweeps a pipe over a partial angular range (0–π, 0–2π etc.).
FluidForm approximates this by intersecting a Pipe with a Box to clip to a sector.

Four segment variants:
  1. Full pipe (360°) — reference
  2. Half-pipe (180°) — Pipe ∩ Box clip
  3. Quarter-pipe (90°) — Pipe ∩ Box clip
  4. Thick-walled quarter-pipe — different wall thickness

Run:
    python Examples/ShapeKernel/example_pipe_segment.py
"""

import taichi as ti
import math

from fluidform.Primitives import Pipe, Box
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# 1. Full pipe (360° reference)
pipe_full = Pipe(
    center=ti.Vector([-30.0, 6.0, 0.0]),
    height=12.0,
    radius=5.0,
    thickness=1.0,
)
pipe_full.material = mat.stainless_steel

# 2. Half-pipe: Pipe ∩ half-space (positive-X half)
pos_2 = ti.Vector([-10.0, 6.0, 0.0])
pipe_2 = Pipe(center=pos_2, height=12.0, radius=5.0, thickness=1.0)
# Clip box centred to the +X side — offset so it covers exactly half the pipe
clip_2 = Box(center=pos_2 + ti.Vector([5.0, 0.0, 0.0]), bounds=ti.Vector([5.0, 7.0, 7.0]))
half_pipe = pipe_2.intersection(clip_2)
half_pipe.material = mat.copper

# 3. Quarter-pipe: Pipe ∩ first-quadrant box
pos_3 = ti.Vector([10.0, 6.0, 0.0])
pipe_3 = Pipe(center=pos_3, height=12.0, radius=5.0, thickness=1.0)
clip_3 = Box(center=pos_3 + ti.Vector([2.5, 0.0, 2.5]), bounds=ti.Vector([2.5, 7.0, 2.5]))
quarter_pipe = pipe_3.intersection(clip_3)
quarter_pipe.material = mat.gold

# 4. Thick-walled quarter-pipe
pos_4 = ti.Vector([30.0, 6.0, 0.0])
pipe_4 = Pipe(center=pos_4, height=12.0, radius=5.0, thickness=2.5)
clip_4 = Box(center=pos_4 + ti.Vector([2.5, 0.0, 2.5]), bounds=ti.Vector([2.5, 7.0, 2.5]))
thick_quarter = pipe_4.intersection(clip_4)
thick_quarter.material = mat.platinum

bv = BuildVolume(center=[0.0, 7.0, 0.0], size=[80.0, 25.0, 20.0], shape='box')
camera = Camera(pos=(0, 22, 60), target=(0, 6, 0))

scene = Scene(
    name="ShapeKernel — Pipe Segment",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[pipe_full, half_pipe, quarter_pipe, thick_quarter],
)

is_compiled = False
while scene.window.running:
    if not is_compiled:
        scene.precompile()
        is_compiled = True
    else:
        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()
