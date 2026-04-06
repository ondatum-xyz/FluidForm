"""
ShapeKernel — Lattice Pipe Showcase
=====================================
FluidForm equivalent of Ex_LatticePipeShowCase.cs

A pipe (hollow cylinder shell) infilled with a TPMS lattice — the standard
approach for AM cooling channels, heat exchangers, and structural tubes.

ShapeKernel's LatticePipe uses explicit lattice nodes and beams along a pipe path.
FluidForm uses TPMS intersection: Pipe ∩ TPMS — mathematically smoother and O(1) GPU cost.

Four variants:
  1. Pipe ∩ Gyroid skeletal (struts fill the pipe wall volume)
  2. Pipe ∩ SchwarzP skeletal (different strut topology)
  3. Pipe ∩ GridLattice skeletal (orthogonal beam network)
  4. Pipe ∩ Gyroid sheet (thin-walled labyrinthine channels inside pipe)

Run:
    python Examples/ShapeKernel/example_lattice_pipe.py
"""

import taichi as ti

from fluidform.Primitives import Pipe
from fluidform.Infills import Gyroid, SchwarzP, GridLattice
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# 1. Pipe ∩ Gyroid skeletal
pos_1 = ti.Vector([-30.0, 6.0, 0.0])
pipe_1 = Pipe(center=pos_1, height=12.0, radius=5.0, thickness=3.0)
gyroid_1 = Gyroid(period=6.0, thickness=0.8, center=pos_1, lattice_type='skeletal')
lattice_pipe_1 = pipe_1.intersection(gyroid_1)
lattice_pipe_1.material = mat.copper

# 2. Pipe ∩ SchwarzP skeletal
pos_2 = ti.Vector([-10.0, 6.0, 0.0])
pipe_2 = Pipe(center=pos_2, height=12.0, radius=5.0, thickness=3.0)
schwarz_2 = SchwarzP(period=6.0, thickness=0.8, center=pos_2, lattice_type='skeletal')
lattice_pipe_2 = pipe_2.intersection(schwarz_2)
lattice_pipe_2.material = mat.stainless_steel

# 3. Pipe ∩ GridLattice skeletal (orthogonal beam network)
pos_3 = ti.Vector([10.0, 6.0, 0.0])
pipe_3 = Pipe(center=pos_3, height=12.0, radius=5.0, thickness=3.0)
grid_3 = GridLattice(period=4.0, thickness=0.5, center=pos_3, lattice_type='skeletal')
lattice_pipe_3 = pipe_3.intersection(grid_3)
lattice_pipe_3.material = mat.gold

# 4. Pipe ∩ Gyroid sheet (thin-walled labyrinthine channels)
pos_4 = ti.Vector([30.0, 6.0, 0.0])
pipe_4 = Pipe(center=pos_4, height=12.0, radius=5.0, thickness=3.5)
gyroid_4 = Gyroid(period=5.0, thickness=0.4, center=pos_4, lattice_type='sheet')
lattice_pipe_4 = pipe_4.intersection(gyroid_4)
lattice_pipe_4.material = mat.cyan_glass

bv = BuildVolume(center=[0.0, 7.0, 0.0], size=[80.0, 22.0, 18.0], shape='box')
camera = Camera(pos=(0, 22, 60), target=(0, 6, 0))

scene = Scene(
    name="ShapeKernel — Lattice Pipe",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[lattice_pipe_1, lattice_pipe_2, lattice_pipe_3, lattice_pipe_4],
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
