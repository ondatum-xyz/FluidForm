"""
ShapeKernel — Lattice Manifold Showcase
=========================================
FluidForm equivalent of Ex_LatticeManifoldShowCase.cs

A "manifold" lattice is a surface-like thin-walled structure (membrane),
in contrast to a volumetric infill. ShapeKernel's LatticeManifold controls
overhang angle for printability.

FluidForm provides GyroidShell and other TPMS types in shell/sheet mode
as exact equivalents — constant-wall-thickness membranes following a minimal surface.

Four manifold variants:
  1. GyroidShell in a box — symmetric two-sided gyroid membrane
  2. FischerKoch shell — six-fold symmetry TPMS manifold
  3. SplitP shell — alternating topology manifold
  4. Cylindrical GyroidShell — Gyroid membrane in cylindrical coordinates
     (concentric tubular channels)

Run:
    python Examples/ShapeKernel/example_lattice_manifold.py
"""

import taichi as ti

from fluidform.Primitives import Box, Cylinder
from fluidform.Infills import GyroidShell, FischerKoch, SplitP
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# 1. GyroidShell in a box (Cartesian)
pos_1 = ti.Vector([-30.0, 6.0, 0.0])
box_1 = Box(center=pos_1, bounds=ti.Vector([7.0, 6.0, 7.0]))
shell_1 = GyroidShell(period=8.0, thickness=0.5, center=pos_1)
manifold_1 = box_1.intersection(shell_1)
manifold_1.material = mat.stainless_steel

# 2. FischerKoch shell in a box — six-fold symmetry
pos_2 = ti.Vector([-10.0, 6.0, 0.0])
box_2 = Box(center=pos_2, bounds=ti.Vector([7.0, 6.0, 7.0]))
shell_2 = FischerKoch(period=8.0, thickness=0.5, center=pos_2, lattice_type='sheet')
manifold_2 = box_2.intersection(shell_2)
manifold_2.material = mat.copper

# 3. SplitP shell — alternating split-P topology
pos_3 = ti.Vector([10.0, 6.0, 0.0])
box_3 = Box(center=pos_3, bounds=ti.Vector([7.0, 6.0, 7.0]))
shell_3 = SplitP(period=8.0, thickness=0.5, center=pos_3, lattice_type='sheet')
manifold_3 = box_3.intersection(shell_3)
manifold_3.material = mat.gold

# 4. Cylindrical GyroidShell — concentric tubular manifold
pos_4 = ti.Vector([30.0, 6.0, 0.0])
cyl_4 = Cylinder(radius=7.0, height=12.0, center=pos_4)
shell_4 = GyroidShell(period=5.0, thickness=0.5, center=pos_4).set_cylindrical()
manifold_4 = cyl_4.intersection(shell_4)
manifold_4.material = mat.platinum

bv = BuildVolume(center=[0.0, 7.0, 0.0], size=[80.0, 22.0, 22.0], shape='box')
camera = Camera(pos=(0, 22, 60), target=(0, 6, 0))

scene = Scene(
    name="ShapeKernel — Lattice Manifold",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[manifold_1, manifold_2, manifold_3, manifold_4],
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
