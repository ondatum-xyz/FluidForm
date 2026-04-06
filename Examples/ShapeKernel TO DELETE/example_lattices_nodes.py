"""
ShapeKernel — Basic Lattices (Node + Beam)
===========================================
FluidForm equivalent of Ex_BasicLattices.cs

ShapeKernel builds explicit node-beam lattices: spheres at junctions, capsules for struts.
FluidForm can replicate this with SDF unions, and offers TPMS as a higher-order alternative.

Two approaches shown side by side:
  Left  — Explicit node-beam lattice (3×3×3 grid of spheres + connecting capsules)
  Right — TPMS GridLattice (equivalent skeletal topology, mathematically smooth)

Note: For AM design, TPMS lattices (right) are generally preferred — no sharp junctions,
predictable mechanical properties, and O(1) GPU evaluation regardless of node count.

Run:
    python Examples/ShapeKernel/example_lattices_nodes.py
"""

import math
import taichi as ti

from fluidform.Primitives import Sphere, Capsule, Box
from fluidform.Infills import GridLattice, Gyroid
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

# ── Left: Explicit node-beam lattice ──────────────────────────────────────────
# 3×3×3 cubic grid: 27 nodes, 54 struts (3 axes × 18 pairs)
OFFSET = ti.Vector([-18.0, 0.0, 0.0])
NODE_SPACING = 5.0
NODE_R = 0.6
BEAM_R = 0.3

nodes = []
for ix in range(3):
    for iy in range(3):
        for iz in range(3):
            c = OFFSET + ti.Vector([
                (ix - 1) * NODE_SPACING,
                iy * NODE_SPACING + 3.0,
                (iz - 1) * NODE_SPACING,
            ])
            n = Sphere(center=c, radius=NODE_R)
            n.material = mat.stainless_steel
            nodes.append(n)

beams = []
for ix in range(3):
    for iy in range(3):
        for iz in range(3):
            base = OFFSET + ti.Vector([
                (ix - 1) * NODE_SPACING,
                iy * NODE_SPACING + 3.0,
                (iz - 1) * NODE_SPACING,
            ])
            # X-direction beam
            if ix < 2:
                end = base + ti.Vector([NODE_SPACING, 0.0, 0.0])
                mid = (base + end) * 0.5
                b = Capsule(height=NODE_SPACING - 2 * NODE_R, radius=BEAM_R, center=mid,
                            orientation=ti.Vector([0.0, 0.0, math.sin(math.pi/4), math.cos(math.pi/4)]))
                b.material = mat.stainless_steel
                beams.append(b)
            # Y-direction beam
            if iy < 2:
                end = base + ti.Vector([0.0, NODE_SPACING, 0.0])
                mid = (base + end) * 0.5
                b = Capsule(height=NODE_SPACING - 2 * NODE_R, radius=BEAM_R, center=mid)
                b.material = mat.stainless_steel
                beams.append(b)
            # Z-direction beam
            if iz < 2:
                end = base + ti.Vector([0.0, 0.0, NODE_SPACING])
                mid = (base + end) * 0.5
                b = Capsule(height=NODE_SPACING - 2 * NODE_R, radius=BEAM_R, center=mid,
                            orientation=ti.Vector([math.sin(math.pi/4), 0.0, 0.0, math.cos(math.pi/4)]))
                b.material = mat.stainless_steel
                beams.append(b)

# ── Right: TPMS GridLattice (skeletal) in a bounding box ──────────────────────
pos_r = ti.Vector([18.0, 6.5, 0.0])
container = Box(center=pos_r, bounds=ti.Vector([7.0, 6.5, 7.0]))
grid = GridLattice(period=4.5, thickness=0.4, center=pos_r, lattice_type='skeletal')
tpms_lattice = container.intersection(grid)
tpms_lattice.material = mat.copper

# ── Scene ──────────────────────────────────────────────────────────────────────
all_objects = nodes + beams + [tpms_lattice]

bv = BuildVolume(center=[0.0, 7.0, 0.0], size=[50.0, 25.0, 25.0], shape='box')
camera = Camera(pos=(0, 25, 55), target=(0, 7, 0))

scene = Scene(
    name="ShapeKernel — Lattice Nodes & Beams",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=all_objects,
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
