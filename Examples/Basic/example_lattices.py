"""
TPMS Lattice Showcase
=====================
Every built-in Triply Periodic Minimal Surface (TPMS) infill plus the main
coordinate-warping and container tricks, laid out in a 4x4 grid.

Layout (back to front):

  Row 1 — Skeletal core:    Gyroid · SchwarzP · SchwarzD · GridLattice
  Row 2 — Sheet / new TPMS: Gyroid sheet · SchwarzD sheet · FischerKoch · SplitP
  Row 3 — Novel containers: GyroidShell (box) · Sphere ∩ Gyroid sheet
                            · Torus ∩ Gyroid · Pipe ∩ Gyroid
  Row 4 — Warping + node:   Cylindrical Gyroid · Cylindrical GyroidShell
                            · Polar Gyroid (sphere) · Explicit node + beam lattice

Skeletal lattices are thickened strut networks; sheet lattices are thin walls
carved out of the minimal surface itself (two interpenetrating volumes);
shells (GyroidShell) are constant-thickness membranes following the surface.
The explicit node-beam lattice in row 4 is the classical approach — shown
alongside the TPMS versions for comparison.

Best viewed in Ray Trace mode for full PBR reflection/refraction.

Run:
    python Examples/Basic/example_lattices.py

Startup: about 20 s on a cold kernel cache, about 1 s once cached.
"""

import math

import taichi as ti

from fluidform.Primitives import Box, Cylinder, Sphere, Torus, Pipe, Capsule
from fluidform.Infills import (
    Gyroid, SchwarzP, SchwarzD, GridLattice,
    FischerKoch, SplitP, GyroidShell,
)
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

mat_lib = MaterialsLibrary()

# Grid: x in {-30, -10, 10, 30}, z in {-30, -10, 10, 30}, y = 5
Y = 5.0
BOX_BOUNDS = ti.Vector([7.0, 7.0, 7.0])  # shared half-extents for Row 1 & 2

def _box_at(x, z):
    c = ti.Vector([x, Y, z])
    return c, Box(center=c, bounds=BOX_BOUNDS)

# ── Row 1 — Skeletal core TPMS (thickened struts) ───────────────────────────
# thickness must stay well under each surface's level-set amplitude or the
# "skeletal" |val| - thickness carve never goes positive and the box renders
# as fully solid. Amplitudes: Gyroid max|val|=1.5, SchwarzD max|val|=sqrt(2)
# ~=1.414, SchwarzP max|val|=3.0 — the old thickness=1.5 met or exceeded the
# first two (100% solid fill) and left SchwarzP at ~76% solid.
c, container = _box_at(-30.0, -30.0)
gyroid_skel = Gyroid(period=10.0, thickness=0.6, center=c, lattice_type='skeletal')
row1_gyroid = container.intersection(gyroid_skel)
row1_gyroid.material = mat_lib.copper

c, container = _box_at(-10.0, -30.0)
schwarz_p_skel = SchwarzP(period=10.0, thickness=0.7, center=c, lattice_type='skeletal')
row1_schwarz_p = container.intersection(schwarz_p_skel)
row1_schwarz_p.material = mat_lib.stainless_steel

c, container = _box_at(10.0, -30.0)
schwarz_d_skel = SchwarzD(period=10.0, thickness=0.5, center=c, lattice_type='skeletal')
row1_schwarz_d = container.intersection(schwarz_d_skel)
row1_schwarz_d.material = mat_lib.gold

c, container = _box_at(30.0, -30.0)
grid_skel = GridLattice(period=5.0, thickness=0.5, center=c)
row1_grid = container.intersection(grid_skel)
row1_grid.material = mat_lib.bronze

# ── Row 2 — Sheet TPMS + new types (thin-walled labyrinths) ─────────────────
c, container = _box_at(-30.0, -10.0)
gyroid_sheet = Gyroid(period=12.0, thickness=0.5, center=c, lattice_type='sheet')
row2_gyroid = container.intersection(gyroid_sheet)
row2_gyroid.material = mat_lib.red_glass

c, container = _box_at(-10.0, -10.0)
schwarz_d_sheet = SchwarzD(period=12.0, thickness=0.5, center=c, lattice_type='sheet')
row2_schwarz_d = container.intersection(schwarz_d_sheet)
row2_schwarz_d.material = mat_lib.blue_glass

c, container = _box_at(10.0, -10.0)
# Skeletal (|val| < t) rather than sheet (val < t): the sheet form fills ~75% of
# the cube at t=0.5 and reads as a block with holes; skeletal at t=0.3 is a
# ~30%-solid open lattice following the surface.
fischer_koch = FischerKoch(period=10.0, thickness=0.3, center=c, lattice_type='skeletal')
row2_fischer_koch = container.intersection(fischer_koch)
row2_fischer_koch.material = mat_lib.cyan_glass

c, container = _box_at(30.0, -10.0)
split_p = SplitP(period=10.0, thickness=0.5, center=c, lattice_type='sheet')
row2_split_p = container.intersection(split_p)
row2_split_p.material = mat_lib.green_glass

# ── Row 3 — Novel containers (non-box topology) ─────────────────────────────

# GyroidShell — constant-thickness membrane (not a skeletal strut, not a sheet)
c, container = _box_at(-30.0, 10.0)
shell = GyroidShell(period=8.0, thickness=0.5, center=c)
row3_shell = container.intersection(shell)
row3_shell.material = mat_lib.platinum

# Sphere ∩ Gyroid sheet — canonical implicit-AM showcase
c = ti.Vector([-10.0, Y, 10.0])
sphere_container = Sphere(center=c, radius=7.0)
row3_sphere_gyroid = sphere_container.intersection(
    Gyroid(period=8.0, thickness=0.4, center=c, lattice_type='sheet')
)
row3_sphere_gyroid.material = mat_lib.cyan_glass

# Torus ∩ Gyroid skeletal — lattice on a genus-1 surface
c = ti.Vector([10.0, Y, 10.0])
torus_container = Torus(center=c, tx=5.5, ty=2.0)
row3_torus_gyroid = torus_container.intersection(
    Gyroid(period=5.0, thickness=0.5, center=c, lattice_type='skeletal')
)
row3_torus_gyroid.material = mat_lib.copper

# Pipe ∩ Gyroid skeletal — hollow-cylinder wall lattice (typical AM cooling channel)
c = ti.Vector([30.0, Y, 10.0])
pipe_container = Pipe(center=c, height=12.0, radius=5.0, thickness=3.0)
row3_pipe_gyroid = pipe_container.intersection(
    Gyroid(period=5.0, thickness=0.5, center=c, lattice_type='skeletal')
)
row3_pipe_gyroid.material = mat_lib.gold

# ── Row 4 — Coordinate warping + explicit node-beam lattice ─────────────────

# Cylindrical Gyroid — Gyroid axes mapped to (radius, angle, height)
c = ti.Vector([-30.0, Y, 30.0])
cyl_container_1 = Cylinder(center=c, radius=7.0, height=14.0)
cyl_gyroid = Gyroid(period=4.0, thickness=0.5, center=c).set_cylindrical()
row4_cyl_gyroid = cyl_container_1.intersection(cyl_gyroid)
row4_cyl_gyroid.material = mat_lib.orange_glass

# Cylindrical GyroidShell — concentric tubular membrane
c = ti.Vector([-10.0, Y, 30.0])
cyl_container_2 = Cylinder(center=c, radius=7.0, height=14.0)
cyl_shell = GyroidShell(period=4.0, thickness=0.5, center=c).set_cylindrical()
row4_cyl_shell = cyl_container_2.intersection(cyl_shell)
row4_cyl_shell.material = mat_lib.platinum

# Polar Gyroid — Gyroid in spherical coordinates (onion-like concentric shells)
c = ti.Vector([10.0, Y, 30.0])
polar_sphere = Sphere(center=c, radius=7.0)
polar_gyroid = Gyroid(period=3.0, thickness=0.5, center=c).set_polar()
row4_polar_gyroid = polar_sphere.intersection(polar_gyroid)
row4_polar_gyroid.material = mat_lib.yellow_glass

# Explicit node + beam lattice — 2x2x2 cubic cage, 8 spheres + 12 capsules.
# Shown alongside the TPMS versions for comparison: classical approach,
# but mesh cost scales O(nodes + beams) rather than O(1) on the GPU.
_NODE_CENTER = ti.Vector([30.0, Y, 30.0])
_NODE_PITCH  = 5.0
_NODE_R      = 0.6
_BEAM_R      = 0.35
_AXIS_X_Q = ti.Vector([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)])  # rot +90° about Z
_AXIS_Z_Q = ti.Vector([math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)])  # rot +90° about X

_node_beam_objects = []
_node_mat = mat_lib.stainless_steel

for ix in range(2):
    for iy in range(2):
        for iz in range(2):
            offset = ti.Vector([
                (ix - 0.5) * _NODE_PITCH,
                (iy - 0.5) * _NODE_PITCH,
                (iz - 0.5) * _NODE_PITCH,
            ])
            node = Sphere(center=_NODE_CENTER + offset, radius=_NODE_R)
            node.material = _node_mat
            _node_beam_objects.append(node)

_beam_len = _NODE_PITCH - 2 * _NODE_R
for ix in range(2):
    for iy in range(2):
        for iz in range(2):
            base = _NODE_CENTER + ti.Vector([
                (ix - 0.5) * _NODE_PITCH,
                (iy - 0.5) * _NODE_PITCH,
                (iz - 0.5) * _NODE_PITCH,
            ])
            if ix == 0:  # +X beam
                mid = base + ti.Vector([_NODE_PITCH * 0.5, 0.0, 0.0])
                b = Capsule(center=mid, height=_beam_len, radius=_BEAM_R,
                            orientation=_AXIS_X_Q)
                b.material = _node_mat
                _node_beam_objects.append(b)
            if iy == 0:  # +Y beam (Capsule's default orientation is Y-axis)
                mid = base + ti.Vector([0.0, _NODE_PITCH * 0.5, 0.0])
                b = Capsule(center=mid, height=_beam_len, radius=_BEAM_R)
                b.material = _node_mat
                _node_beam_objects.append(b)
            if iz == 0:  # +Z beam
                mid = base + ti.Vector([0.0, 0.0, _NODE_PITCH * 0.5])
                b = Capsule(center=mid, height=_beam_len, radius=_BEAM_R,
                            orientation=_AXIS_Z_Q)
                b.material = _node_mat
                _node_beam_objects.append(b)

# ── Scene ───────────────────────────────────────────────────────────────────
bv = BuildVolume(center=[0.0, 25.0, 0.0], size=[90.0, 60.0, 80.0], shape='box')

all_objects = [
    row1_gyroid, row1_schwarz_p, row1_schwarz_d, row1_grid,
    row2_gyroid, row2_schwarz_d, row2_fischer_koch, row2_split_p,
    row3_shell, row3_sphere_gyroid, row3_torus_gyroid, row3_pipe_gyroid,
    row4_cyl_gyroid, row4_cyl_shell, row4_polar_gyroid,
    *_node_beam_objects,
]

renderer = Scene(
    name="Lattice Showcase",
    res=(1280, 720),
    build_volume=bv,
    show_controls=True,
    objects=all_objects,
)

is_compiled = False
while renderer.window.running:
    if not is_compiled:
        renderer.precompile()
        is_compiled = True
    else:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()
