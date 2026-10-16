"""
PolyHex Volume Meshing
=======================
Converts an implicit SDF into a hybrid hex/polyhedral volume mesh via
PolyHexGrid: hex cells fill the solid core, boundary voxels are classified
as poly cells, and the result is rendered as a wireframe so the cell
topology is visible.

Run:
    python Examples/Features/example_polyhex_meshing.py

Startup: about 100 s on every run — the volume meshing runs before the window opens.
"""

import taichi as ti
import os
import numpy as np

from fluidform.scene_renderer import Scene, BuildVolume
from fluidform.primitives import Sphere
from fluidform.primitives import LineSegments
from fluidform.assets.themes import themes
from fluidform.poly_hex_grid import PolyHexGrid

print("--- PolyHexCore Volume Meshing Example ---")

# 1. Setup Grid
grid = PolyHexGrid(res=(64, 64, 64), bounds_min=(-20, -20, -20), bounds_max=(20, 20, 20))
grid.set_theme_colors(themes["Classic"])

# 2. Define Implicit Object (SDF)
sdf = Sphere(center=ti.Vector([0, 0, 0]), radius=15.0)

# 3. Optimize Grid (Snap Vertices)
print("Optimizing Grid Vertices...")
grid.init_vertices()
grid.snap_vertices(sdf)

# 4. Generate Volume Mesh
print("Classifying Voxels...")
grid.generate_poly_hex_volume(sdf)

# 5. Count and Extract Visualization Data
voxel_counters = ti.field(dtype=ti.i32, shape=3)
voxel_counters.fill(0)
grid.count_voxels(voxel_counters)

n_hex = voxel_counters[0]
n_poly = voxel_counters[1]
n_layer = voxel_counters[2]
print(f"Generated {n_hex} Hex Cells (Core), {n_layer} Layer Cells, and {n_poly} Poly Cells (Boundary).")

n_total_voxels = n_hex + n_poly + n_layer
if n_total_voxels > 0:
    max_lines = n_total_voxels * 12
    line_vertices = ti.Vector.field(3, dtype=ti.f32, shape=max_lines * 2)
    line_colors = ti.Vector.field(3, dtype=ti.f32, shape=max_lines * 2)
    line_counter = ti.field(dtype=ti.i32, shape=1)
    line_counter.fill(0)

    grid.extract_visualization_lines(line_vertices, line_colors, line_counter)
    n_lines = line_counter[0]
else:
    n_lines = 0

# 6. Visualization
bv = BuildVolume(center=[0, 0, 0], size=[40, 40, 40])

# Built before the Scene: grid-backed objects such as LineSegments are
# collected in Scene.__init__, so appending to scene.objects later fails.
objects = []
if n_lines > 0:
    verts = line_vertices.to_numpy()[:n_lines*2]
    indices = np.arange(n_lines * 2).reshape(-1, 2)

    # Use a flat orange color for the wireframe
    objects.append(LineSegments(verts, indices, thickness=0.1, color=(0.9, 0.4, 0.1)))

scene = Scene(name="PolyHex Volume Visualization",
              res=(1280, 720),
              objects=objects,
              build_volume=bv,
              show_controls=True,
              theme="Classic")

# Boilerplate for the execution loop
# --- Setup ---
is_compiled = False

while scene.window.running:
    if not is_compiled:
        scene.precompile()
        is_compiled = True
    else:
        # 3. Normal high-speed rendering
        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()

