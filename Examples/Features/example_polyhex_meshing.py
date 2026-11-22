"""
PolyHex Volume Meshing
=======================
Converts an implicit SDF into a hybrid hex/polyhedral volume mesh via
PolyHexGrid: hex cells fill the solid core, boundary voxels are classified
as poly cells, and the result is rendered as a wireframe so the cell
topology is visible.

Run:
    python Examples/Features/example_polyhex_meshing.py

Startup: about 5 s (the wireframe's distance grid bakes on the GPU; about 75 s
without one, where it bakes in NumPy); the volume meshing itself takes about a second.
"""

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
sdf = Sphere(center=(0, 0, 0), radius=15.0)

# 3. Optimize Grid (Snap Vertices)
print("Optimizing Grid Vertices...")
grid.init_vertices()
grid.snap_vertices(sdf)

# 4. Generate Volume Mesh
print("Classifying Voxels...")
grid.generate_poly_hex_volume(sdf)

# 5. Count and Extract Visualization Data
n_hex, n_poly, n_layer = grid.count_voxels()
print(f"Generated {n_hex} Hex Cells (Core), {n_layer} Layer Cells, and {n_poly} Poly Cells (Boundary).")

# The 12 edges of every cell, consecutive rows a segment (colours by cell class, unused here).
verts, cols = grid.extract_visualization_lines()
# Neighbouring cells share edges (an inner edge is listed up to four times):
# keep each once, which leaves the wireframe unchanged and bakes it faster.
ends = np.round(np.asarray(verts, np.float64).reshape(-1, 2, 3), 5)
diff = ends[:, 0] - ends[:, 1]
first = np.argmax(diff != 0.0, axis=1)
flip = diff[np.arange(len(diff)), first] > 0.0
ends = np.where(flip[:, None, None], ends[:, ::-1], ends)
verts = np.unique(ends.reshape(-1, 6), axis=0).reshape(-1, 3).astype(np.float32)
n_lines = len(verts) // 2

# 6. Visualization
bv = BuildVolume(center=[0, 0, 0], size=[40, 40, 40])

# Built before the Scene: grid-backed objects such as LineSegments are
# collected in Scene.__init__, so appending to scene.objects later fails.
objects = []
if n_lines > 0:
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

