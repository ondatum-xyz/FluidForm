"""
Field-Driven Infill
===================
Demonstrates spatially-varying lattice infill density using a point cloud field.

A PointCloudField bakes a Gaussian RBF density from a set of 3D points into a
voxel grid. That density field is then used to modulate the thickness of a
Gyroid infill — thin near field sources, thick away from them.

Practical use: reinforce 3D-printed parts only where stress concentrators or
attachment points demand it, with smooth transitions to open lattice regions.

Run:
    python Examples/Features/example_field_infill.py

Startup: about 20 s on a cold kernel cache, about 1 s once cached.
"""

import taichi as ti
import numpy as np

from fluidform.point_cloud import PointCloud
from fluidform.field import PointCloudField
from fluidform.infills import Gyroid
from fluidform.primitives import Box
from fluidform.scene_renderer import Scene, BuildVolume
from fluidform.assets.library import MaterialsLibrary

# 1. Setup Point Cloud Data
# We create a cloud of points that will define the "density" of our structure
max_pts = 500
pc = PointCloud(max_points=max_pts, center=(0, 0, 0))

# Generate a random cluster of points in the center (Gaussian distribution)
# This creates a dense core and sparse edges
print(f"Generating {max_pts} points...")
np_pts = np.random.randn(max_pts, 3).astype(np.float32) * 12.0

# Color based on distance for visualization
dists = np.linalg.norm(np_pts, axis=1)
colors = np.zeros((max_pts, 3), dtype=np.float32)

# Map distance to color (Red center -> Blue edge)
t = np.clip(dists / 30.0, 0.0, 1.0)
colors[:, 0] = 1.0 - t # Red
colors[:, 1] = 0.2     # Green
colors[:, 2] = t       # Blue

pc.load_from_numpy(np_pts, colors)

# 2. Setup Field
# The field bounds should cover the area where we want the infill
res = (64, 64, 64)
bounds_min = (-40.0, -40.0, -40.0)
bounds_max = (40.0, 40.0, 40.0)

# Sigma controls the influence radius of each point. 
# Larger sigma = smoother transitions but less detail.
pc_field = PointCloudField(res=res, bounds_min=bounds_min, bounds_max=bounds_max, sigma=3.0)

# 3. Pre-compute the field
# This uses the Spatial Hash Grid to efficiently splat 50k points into the voxel grid
print("Updating Field (Spatial Hash Grid)...")
pc_field.update_field(pc.points, pc.current_count[None])
print("Field Updated.")

# 4. Create the Geometry
mat_lib = MaterialsLibrary()

# Container Box
container = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([25.0, 25.0, 25.0]))

# Field-Driven Gyroid
# Base thickness is 0.5. The field will modulate this multiplier.
# High density areas (center) -> Thicker struts
# Low density areas (edges) -> Thinner struts
gyroid = Gyroid(period=8.0, thickness=0.5, center=ti.Vector([0.0, 0.0, 0.0]))
gyroid.set_field_driven()

# Intersection: The Gyroid exists only inside the Box
obj = container.intersection(gyroid)
obj.material = mat_lib.platinum

# 5. Render
bv = BuildVolume(center=[0.0, 0.0, 0.0], size=[60.0, 60.0, 60.0])

renderer = Scene(
    name="Field Driven Infill", 
    res=(1280, 720), 
    objects=[obj, pc], # Render both the object and the source point cloud
    build_volume=bv,
    field=pc_field, # Pass the field to the renderer for sampling
    show_controls=True,
    theme="Classic"
)

# Enable Volumetric Field
renderer.show_field_volumetric[None] = 1

# Boilerplate for the execution loop
# --- Setup ---
is_compiled = False

while renderer.window.running:
    if not is_compiled:
        renderer.precompile()
        is_compiled = True
    else:
        # 3. Normal high-speed rendering
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()