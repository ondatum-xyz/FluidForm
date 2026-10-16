"""
Point Cloud Galaxy
==================
A procedural spiral galaxy rendered with the PointCloud system: points are
generated in NumPy (logarithmic arms, centre-biased radius, scatter that
grows with distance) and uploaded in one call with `load_from_numpy`.

Key parameters (generate_galaxy):
  n_points  number of points uploaded to the GPU
  arms      spiral arm count
  radius    galaxy radius in scene units

Run:
    python Examples/Features/example_pointcloud.py

Startup: about 4 s on a cold kernel cache, under 1 s once cached.
"""

import taichi as ti
import numpy as np

from fluidform.point_cloud import PointCloud
from fluidform.scene_renderer import Scene, BuildVolume

def generate_galaxy(n_points=10000, arms=5, radius=40.0):
    """
    Generates a spiral galaxy point cloud using NumPy.
    """
    points = np.zeros((n_points, 3), dtype=np.float32)
    colors = np.zeros((n_points, 3), dtype=np.float32)
    
    # Random distribution parameters
    indices = np.arange(n_points)
    arm_idx = indices % arms
    
    # Distance from center (biased towards center for density)
    # Squaring a uniform random number [0,1] pushes distribution towards 0
    dist = (np.random.rand(n_points) ** 2) * radius
    
    # Angle with spiral winding
    angle_offset = (arm_idx / arms) * 2 * np.pi
    spiral_factor = 3.5 
    angle = (dist / radius) * spiral_factor * 2 * np.pi + angle_offset
    
    # Add noise/scatter (increases with distance)
    scatter = (dist / radius) * 4.0 + 0.5
    
    px = np.cos(angle) * dist + np.random.randn(n_points) * scatter
    pz = np.sin(angle) * dist + np.random.randn(n_points) * scatter
    
    # Thickness (bulge at center, thinner at edges)
    thickness = (1.0 - (dist / radius)) * 6.0 + 0.5
    py = np.random.randn(n_points) * thickness * 0.5
    
    points[:, 0] = px
    points[:, 1] = py
    points[:, 2] = pz
    
    # Color mapping
    # Center: Warm White/Yellow -> Edge: Cool Blue/Purple
    t = np.clip(dist / (radius * 0.9), 0.0, 1.0)
    
    c1 = np.array([1.0, 0.95, 0.8]) # Warm Center
    c2 = np.array([0.1, 0.3, 0.9])  # Blue Edge
    
    # Vectorized Linear Interpolation
    colors = c1[None, :] * (1 - t[:, None]) + c2[None, :] * t[:, None]
    
    # Add random color variation
    colors += np.random.randn(n_points, 3) * 0.05
    colors = np.clip(colors, 0.0, 1.0)
    
    return points.astype(np.float32), colors.astype(np.float32)

# --- Setup ---
# 1. Create PointCloud Object
#
# PointCloud.SDF (fluidform/point_cloud.py) is a per-point linear scan with no
# spatial acceleration structure (unlike FluidSystem, which buckets particles
# into a SpatialHash so its metaball SDF only checks nearby ones) -- every ray
# march step queries the distance to *every* point. Measured on this machine:
# ~5.7 fps at 500 points / 640x360, ~0.1 fps at 20,000. The 100,000-point
# galaxy this example used to ask for was never actually reachable -- it also
# predates issue #85, when PointCloud wasn't wired into the GPU dispatch
# tables at all and silently rendered nothing regardless of point count.
# Capped here for interactive framerates; raise it if you don't mind a slideshow.
max_pts = 500
# Default radius (0.1) reads as near-invisible dust across this galaxy's
# ~45-unit spread; sized up so 400 points still read as a cloud, not dots.
pc = PointCloud(max_points=max_pts, theme_color=(1.0, 0.9, 0.75), radius=1.5)

# 2. Generate Data
#
# generate_galaxy's per-point color gradient (warm center -> blue edge) is
# computed and uploaded below, but the SDF-based renderer has no per-point
# color path -- type_id=33 dispatch (see SceneRenderer._is_grid_backed) shades
# the whole object from its single `material.color` (set via theme_color
# above), the same as every other primitive. `cols` only feeds the colors
# field GGUI's direct particle-draw path would use, which this project's
# RT/raster pipeline never calls for PointCloud. Kept anyway since load_from_numpy
# accepts it for free and a per-point color path may exist someday.
print(f"Generating Galaxy with {max_pts} points...")
pts, cols = generate_galaxy(n_points=max_pts, radius=45.0)
pc.load_from_numpy(pts, cols)

# 3. Define Build Volume (Visual reference)
bv = BuildVolume(center=[0.0, 0.0, 0.0], size=[100.0, 40.0, 100.0], shape='box')
bv.bbox_alpha = 0.05 # Subtle bounding box

renderer = Scene(
    name="PointCloud Galaxy", 
    res=(1280, 720), 
    build_volume=bv, 
    show_controls=True,
    theme="Dark",
    objects=[pc]
)

# Customize scene for space look
renderer.show_floor = False
renderer.active_theme_bg = ti.Vector([0.01, 0.01, 0.03]) 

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