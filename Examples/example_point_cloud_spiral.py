import sys
import os
import taichi as ti
import numpy as np

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PointCloud import PointCloud
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Taichi
# ti.init(arch=ti.gpu) # Already initialized in SceneRenderer

# Initialize Materials
mat_lib = MaterialsLibrary()

# --- Point Cloud Generation ---
num_points = 500
points_np = np.zeros((num_points, 3), dtype=np.float32)
colors_np = np.zeros((num_points, 3), dtype=np.float32)

# Generate a Galaxy-like spiral
for i in range(num_points):
    # Radius
    r = np.random.uniform(0.0, 20.0)
    # Angle (spiral)
    theta = r * 0.5 + np.random.uniform(0.0, np.pi * 2.0) if i % 2 == 0 else r * 0.5 + np.pi
    
    # Add some noise
    x = r * np.cos(theta) + np.random.normal(0, 0.5)
    z = r * np.sin(theta) + np.random.normal(0, 0.5)
    y = np.random.normal(0, 1.0) * (1.0 - r/25.0) # Thinner at edges
    
    points_np[i] = [x, y, z]
    
    # Color based on radius
    t = r / 20.0
    c1 = np.array([0.2, 0.5, 1.0]) # Blue center
    c2 = np.array([1.0, 0.2, 0.5]) # Reddish outer
    colors_np[i] = c1 * (1.0 - t) + c2 * t

# Create PointCloud Object
# Define bounds slightly larger than generation area
pc = PointCloud(grid_res=128, 
                bounds_min=ti.Vector([-25.0, -10.0, -25.0]), 
                bounds_max=ti.Vector([25.0, 10.0, 25.0]), 
                mode='cloud')
pc.material = mat_lib.vapor

# Ingest points
pc.ingest_points(points_np, colors_np, radius=1.5)

# Define Build Volume
bv = BuildVolume(center=[0.0, 0.0, 0.0], size=[60.0, 30.0, 60.0], shape='box')

@ti.func
def scene_fn(p):
    d = pc.SDF(p)
    mat = pc.get_material(p)
    return d, mat

def main():
    renderer = Scene(
        name="Point Cloud Demo", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True
    )
    
    renderer.camera.cam.position(0, 30, 40)
    renderer.camera.cam.lookat(0, 0, 0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()