import sys
import os
import taichi as ti
import numpy as np

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PointCloud import PointCloud
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Materials
mat_lib = MaterialsLibrary()

# --- Point Cloud Generation ---
# Generate a Torus Knot
num_points = 200
points_np = np.zeros((num_points, 3), dtype=np.float32)
colors_np = np.zeros((num_points, 3), dtype=np.float32)

major_radius = 15.0
minor_radius = 6.0

for i in range(num_points):
    t = (i / num_points) * 2.0 * np.pi * 10.0 # 10 loops
    
    # Torus Knot (p, q) = (2, 3)
    p_val = 2
    q_val = 3
    
    r = major_radius + minor_radius * np.cos(q_val * t)
    x = r * np.cos(p_val * t)
    z = r * np.sin(p_val * t)
    y = minor_radius * np.sin(q_val * t)
    
    # Add random jitter to make it a "cloud"
    jitter = np.random.normal(0, 0.4, 3)
    points_np[i] = [x, y, z] + jitter
    
    # Color based on angle
    hue = (t % (2 * np.pi)) / (2 * np.pi)
    # Simple RGB gradient
    c = np.array([
        0.5 + 0.5 * np.sin(t),
        0.5 + 0.5 * np.sin(t + 2.0),
        0.5 + 0.5 * np.sin(t + 4.0)
    ])
    colors_np[i] = c

# Create PointCloud Object
# mode='sphere' renders points as explicit spheres (SDF union)
pc = PointCloud(grid_res=128, 
                bounds_min=ti.Vector([-25.0, -15.0, -25.0]), 
                bounds_max=ti.Vector([25.0, 15.0, 25.0]), 
                mode='sphere')

# Ingest points
# Radius needs to be large enough to cover at least one voxel diagonal (~0.7 units here)
pc.ingest_points(points_np, colors_np, radius=0.6)

# Propagate SDF
pc.propagate_sdf()

# Define Build Volume
bv = BuildVolume(center=[0.0, 0.0, 0.0], size=[60.0, 40.0, 60.0], shape='box')

@ti.func
def scene_fn(p):
    d = pc.SDF(p)
    mat = pc.get_material(p)
    return d, mat

def main():
    renderer = Scene(
        name="Point Cloud (Points Mode)", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True,
        theme="Dark"
    )
    
    renderer.camera.cam.position(0, 40, 50)
    renderer.camera.cam.lookat(0, 0, 0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()