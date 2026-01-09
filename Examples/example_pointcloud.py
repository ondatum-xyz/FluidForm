import sys
import os
import taichi as ti
import numpy as np

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidform.PointCloud import PointCloud
from fluidform.SceneRenderer import Scene, BuildVolume

def generate_galaxy(n_points=100000, arms=5, radius=40.0):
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
max_pts = 100000
pc = PointCloud(max_points=max_pts)

# 2. Generate Data
print(f"Generating Galaxy with {max_pts} points...")
pts, cols = generate_galaxy(n_points=max_pts, radius=45.0)
pc.load_from_numpy(pts, cols)

# 3. Define Build Volume (Visual reference)
bv = BuildVolume(center=[0.0, 0.0, 0.0], size=[100.0, 40.0, 100.0], shape='box')
bv.bbox_alpha = 0.05 # Subtle bounding box

def main():
    renderer = Scene(
        name="PointCloud Galaxy", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True,
        theme="Dark",
        objects=[pc]
    )
    
    renderer.camera.cam.position(0, 60, 90)
    renderer.camera.cam.lookat(0, 0, 0)
    
    # Customize scene for space look
    renderer.show_floor = False
    renderer.active_theme_bg = ti.Vector([0.01, 0.01, 0.03]) 
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0)
        renderer.show()

if __name__ == "__main__":
    main()