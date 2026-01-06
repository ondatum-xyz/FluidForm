import sys
import os
import taichi as ti
import numpy as np

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PointCloud import PointCloud
from Field import PointCloudField
from Infills import Gyroid
from Primitives import Box
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

def main():
    # 1. Setup Point Cloud Data
    # We create a cloud of points that will define the "density" of our structure
    max_pts = 50000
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
        theme="Dark"
    )
    
    renderer.camera.cam.position(0, 50, 80)
    renderer.camera.cam.lookat(0, 0, 0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0)
        renderer.show()

if __name__ == "__main__":
    main()