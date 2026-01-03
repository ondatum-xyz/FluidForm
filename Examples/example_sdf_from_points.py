import sys
import os
import numpy as np
import taichi as ti

# Add the root directory of the project to the Python path
script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(script_dir, '..'))
sys.path.append(root_dir)

from SceneRenderer import Scene, BuildVolume
from PointCloud import PointCloud

def main():
    # Note: ti.init is called inside SceneRenderer on import
    
    # 1. Create a PointCloud object
    # We use 'sphere' mode which treats points as SDF primitives
    point_cloud = PointCloud(
        grid_res=128,
        mode='sphere',
        bounds_min=ti.Vector([-30.0, -30.0, -30.0]),
        bounds_max=ti.Vector([30.0, 30.0, 30.0])
    )

    # 2. Generate points: A sparse Fibonacci Sphere
    # This demonstrates how JFA fills the gaps between points to create a continuous field
    num_points = 150
    points = np.zeros((num_points, 3), dtype=np.float32)
    colors = np.zeros((num_points, 3), dtype=np.float32)
    
    phi = np.pi * (3. - np.sqrt(5.))  # golden angle
    r_scale = 20.0
    
    for i in range(num_points):
        y = 1 - (i / float(num_points - 1)) * 2
        radius = np.sqrt(1 - y * y)
        theta = phi * i
        
        x = np.cos(theta) * radius
        z = np.sin(theta) * radius
        
        points[i] = [x * r_scale, y * r_scale, z * r_scale]
        colors[i] = [0.5, 0.5, 1.0]  # Light blue color

    # 3. Ingest points
    # radius=2.0 means each point is a sphere of radius 2.0
    print(f"Ingesting {num_points} points...")
    point_cloud.ingest_points(points, colors, radius=2.0)

    # 4. Propagate SDF using Jump Flooding Algorithm
    # This calculates the global SDF from the seed points
    # print("Propagating SDF (Jump Flooding)...")
    point_cloud.propagate_sdf()
    # print("SDF Generation Complete.")
    
    scene = Scene(
        name="SDF from Point Cloud (JFA)",
        objects=[point_cloud],
        show_controls=True
    )

    # 6. Run the render loop
    t = 0
    while scene.window.running:
        scene.camera.update(scene.window, scene.handle_input)
        scene.render(t)
        scene.show()
        t += 1

if __name__ == '__main__':
    main()