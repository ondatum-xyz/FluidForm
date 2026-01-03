
import sys
import os
import numpy as np
import taichi as ti

# Add the root directory of the project to the Python path
script_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(script_dir, '..'))
sys.path.append(root_dir)

from SceneRenderer import Scene, Camera, BuildVolume
from PointCloud import PointCloud

def main():
    """
    Main function to create and visualize a PointCloud.
    """
    
    # 1. Create a PointCloud object
    point_cloud = PointCloud(
        grid_res=128,
        mode='sphere', # 'cloud' for density, 'sphere' for SDF
        bounds_min=ti.Vector([-60.0, -10.0, -60.0]),
        bounds_max=ti.Vector([60.0, 100.0, 60.0])
    )

    # 2. Create some points to ingest (a spiral)
    num_points = 10000
    points = np.zeros((num_points, 3), dtype=np.float32)
    colors = np.zeros((num_points, 3), dtype=np.float32)
    
    for i in range(num_points):
        theta = i * 0.1
        r = i * 0.005
        points[i] = [r * np.cos(theta), i * 0.01 - 5, r * np.sin(theta)]
        colors[i] = [0.5 + 0.5 * np.sin(theta), 0.5 + 0.5 * np.cos(theta), i / num_points]

    # Ingest points into the grid
    point_cloud.ingest_points(points, colors, radius=0.1)

    # Propagate SDF to generate a continuous distance field
    point_cloud.propagate_sdf()

    # Smooth the SDF to blend spheres (Metaball effect)
    point_cloud.smooth_sdf(iterations=3)
    
    scene = Scene(
        name="PointCloud Visualization",
        objects=[point_cloud],
        show_controls=True
    )

    # 4. Run the render loop
    t = 0
    while scene.window.running:
        scene.camera.update(scene.window, scene.handle_input)
        scene.render(t)
        scene.show()
        t += 1

if __name__ == '__main__':
    main()
