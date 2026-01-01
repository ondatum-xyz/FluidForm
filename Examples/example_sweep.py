import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Primitives import Sweep, Spline, Box
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Materials
mat_lib = MaterialsLibrary()

# --- Box Loft Setup ---
# 1. Path: A simple arc or S-curve
path_points = [
    [-10.0, 0.0, 0.0],
    [-5.0, 0.0, 5.0],
    [5.0, 5.0, -5.0],
    [10.0, 10.0, 0.0]
]

# 2. Profile: Create a box around an input point
# Define the center point and box dimensions
center_point = ti.Vector([0.0, 0.0, 0.0])
box_size = ti.Vector([2.0, 2.0, 2.0])

# Create a box around the center point
ref_box = Box(center=center_point, bounds=box_size)

# 3. Create Sweep
box_sweep = Sweep(path_points=path_points, primitive=ref_box, closed=False)
box_sweep.material = mat_lib.orange_glass

# 4. Create Path Spline (Visualization)
path_spline = Spline(points=path_points, radius=0.15, closed=False, subdivisions=20)
path_spline.material = mat_lib.matte_white

# Define Build Volume
bv = BuildVolume(center=[0.0, 15.0, 0.0], size=[30.0, 30.0, 30.0], shape='box')

@ti.func
def scene_fn(p):
    d_sweep = box_sweep.SDF(p)
    d_spline = path_spline.SDF(p)
    
    res_d = d_sweep
    res_mat = box_sweep.material
    
    if d_spline < d_sweep:
        res_d = d_spline
        res_mat = path_spline.material
    return res_d, res_mat

def main():
    renderer = Scene(
        name="Simple Box Sweep", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True
    )
    
    renderer.camera.cam.position(0, 20, 40)
    renderer.camera.cam.lookat(0, 5, 0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()
