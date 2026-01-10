import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidform.Primitives import Sweep, Spline, Box
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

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

# 2. Profile: A box centered at the origin.
ref_box = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([2.0, 2.0, 2.0]))

# 3. Create Sweep object
box_sweep = Sweep(path_points=path_points, primitive=ref_box, closed=False)
box_sweep.material = mat_lib.orange_glass

# 4. Create a spline to visualize the path
path_spline = Spline(points=path_points, radius=0.15, closed=False, subdivisions=20)
path_spline.material = mat_lib.matte_white

# Define Build Volume
bv = BuildVolume(center=[0.0, 15.0, 0.0], size=[30.0, 30.0, 30.0], shape='box')

all_objects = [box_sweep, path_spline]

def main():
    renderer = Scene(
        name="Simple Box Sweep", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True,
        objects=all_objects
    )
    
    renderer.camera.cam.position(0, 20, 40)
    renderer.camera.cam.lookat(0, 5, 0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0)
        renderer.show()

if __name__ == "__main__":
    main()