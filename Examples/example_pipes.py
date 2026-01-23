import sys
import os
import taichi as ti
import math

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidform.Primitives import Pipe, Spline, Sweep
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

def main():

    mat_lib = MaterialsLibrary()

    # --- 1. Straight Pipe ---
    # A simple straight pipe using the new primitive.
    # Defined by height, outer radius, and wall thickness.
    straight_pipe = Pipe(
        height=20.0, 
        radius=5.0, 
        thickness=1.0, 
        center=ti.Vector([-25.0, 10.0, 0.0])
    )
    straight_pipe.material = mat_lib.copper

    # --- 2. Branching Pipe (Method A: Sweep Union) ---
    # We create a branching structure by unioning two Sweep objects.
    # This allows for smooth transitions (welds) between pipes.
    
    # Profile: 3.0 radius, 0.6 thickness
    # Rotate Pipe profile -90 degrees around X to align ring with Sweep plane
    rot_x_neg90 = ti.Vector([-0.7071, 0.0, 0.0, 0.7071])
    pipe_profile = Pipe(height=1.0, radius=3.0, thickness=0.6, orientation=rot_x_neg90)

    # Path 1: Main Trunk
    path_1 = [
        [0.0, 0.0, 0.0],
        [0.0, 15.0, 0.0],
        [-4.0, 30.0, 0.0]
    ]
    
    # Path 2: Branch
    path_2 = [
        [0.0, 12.0, 0.0],     # Start inside the main trunk
        [6.0, 22.0, 4.0],
        [12.0, 28.0, 6.0]
    ]
    
    trunk = Sweep(path_points=path_1, primitive=pipe_profile, closed=False, grid_res=128)
    branch = Sweep(path_points=path_2, primitive=pipe_profile, closed=False, grid_res=128)
    
    # Smooth union (k=3.0) creates a fillet at the junction
    swept_pipe = trunk.union(branch, k=3.0)
    swept_pipe.material = mat_lib.gold

    # --- 3. Curved Pipe (Method B: CSG Subtraction) ---
    # Subtracting a thinner spline from a thicker spline.
    # This creates a hollow tube and is very robust.
    
    path_b = []
    for i in range(60):
        t = i / 59.0
        angle = t * 4.0 * math.pi # 2 turns
        r = 8.0
        x = 25.0 + r * math.cos(angle)
        y = t * 30.0
        z = r * math.sin(angle)
    radii_outer = []
    radii_inner = []
    
    for i in range(100):
        t = i / 99.0
        angle = t * 6.0 * math.pi # 3 turns
        
        # Modulate the radius of the path (wobbly helix)
        path_r = 8.0 + 2.0 * math.cos(angle * 2.0)
        
        x = 25.0 + path_r * math.cos(angle)
        y = t * 40.0
        z = path_r * math.sin(angle)
        path_b.append([x, y, z])
        
        # Modulate the radius of the pipe
        r_out = 3.5 + 1.5 * math.sin(angle * 3.0)
        radii_outer.append(r_out)
        radii_inner.append(r_out - 0.6) # Constant wall thickness
    
    outer_spline = Spline(points=path_b, radius=4.0)
    inner_spline = Spline(points=path_b, radius=3.2) # 0.8 thickness
    outer_spline = Spline(points=path_b, radii=radii_outer)
    inner_spline = Spline(points=path_b, radii=radii_inner)
    
    csg_pipe = outer_spline.subtraction(inner_spline)
    csg_pipe.material = mat_lib.blue_glass

    # --- Setup Scene ---
    bv = BuildVolume(center=[0.0, 15.0, 0.0], size=[80.0, 50.0, 50.0])
    
    renderer = Scene(
        name="Pipe Primitive Example",
        res=(1280, 720),
        build_volume=bv,
        show_controls=True,
        objects=[straight_pipe, swept_pipe, csg_pipe],
        theme="Classic"
    )
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()

if __name__ == "__main__":
    main()
