import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from Primitives import Spline
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Geometry and Materials
geo = GeometryObject()
mat_lib = MaterialsLibrary()

# --- Simple Pear ---
pear_points = [
    [20.0, 1.0, 10.0],
    [20.0, 5.0, 10.0],
    [20.0, 9.0, 10.0],
    [20.0, 13.0, 10.0],
    [20.0, 15.0, 10.0]
]
pear_radii = [3.5, 4.8, 4.2, 2.5, 0.8]
pear_spline = Spline(points=pear_points, radii=pear_radii, closed=False, subdivisions=20)
pear_spline.material = mat_lib.yellow_glass

# --- Branching Tree ---
# Trunk
trunk_points = [[-20.0, 0.0, 0.0], [-20.0, 10.0, 0.0], [-20.0, 20.0, 0.0], [-20.0, 25.0, 5.0]]
trunk_radii = [4.0, 3.0, 2.0, 0.5]
trunk = Spline(points=trunk_points, radii=trunk_radii, closed=False)
trunk.material = mat_lib.green_glass

# Branch 1
b1_points = [[-20.0, 10.0, 0.0], [-10.0, 18.0, 5.0]]
b1_radii = [1.5, 0.5]
branch1 = Spline(points=b1_points, radii=b1_radii, closed=False)
branch1.material = mat_lib.green_glass

# Branch 2
b2_points = [[-20.0, 15.0, 0.0], [-28.0, 22.0, -5.0]]
b2_radii = [1.2, 0.4]
branch2 = Spline(points=b2_points, radii=b2_radii, closed=False)
branch2.material = mat_lib.green_glass

# --- Tapering Snake ---
snake_points = []
snake_radii = []
for i in range(15):
    x = -15.0 + i * 3.0
    z = 25.0 + 4.0 * ti.math.sin(i * 0.8)
    y = 2.0
    snake_points.append([x, y, z])
    snake_radii.append(1.5 * (1.0 - i/15.0) + 0.2)

snake = Spline(points=snake_points, radii=snake_radii, closed=False)
snake.material = mat_lib.cyan_glass

# --- Trefoil Knot Spline ---
knot_points = []
num_knot_points = 64
for i in range(num_knot_points):
    t = i / num_knot_points * 2 * ti.math.pi
    # Trefoil knot parametric equations
    x = 8.0 * (ti.math.sin(t) + 2 * ti.math.sin(2 * t))
    y = 8.0 * (ti.math.cos(t) - 2 * ti.math.cos(2 * t)) + 30.0 # Lift up
    z = 8.0 * (-ti.math.sin(3 * t)) - 20.0 # Shift back
    knot_points.append([x, y, z])

knot_spline = Spline(points=knot_points, radius=2.5, closed=True, subdivisions=40)
knot_spline.material = mat_lib.orange_glass

# Define Build Volume
bv = BuildVolume(center=[0.0, 25.0, 0.0], size=[80.0, 60.0, 80.0], shape='box')

@ti.func
def scene_fn(p):
    d_knot = knot_spline.SDF(p)
    d_pear = pear_spline.SDF(p)
    d_snake = snake.SDF(p)
    
    # Tree Union
    d_trunk = trunk.SDF(p)
    d_b1 = branch1.SDF(p)
    d_b2 = branch2.SDF(p)
    d_tree = geo.union(d_trunk, geo.union(d_b1, d_b2, 1.0), 1.0)
    
    d_min = d_knot
    mat_min = knot_spline.material
    
    if d_pear < d_min:
        d_min = d_pear
        mat_min = pear_spline.material
        
    if d_snake < d_min:
        d_min = d_snake
        mat_min = snake.material
        
    if d_tree < d_min:
        d_min = d_tree
        mat_min = trunk.material

    return d_min, mat_min


def main():
    # Initialize Scene
    renderer = Scene(
        name="Spline Showcase", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True
    )
    
    renderer.camera.cam.position(0, 40, 80)
    renderer.camera.cam.lookat(0, 20, 0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()