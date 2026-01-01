import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from Primitives import Box, Sphere, Torus, Cylinder, Cone, Helix, Pyramid, Polyhedron, Capsule
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Geometry and Materials
geo = GeometryObject()
mat_lib = MaterialsLibrary()

# --- Define Primitives ---

# Row 1 (Back)
sphere = Sphere(center=ti.Vector([-20.0, 5.0, -20.0]), radius=4.0)
sphere.material = mat_lib.red_glass

box = Box(center=ti.Vector([0.0, 5.0, -20.0]), bounds=ti.Vector([3.5, 3.5, 3.5]))
box.material = mat_lib.green_glass

torus = Torus(center=ti.Vector([20.0, 5.0, -20.0]), tx=3.0, ty=1.0)
torus.material = mat_lib.blue_glass

# Row 2 (Middle)
cylinder = Cylinder(radius=3.0, height=8.0, center=ti.Vector([-20.0, 5.0, 0.0]))
cylinder.material = mat_lib.yellow_glass

cone = Cone(radius_1=0.0, radius_2=4.0, height=8.0, center=ti.Vector([0.0, 5.0, 0.0]))
cone.material = mat_lib.purple_glass

helix = Helix(radius=3.0, height=8.0, pitch=2.0, thickness=0.5, center=ti.Vector([20.0, 5.0, 0.0]))
helix.material = mat_lib.cyan_glass

# Row 3 (Front)
pyramid = Pyramid(height=8.0, base_size=4.0, center=ti.Vector([-20.0, 5.0, 20.0]))
pyramid.material = mat_lib.orange_glass

# Polyhedron (Tetrahedron)
# Define vertices for a tetrahedron
points = [
    [ 4.0,  4.0,  4.0],
    [-4.0, -4.0,  4.0],
    [-4.0,  4.0, -4.0],
    [ 4.0, -4.0, -4.0]
]
# Scale down
scaled_points = [[p[0]*0.5, p[1]*0.5, p[2]*0.5] for p in points]

poly = Polyhedron(points=scaled_points, center=ti.Vector([0.0, 5.0, 20.0]))
poly.material = mat_lib.clear_glass

capsule = Capsule(height=6.0, radius=2.0, center=ti.Vector([20.0, 5.0, 20.0]))
capsule.material = mat_lib.matte_white

# Define Build Volume
bv = BuildVolume(center=[0.0, 25.0, 0.0], size=[60.0, 50.0, 60.0], shape='box')

@ti.func
def scene_fn(p):
    # Calculate SDFs for all objects
    d_sphere = sphere.SDF(p)
    d_box = box.SDF(p)
    d_torus = torus.SDF(p)
    d_cyl = cylinder.SDF(p)
    d_cone = cone.SDF(p)
    d_helix = helix.SDF(p)
    d_pyr = pyramid.SDF(p)
    d_poly = poly.SDF(p)
    d_capsule = capsule.SDF(p)
    
    # Determine the closest object and its material
    d_min = d_sphere
    mat_min = sphere.material
    
    if d_box < d_min:
        d_min = d_box
        mat_min = box.material
    if d_torus < d_min:
        d_min = d_torus
        mat_min = torus.material
    if d_cyl < d_min:
        d_min = d_cyl
        mat_min = cylinder.material
    if d_cone < d_min:
        d_min = d_cone
        mat_min = cone.material
    if d_helix < d_min:
        d_min = d_helix
        mat_min = helix.material
    if d_pyr < d_min:
        d_min = d_pyr
        mat_min = pyramid.material
    if d_poly < d_min:
        d_min = d_poly
        mat_min = poly.material
    if d_capsule < d_min:
        d_min = d_capsule
        mat_min = capsule.material
        
    return d_min, mat_min

def main():
    # Initialize Scene
    renderer = Scene(
        name="Primitives Showcase", 
        res=(1280, 720),
        build_volume=bv, 
        show_controls=True
    )
    
    # Position Camera to see everything
    renderer.camera.cam.position(0, 40, 60)
    renderer.camera.cam.lookat(0, 0, 0)
    
    while renderer.window.running:
        # Handle Input
        renderer.camera.update(renderer.window, renderer.handle_input)
        
        # Render
        renderer.render(0.0, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()