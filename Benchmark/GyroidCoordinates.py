import sys
import os
import taichi as ti

# Add parent directory to path to allow imports from root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from Infills import Gyroid
from Primitives import Box, Cylinder, Sphere
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

def main():
    # Initialize Materials
    mat_lib = MaterialsLibrary()
    
    # --- 1. Cartesian Gyroid (Left) ---
    # Standard grid-like gyroid
    pos_cart = ti.Vector([-25.0, 10.0, 0.0])
    box_bounds = ti.Vector([10.0, 10.0, 10.0])
    
    # Container
    container_cart = Box(center=pos_cart, bounds=box_bounds)
    container_cart.material = mat_lib.red_glass
    
    # Infill
    gyroid_cart = Gyroid(period=5.0, thickness=0.8, center=pos_cart)
    # Default is Cartesian
    
    # Intersection
    obj_cart = container_cart.intersection(gyroid_cart)


    # --- 2. Cylindrical Gyroid (Center) ---
    # Radial gyroid
    pos_cyl = ti.Vector([0.0, 10.0, 0.0])
    
    # Container
    container_cyl = Cylinder(radius=10.0, height=20.0, center=pos_cyl)
    container_cyl.material = mat_lib.green_glass
    
    # Infill
    # Note: Period affects radial spacing and angular frequency.
    gyroid_cyl = Gyroid(period=3.0, thickness=0.8, center=pos_cyl).set_cylindrical()
    
    # Intersection
    obj_cyl = container_cyl.intersection(gyroid_cyl)


    # --- 3. Spherical/Polar Gyroid (Right) ---
    # Spherical gyroid
    pos_sph = ti.Vector([25.0, 10.0, 0.0])
    
    # Container
    container_sph = Sphere(center=pos_sph, radius=10.0)
    container_sph.material = mat_lib.blue_glass
    
    # Infill
    gyroid_sph = Gyroid(period=3.0, thickness=0.8, center=pos_sph).set_polar()
    
    # Intersection
    obj_sph = container_sph.intersection(gyroid_sph)


    # --- Scene Setup ---
    # Define Build Volume
    bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[80.0, 30.0, 30.0], shape='box')

    scene = Scene(
        name="Gyroid Coordinate Systems",
        res=(1280, 720),
        build_volume=bv,
        theme="Dark",
        objects=[obj_cart, obj_cyl, obj_sph]
    )

    # Position Camera
    scene.camera.cam.position(0, 35, 55)
    scene.camera.cam.lookat(0, 10, 0)
    
    # Lighting
    scene.set_sun_lighting(direction=(0.2, 0.8, 0.5), intensity=3.0)

    print("Starting Benchmark Loop...")
    
    while scene.window.running:
        scene.camera.update(scene.window, scene.handle_input)
        scene.render(0.0)
        scene.show()

if __name__ == "__main__":
    main()