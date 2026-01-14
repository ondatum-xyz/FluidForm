import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidform.Primitives import Sphere, Box, Cylinder
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

def main():
    ti.init(arch=ti.gpu)

    mat_lib = MaterialsLibrary()
    glass_mat = mat_lib.clear_glass
    glass_mat.roughness = 0.0 # Make it perfectly smooth for clear refraction

    # --- 1. Biconvex Lens ---
    # Created by the intersection of two spheres.
    convex_center = ti.Vector([-30.0, 10.0, 0.0])
    sphere1 = Sphere(center=convex_center + ti.Vector([0.0, 0.0, -8.0]), radius=15.0)
    sphere2 = Sphere(center=convex_center + ti.Vector([0.0, 0.0, 8.0]), radius=15.0)
    
    convex_lens = sphere1.intersection(sphere2)
    convex_lens.material = glass_mat

    # --- 2. Biconcave Lens ---
    # Created by subtracting two spheres from a cylinder.
    concave_center = ti.Vector([0.0, 10.0, 0.0])
    # Rotate cylinder 90 deg around X to align with Z-axis (Optical Axis)
    # Quaternion (x,y,z,w) for 90 deg X: (sin(45), 0, 0, cos(45)) -> (0.707, 0.0, 0.0, 0.707)
    lens_body = Cylinder(radius=8.0, height=10.0, center=concave_center, orientation=ti.Vector([0.707, 0.0, 0.0, 0.707]))
    
    # Spheres to cut out the concave shape
    # Offset must be > radius to leave material in the center (16 - 15 = 1.0 gap per side)
    cutter1 = Sphere(center=concave_center + ti.Vector([0.0, 0.0, -16.0]), radius=15.0)
    cutter2 = Sphere(center=concave_center + ti.Vector([0.0, 0.0, 16.0]), radius=15.0)
    
    concave_lens = lens_body.subtraction(cutter1).subtraction(cutter2)
    concave_lens.material = glass_mat

    # --- 3. Plano-Convex Lens ---
    # Created by intersecting a sphere with a box (plane).
    plano_center = ti.Vector([30.0, 10.0, 0.0])
    sphere_plano = Sphere(center=plano_center + ti.Vector([0.0, 0.0, -5.0]), radius=15.0)
    plane_cutter = Box(center=plano_center + ti.Vector([0.0, 0.0, 7.5]), bounds=ti.Vector([10.0, 10.0, 7.5]))

    plano_convex_lens = sphere_plano.intersection(plane_cutter)
    plano_convex_lens.material = glass_mat

    # --- 4. Background Sphere ---
    # A red sphere placed behind the lenses to demonstrate refraction.
    bg_sphere = Sphere(center=ti.Vector([0.0, 10.0, -40.0]), radius=10.0)
    bg_sphere.material = mat_lib.default_grey
    bg_sphere.material.color = ti.Vector([0.9, 0.1, 0.1]) # Bright Red
    bg_sphere.material.roughness = 0.2

    # --- Setup Scene ---
    bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[100.0, 75.0, 75.0])
    
    renderer = Scene(
        name="Glass Lenses Showcase",
        res=(1280, 720),
        build_volume=bv,
        show_controls=True,
        objects=[convex_lens, concave_lens, plano_convex_lens, bg_sphere],
        theme="Classic"
    )
    
    # Position camera to look at the lenses
    renderer.camera.cam.position(0, 15, 50)
    renderer.camera.cam.lookat(0, 10, 0)
    
    # Use sun lighting to get nice caustics and refractions
    renderer.set_sun_lighting(direction=(-0.2, -0.5, -1.0), intensity=3.0)
    
    # Main loop
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()

if __name__ == "__main__":
    main()
