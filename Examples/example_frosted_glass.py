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
    
    # Base glass material
    # We start with a standard clear glass
    glass_mat = mat_lib.clear_glass
    glass_mat.roughness = 0.1 # Slight specular roughness
    
    # --- 1. Clear Glass Sphere (Control) ---
    # No roughening applied.
    sphere_clear = Sphere(center=ti.Vector([-25.0, 15.0, 0.0]), radius=10.0)
    sphere_clear.material = glass_mat

    # --- 2. Lightly Frosted Sphere ---
    # We apply surface_roughen to physically displace the surface with noise.
    # scale=5.0: Medium frequency noise
    # magnitude=0.1: Small displacement
    sphere_frosted_light = Sphere(center=ti.Vector([0.0, 15.0, 0.0]), radius=10.0)
    sphere_frosted_light.surface_roughen(scale=1.0, magnitude=0.1, octaves=5)
    sphere_frosted_light.material = glass_mat

    # --- 3. Heavily Frosted Box ---
    # scale=15.0: High frequency (fine grain)
    # magnitude=0.15: Deeper displacement
    box_frosted_heavy = Box(center=ti.Vector([25.0, 15.0, 0.0]), bounds=ti.Vector([8.0, 10.0, 8.0]))
    box_frosted_heavy.surface_roughen(scale=1.0, magnitude=0.15, octaves=5)
    box_frosted_heavy.material = glass_mat
    # Tint it slightly blue to look like "ice" or "arctic glass"
    box_frosted_heavy.material.color = ti.Vector([0.7, 0.85, 1.0])

    # --- 4. Background Objects ---
    # We place distinct shapes behind the glass to demonstrate the blurring/refraction effects.
    bg_bar_1 = Cylinder(radius=2.0, height=80.0, center=ti.Vector([0.0, 15.0, -25.0]), orientation=ti.Vector([0.707, 0.0, 0.0, 0.707]))
    bg_bar_1.material = mat_lib.matte_white
    bg_bar_1.material.color = ti.Vector([1.0, 0.2, 0.2]) # Red Bar

    bg_bar_2 = Cylinder(radius=2.0, height=80.0, center=ti.Vector([0.0, 15.0, -25.0]))
    bg_bar_2.material = mat_lib.matte_white
    bg_bar_2.material.color = ti.Vector([0.2, 1.0, 0.2]) # Green Bar

    # --- Setup Scene ---
    bv = BuildVolume(center=[0.0, 20.0, 0.0], size=[80.0, 60.0, 80.0])
    
    renderer = Scene(
        name="Frosted Glass Example",
        res=(1280, 720),
        build_volume=bv,
        show_controls=True,
        objects=[sphere_clear, sphere_frosted_light, box_frosted_heavy, bg_bar_1, bg_bar_2],
        theme="Classic"
    )
    
    renderer.camera.cam.position(0, 30, 60)
    renderer.camera.cam.lookat(0, 15, 0)
    
    # Strong lighting helps highlight the surface texture
    renderer.set_sun_lighting(direction=(0.5, 0.5, 0.5), intensity=4.0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()

if __name__ == "__main__":
    main()