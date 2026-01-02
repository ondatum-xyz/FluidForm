import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from Primitives import Sphere
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Geometry and Materials
geo = GeometryObject()
mat_lib = MaterialsLibrary()

# Create a base sphere
sphere = Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=15.0)
sphere.material = mat_lib.copper

# Define Build Volume
bv = BuildVolume(center=[0.0, 0.0, 0.0], size=[50.0, 50.0, 50.0], shape='box')

@ti.func
def scene_fn(p):
    d = sphere.SDF(p)
    
    # Apply Displacement
    # Scale: Controls the frequency (higher = smaller bumps)
    # Magnitude: Controls the height of the bumps
    # Octaves: Controls the smoothness of the bumps, more octaves = smoother
    d = geo.roughen(p, d, scale=0.1, magnitude=0.1, octaves=10)
    
    return d, sphere.material

def main():
    renderer = Scene(name="Displacement Transformation", res=(1280, 720), build_volume=bv, show_controls=True, theme="Dark")
    renderer.camera.cam.position(0, 0, 60)
    renderer.camera.cam.lookat(0, 0, 0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()