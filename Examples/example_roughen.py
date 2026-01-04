import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from Primitives import Sphere
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Materials
mat_lib = MaterialsLibrary()

@ti.data_oriented
class Roughened(GeometryObject):
    def __init__(self, primitive, scale, magnitude, octaves, **kwargs):
        super().__init__(**kwargs)
        self.primitive = primitive
        self.scale = scale
        self.magnitude = magnitude
        self.octaves = octaves

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        d = self.primitive.SDF(p)
        return self.roughen(p, d, self.scale, self.magnitude, self.octaves)

def main():
    # Create a base sphere
    sphere = Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=15.0)
    sphere.material = mat_lib.copper

    # Create the roughened version
    roughened_sphere = Roughened(
        primitive=sphere,
        scale=0.1,
        magnitude=0.1,
        octaves=10
    )
    # The new object should have the same material as the primitive
    roughened_sphere.material = sphere.material

    # Define Build Volume
    bv = BuildVolume(center=[0.0, 0.0, 0.0], size=[50.0, 50.0, 50.0], shape='box')

    renderer = Scene(
        name="Displacement Transformation", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True, 
        theme="Dark",
        objects=[roughened_sphere]
    )
    renderer.camera.cam.position(0, 0, 60)
    renderer.camera.cam.lookat(0, 0, 0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0)
        renderer.show()

if __name__ == "__main__":
    main()
