import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from Primitives import Box, Cylinder
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Materials
mat_lib = MaterialsLibrary()

@ti.data_oriented
class GridPattern(GeometryObject):
    def __init__(self, primitive, spacing, count, **kwargs):
        super().__init__(**kwargs)
        self.primitive = primitive
        self.spacing = spacing
        self.count = count

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        q = self.pattern_grid(p_rel, self.spacing, self.count)
        return self.primitive.SDF(q)

@ti.data_oriented
class CircularPattern(GeometryObject):
    def __init__(self, primitive, count, **kwargs):
        super().__init__(**kwargs)
        self.primitive = primitive
        self.count = count

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        q = self.pattern_circular(p_rel, self.count)
        return self.primitive.SDF(q)

def main():
    # --- Primitives ---
    box = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([0.8, 0.8, 0.8]))
    box.material = mat_lib.cyan_glass
    
    pillar = Cylinder(radius=0.6, height=8.0, center=ti.Vector([10.0, 0.0, 0.0]))
    pillar.material = mat_lib.gold

    # --- Pattern Objects ---
    grid_obj = GridPattern(
        primitive=box,
        spacing=ti.Vector([3.0, 3.0, 3.0]),
        count=ti.Vector([5.0, 5.0, 5.0]),
        center=ti.Vector([-15.0, 5.0, 0.0])
    )
    grid_obj.material = box.material

    circ_obj = CircularPattern(
        primitive=pillar,
        count=8.0,
        center=ti.Vector([15.0, 0.0, 0.0])
    )
    circ_obj.material = pillar.material

    # Define Build Volume
    bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[60.0, 40.0, 40.0], shape='box')

    renderer = Scene(
        name="Pattern Transformation Demo", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True,
        objects=[grid_obj, circ_obj]
    )
    
    renderer.camera.cam.position(0, 30, 60)
    renderer.camera.cam.lookat(0, 5, 0)
    
    renderer.set_sun_lighting(direction=(0.2, 0.8, 0.5), intensity=3.0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0)
        renderer.show()

if __name__ == "__main__":
    main()
