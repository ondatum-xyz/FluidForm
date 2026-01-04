import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from Primitives import Box
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Materials
mat_lib = MaterialsLibrary()
geo = GeometryObject()

# --- Define distorted primitive classes ---

@ti.data_oriented
class TwistedBox(Box):
    def __init__(self, k, axis, **kwargs):
        super().__init__(**kwargs)
        self.k = k
        self.axis = axis

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_distorted = geo.twist(p_rel, self.k, self.axis)
        # The original SDF expects a world-space point. We provide one that,
        # after its internal translation, results in our distorted point.
        d = super(TwistedBox, self).SDF(p_distorted + self.center)
        d *= 0.6  # Apply sharpening factor for visual clarity
        return d

@ti.data_oriented
class BentBox(Box):
    def __init__(self, k, **kwargs):
        super().__init__(**kwargs)
        self.k = k

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_distorted = geo.bend(p_rel, self.k)
        d = super(BentBox, self).SDF(p_distorted + self.center)
        d *= 0.6
        return d

@ti.data_oriented
class ShearedBox(Box):
    def __init__(self, k_xy, **kwargs):
        super().__init__(**kwargs)
        self.k_xy = k_xy
    
    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        p_rel = p - self.center
        p_distorted = geo.shear(p_rel, self.k_xy, 0.0, 0.0, 0.0, 0.0, 0.0)
        d = super(ShearedBox, self).SDF(p_distorted + self.center)
        d *= 0.6
        return d

# --- Create Objects ---
box_twist = TwistedBox(
    k=0.3, axis=1,
    center=ti.Vector([-25.0, 10.0, 0.0]),
    bounds=ti.Vector([2.0, 8.0, 2.0]),
)
box_twist.material = mat_lib.orange_glass

box_bend = BentBox(
    k=0.15,
    center=ti.Vector([0.0, 10.0, 0.0]),
    bounds=ti.Vector([2.0, 8.0, 2.0]),
)
box_bend.material = mat_lib.cyan_glass

box_shear = ShearedBox(
    k_xy=1.0,
    center=ti.Vector([25.0, 10.0, 0.0]),
    bounds=ti.Vector([2.0, 8.0, 2.0]),
)
box_shear.material = mat_lib.purple_glass

# Define Build Volume
bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[60.0, 40.0, 40.0], shape='box')

def main():
    renderer = Scene(
        name="Distortion Transformations",
        res=(1280, 720),
        build_volume=bv,
        show_controls=True,
        objects=[box_twist, box_bend, box_shear]
    )

    renderer.camera.cam.position(0, 30, 50)
    renderer.camera.cam.lookat(0, 10, 0)

    # Lighting
    renderer.set_sun_lighting(direction=(0.5, 0.8, 0.5), intensity=3.0)

    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0)
        renderer.show()

if __name__ == "__main__":
    main()
