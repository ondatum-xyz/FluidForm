import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from SceneRenderer import Scene
from Library import MaterialsLibrary

# Initialize Materials
mat_lib = MaterialsLibrary()

@ti.data_oriented
class MergingShapes(GeometryObject):
    def __init__(self, k, **kwargs):
        super().__init__(**kwargs)
        self.k = k
        self.time = ti.field(dtype=ti.f32, shape=())

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        t = self.time[None]
        separation = 2.5 * ti.cos(t)
        
        # Sphere SDF
        center1 = ti.Vector([-separation * 0.5, 0.0, 0.0])
        d1 = (p - center1).norm() - 0.8

        # Box SDF
        center2 = ti.Vector([separation * 0.5, 0.0, 0.0])
        bounds = ti.Vector([0.7, 0.7, 0.7])
        d_box = ti.abs(p - center2) - bounds
        d2 = ti.Vector([ti.max(d_box.x, 0), ti.max(d_box.y, 0), ti.max(d_box.z, 0)]).norm() + \
               ti.min(ti.max(d_box.x, ti.max(d_box.y, d_box.z)), 0.0)
               
        return self.smooth_union(d1, d2, self.k)

def main():
    # Create the merging object
    merging_object = MergingShapes(k=1.5)
    merging_object.material = mat_lib.default_grey

    # Initialize Scene
    renderer = Scene(
        name="Merging Sphere and Cube",
        res=(1280, 720),
        theme="Dark",
        objects=[merging_object]
    )
    
    # Camera Setup
    renderer.camera.cam.position(0, 0, 4)
    renderer.camera.cam.lookat(0, 0, 0)
    
    # Simulation State
    t = 0.0
    speed = ti.field(dtype=ti.f32, shape=())
    speed[None] = 1.0
    is_paused = False
    
    while renderer.window.running:
        renderer.camera.update(renderer.window)
        
        if not is_paused:
            t += 0.01 * speed[None]
        merging_object.time[None] = t
        
        renderer.render(t)
        
        gui = renderer.window.get_gui()
        with gui.sub_window("Simulation", 0.025, 0.5, 0.25, 0.2) as w:
            speed[None] = w.slider_float("Speed", speed[None], 0.0, 5.0)
            if w.button("Pause/Resume"): is_paused = not is_paused
            w.text("Material")
            if w.button("Red Glass"): merging_object.material = mat_lib.red_glass
            if w.button("Matte White"): merging_object.material = mat_lib.matte_white
            if w.button("Default Grey"): merging_object.material = mat_lib.default_grey

        renderer.show()

if __name__ == "__main__":
    main()