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
class MergingSpheres(GeometryObject):
    def __init__(self, k, **kwargs):
        super().__init__(**kwargs)
        self.k = k
        self.time = ti.field(dtype=ti.f32, shape=())

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        t = self.time[None]
        separation = 2.0 * ti.cos(t)
        
        # Sphere 1
        center1 = ti.Vector([-separation * 0.5, 0.0, 0.0])
        d1 = (p - center1).norm() - 0.8

        # Sphere 2
        center2 = ti.Vector([separation * 0.5, 0.0, 0.0])
        d2 = (p - center2).norm() - 0.8
               
        return self.smooth_union(d1, d2, self.k)

def main():
    merging_object = MergingSpheres(k=0.6)
    merging_object.material = mat_lib.red_glass

    # Initialize Scene
    renderer = Scene(
        name="Merging Spheres Example", 
        res=(1280, 720), 
        theme="Dark",
        objects=[merging_.venv/lib/python3.11/site-packages/numpy/core/include/numpy/npy_common.hobject]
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
        # 1. Update Camera
        renderer.camera.update(renderer.window)
        
        # 2. Update Time
        if not is_paused:
            t += 0.01 * speed[None]
        merging_object.time[None] = t
        
        # 3. Render
        renderer.render(t)
        
        # 4. Custom GUI
        gui = renderer.window.get_gui()
        with gui.sub_window("Simulation", 0.025, 0.5, 0.25, 0.2) as w:
            w.text("Speed Control")
            speed[None] = w.slider_float("Speed", speed[None], 0.0, 5.0)
            
            if w.button("Pause/Resume"):
                is_paused = not is_paused
                
            w.text("Material")
            if w.button("Red Glass"): merging_object.material = mat_lib.red_glass
            if w.button("Matte White"): merging_object.material = mat_lib.matte_white
            if w.button("Default Grey"): merging_object.material = mat_lib.default_grey

        # 5. Show Frame
        renderer.show()

if __name__ == "__main__":
    main()
