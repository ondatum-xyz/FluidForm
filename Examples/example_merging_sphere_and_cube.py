import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import taichi as ti

from GeometryObject import GeometryObject
from Primitives import Sphere, Box
from SceneRenderer import Scene
from Library import MaterialsLibrary

ti.init(arch=ti.gpu)

# Global fields
time_field = ti.field(dtype=ti.f32, shape=())
speed_field = ti.field(dtype=ti.f32, shape=())

# Initialize Geometry and Materials
geo = GeometryObject()
mat_lib = MaterialsLibrary()

@ti.func
def scene_fn(p):
    t = time_field[None]
    
    # Oscillating separation
    separation = 2.5 * ti.cos(t)
    
    # Sphere and Box
    d1 = Sphere(ti.Vector([-separation * 0.5, 0.0, 0.0]), 0.8)
    d2 = Box(ti.Vector([separation * 0.5, 0.0, 0.0]), ti.Vector([0.7, 0.7, 0.7]))
    
    # Smooth Union
    return geo.union(d1.SDF(p), d2.SDF(p), k=1.5)

def main():
    # Initialize Scene
    renderer = Scene(
        name="Merging Sphere and Cube", 
        res=(1280, 720), 
        material=mat_lib.default_grey,
        theme="Dark"
    )
    
    # Camera Setup
    renderer.camera.cam.position(0, 0, 4)
    renderer.camera.cam.lookat(0, 0, 0)
    
    # Simulation State
    t = 0.0
    speed_field[None] = 1.0
    is_paused = False
    
    while renderer.window.running:
        renderer.camera.update(renderer.window)
        
        if not is_paused:
            t += 0.01 * speed_field[None]
        time_field[None] = t
        
        renderer.render(t, scene_fn)
        
        gui = renderer.window.get_gui()
        with gui.sub_window("Simulation", 0.025, 0.5, 0.25, 0.2) as w:
            speed_field[None] = w.slider_float("Speed", speed_field[None], 0.0, 5.0)
            if w.button("Pause/Resume"): is_paused = not is_paused
            w.text("Material")
            if w.button("Red Glass"): renderer.material = mat_lib.red_glass
            if w.button("Matte White"): renderer.material = mat_lib.matte_white
            if w.button("Default Grey"): renderer.material = mat_lib.default_grey

        renderer.show()

if __name__ == "__main__":
    main()
