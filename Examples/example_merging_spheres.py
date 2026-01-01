import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import taichi as ti

from GeometryObject import GeometryObject
from Primitives import Sphere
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
    separation = 2.0 * ti.cos(t)
    
    # Two spheres
    s1 = Sphere(ti.Vector([-separation * 0.5, 0.0, 0.0]), 0.8)
    s2 = Sphere(ti.Vector([separation * 0.5, 0.0, 0.0]), 0.8)
    
    # Smooth Union (Metaball effect)
    return geo.union(s1.SDF(p), s2.SDF(p), k=0.6)

def main():
    # Initialize Scene with Red Glass material
    renderer = Scene(
        name="Merging Spheres Example", 
        res=(1280, 720), 
        material=mat_lib.red_glass,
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
        # 1. Update Camera
        renderer.camera.update(renderer.window)
        
        # 2. Update Time
        if not is_paused:
            t += 0.01 * speed_field[None]
        time_field[None] = t
        
        # 3. Render
        renderer.render(t, scene_fn)
        
        # 4. Custom GUI
        gui = renderer.window.get_gui()
        with gui.sub_window("Simulation", 0.025, 0.5, 0.25, 0.2) as w:
            w.text("Speed Control")
            speed_field[None] = w.slider_float("Speed", speed_field[None], 0.0, 5.0)
            
            if w.button("Pause/Resume"):
                is_paused = not is_paused
                
            w.text("Material")
            if w.button("Red Glass"): renderer.material = mat_lib.red_glass
            if w.button("Matte White"): renderer.material = mat_lib.matte_white
            if w.button("Default Grey"): renderer.material = mat_lib.default_grey

        # 5. Show Frame
        renderer.show()

if __name__ == "__main__":
    main()