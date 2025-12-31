import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import taichi as ti

from GeometryKernel import GeometryKernel, Sphere, Box
from SceneRenderer import Scene

ti.init(arch=ti.gpu)

# Global field to pass time to the Taichi kernel
time_field = ti.field(dtype=ti.f32, shape=())

geo = GeometryKernel()

@ti.func
def scene_fn(p):
    t = time_field[None]
    
    # Calculate separation based on time (oscillates)
    separation = 2.0 * (ti.cos(t/3))
    
    # Define two spheres moving along the X-axis
    # Radius = 0.8
    d1 = Sphere(ti.Vector([-separation * 0.5, 0.0, 0.0]), 0.8)
    d2 = Sphere(ti.Vector([separation * 0.5, 0.0, 0.0]), 0.8)
    
    # Smooth Union creates the merging/metaball effect
    # k is the smoothing radius (blend distance)
    k = 0.6

    return geo.union(d1.SDF(p), d2.SDF(p), k)

def main():
    window = ti.ui.Window("Merging Spheres", res=(1280, 720), fps_limit=60)
    canvas = window.get_canvas()
    
    renderer = Scene(res=(1280, 720))
    
    # Position camera to view the merging action
    renderer.camera.cam.position(0, 0, 4)
    renderer.camera.cam.lookat(0, 0, 0)
    
    frame_id = 0
    while window.running:
        renderer.camera.update(window)
        
        # Update time
        t = frame_id * 0.05
        time_field[None] = t
        
        renderer.render(t, scene_fn)
        canvas.set_image(renderer.pixels)
        window.show()
        
        frame_id += 1

if __name__ == "__main__":
    main()