import sys
import os
import taichi as ti
import math

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from SceneRenderer import Scene
from Library import MaterialsLibrary

# Initialize Materials
mat_lib = MaterialsLibrary()

@ti.data_oriented
class MergingGyroidSpheres(GeometryObject):
    def __init__(self, k, **kwargs):
        super().__init__(**kwargs)
        self.k = k
        self.time = ti.field(dtype=ti.f32, shape=())

    @ti.func
    def create_gyroid_sphere(self, p, center, orientation, period, thickness, radius):
        # Gyroid SDF
        p_rel_g = p - center
        p_local_g = self.rotate_vector(p_rel_g, self.quat_inv(orientation))
        freq = 2.0 * math.pi / period
        sp = p_local_g * freq
        val = ti.sin(sp.x) * ti.cos(sp.y) + ti.sin(sp.y) * ti.cos(sp.z) + ti.sin(sp.z) * ti.cos(sp.x)
        d_gyroid = 0.5 * (ti.abs(val) - thickness) / freq

        # Sphere SDF
        d_sphere = (p - center).norm() - radius

        return self.smooth_intersection(d_gyroid, d_sphere)

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        t = self.time[None]
        
        separation = 1.0 * ti.cos(t)
        
        center1 = ti.Vector([-separation, 0.0, 0.0])
        center2 = ti.Vector([separation, 0.0, 0.0])
        
        orientation1 = ti.Vector([0.0, 0.0, 0.0, 1.0])
        
        angle = math.pi / 2.0
        rot_axis = ti.Vector([0.0, 1.0, 0.0])
        q_sin = ti.sin(angle / 2.0)
        q_cos = ti.cos(angle / 2.0)
        orientation2 = ti.Vector([rot_axis.x * q_sin, rot_axis.y * q_sin, rot_axis.z * q_sin, q_cos])

        gyroid_sphere1 = self.create_gyroid_sphere(p, center1, orientation1, 0.7, 0.2, 0.8)
        gyroid_sphere2 = self.create_gyroid_sphere(p, center2, orientation2, 0.7, 0.2, 0.8)
        
        return self.smooth_union(gyroid_sphere1, gyroid_sphere2, self.k)

def main():
    merging_object = MergingGyroidSpheres(k=0.1)
    merging_object.material = mat_lib.matte_white
    
    # Initialize Scene
    renderer = Scene(
        name="Merging Gyroid Spheres", 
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