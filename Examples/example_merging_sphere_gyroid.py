import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import taichi as ti

from GeometryObject import GeometryObject, Gyroid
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
def create_gyroid_sphere(p, center, orientation=ti.Vector([0.0, 0.0, 0.0, 1.0])):
    """
    Creates a 'gyroid sphere' by intersecting a Gyroid primitive with a Sphere.
    The gyroid pattern can be translated and oriented.
    """
    # The gyroid's coordinate system is locked to the center and orientation.
    gyroid_shape = Gyroid(period=0.7, thickness=0.2, center=center, orientation=orientation)
    
    # The clipping sphere defines the outer boundary of the shape.
    clipping_sphere = Sphere(center=center, radius=0.8)
    
    # The final shape is the intersection of the gyroid pattern and the sphere.
    return geo.intersection(gyroid_shape.SDF(p), clipping_sphere.SDF(p))

@ti.func
def scene_fn(p):
    t = time_field[None]
    
    # --- Merging Logic ---
    # Calculate an oscillating separation distance for the two objects.
    separation = 1.0 * (ti.cos(t))
    
    # 1. Define two moving centers that oscillate along the X-axis.
    center1 = ti.Vector([-separation, 0.0, 0.0])
    center2 = ti.Vector([separation, 0.0, 0.0])
    
    # 2. Define an orientation for the second gyroid.
    # This quaternion represents a 90-degree rotation around the Y-axis.
    angle = ti.math.pi / 2.0
    rot_axis = ti.Vector([0.0, 1.0, 0.0])
    q_sin = ti.sin(angle / 2.0)
    q_cos = ti.cos(angle / 2.0)
    orientation2 = ti.Vector([rot_axis.x * q_sin, rot_axis.y * q_sin, rot_axis.z * q_sin, q_cos])

    # 3. Create two distinct gyroid spheres. One with default orientation, one rotated.
    gyroid_sphere1 = create_gyroid_sphere(p, center1) # Default orientation
    gyroid_sphere2 = create_gyroid_sphere(p, center2, orientation=orientation2)
    
    # 4. Smoothly merge the two gyroid spheres together using a union operation.
    smoothing_factor = 0.1
    return geo.union(gyroid_sphere1, gyroid_sphere2, smoothing_factor)

def main():
    # Initialize Scene
    renderer = Scene(
        name="Merging Gyroid Spheres", 
        res=(1280, 720), 
        material=mat_lib.matte_white, # Matte looks good for showing gyroid shadows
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
