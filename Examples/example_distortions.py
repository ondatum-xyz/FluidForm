import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import GeometryObject
from Primitives import Box
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Geometry and Materials
geo = GeometryObject()
mat_lib = MaterialsLibrary()

# --- Primitives ---
# 1. Twist Object (Tall Box)
# Defined at origin, will be shifted in scene_fn
box_twist = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([2.0, 8.0, 2.0]))
box_twist.material = mat_lib.orange_glass

# 2. Bend Object (Tall Box)
box_bend = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([2.0, 8.0, 2.0]))
box_bend.material = mat_lib.cyan_glass

# 3. Shear Object (Tall Box)
box_shear = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([2.0, 8.0, 2.0]))
box_shear.material = mat_lib.purple_glass

# Define Build Volume
bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[60.0, 40.0, 40.0], shape='box')

@ti.func
def scene_fn(p):
    # --- 1. Twist (Left) ---
    # Shift space to local frame for the object
    p_twist = p - ti.Vector([-25.0, 10.0, 0.0])
    # Apply Twist: Rotate around Y (axis=1) based on Y height
    # k=0.3 means 0.3 radians rotation per unit height
    q_twist = geo.twist(p_twist, k=0.3, axis=1)
    d_twist = box_twist.SDF(q_twist)
    d_twist *= 0.6 # Step correction for distortion
    
    # --- 2. Bend (Center) ---
    p_bend = p - ti.Vector([0.0, 10.0, 0.0])
    # Apply Bend: Bends the object along the Y axis
    q_bend = geo.bend(p_bend, k=0.15)
    d_bend = box_bend.SDF(q_bend)
    d_bend *= 0.6 # Step correction for distortion
    
    # --- 3. Shear (Right) ---
    p_shear = p - ti.Vector([25.0, 10.0, 0.0])
    # Apply Shear: Skew X based on Y (k_xy=1.0)
    # This makes the box lean to the right
    q_shear = geo.shear(p_shear, k_xy=1.0, k_xz=0.0, k_yx=0.0, k_yz=0.0, k_zx=0.0, k_zy=0.0)
    d_shear = box_shear.SDF(q_shear)
    d_shear *= 0.6 # Step correction for distortion
    
    # --- Combine ---
    d_min = d_twist
    mat_min = box_twist.material
    
    if d_bend < d_min:
        d_min = d_bend
        mat_min = box_bend.material
        
    if d_shear < d_min:
        d_min = d_shear
        mat_min = box_shear.material
        
    return d_min, mat_min

def main():
    renderer = Scene(
        name="Distortion Transformations", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True
    )
    
    renderer.camera.cam.position(0, 30, 50)
    renderer.camera.cam.lookat(0, 10, 0)
    
    # Lighting
    renderer.set_sun_lighting(direction=(0.5, 0.8, 0.5), intensity=3.0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0, scene_fn)
        renderer.show()

if __name__ == "__main__":
    main()