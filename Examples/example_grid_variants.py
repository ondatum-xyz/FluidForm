import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fluidform.Infills import GridLattice
from fluidform.Primitives import Box, Cylinder, Sphere
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

def main():
    mat_lib = MaterialsLibrary()
    
    # --- 1. Orthogonal Grid (Standard) ---
    # Simple cubic lattice
    pos_1 = ti.Vector([-25.0, 10.0, 0.0])
    box_1 = Box(center=pos_1, bounds=ti.Vector([8.0, 8.0, 8.0]))
    
    grid_ortho = GridLattice(period=5.0, thickness=0.3, center=pos_1, grid_type='orthogonal')
    obj_1 = box_1.intersection(grid_ortho)
    obj_1.material = mat_lib.matte_white
    obj_1.material.color = ti.Vector([0.8, 0.2, 0.2]) # Red

    # --- 2. Diagonal Grid (BCC-like) ---
    # Struts connecting center to corners
    pos_2 = ti.Vector([0.0, 10.0, 0.0])
    box_2 = Box(center=pos_2, bounds=ti.Vector([8.0, 8.0, 8.0]))
    
    grid_diag = GridLattice(period=5.0, thickness=0.3, center=pos_2, grid_type='diagonal')
    obj_2 = box_2.intersection(grid_diag)
    obj_2.material = mat_lib.matte_white
    obj_2.material.color = ti.Vector([0.2, 0.8, 0.2]) # Green

    # --- 3. Reinforced Grid (Orthogonal + Diagonal) ---
    # Strongest structure, combines both
    pos_3 = ti.Vector([25.0, 10.0, 0.0])
    box_3 = Box(center=pos_3, bounds=ti.Vector([8.0, 8.0, 8.0]))
    
    grid_reinf = GridLattice(period=5.0, thickness=0.2, center=pos_3, grid_type='reinforced')
    obj_3 = box_3.intersection(grid_reinf)
    obj_3.material = mat_lib.matte_white
    obj_3.material.color = ti.Vector([0.2, 0.2, 0.8]) # Blue

    # --- 4. Cylindrical Diagonal Grid ---
    # Warped coordinate system
    pos_4 = ti.Vector([-15.0, 10.0, 25.0])
    cyl_container = Cylinder(radius=8.0, height=16.0, center=pos_4)
    
    # Diagonal grid in cylindrical coords creates spiral/helical structures
    grid_cyl = GridLattice(period=4.0, thickness=0.3, center=pos_4, grid_type='diagonal').set_cylindrical()
    obj_4 = cyl_container.intersection(grid_cyl)
    obj_4.material = mat_lib.gold

    # --- 5. Spherical Reinforced Grid ---
    # Warped coordinate system
    pos_5 = ti.Vector([15.0, 10.0, 25.0])
    sph_container = Sphere(radius=8.0, center=pos_5)
    
    # Reinforced grid in polar coords
    grid_sph = GridLattice(period=3.0, thickness=0.2, center=pos_5, grid_type='reinforced').set_polar()
    obj_5 = sph_container.intersection(grid_sph)
    obj_5.material = mat_lib.platinum

    # Define Build Volume
    bv = BuildVolume(center=[0.0, 20.0, 0.0], size=[80.0, 60.0, 80.0], shape='box')

    all_objects = [obj_1, obj_2, obj_3, obj_4, obj_5]

    renderer = Scene(
        name="Grid Variants Showcase", 
        res=(1280, 720), 
        build_volume=bv, 
        show_controls=True,
        objects=all_objects
    )
    
    renderer.camera.cam.position(0, 60, 80)
    renderer.camera.cam.lookat(0, 0, 0)
    
    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0)
        renderer.show()

if __name__ == "__main__":
    main()