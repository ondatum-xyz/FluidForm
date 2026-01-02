import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary
from References import Gizmo, RefPlane, RefLine

# Instantiate Library
mat = MaterialsLibrary()

# Define Build Volume
chamber = BuildVolume(center=[0.0, 50.0, 0.0], size=[100.0, 100.0, 100.0], shape='box')

# Create Reference Objects
# 1. Gizmos
# Main origin gizmo
gizmo_main = Gizmo(center=ti.Vector([0.0, 0.0, 0.0]), size=8.0, thickness=0.08)
# Secondary gizmo floating in space
gizmo_float = Gizmo(center=ti.Vector([30.0, 40.0, -20.0]), size=4.0, thickness=0.05)

# 2. Reference Planes
# Ground plane (clipped to chamber)
plane_ground = RefPlane(center=ti.Vector([0.0, 10.0, 0.0]), normal=ti.Vector([0.0, 1.0, 0.0]), thickness=0.02, clip_center=chamber.center_val, clip_size=chamber.size_val)
plane_ground.material = mat.default_grey

# Angled slicing plane
plane_angle = RefPlane(center=ti.Vector([0.0, 40.0, 0.0]), normal=ti.Vector([1.0, 1.0, 0.0]), thickness=0.02, clip_center=chamber.center_val, clip_size=chamber.size_val)
plane_angle.material = mat.blue_glass

# 3. Reference Lines
# Diagonal connector
line_diag = RefLine(start=ti.Vector([0.0, 0.0, 0.0]), end=ti.Vector([30.0, 40.0, -20.0]), thickness=0.15)
line_diag.material = mat.yellow_glass

# Vertical measurement marker
line_vert = RefLine(start=ti.Vector([-40.0, 0.0, 40.0]), end=ti.Vector([-40.0, 80.0, 40.0]), thickness=0.2)
line_vert.material = mat.red_glass

# Initialize Scene
renderer = Scene(name="Reference Objects Demo", res=(1280, 720), build_volume=chamber, show_controls=True)
renderer.set_sun_lighting(direction=(0.5, 0.8, 0.5), intensity=3.0)

@ti.func
def scene_sdf(p):
    # Default to a large distance
    res_d = 1000.0
    res_mat = mat.default_grey
    
    # Only render if references are enabled in the renderer settings (Toggle with 'G')
    if renderer.show_references[None]:
        # Gizmos
        d_g1, m_g1 = gizmo_main.SDF_with_material(p)
        d_g2, m_g2 = gizmo_float.SDF_with_material(p)
        
        # Planes
        d_p1 = plane_ground.SDF(p)
        d_p2 = plane_angle.SDF(p)
        
        # Lines
        d_l1 = line_diag.SDF(p)
        d_l2 = line_vert.SDF(p)
        
        # Combine
        if d_g1 < res_d: res_d, res_mat = d_g1, m_g1
        if d_g2 < res_d: res_d, res_mat = d_g2, m_g2
            
        if d_p1 < res_d: res_d, res_mat = d_p1, plane_ground.material
        if d_p2 < res_d: res_d, res_mat = d_p2, plane_angle.material
            
        if d_l1 < res_d: res_d, res_mat = d_l1, line_diag.material
        if d_l2 < res_d: res_d, res_mat = d_l2, line_vert.material
            
    return res_d, res_mat

while renderer.window.running:
    renderer.camera.update(renderer.window, renderer.handle_input)
    renderer.render(0.0, scene_sdf)
    renderer.show()