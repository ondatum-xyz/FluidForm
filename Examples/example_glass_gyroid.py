import taichi as ti

import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from GeometryObject import Gyroid, GeometryObject
from Primitives import Box
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Instantiate objects
mat = MaterialsLibrary()

gyroid_surf = Gyroid(period=5.0, thickness=0.5)

# The offset can be done by creating a new SDF.
# In the original, geo.offset(g, -0.005) results in d - (-0.005) = d + 0.005, which shrinks the gyroid.
base_gyroid_sdf = gyroid_surf.SDF
k_offset = -0.005
@ti.func
def offset_gyroid_sdf(p: ti.math.vec3) -> ti.f32:
    return base_gyroid_sdf(p) - k_offset
gyroid_surf.SDF = offset_gyroid_sdf


box_1 = Box(center=ti.Vector([-5.0, 10.0, 0.0]), bounds=ti.Vector([10.0, 10.0, 10.0]))
box_2 = Box(center=ti.Vector([5.0, 10.0, 0.0]), bounds=ti.Vector([10.0, 10.0, 10.0]))

# Assign materials
box_1.material = mat.red_glass
box_2.material = mat.cyan_glass

# Boolean operations
k = 0.005 # Smoothness blending factor
box_1.intersection(gyroid_surf, k)
box_2.subtraction(gyroid_surf, k)

# Define Build Volume
rectangular_chamber = BuildVolume(center=[0.0, 50.0, 0.0], size=[100.0, 100.0, 100.0], shape='box')


# Initialize our components
renderer = Scene(name="Implicit Engine", res=(1280, 720), camera=None, build_volume=rectangular_chamber, theme="Light", show_controls=True, objects=[box_1, box_2])

while renderer.window.running:
    # 1. Handle Inputs using the track_user_inputs wrapper
    renderer.camera.update(renderer.window, renderer.handle_input)
    
    # 2. Render the Scene
    renderer.render(0.0)
    renderer.show()
