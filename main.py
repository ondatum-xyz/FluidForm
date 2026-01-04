import taichi as ti

from GeometryObject import Gyroid, GeometryObject, Material
from Primitives import Box
from SceneRenderer import Scene, Camera, BuildVolume
from Library import MaterialsLibrary
from References import Gizmo, RefPlane

# Instantiate objects
geo = GeometryObject()
mat = MaterialsLibrary()

gyroid_surf = Gyroid(period=16.0, thickness=1.0)
box_1 = Box(center=ti.Vector([-12.5, 25.0, 0.0]), bounds=ti.Vector([25.0, 25.0, 25.0]))
box_2 = Box(center=ti.Vector([12.5, 25.0, 0.0]), bounds=ti.Vector([25.0, 25.0, 25.0]))

# Define Build Volume (e.g., 100x100x100 (x,y,z) printing area)
rectangular_chamber = BuildVolume(center=[0.0, 50.0, 0.0], size=[100.0, 100.0, 100.0], shape='box')

# Assign materials
box_1.material = mat.red_glass
box_2.material = mat.cyan_glass

# Implement gyroid and "counter" gyroid fluid form scene
box_1 = box_1.subtraction(gyroid_surf)
box_2 = box_2.intersection(gyroid_surf)

# Initialize our components
renderer = Scene(name="Implicit Engine", res=(1280, 720), camera=None, build_volume=rectangular_chamber, theme="Light", show_controls=True, objects=[box_1, box_2])

# Boilerplate for the execution loop
# --- Setup ---
while renderer.window.running:
    # 1. Handle Inputs using the track_user_inputs wrapper
    renderer.camera.update(renderer.window, renderer.handle_input)
    
    # 2. Render the Scene
    renderer.render(0.0)
    renderer.show()