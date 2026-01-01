import taichi as ti

from GeometryObject import Box, Gyroid, GeometryObject
from SceneRenderer import Scene, Camera, BuildVolume
from Library import MaterialsLibrary

# Instantiate objects
geo = GeometryObject()
mat = MaterialsLibrary()

gyroid_surf = Gyroid(period=5.0, thickness=0.5)
box_1 = Box(center=ti.Vector([-5.0, 10.0, 0.0]), bounds=ti.Vector([10.0, 10.0, 10.0]))
box_2 = Box(center=ti.Vector([5.0, 10.0, 0.0]), bounds=ti.Vector([10.0, 10.0, 10.0]))

# Define Build Volume (e.g., 100x100x100 (x,y,z) printing area)
rectangular_chamber = BuildVolume(center=[0.0, 50.0, 0.0], size=[100.0, 100.0, 100.0], shape='box')

# Coordinate system

@ti.func
def my_custom_scene(p):
    k = 0.005 # Smoothness blending factor
    
    # Gyroid Surface
    g = gyroid_surf.SDF(p)

    # Offset the gyroid surface
    g = geo.offset(g, -0.005)

    # Intersection of a Box and a Gyroid
    b1 = box_1.SDF(p)
    
    b1 = geo.intersection(b1, g, k)

    # Subtraction of gyroid from box
    b2 = box_2.SDF(p)
    b2 = geo.subtraction(b2, g, k)

    # Where x > 0, use b2, else use b1
    scene = geo.union(b1, b2, k)

    # Create a reference at the origin

    # Floor at Y = -1.0
    #floor = ref.plane_SDF(p, origin=ti.Vector([0.0, 1.0, 0.0]), normal=ti.Vector([0.0, 1.0, 0.0]), q=ti.Vector([0, 0, 0, 1]))
    
    # Coordinate system at world origin
    #gizmo = ref.coordinate_system_SDF(p, origin=ti.Vector([0.0, 0.0, 0.0]), size=1.0, thickness=1.0, q=ti.Vector([0, 0, 0, 1]))
    
    # Create a plane platform
    return scene

# Boilerplate for the execution loop
# --- Setup ---

# Initialize our components
renderer = Scene(name="Implicit Engine", res=(1280, 720), camera=None, build_volume=rectangular_chamber, theme="Modern", material=mat.red_glass, show_controls=True)

while renderer.window.running:
    # 1. Handle Inputs using the track_user_inputs wrapper
    renderer.camera.update(renderer.window, renderer.handle_input)
    
    # 2. Render the Scene
    # We pass the extracted position and target from the GGUI camera
    renderer.render(0.0, my_custom_scene)
    renderer.show()