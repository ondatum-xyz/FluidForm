import taichi as ti

from GeometryObject import Gyroid, GeometryObject
from Primitives import Box
from SceneRenderer import Scene, Camera, BuildVolume
from Library import MaterialsLibrary
from References import Gizmo, RefPlane

# Instantiate objects
geo = GeometryObject()
mat = MaterialsLibrary()

gyroid_surf = Gyroid(period=5.0, thickness=1.0)
box_1 = Box(center=ti.Vector([-5.0, 10.0, 0.0]), bounds=ti.Vector([10.0, 10.0, 10.0]))
box_2 = Box(center=ti.Vector([5.0, 10.0, 0.0]), bounds=ti.Vector([10.0, 10.0, 10.0]))

# Define Build Volume (e.g., 100x100x100 (x,y,z) printing area)
rectangular_chamber = BuildVolume(center=[0.0, 50.0, 0.0], size=[100.0, 100.0, 100.0], shape='box')

# Reference Objects
gizmo = Gizmo(center=ti.Vector([0.0, 0.0, 0.0]), size=5.0)
gizmo.material = mat.matte_white
ref_plane = RefPlane(center=ti.Vector([0.0, 0.0, 0.0]), normal=ti.Vector([0.0, 1.0, 0.0]), clip_center=rectangular_chamber.center_val, clip_size=rectangular_chamber.size_val)
ref_plane.material = mat.default_grey

# Assign materials
box_1.material = mat.red_glass
box_2.material = mat.cyan_glass

# Initialize our components
# We initialize the renderer here so that 'custom_scene' can access 'renderer.show_references'
renderer = Scene(name="Implicit Engine", res=(1280, 720), camera=None, build_volume=rectangular_chamber, theme="Light", show_controls=True)

# Add critical lighting to the scene
renderer.set_sun_lighting(direction=(0.5, 0.4, 0.5), color=(1.0, 0.9, 0.8), intensity=5.0)


# Coordinate system

@ti.func
def custom_scene(p):
    k = 0.005 # Smoothness blending factor
    
    # Gyroid Surface
    g = gyroid_surf.SDF(p)

    # Offset the gyroid surface
    g = geo.offset(g, -0.005)

    # Intersection of a Box and a Gyroid
    b1 = box_1.SDF(p)
    b1 = geo.intersection(b1, g, k)
    mat1 = box_1.material

    # Subtraction of gyroid from box
    b2 = box_2.SDF(p)
    b2 = geo.subtraction(b2, g, k)
    mat2 = box_2.material

    # Create a plane platform
    res_d = b1
    res_mat = mat1
    if b2 < b1:
        res_d = b2
        res_mat = mat2
        
    # Add References (Togglable)
    if renderer.show_references[None]:
        d_gizmo, mat_gizmo = gizmo.SDF_with_material(p)
        d_plane = ref_plane.SDF(p)
        
        if d_gizmo < res_d:
            res_d = d_gizmo
            res_mat = mat_gizmo
        
        if d_plane < res_d:
            res_d = d_plane
            res_mat = ref_plane.material
            
    return res_d, res_mat

# Boilerplate for the execution loop
# --- Setup ---
while renderer.window.running:
    # 1. Handle Inputs using the track_user_inputs wrapper
    renderer.camera.update(renderer.window, renderer.handle_input)
    
    # 2. Render the Scene
    # We pass the extracted position and target from the GGUI camera
    renderer.render(0.0, custom_scene)
    renderer.show()