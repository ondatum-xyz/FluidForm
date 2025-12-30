import taichi as ti

from GeometryKernel import Box, Gyroid, GeometryKernel
from SceneRenderer import Scene, Camera

# Instantiate geometry objects
geo = GeometryKernel()
gyroid_surf = Gyroid(period=0.5, thickness=0.2)
box_1 = Box(center=ti.Vector([-0.5, 0.0, 0.0]), bounds=ti.Vector([1.0, 1.0, 1.0]))
box_2 = Box(center=ti.Vector([0.5, 0.0, 0.0]), bounds=ti.Vector([1.0, 1.0, 1.0]))

@ti.func
def my_custom_scene(p):
    k = 0.005 # Smoothness blending factor
    
    # Gyroid Surface
    g = gyroid_surf.sdf(p)

    # Offset the gyroid surface
    g = geo.offset(g, -0.005)

    # Intersection of a Box and a Gyroid
    b1 = box_1.sdf(p)
    
    b1 = geo.intersection(b1, g, k)

    # Subtraction of gyroid from box
    b2 = box_2.sdf(p)
    b2 = geo.subtraction(b2, g, k)

    # Where x > 0, use b2, else use b1
    scene = geo.union(b1, b2, k)

    # Create a reference at the origin

    # Floor at Y = -1.0
    #floor = ref.plane_sdf(p, origin=ti.Vector([0.0, 1.0, 0.0]), normal=ti.Vector([0.0, 1.0, 0.0]), q=ti.Vector([0, 0, 0, 1]))
    
    # Coordinate system at world origin
    #gizmo = ref.coordinate_system_sdf(p, origin=ti.Vector([0.0, 0.0, 0.0]), size=1.0, thickness=1.0, q=ti.Vector([0, 0, 0, 1]))
    
    # Create a plane platform
    return scene

# Boilerplate for the execution loop
# --- Setup ---
window = ti.ui.Window("Implicit Engine", res=(1280, 720), fps_limit=60)
canvas = window.get_canvas()

# Initialize our components
renderer = Scene(name="Implicit Engine", res=(1280, 720))


while window.running:
    # 1. Handle Inputs using the track_user_inputs wrapper
    renderer.camera.update(window)
    
    # 2. Render the Scene
    # We pass the extracted position and target from the GGUI camera
    renderer.render(0.0, my_custom_scene)
    
    # 3. Set the image to the GGUI canvas
    canvas.set_image(renderer.pixels)
    window.show()