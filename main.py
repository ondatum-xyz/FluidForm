import taichi as ti
from GeometryKernel import GeometryKernel
from SceneRenderer import SceneRenderer, Camera

origin = ti.Vector([0.0, 0.0, 0.0])

@ti.func
def my_custom_scene(p):
    # Intersection of a Box and a Gyroid
    b1 = geo.box_sdf(p, c=origin, b=ti.Vector([1.0, 1.0, 1.0]))
    g = geo.gyroid_sdf(p, c=origin, period=0.5, thickness=0.1)
    scene = ti.max(b1, g)

    # Add a box off the side
    b2 = geo.box_sdf(p, c=ti.Vector([1.0, 0.0, 0.0]), b=ti.Vector([1.0, 1.0, 1.0]))
    scene = ti.min(scene, b2)

    # Create a plane platform
    return scene

# Boilerplate for the execution loop
# --- Setup ---
window = ti.ui.Window("Implicit Engine", res=(1280, 720), fps_limit=60)
canvas = window.get_canvas()

# Initialize our components
geo = GeometryKernel()
renderer = SceneRenderer(res=res)
camera = Camera(pos=(3, 2, 3), target=(0, 0, 0))

while window.running:
    # 1. Handle Inputs using the track_user_inputs wrapper
    camera.update(window)
    
    # 2. Render the Scene
    # We pass the extracted position and target from the GGUI camera
    renderer.render(0.0, my_custom_scene, camera)
    
    # 3. Set the image to the GGUI canvas
    canvas.set_image(renderer.pixels)
    window.show()