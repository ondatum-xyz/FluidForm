import os
import taichi as ti

from fluidform.Primitives import Sphere
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

mat_lib = MaterialsLibrary()

# --- 1. Glass Sphere ---
# We place a glass sphere in the center of the build plane.
# Radius 15.0, centered at Y=15.0 so it sits on the floor (Y=0).
sphere = Sphere(center=ti.Vector([0.0, 15.0, 0.0]), radius=15.0)
sphere.material = mat_lib.clear_glass
sphere.material.roughness = 0.05 # Slight roughness for realism

# --- 2. Setup Scene ---
bv = BuildVolume(center=[0.0, 20.0, 0.0], size=[60.0, 60.0, 60.0])

renderer = Scene(
    name="Image Import Example",
    res=(1280, 720),
    build_volume=bv,
    show_controls=True,
    objects=[sphere],
    theme="Classic"
)

# --- 3. Import Reference Image ---
# We construct the path to the image in the Library folder.
# This will load the image and display it in a movable GUI window within the scene.
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
image_path = os.path.join(project_root, "Library", "Images", "Checkerboard_pattern.png")

print(f"Loading reference image from: {image_path}")
renderer.import_reference_image(image_path)

# Boilerplate for the execution loop
# --- Setup ---
is_compiled = False

while renderer.window.running:
    if not is_compiled:
        renderer.precompile()
        is_compiled = True
    else:
        # 3. Normal high-speed rendering
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()