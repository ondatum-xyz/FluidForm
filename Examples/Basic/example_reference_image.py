"""
Reference Image Overlay
=========================
Loads a reference image (e.g. an engineering drawing or texture swatch) as a
picture-in-picture overlay in the bottom-left corner of the view, alongside a
glass sphere — useful for tracing profiles or matching materials against a
source image while modelling.

Taichi GGUI (1.7.4) has no widget for displaying an image in its own
sub-window, so the overlay is composited directly into the rendered frame
each draw call instead of floating in a separate movable window. Open the
"Reference" tab in the controls panel to pan, zoom, adjust opacity, or clear
the image at runtime.

Run:
    python Examples/Basic/example_reference_image.py

Startup: about 3 s on a cold kernel cache, under 1 s once cached.
"""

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
    name="Reference Image Overlay",
    res=(1280, 720),
    build_volume=bv,
    show_controls=True,
    objects=[sphere],
    theme="Classic"
)

# --- 3. Import Reference Image ---
# We construct the path to the image in the Library folder.
# This loads the image and shows it as a picture-in-picture overlay,
# bottom-left. Use the "Reference" controls tab to pan/zoom/adjust opacity,
# or set renderer.show_ref_image = False to hide it without unloading it.
# Examples/Basic/<this file> -> three levels up is the repository root.
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
image_path = os.path.join(project_root, "Library", "Images", "Checkerboard_pattern.png")

print(f"Loading reference image from: {image_path}")
renderer.import_reference_image(image_path)

# Boilerplate for the execution loop
renderer.start()