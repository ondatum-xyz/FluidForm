import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Primitives import Box, Sphere
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Materials
mat_lib = MaterialsLibrary()

# --- Grid Configuration ---
rows = 5
cols = 5
spacing = 5.0
cube_size = ti.Vector([2.0, 2.0, 2.0])

grid_width = (cols - 1) * spacing
grid_depth = (rows - 1) * spacing
start_x = -grid_width / 2.0
start_z = -grid_depth / 2.0
start_y = 2.0

# --- Create Objects ---
objects = []
silver_color = ti.Vector([0.97, 0.96, 0.91])

for y_idx in range(rows):
    for x_idx in range(cols):
        pos = ti.Vector([
            start_x + x_idx * spacing,
            start_y,
            start_z + y_idx * spacing
        ])

        box = Box(center=pos, bounds=cube_size)

        box.material.color = silver_color
        box.material.alpha = 1.0

        roughness = 0.05 + 0.9 * (x_idx / max(1, cols - 1))
        box.material.roughness = roughness

        metallic = y_idx / max(1, rows - 1)
        box.material.metallic = metallic
        
        objects.append(box)

# Add a reflective sphere above the grid
sphere = Sphere(center=ti.Vector([0.0, 15.0, 0.0]), radius=4.0)
sphere.material.color = ti.Vector([0.8, 0.1, 0.1]) # Shiny Red
sphere.material.alpha = 1.0
sphere.material.metallic = 1.0
sphere.material.roughness = 0.05
objects.append(sphere)


# Define Build Volume
bv = BuildVolume(center=[0.0, 10.0, 0.0],
                 size=[grid_width + 10.0, 20.0, grid_depth + 10.0],
                 shape='box')

def main():
    renderer = Scene(
        name="Metal Material Grid",
        res=(1280, 720),
        build_volume=bv,
        show_controls=True,
        objects=objects
    )

    renderer.camera.cam.position(0, 45, 45)
    renderer.camera.cam.lookat(0, 0, 0)

    renderer.set_sun_lighting(direction=(0.5, 0.8, 0.5), intensity=4.0)

    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0)
        renderer.show()

if __name__ == "__main__":
    main()
