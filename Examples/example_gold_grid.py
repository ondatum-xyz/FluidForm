import sys
import os
import taichi as ti

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Primitives import Box
from SceneRenderer import Scene, BuildVolume
from Library import MaterialsLibrary

# Initialize Materials
mat_lib = MaterialsLibrary()

# --- Grid Configuration ---
rows = 10  # Z-axis (Metallic)
cols = 10  # X-axis (Roughness)
spacing = 5.0
cube_size = ti.Vector([2.0, 2.0, 2.0])

# Calculate offsets to center the grid
grid_width = (cols - 1) * spacing
grid_depth = (rows - 1) * spacing
start_x = -grid_width / 2.0
start_z = -grid_depth / 2.0
start_y = 2.0 # Sits on the floor

# --- Create Objects ---
cubes = []
for y_idx in range(rows):
    for x_idx in range(cols):
        # Position
        pos = ti.Vector([
            start_x + x_idx * spacing,
            start_y,
            start_z + y_idx * spacing
        ])

        # Create the box
        box = Box(center=pos, bounds=cube_size)

        # --- Material Generation ---
        # Base gold material
        box.material = mat_lib.gold

        # Roughness varies on X-axis (0.05 to 0.95)
        roughness = 0.05 + 0.9 * (x_idx / max(1, cols - 1))
        box.material.roughness = roughness

        # Metallic varies on Z-axis (0.0 to 1.0)
        metallic = y_idx / max(1, rows - 1)
        box.material.metallic = metallic
        
        cubes.append(box)

# Define Build Volume
bv = BuildVolume(center=[0.0, 10.0, 0.0],
                 size=[grid_width + 10.0, 20.0, grid_depth + 10.0],
                 shape='box')

def main():
    renderer = Scene(
        name="Gold Material Grid",
        res=(1280, 720),
        build_volume=bv,
        show_controls=True,
        theme="Dark",
        objects=cubes
    )

    # Position Camera
    renderer.camera.cam.position(0, 45, 45)
    renderer.camera.cam.lookat(0, 0, 0)

    # Adjust lighting to highlight reflections
    renderer.set_sun_lighting(direction=(0.5, 0.8, 0.5), intensity=4.0)

    while renderer.window.running:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render(0.0)
        renderer.show()

if __name__ == "__main__":
    main()
