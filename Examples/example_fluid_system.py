import taichi as ti

from fluidform.FluidSystem import FluidSystem
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Primitives import Box
from fluidform.Assets.Library import MaterialsLibrary

# Create Fluid System
# Max particles 50k
fluid = FluidSystem(max_particles=50000, radius=0.15)

# Spawn a block of fluid
print("Spawning Fluid...")
# Spawning 20k particles in a cube shape
fluid.spawn_cube(count=50000, center=ti.Vector([0.0, 15.0, 0.0]), size=10.0)

# Create a container box (visual only)
# The physics bounds are currently hardcoded in FluidSystem.py to +/- 20 in X/Z and 0 in Y
# We create a glass box to visualize these boundaries
container = Box(center=ti.Vector([0.0, 10.0, 0.0]), bounds=ti.Vector([20.0, 10.0, 20.0]))
mat_lib = MaterialsLibrary()
container.material = mat_lib.clear_glass

# Define Build Volume
bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0], shape='box')

# Initialize Scene
# We pass the fluid object. SceneRenderer detects it's a FluidSystem and handles it.
renderer = Scene(
    name="Fluid System Example", 
    res=(1280, 720), 
    build_volume=bv, 
    show_controls=True,
    objects=[fluid, container]
)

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