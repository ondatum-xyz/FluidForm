import taichi as ti

from fluidform.FluidSystem import FluidSystem
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Primitives import Box
from fluidform.Assets.Library import MaterialsLibrary

# Create Fluid System
fluid = FluidSystem(max_particles=50000, radius=0.15)

# Spawn a block of fluid above the container
fluid.spawn_cube(count=50000, center=ti.Vector([0.0, 30.0, 0.0]), size=10.0)

# Glass container — visual only (physics boundary hardcoded in FluidSystem to ±20 X/Z, Y≥0)
container = Box(center=ti.Vector([0.0, 10.0, 0.0]), bounds=ti.Vector([20.0, 10.0, 20.0]))
mat_lib = MaterialsLibrary()
container.material = mat_lib.clear_glass

# Physics obstacle: particles bounce off the container walls
fluid.obstacle = container

bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0], shape='box')

# Physics steps automatically each frame inside renderer.render().
# Control with: renderer.fluid_paused = True/False, renderer.fluid_speed = 0.5
renderer = Scene(
    name="Fluid System Example",
    res=(1280, 720),
    build_volume=bv,
    show_controls=True,
    objects=[fluid, container]
)

is_compiled = False

while renderer.window.running:
    if not is_compiled:
        renderer.precompile()
        is_compiled = True
    else:
        renderer.camera.update(renderer.window, renderer.handle_input)
        renderer.render()
        renderer.show()
