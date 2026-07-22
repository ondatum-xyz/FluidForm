"""
Fluid Through a Gyroid
======================
Combines real-time particle fluid simulation with gyroid lattice geometry.

Fluid particles are spawned above a gyroid-infilled box and fall through its
tortuous channels under gravity. The gyroid acts as both a visual object and
a collision obstacle — set via fluid.obstacle so step_physics() enforces the
SDF boundary automatically each frame.

Physics step automatically inside Scene.render(); use fluid_paused and
fluid_speed to control the simulation from the controls window.

Run:
    python Examples/Advanced/example_fluid_gyroid.py
"""
# TODO: Make more impressive with a prerssure driven inlet outlet flow setup driving the fluid through the gyroid, rather than just gravity. Creating a heat exchanger style setup with hot fluid entering from one side and cold fluid exiting the other would be a great demo of the gyroid's high surface area and flow characteristics.
# 

import taichi as ti

from fluidform.FluidSystem import FluidSystem
from fluidform.Infills import Gyroid
from fluidform.Primitives import Box
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

# Fluid starts above the gyroid and falls through its channels
fluid = FluidSystem(max_particles=60000, radius=0.12)
fluid.spawn_cube(count=50000, center=ti.Vector([0.0, 55.0, 0.0]), size=10.0)

# Sheet gyroid bounded to a box — creates channels for the fluid to flow through
gyroid = Gyroid(period=15.0, thickness=1.0, lattice_type='sheet')
bounds = Box(center=ti.Vector([0.0, 15.0, 0.0]), bounds=ti.Vector([20.0, 15.0, 20.0]))
obstacle = bounds.intersection(gyroid)

mat_lib = MaterialsLibrary()
obstacle.material = mat_lib.copper

# Fluid collides with the gyroid surface
fluid.obstacle = obstacle

bv = BuildVolume(center=[0.0, 20.0, 0.0], size=[50.0, 60.0, 50.0])

# Physics steps automatically each frame inside renderer.render().
renderer = Scene(
    name="Fluid in Gyroid",
    res=(1280, 720),
    build_volume=bv,
    show_controls=True,
    objects=[fluid, obstacle]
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
