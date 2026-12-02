# Fluid Simulation

`FluidSystem` is a particle system drawn as a liquid surface. It is a visual aid for showing how a liquid might fall onto or through a part. It is not a fluid solver.

## What it does and does not do

It does:

- Move each particle under gravity (9.8 units/s² along −Y).
- Bounce particles off a floor at `y = 0` and off four walls at `x = ±20` and `z = ±20`.
- Push particles out of one obstacle object, using that object's signed distance.
- Draw the particles as one blended surface (metaballs) with a water material.
- Export the current surface as a mesh.

It does not:

- Model any interaction between particles. There is no pressure, viscosity, surface tension or incompressibility. Particles pass through each other, and a pool of them does not fill up; it flattens onto the floor.
- Solve any flow equations. It is not SPH and not CFD. Do not read flow rates, pressure drops, fill times or wetting from it.
- Let you configure the physics. Gravity, the floor, the walls and the bounce and friction factors are constants in `fluidform/fluid_system.py`.
- Collide with more than one obstacle object. Combine the parts into one object first.

## Creating a fluid

```text
FluidSystem(max_particles=100000, domain_size=(64, 64, 64), radius=0.15, origin=None, seed=None)
```

| Parameter | Meaning |
|---|---|
| `max_particles` | Capacity. |
| `domain_size` | Size of the region used for the rendering lookup grid, in units of 1 mm cells. |
| `radius` | Particle radius in mm. It sets both the collision distance and the size of each blob. |
| `origin` | Lower corner of that region. By default `(-20, 0, -20)` when the domain is at least 40 wide in X and Z, and `(0, 0, 0)` otherwise. |
| `seed` | Seed for the random positions `spawn_cube` generates. |

The default material is water: colour `(0.1, 0.6, 0.9)`, alpha 0.4, IOR 1.33. Change it by assigning `fluid.material` or its fields.

| Method | Meaning |
|---|---|
| `spawn_cube(count, center, size)` | Add `count` particles at random positions in a cube of side `size` round `center`, moving down at 5 units/s. Stops at `max_particles`. |
| `set_particles(positions, velocities=None, colors=None)` | Replace all particles with your own arrays. Raises `ValueError` when there are more than `max_particles`. |
| `update(dt, obstacle=None)` | Advance one step of `dt` seconds. `obstacle` overrides `fluid.obstacle` for that step. |
| `reset()` | Remove all particles. |

| Attribute | Meaning |
|---|---|
| `count` | Number of live particles. |
| `positions`, `velocities` | NumPy arrays, `max_particles` rows; the first `count` rows are live. |
| `obstacle` | The object particles collide with, or `None`. |

## Stepping it yourself

```python
import numpy as np
from fluidform import FluidSystem, Sphere

ball = Sphere(center=(0.0, 4.0, 0.0), radius=3.0)

fluid = FluidSystem(max_particles=2000, radius=0.3, seed=0)
fluid.obstacle = ball
fluid.spawn_cube(500, center=(0.0, 12.0, 0.0), size=3.0)

for _ in range(60):
    fluid.update(1.0 / 30.0)

live = fluid.positions[:fluid.count]
print(fluid.count, "particles")
print("lowest:", float(live[:, 1].min()), "highest:", float(live[:, 1].max()))
print("closest to the ball:", float(ball.evaluate(live.astype(np.float64)).min()))
```

Collision uses `obstacle.evaluate(points)`. Any `GeometryObject` works, including one built with CSG. A particle found within one particle radius of the obstacle is moved back out along the surface normal and loses most of its speed into the surface.

Because collision is checked once per step, a fast particle can pass straight through an obstacle thinner than the distance it travels in one step. Use smaller steps for thin walls.

## In a scene

Add the fluid to the scene like any other object. The scene steps every `FluidSystem` once per `render()` call, in a window and headless alike, so the liquid moves while the viewer runs.

```python
from fluidform import Scene, BuildVolume, Camera, Sphere, FluidSystem

ball = Sphere(center=(0.0, 4.0, 0.0), radius=3.0, color=(0.8, 0.8, 0.8))

fluid = FluidSystem(max_particles=2000, radius=0.3, seed=0)
fluid.obstacle = ball
fluid.spawn_cube(500, center=(0.0, 12.0, 0.0), size=3.0)

scene = Scene(
    name="Fluid on a ball",
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0]),
    camera=Camera(pos=(20.0, 18.0, 28.0), target=(0.0, 5.0, 0.0)),
    objects=[ball, fluid],
    show_controls=True,
)
scene.start()
```

| Scene attribute | Meaning |
|---|---|
| `scene.fluid_paused` | `True` stops the stepping. |
| `scene.fluid_speed` | Multiplier on the time step. |

The step is the real time since the last frame, limited to 1/30 s, times `fluid_speed`.

With `show_controls=True` the controls panel has a Fluid tab: Paused, Step, Speed, a Spawn group (Count, Height, Size) and Reset. See [Controls Panel](Controls-Panel.md).

The fluid is never baked into the scene's distance grid, so [Grid Edits](Grid-Edits.md) do not act on it.

## Freezing the surface to a mesh

```text
scene.freeze_fluid(fluid_system, filename=None, resolution=128, bounds=None)
```

Meshes the fluid's current surface with marching cubes. Returns a `trimesh.Trimesh`, or `None` when there is no surface. With `filename` it also writes the mesh.

```python
from fluidform import Scene, BuildVolume, Sphere, FluidSystem

ball = Sphere(center=(0.0, 4.0, 0.0), radius=3.0)
fluid = FluidSystem(max_particles=2000, radius=0.3, seed=0)
fluid.obstacle = ball
fluid.spawn_cube(500, center=(0.0, 12.0, 0.0), size=3.0)
for _ in range(60):
    fluid.update(1.0 / 30.0)

scene = Scene(
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0]),
    objects=[ball, fluid],
    headless=True,
)
mesh = scene.freeze_fluid(fluid, "fluid.stl", resolution=48)
print(len(mesh.faces), "triangles")
```

## See also

- `Examples/Features/example_fluid_gyroid.py`: particles falling through a gyroid filter. It shows how to wrap several parts in one obstacle.
- [Mesh Import and Export](Mesh-Import-and-Export.md)
