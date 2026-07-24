# Fluid Simulation

`fluidform/FluidSystem.py` — a real-time, SPH-style particle fluid that renders via metaball smooth-union of nearby particles, and can collide against any SDF in the scene.

```python
from fluidform.FluidSystem import FluidSystem

fluid = FluidSystem(max_particles=100000, domain_size=(64, 64, 64), radius=0.15)
```

`FluidSystem(max_particles=100000, domain_size=(64,64,64), radius=0.15)` — a `GeometryObject` subclass, `bakeable=False` (always evaluated live, never SDF-cached — it's constantly moving). Defaults to a water-like material (`color=(0.1,0.6,0.9), alpha=0.4, metallic=0.1, roughness=0.1, ior=1.33`) rather than the base-class grey default.

Physics is not user-configurable beyond geometry — gravity is hardcoded at `-9.8` in `step_physics`, and there's no viscosity model; what exists is floor bounce, box containment, and, when a collision obstacle is supplied, restitution (`0.3`) and friction (`0.9`–`0.1`) against that obstacle's SDF surface.

## Adding a fluid to a scene

Just include the `FluidSystem` instance in `Scene(objects=[...])` — no separate "add" call:

```python
scene = Scene(..., objects=[container, fluid])
```

`Scene.__init__` filters `self.fluid_systems = [o for o in objects if isinstance(o, FluidSystem)]`, and every `render()` call steps physics for all of them (unless `scene.fluid_paused`, which the **Fluid** controls tab exposes — see [Controls Panel](Controls-Panel)).

## Key methods

- `spawn_cube(count, center, size)` — a kernel that spawns `count` particles in a cube region.
- `update(dt, obstacle=None)` — advances physics by `dt`; if `obstacle` isn't passed, falls back to `self.obstacle`.
- `reset()` — clears all particles.
- `SDF(p)` (`@ti.func`) — the particle system's own metaball SDF: a smooth union over neighboring particles found via the spatial hash, which is what makes the fluid render as a continuous surface rather than discrete spheres.

## Collision with scene geometry

Pass another `GeometryObject`'s SDF as `obstacle` (directly, or via the container object used in your scene) to have the fluid collide against arbitrary implicit geometry — a glass container, a Gyroid lattice, anything else in the scene. `Examples/Advanced/example_fluid_system.py` pours particles into a glass container acting as an SDF collision boundary; `Examples/Advanced/example_fluid_gyroid.py` drops particles through a Gyroid-infilled box, using the lattice as both visual geometry and a physics obstacle — a way to visualise a TPMS surface's flow characteristics.

## Controls-panel access

When a scene includes any `FluidSystem`, the **Fluid** tab appears in the controls panel automatically: pause/step/speed controls under *Physics*, and count/height/size spawn controls with Spawn/Reset buttons under *Spawn Controls* (calling `spawn_cube()`/`reset()` under the hood). See [Controls Panel](Controls-Panel).
