# FluidForm Wiki

FluidForm is a GPU-accelerated implicit geometry engine for 3D printing and visualisation, built in Python on top of [Taichi](https://taichi-lang.org/). Every shape is a **Signed Distance Field (SDF)**, evaluated live on the GPU — booleans, TPMS lattices, and mesh imports all compose into one scene that a ray marcher renders at interactive frame rates.

<p align="center">
  <img width="70%" alt="FluidForm renderer — boolean CSG with glass, copper and gyroid infill" src="https://raw.githubusercontent.com/GibbinsJosh/FluidForm/main/Renders/Light.png" />
</p>

This wiki is the detailed reference. The [README](https://github.com/GibbinsJosh/FluidForm#readme) is the pitch; this is the manual.

## Where to start

- New to the project? Read **[Installation](Installation)** then **[Quickstart](Quickstart)**.
- Want to understand how geometry is represented? Read **[Core Concepts](Core-Concepts)**.
- Looking for a specific shape, lattice, or material? Jump to **[Primitives](Primitives)**, **[Infills & Lattices](Infills-and-Lattices)**, or **[Materials](Materials)**.
- Want to see it in action first? Browse **[Examples](Examples)** — 20+ runnable scenes, from a primitive reference gallery to a rocket injector head.

## How the docs are organised

| Section | Covers |
|---|---|
| [Core Concepts](Core-Concepts) | `GeometryObject`, `Scene`, `Material` — the three classes everything else builds on |
| [Primitives](Primitives) | Every built-in SDF shape and its constructor |
| [Boolean CSG & Transforms](Boolean-CSG-and-Transforms) | `union`/`subtraction`/`intersection`, smooth blends, twist/bend/shear, tiling & patterns |
| [Infills & Lattices](Infills-and-Lattices) | TPMS surfaces (Gyroid, Schwarz P/D, Lidinoid, Neovius, …), skeletal vs. sheet, coordinate warping |
| [Materials](Materials) | The PBR material model and the 18 built-in presets |
| [Mesh Import & Export](Mesh-Import-and-Export) | STL/OBJ/3MF → SDF, and SDF → STL via marching cubes |
| [Fields & Point Clouds](Fields-and-Point-Clouds) | Density fields that drive variable infill thickness |
| [Fluid Simulation](Fluid-Simulation) | The particle-based fluid system |
| [Rendering](Rendering-Modes) | The WGSL path tracer, `render_image`, requirements |
| [Controls Panel](Controls-Panel) | The built-in GGUI panel — every tab, what it controls |
| [Camera & Keyboard](Camera-and-Keyboard) | Orbit/pan/zoom and every keybinding |
| [Examples](Examples) | What each example script demonstrates |
| [Performance](Performance) | BVH acceleration, SDF caching, LOD, and what actually costs GPU time |
| [Architecture](Architecture) | How the pieces fit together internally, for contributors |

## A note on accuracy

This wiki documents the code as it exists in the `fluidform/` package today — constructor signatures, method names, and defaults are read directly from source, not aspirational. If you find a mismatch, the source is always the tiebreaker.
