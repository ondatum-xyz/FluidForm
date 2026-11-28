# FluidForm Wiki

FluidForm is a Python library for implicit geometry, aimed at design for 3D printing. Every shape is a signed distance field (SDF): a box, a gyroid lattice and an imported STL are all functions of position, so booleans, lattice infills and offsets compose without meshing. Scenes are drawn by a WGSL path tracer running on [wgpu](https://github.com/pygfx/wgpu-py); evaluating, meshing and exporting run on NumPy.

<p align="center">
  <img width="70%" alt="A graded-gyroid heat exchanger with a glass wall and a cut-away housing, path traced in FluidForm" src="https://raw.githubusercontent.com/GibbinsJosh/FluidForm/main/Renders/Light.png" />
</p>

The [README](https://github.com/GibbinsJosh/FluidForm#readme) is the overview. This wiki is the manual.

## Where to start

1. [Installation](Installation): requirements, installing from a clone, checking that it works.
2. [Quickstart](Quickstart): a first scene, in a window and as an image file.
3. [Core Concepts](Core-Concepts): `GeometryObject`, `Scene`, `Material`, `BuildVolume` and `Camera`.
4. [Examples](Examples): every example script and what it shows.

## Pages

### Geometry

| Page | Covers |
|---|---|
| [Primitives](Primitives) | Every built-in shape and its constructor |
| [Boolean CSG & Transforms](Boolean-CSG-and-Transforms) | `union`, `subtraction`, `intersection`, smooth blends, shells, twist, bend, shear, tiling and patterns |
| [Infills & Lattices](Infills-and-Lattices) | Gyroid, Schwarz P and D, Lidinoid, Neovius and the other lattices; skeletal and sheet forms; field-driven thickness |
| [Pipes & Sweeps](Pipes-and-Sweeps) | Pipes, splines, sweeps, pipe networks, fractal manifolds and evolving sections |
| [Custom SDFs](Custom-SDFs) | Writing your own shape with `CustomSDF` |
| [Materials](Materials) | The material model and the built-in presets |

### Data in and out

| Page | Covers |
|---|---|
| [Mesh Import & Export](Mesh-Import-and-Export) | STL, OBJ and 3MF in; STL and STEP out; voxel export |
| [Grid Edits](Grid-Edits) | Offset, shell, smoothing and booleans on the baked SDF grid |
| [Printability](Printability) | Overhang analysis and minimum feature size checks |
| [Fields & Point Clouds](Fields-and-Point-Clouds) | Point clouds and the fields that drive lattice thickness |
| [Fluid Simulation](Fluid-Simulation) | The particle system, and what it does not model |
| [Scene Files](Scene-Files) | Saving and loading scenes, and undo |

### Rendering and the viewer

| Page | Covers |
|---|---|
| [Rendering](Rendering-Modes) | The path tracer, lights, HDRI, themes, rendering without a window |
| [Controls Panel](Controls-Panel) | Every tab of the built-in panel |
| [Camera & Keyboard](Camera-and-Keyboard) | Mouse controls and key bindings |

### Reference

| Page | Covers |
|---|---|
| [Examples](Examples) | The scripts in `Examples/`, with their command-line flags |
| [Performance](Performance) | What costs time, the BVH, the SDF cache, tips for heavy scenes |
| [Architecture](Architecture) | How the package fits together, for contributors |

## Accuracy

These pages describe version 0.4.1. Signatures and defaults were read from the source, and every Python snippet was run. Where a page and the code disagree, the code is right; please open an issue.
