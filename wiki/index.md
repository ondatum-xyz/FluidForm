# FluidForm

FluidForm is a Python library for implicit geometry, aimed at design for 3D printing. Every shape is a signed distance field (SDF): a box, a gyroid lattice and an imported STL are all functions of position, so booleans, lattice infills and offsets compose without meshing. Scenes are drawn by a WGSL path tracer running on [wgpu](https://github.com/pygfx/wgpu-py); evaluating, meshing and exporting run on NumPy, or sample their grids on the GPU when there is one. Install it with `pip install fluidform`.

<p align="center">
  <img width="70%" alt="A graded-gyroid heat exchanger with a glass wall and a cut-away housing, path traced in FluidForm" src="https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Renders/Light.png" />
</p>

The [README](https://github.com/ondatum-xyz/FluidForm#readme) is the overview. These pages are the manual; the [API reference](api/index.md) lists every public class and function.

## Where to start

1. [Installation](Installation.md): requirements, installing from PyPI or a clone, checking that it works.
2. [Quickstart](Quickstart.md): a first scene, in a window and as an image file.
3. [Core Concepts](Core-Concepts.md): `GeometryObject`, `Scene`, `Material`, `BuildVolume` and `Camera`.
4. [Examples](Examples.md): every example script and what it shows.

## Pages

### Geometry

| Page | Covers |
|---|---|
| [Primitives](Primitives.md) | Every built-in shape and its constructor |
| [Boolean CSG & Transforms](Boolean-CSG-and-Transforms.md) | `union`, `subtraction`, `intersection`, smooth blends, shells, twist, bend, shear, tiling and patterns |
| [Surface Textures](Surface-Textures.md) | Height maps displaced into a shape's surface |
| [Infills & Lattices](Infills-and-Lattices.md) | Gyroid, Schwarz P and D, Lidinoid, Neovius and the other lattices; skeletal and sheet forms; field-driven thickness; measuring a lattice (`analyse_lattice`) |
| [Pipes & Sweeps](Pipes-and-Sweeps.md) | Pipes, splines, sweeps, pipe networks, fractal manifolds and evolving sections |
| [Custom SDFs](Custom-SDFs.md) | Writing your own shape with `CustomSDF` |
| [Materials](Materials.md) | The material model and the built-in presets |

### Data in and out

| Page | Covers |
|---|---|
| [Mesh Import & Export](Mesh-Import-and-Export.md) | STL, OBJ and 3MF in; STL, 3MF and STEP out; large meshes in blocks; build records; voxel export |
| [Medical Imaging](Medical-Imaging.md) | CT and MRI scans (DICOM, NIfTI) as SDF objects |
| [Grid Edits](Grid-Edits.md) | Offset, shell, smoothing and booleans on the baked SDF grid |
| [Printability](Printability.md) | Overhang analysis and minimum feature size checks |
| [Structural Optimisation](Structural-Optimisation.md) | FEA, stress-graded lattices and topology optimisation (experimental) |
| [Flow Through a Part](Flow-Through-a-Part.md) | Liquid flow solved from the model and drawn on its walls (experimental, optional) |
| [Fields & Point Clouds](Fields-and-Point-Clouds.md) | Point clouds and the fields that drive lattice thickness |
| [Fluid Simulation](Fluid-Simulation.md) | The particle system, and what it does not model |
| [Scene Files](Scene-Files.md) | Saving and loading scenes, and undo |

### Rendering and the viewer

| Page | Covers |
|---|---|
| [Rendering](Rendering-Modes.md) | The path tracer, lights, HDRI, themes, rendering without a window |
| [Production finishes](Production-Finishes.md) | Render a part as printed (FDM, powder bed, resin) or machined, without changing its export |
| [Controls Panel](Controls-Panel.md) | Every tab of the built-in panel |
| [Camera & Keyboard](Camera-and-Keyboard.md) | Mouse controls and key bindings |

### Reference

| Page | Covers |
|---|---|
| [Examples](Examples.md) | The scripts in `Examples/`, with their command-line flags |
| [Performance](Performance.md) | What costs time in rendering and in export, the BVH, the SDF cache, tips for heavy scenes |
| [Architecture](Architecture.md) | How the package fits together, for contributors |

## Accuracy

These pages describe version 0.6.0. Signatures and defaults were read from the source, and every Python snippet was run. Where a page and the code disagree, the code is right; please open an issue.
