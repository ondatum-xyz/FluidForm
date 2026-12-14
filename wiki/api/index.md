# API reference

Everything below imports straight from the package:

```python
from fluidform import Scene, Box, Gyroid, MaterialsLibrary
```

Four modules are imported on their own: `fluidform.physics`, `fluidform.textures`,
`fluidform.studio` and `fluidform.denoise`, and build records come from `fluidform.build_record`.

The package is the geometry core. The domain libraries, `fluidform.medical` and `fluidform.physics`,
are subpackages beside it: the core never imports them, so `import fluidform` loads neither until you
use one ([Architecture](../Architecture.md#domain-libraries)).

Generated from the docstrings. The [manual](../index.md) explains how the pieces fit together.

| Page | Covers |
|---|---|
| [Scene](scene.md) | The scene, its camera and build volume. |
| [Geometry objects and materials](geometry.md) | The base class every shape derives from, custom SDFs, materials and vectors. |
| [Primitives](primitives.md) | The built-in shapes. |
| [Lattice infills](infills.md) | Triply periodic minimal surfaces and other lattices. |
| [Meshes, fluids and fields](meshes-fields.md) | Imported meshes, particle fluids, point clouds and fields. |
| [Generative geometry](generative.md) | Pipe networks, fractal manifolds and evolving sections. |
| [Export and analysis](export.md) | Meshing, voxelising, printability checks, lattice metrology and build records. |
| [Production finishes](finishes.md) | Render-only production surfaces and production limits. |
| [Surface textures](textures.md) | `fluidform.textures`: height maps for `displace()`. |
| [Studio environment](studio.md) | `fluidform.studio`: a procedural studio to light renders, with no HDRI file. |
| [Denoising](denoise.md) | `fluidform.denoise` (experimental): Open Image Denoise for path-traced renders. |
| [Runtime](runtime.md) | Initialisation and logging. |

## Libraries

| Page | Covers |
|---|---|
| [Medical imaging](medical.md) | `fluidform.medical`: CT and MRI scans read as volumes and thresholded into shapes. |
| [Structural optimisation](physics.md) | `fluidform.physics` (experimental): FEA, stress-graded lattices, topology optimisation. |
