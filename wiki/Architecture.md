# Architecture

This page is for contributors. It maps the package, follows an object from Python to pixels, and lists the steps to add a primitive. `Docs/SDF_IR.md` is the full design record; `Docs/DIRECT_SDF_TO_IR.md` covers custom shapes.

## The short version

1. A geometry object is plain Python: attributes plus a list of the operators applied to it.
2. `obj.to_ir()` turns it into an IR tree, a small tree of frozen dataclass nodes.
3. The IR has two backends that must agree: NumPy on the CPU and WGSL on the GPU.
4. The scene's trees are compiled into one WGSL shader, and a path tracer marches it.

No part of the library depends on Taichi.

## Package map

Everything is in `fluidform/`. Public names are re-exported lazily from `fluidform/__init__.py`.

### Geometry

| Module | Holds |
|---|---|
| `geometry_object.py` | `GeometryObject`, the base class: material, CSG, transforms, patterns, `to_ir()`, `evaluate()`, `sample()`. Also `Material`. |
| `primitives.py` | The built-in shapes. |
| `infills.py` | TPMS lattices and `GridLattice`. |
| `custom_sdf.py` | `CustomSDF`: a user shape written as WGSL plus NumPy. |
| `mesh_object.py` | `MeshObject`: an STL, OBJ or 3MF baked to a distance grid. |
| `evolving_section.py` | Solids whose 2D cross-section changes along their length. |
| `fractal_manifold.py`, `pipe_network.py` | Branching pipework. |
| `fluid_system.py`, `point_cloud.py`, `field.py` | Particles, point clouds and density fields. |
| `references.py` | Gizmos, datum planes, construction lines, reference images. |
| `vec.py` | `Vec`, `vec3`, `vec4`: the small vector type used throughout. |

### Scene and rendering

| Module | Holds |
|---|---|
| `scene_renderer.py` | `Scene`, `Camera`, `BuildVolume`, `SceneLight`, `SceneSlice`. Scene state, the public render calls, input handling. |
| `viewer.py` | `Window` (rendercanvas and glfw), `HeadlessWindow`, `Viewer` (keeps the GPU scene in step with the `Scene`), `Presenter` (puts the image and the panel on screen). |
| `app_identity.py` | FluidForm's name and icon on the window, the Dock and the taskbar, in place of Python's. |
| `ir/` | The IR and its backends. See below. |
| `controls/` | The controls panel, drawn by FluidForm itself: `panel.py` (widgets), one `*_tab.py` per tab, `hud.py` (selection card), `text.py`, `canvas.py`, `wgpu_overlay.py`. |
| `assets/` | `library.py` (material presets), `themes.py`, fonts. |

### Analysis and output

| Module | Holds |
|---|---|
| `scene_sampling.py` | `sample_points`, `sample_grid`: the scene's distance field at points or on a grid, in NumPy or WGSL. |
| `grid_store.py`, `grid_ops.py` | The SDF cache grid and the grid edits (offset, shell, fillet, grid booleans). |
| `marching_cubes.py` | Mesh extraction and STL export. |
| `step_writer.py` | STEP export. |
| `voxelizer.py`, `poly_hex_grid.py` | Voxel grids and hex/polyhedral volume meshes. |
| `printability.py` | `PrintabilityAnalyser`, `FeatureSizeChecker`. |
| `finishes.py` | Production finishes (`FDMFinish`, `PowderBedFinish`, `ResinFinish`, `MachinedFinish`): render-only surfaces drawn as an `ir.nodes.Finish` node. |
| `scene_io.py`, `undo_stack.py` | Scene files and undo. |

### Domain libraries

Domain libraries are subpackages beside the core, listed once in `fluidform/_libraries.py`:

| Package | Holds |
|---|---|
| `medical/` | CT and MRI scans as shapes: `readers.py` (NIfTI, DICOM), `volume.py` (`ImageVolume`), `scan.py` (`ScanObject`, `volume_sdf`). |
| `physics/` | Experimental. Mechanical materials, load cases, voxel FEA, stress-graded lattices, topology optimisation, the stress overlay, `flow.py` (liquid flow through the optional Streamwise solver, drawn on the walls), and `panel.py`, the Build tab's Structure section. |
| `flow/` | Planned: CFD export and checks. |

**The rule: core never imports a domain library. A library may import core.** Core is everything else
under `fluidform/`. `import fluidform`, building a scene, sampling, meshing and exporting never load a
library. `Tests/test_library_boundary.py` checks this in a fresh interpreter, and also reads every core
module's imports, so CI fails if one names a library.

Core reaches a library in two ways only:

- **Lazy names.** `fluidform/__init__.py` maps `ScanObject` and the other medical names to
  `fluidform.medical`, so `from fluidform import ScanObject` imports the library when that name is first
  used, not before.
- **The extension hook, `fluidform/extensions.py`.** Where core has a place a library fills, it asks the
  registry, and the registry imports the libraries that fill that kind of place the first time one is
  asked for. A library lists one register function in `_libraries.EXTENSIONS`, with the kinds it
  registers. Third-party packages use the `fluidform.extensions` entry-point group the same way:

    ```toml
    [project.entry-points."fluidform.extensions"]
    mylib = "mylib.fluidform_hooks:register"
    ```

  The register function calls:

    | Call | Fills |
    |---|---|
    | `register_panel_section(tab, key, draw)` | A section in a controls-panel tab, `draw(gui, renderer, state)`. The Build tab draws its extension sections after Minimum Feature; `fluidform.physics` adds Structure this way, so physics is imported when the panel first draws the Build tab. |
    | `register_object_type(name, attrs, factory)` | An object type scene files hold: `save_scene` writes `attrs`, `load_scene` rebuilds the object with `factory(attrs)` and then applies its operators, material and finish. |

  A register function that raises is reported with a warning and skipped, so a broken extension can't
  break core. `extensions.py` is the only core module that may import a library, and only inside a
  function (it does so through `importlib`).

A new library goes in `fluidform/<name>/`, is added to `LIBRARIES`, and plugs into core only through the
hook. A library that needs a new kind of place in core adds a `register_*` call to `extensions.py` and
the lookup where core uses it.

### `fluidform/ir/`

| Module | Holds |
|---|---|
| `nodes.py` | The node types. `structural_key(node)` and `param_values(node)` split a tree into its shape and its numbers. |
| `from_objects.py` | Library object to IR tree. One table of builders per family of classes. |
| `numpy_eval.py` | The NumPy backend: `float64`, the reference. |
| `wgsl_emit.py` | WGSL for one tree. |
| `analysis.py` | `bounds(tree)`, `lipschitz(tree)` and the step-size guards for twist, shear and roughening. |
| `from_scene.py` | `Scene` to renderer inputs: trees, materials, lights, environment. `SceneSync` detects what changed. |
| `wgsl_scene.py` | The whole-scene shader: layout, shared functions, the BVH, the path tracing kernels. |
| `wgsl_run.py` | The wgpu device, `WgslScene` and `PathSession` (the progressive renderer). |
| `progressive.py` | The accumulation schedule and the frame budget. |
| `bake.py`, `grids.py`, `sections.py`, `scene_field.py` | Baked tables: distance grids, section profiles, the scene field. |

## From object to pixels

```
GeometryObject        attributes + operator list            geometry_object.py, primitives.py
      |  obj.to_ir()
IR tree               frozen dataclass nodes                ir/nodes.py, ir/from_objects.py
      |  wgsl_inputs(scene)
Renderer inputs       trees, materials, lights              ir/from_scene.py
      |  emit_scene(...)
WGSL scene            one shader + parameter buffers + BVH  ir/wgsl_scene.py, ir/wgsl_emit.py
      |  WgslScene, PathSession
Path tracer           progressive accumulation              ir/wgsl_run.py, ir/progressive.py
      |  Viewer, Presenter
Window or array       image + controls panel                viewer.py
```

### Objects

A `GeometryObject` stores its parameters as ordinary attributes (`center`, `radius`, ...). Calling an operator such as `subtraction()` or `apply_twist()` appends to the object's operator list and returns the object. Nothing is computed.

### IR nodes

`obj.to_ir()` looks the object's class up in the builder tables in `ir/from_objects.py`, builds the node for the bare shape, wraps it in a `Transform` for `center` and `orientation`, and then wraps one node per operator.

Each node class declares three kinds of field:

| Kind | Example | Changing it |
|---|---|---|
| Children | The two sides of a `Subtract` | Changes the structure. |
| Static | A lattice's type | Changes the structure. |
| Params | A radius | Does not change the structure. |

`structural_key(tree)` is the tree with its params removed. `param_values(tree)` is the params as a flat list. Two objects with the same key share one compiled WGSL function and read their params from a buffer, so editing a param is a buffer write.

A user class that overrides `SDF` with its own Python formula has no builder and raises `DirectSDFError` from `to_ir()`. Such a shape must be a `CustomSDF`.

### The WGSL scene

`Viewer` asks `SceneSync` what changed since the last frame:

| Change | Action |
|---|---|
| Params, materials, lights, environment | Buffers are rewritten. |
| Structure | `emit_scene` runs again and the shader is recompiled. |
| Nothing | The frame continues the accumulation. |

Scripts can change objects at any time. The viewer checks for edits every 0.25 s; `scene.sync_objects_to_gpu()` makes it check at the next frame.

`wgsl_scene.py` also builds the bounding volume hierarchy over the objects whose trees have finite bounds. See [Performance](Performance.md).

### The path tracer

`PathSession` owns the accumulation buffers and runs the kernels: camera rays, bounces, shadow rays, the convergence scan and the tone map. `progressive.py` decides what each frame does. See [Rendering](Rendering-Modes.md).

## The NumPy twin

Every node has a NumPy implementation in `ir/numpy_eval.py` beside its WGSL in `ir/wgsl_emit.py`. NumPy is the reference: it is `float64` and easy to read. The tests compare the two.

```python
import numpy as np
from fluidform import Box, Sphere
from fluidform.ir import analysis

part = Box(center=(0, 0, 0), bounds=(10, 10, 10)).subtraction(Sphere(center=(0, 5, 0), radius=4))

tree = part.to_ir()                       # the IR tree: frozen dataclass nodes
print(type(tree).__name__)
print(analysis.bounds(tree))              # ((lo), (hi)) of the solid
print(analysis.lipschitz(tree))           # how far |gradient| can exceed 1

points = np.array([[0.0, 0.0, 0.0], [0.0, 5.0, 0.0], [20.0, 0.0, 0.0]])
print(part.evaluate(points))                    # NumPy reference, float64
print(part.evaluate(points, backend="wgsl"))    # the same formula on the GPU
print(part.sample((0.0, 0.0, 0.0)))             # one point
```

Everything that is not rendering reads distances through this path: grid bakes, marching cubes, the voxeliser, the printability checks and `closest_point`. `scene_sampling.sample_grid` uses the GPU for large grids when wgpu is available and NumPy otherwise.

## Tests

| Command | Runs |
|---|---|
| `python Tests/run_tests.py` | Every suite, each in a fresh subprocess. |
| `python Tests/run_tests.py NAME ...` | Suites whose names contain `NAME`. |
| `python Tests/run_tests.py --list` | Lists the suites. |
| `python Tests/run_examples_headless.py [path ...]` | Every example in `Basic`, `Advanced` and `Features`, headless at 160 x 90 for 3 frames. |
| `Tests/ci_local.sh` | What CI runs. |

`run_tests.py` options:

| Option | Meaning |
|---|---|
| `--list`, `-l` | List suites and exit. |
| `--fail-fast`, `-x` | Stop at the first failure. |
| `--verbose`, `-v` | Show each suite's output. |
| `--tag TAG` | Only suites with this tag. |
| `--exclude-tag TAG` | Skip suites with this tag. |
| `--shard K/N` | Run the K-th of N slices. |
| `--timeout SEC` | Per-suite time limit. |

Tags in use: `slow`, `needs_gpu`, `gpu`, `macos`, `timing`.

A suite is an entry in the `SUITES` list in `Tests/run_tests.py`. The `goldens` suite renders the scenes in `Tests/goldens/scenes.py` and compares them with stored images. `Docs/TESTING.md` describes the layout and how to add a suite.

Benchmarks are in `Tests/bench/` and `Tests/bench_sdf_ir_*.py`. They are not part of the test run.

## Adding a primitive

### Outside the library

Write a `CustomSDF`. It needs no change to the package:

```python
import numpy as np
from fluidform import CustomSDF, Scene
from fluidform.formula import length, max, vec3


class Lens(CustomSDF):
    """Two spheres of radius k[0] whose centres are k[1] apart, intersected."""

    def __init__(self, radius, spacing, **kw):
        super().__init__(**kw)
        self.radius, self.spacing = radius, spacing

    def sdf_params(self):
        return (self.radius, self.spacing)

    def sdf_formula(self, p, k):
        off = vec3(0.0, 0.0, k[1] * 0.5)
        return max(length(p - off) - k[0], length(p + off) - k[0])

    def sdf_bounds(self):
        r = self.radius
        return (-r, -r, -r), (r, r, r)


lens = Lens(radius=5.0, spacing=6.0, color=(0.9, 0.95, 1.0), alpha=0.1, roughness=0.0)
print(lens.evaluate(np.zeros((1, 3))))    # [-2.]
scene = Scene(objects=[lens])
scene.start()
```

`sdf_formula` is the shape's formula, written once with the functions of `fluidform.formula`. It runs on NumPy arrays for the CPU and is traced into WGSL for the GPU. `p` is the point in the object's own frame and `k` is the tuple from `sdf_params()`. A formula can also be given as a WGSL string plus a NumPy method. See [Custom SDFs](Custom-SDFs.md).

### Inside the library

A built-in primitive touches these places. `Torus` is a short one to copy; search each file for it.

| Step | File | What to add |
|---|---|---|
| 1 | `fluidform/primitives.py` | The class. Store the constructor arguments as attributes and give `aabb_hint()`. |
| 2 | `fluidform/ir/nodes.py` | A frozen dataclass node with its `PARAMS`. Export it from `fluidform/ir/__init__.py`. |
| 3 | `fluidform/ir/formulas.py` | The formula, once: a Python function decorated `@leaf(n.Torus, "ir_sd_torus")`, written with the names from `fluidform/ir/formula.py` (`length`, `max`, `select`, `vec2`, ...). |
| 4 | `fluidform/ir/analysis.py` | The bounding box, and the Lipschitz constant if the formula is not an exact distance. |
| 5 | `fluidform/ir/from_objects.py` | A line in `_builders()` that maps the class to the node. |
| 6 | `fluidform/__init__.py` | The name in the export table. |
| 7 | `fluidform/scene_io.py` | Optional. An entry in `_PRIMITIVE_ATTRS` and in the constructor table so that scene files and undo can hold it. |
| 8 | `Tests/` | A case in `CASES` in `Tests/test_formula.py` (it fails until every formula has one), and a test of the bounds. `Tests/test_sdf_ir_nodes.py` is the pattern. Register a new file in `SUITES`. |

The one function in step 3 runs on NumPy arrays as the CPU evaluator and is traced into the WGSL function the GPU calls, so the two cannot drift apart. A branch on the point is `select(if_false, if_true, condition)`; a Python `if` on a point raises an error that says so. The formula must never report a distance larger than the true one, or rays step through the surface.
