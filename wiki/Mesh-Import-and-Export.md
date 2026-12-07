# Mesh Import and Export

FluidForm models are distance functions, not triangles. This page covers the four bridges between the two:

| Direction | Tool | Output |
|---|---|---|
| Mesh in | `MeshObject` | A `GeometryObject` built from an STL, OBJ or other mesh file. |
| Mesh out | `MarchingCubes` | STL (or any format trimesh writes). |
| CAD out | `Scene.export_step` | STEP AP214. |
| Voxels out | `SceneVoxelizer` | NumPy arrays, CSV, PNG slices. |

All four classes and methods are available from the top level: `from fluidform import MeshObject, MarchingCubes, SceneVoxelizer`.

## Importing a mesh

```text
MeshObject(mesh_path, grid_res=64, up_axis='y', place_on_floor=False, **kwargs)
```

| Parameter | Meaning |
|---|---|
| `mesh_path` | File to load. Loading is done by `trimesh.load`, so any format trimesh reads is accepted. A file holding several bodies is merged into one. |
| `grid_res` | Cells per axis of the distance grid the mesh is converted to. Must be at least 2. |
| `up_axis` | `'y'` or `'z'`. FluidForm is Y-up. `'z'` rotates a Z-up file so that its +Z becomes +Y. |
| `place_on_floor` | `True` centres the mesh on X and Z and rests its lowest point on `y = 0`. |
| `**kwargs` | `GeometryObject` material keywords, or `material=` with a `Material`. |

The mesh is converted once, at construction, to a signed distance grid of `grid_res` cells per axis that covers the mesh bounding box plus a margin. Distances are exact within a few cells of the surface. The renderer and every export then read that grid.

```python
import trimesh
from fluidform import Scene, BuildVolume, Camera, MeshObject, Box

# Any mesh file works. This writes a small one so the snippet is self-contained.
trimesh.creation.icosphere(subdivisions=3, radius=8.0).export("ball.stl")

ball = MeshObject("ball.stl", grid_res=48, place_on_floor=True, color=(0.8, 0.8, 0.85))
print("bounds:", ball.bounds_min, ball.bounds_max)

# An imported mesh takes part in CSG like any other object.
ball.subtraction(Box(center=(0.0, 14.0, 0.0), bounds=(10.0, 4.0, 10.0)), k=0.0)

scene = Scene(
    name="Imported mesh",
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0]),
    camera=Camera(pos=(25.0, 25.0, 30.0), target=(0.0, 8.0, 0.0)),
    objects=[ball],
)
scene.start()
```

Things to know:

- **Position.** A `MeshObject` has no `center` parameter. The mesh keeps the coordinates in its file, changed only by `up_axis` and `place_on_floor`. To place a mesh elsewhere, move it in the file, or with trimesh, before loading it.
- **Resolution.** Detail smaller than one grid cell is lost. The cell size along each axis is stored in `spacing`. Raise `grid_res` for fine detail; the grid's memory grows with its cube.
- **Watertightness.** Inside and outside are decided from the mesh surface, so use a closed (watertight) mesh. Repair a mesh with holes before importing it.
- **Dependencies.** Conversion needs SciPy. Without it, a slower fallback is used that needs the `rtree` package.
- **Errors.** A missing file raises trimesh's `ValueError` ("string is not a file"), not `FileNotFoundError`. A bad `grid_res` or `up_axis`, or a mesh with no extent, raises `ValueError`.
- **Grid edits.** An imported mesh is not baked into the scene grid (`bakeable` is `False`), so [Grid Edits](Grid-Edits.md) do not act on it.

| Attribute or method | Meaning |
|---|---|
| `mesh` | The loaded `trimesh.Trimesh`, after `up_axis` and `place_on_floor`. |
| `bounds_min`, `bounds_max` | Corners of the distance grid, in mm. |
| `mesh_sdf_grid` | The distance grid, a NumPy array. |
| `res`, `spacing` | Grid resolution and cell size. |
| `export_mesh(path)` | Write the loaded mesh back out. This is the original triangles, not the SDF. |

## Exporting a mesh

`MarchingCubes` samples the scene on a regular grid and extracts the zero surface as triangles. Its methods are called on the class.

| Method | Returns |
|---|---|
| `MarchingCubes.mesh_scene(scene, resolution=128, printed_only=False)` | A `trimesh.Trimesh`, or `None` when the scene has no surface. |
| `MarchingCubes.export_sdf_to_stl(scene, filename, resolution=128, printed_only=False, record=False)` | The same mesh, after writing it to `filename`. |
| `MarchingCubes.export_multi_material_stl(scene, base_filename, resolution=128, printed_only=False, record=False)` | A list of the files written, one per material: `{base_filename}_mat0.stl`, `_mat1.stl`, ... |

| Parameter | Meaning |
|---|---|
| `resolution` | Samples along the longest axis of the export box. Cells are cubes, so the other axes get fewer samples. |
| `printed_only` | `True` leaves out objects whose `printed` attribute is `False`. |
| `record` | `True` also writes a [build record](#build-records) beside the file, or give a path. |

The export box is the bounding box of the scene's objects, clipped to the build volume, plus 5%. Features thinner than one cell are lost or broken up; halve the cell size until the result stops changing.

```python
from fluidform import Scene, BuildVolume, Box, Gyroid, Sphere, MarchingCubes

block = Box(center=(0.0, 10.0, 0.0), bounds=(10.0, 10.0, 10.0), color=(0.8, 0.5, 0.2))
block.intersection(Gyroid(period=10.0, thickness=0.6, center=(0.0, 10.0, 0.0)), k=0.0)
ball = Sphere(center=(16.0, 4.0, 0.0), radius=4.0, color=(0.2, 0.5, 0.9))

scene = Scene(
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[50.0, 20.0, 40.0]),
    objects=[block, ball],
    headless=True,
)

mesh = MarchingCubes.export_sdf_to_stl(scene, "part.stl", resolution=64)
print(len(mesh.faces), "triangles, watertight:", mesh.is_watertight)

files = MarchingCubes.export_multi_material_stl(scene, "part", resolution=64)
print(files)
```

A headless scene is enough for exports; no window is opened. Use `mesh_scene` when you want the trimesh object to write another format yourself, for example `mesh.export("part.3mf")`.

`export_multi_material_stl` groups objects by colour, rounded to two decimal places. Two objects of the same colour go into the same file.

## Exporting STEP

```text
scene.export_step(path, resolution=128, analytic=None, record=False) -> bool
```

There are two modes:

| Mode | When | Result |
|---|---|---|
| Analytic | Every object is an unmodified `Box`, `Sphere` or `Cylinder`. | Exact B-rep solids: planes, spheres and cylinders. |
| Tessellated | Anything else: other primitives, CSG, lattices, meshes, grid edits. | The marching cubes mesh written as a faceted solid, with coplanar triangles merged into larger faces. |

`analytic=None` picks the analytic mode when it is possible. `analytic=False` forces the tessellated mode. `resolution` applies to the tessellated mode only and means the same as for `MarchingCubes`. The method returns `True` when a file was written. `record=True` also writes a [build record](#build-records).

```python
from fluidform import Scene, BuildVolume, Box, Cylinder, Sphere

# Analytic: unmodified primitives only.
exact = Scene(
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0]),
    objects=[Box(center=(0.0, 5.0, 0.0), bounds=(8.0, 5.0, 8.0)),
             Cylinder(center=(0.0, 15.0, 0.0), radius=4.0, height=10.0)],
    headless=True,
)
print("analytic:", exact.export_step("exact.step"))

# Tessellated: a boolean makes the shape non-analytic.
plate = Box(center=(0.0, 5.0, 0.0), bounds=(8.0, 5.0, 8.0))
plate.subtraction(Sphere(center=(0.0, 10.0, 0.0), radius=5.0), k=0.0)
cut = Scene(
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 20.0, 40.0]),
    objects=[plate],
    headless=True,
)
print("tessellated:", cut.export_step("cut.step", resolution=48))
```

A tessellated STEP file is a mesh in a CAD container. CAD systems open it as a solid, but its curved surfaces are facets and the file grows quickly with `resolution`. It is not a route to editable CAD features.

## Voxelising a scene

```text
SceneVoxelizer(scene, resolution=128, padding=0.05)
```

`voxelize()` samples the scene on a `resolution`³ grid and records which cells are solid and which object owns each one.

The grid covers the build volume when the scene has one, and the objects' bounding box otherwise, grown by `padding` (a fraction of the size). There are `resolution` cells along every axis, so cells are cubes only when the box is a cube.

| Key of the `voxelize()` result | Value |
|---|---|
| `solid` | Boolean array, shape `(N, N, N)`. |
| `obj_ids` | Integer array: index of the owning object for each cell. |
| `colors` | Float array, shape `(N, N, N, 3)`: the owning object's colour. |
| `gmin`, `gmax` | Corners of the grid, in mm. |
| `cell` | Cell size along X, Y, Z. |
| `resolution` | `N`. |

| Method | Meaning |
|---|---|
| `voxelize()` | Run the sampling. Returns the dictionary above. The other methods raise `RuntimeError` until it has been called. |
| `to_numpy_rgba()` | An `(N, N, N, 4)` `uint8` array: colour, with alpha 255 in solid cells and 0 elsewhere. |
| `to_csv(path)` | One row per solid cell: `x, y, z, r, g, b`. |
| `to_slice_png(output_dir, axis='z', resolution=None, colormap='material')` | One PNG per layer along `axis` (`'x'`, `'y'` or `'z'`), written into `output_dir`. `resolution` is the image size in pixels and defaults to the grid resolution. `colormap` is `'material'` (object colours) or `'solid'` (white on black). Returns the list of files. Needs Pillow. |
| `show(angle=35, elevation=25, size=800, open_viewer=True)` | Draw a still preview and return it as a PIL image. `open_viewer=True` also opens it in the system image viewer. |

```python
import numpy as np
from fluidform import Scene, BuildVolume, Box, Gyroid, SceneVoxelizer

block = Box(center=(0.0, 10.0, 0.0), bounds=(10.0, 10.0, 10.0), color=(0.8, 0.5, 0.2))
block.intersection(Gyroid(period=10.0, thickness=0.6, center=(0.0, 10.0, 0.0)), k=0.0)

scene = Scene(
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[20.0, 20.0, 20.0]),
    objects=[block],
    headless=True,
)

vox = SceneVoxelizer(scene, resolution=48)
result = vox.voxelize()

solid = result["solid"]
volume = int(solid.sum()) * float(np.prod(result["cell"]))
print(f"{int(solid.sum())} solid cells, about {volume:.0f} mm^3")

vox.to_csv("voxels.csv")
vox.to_slice_png("slices", axis="y")
preview = vox.show(open_viewer=False)
preview.save("voxels.png")
```

## Exports and grid edits

When a scene holds [Grid Edits](Grid-Edits.md) (offset, shell, smoothen, grid booleans), `MarchingCubes`, `export_step` and `SceneVoxelizer` read the edited grid, so the export matches what is on screen. In that case:

- The export box is the grid's box, not the build volume.
- `export_step` always uses the tessellated mode.
- Detail is limited by the grid's cell size as well as by `resolution`.

## Build records

Pass `record=True` to `export_sdf_to_stl`, `export_multi_material_stl` or `scene.export_step` and FluidForm writes a JSON build record beside the export: `part.stl.build.json` for `part.stl`, or `part.build.json` for the files of a multi-material export. Give a path instead of `True` to write it elsewhere.

```python
from fluidform import MarchingCubes, build_record

MarchingCubes.export_sdf_to_stl(scene, "part.stl", resolution=128, record=True)

build_record.verify("part.stl.build.json").ok     # True: the file on disk is the one recorded
build_record.rebuild("part.stl.build.json").ok    # True: the scene rebuilds the same file
```

| Record field | Meaning |
|---|---|
| `software` | FluidForm's version and git commit, `git_dirty` when the checkout had uncommitted changes, Python, the platform, and the versions of NumPy, SciPy, scikit-image, trimesh and wgpu. |
| `export` | The export kind (`stl`, `stl-multi`, `step`) and its arguments. |
| `files` | Each file's name, its `path` relative to the record's folder, its size and SHA-256, and for an STL its triangle count, volume, area, bounding box and whether it is watertight. |
| `scene` | The whole scene, in the [scene-file](Scene-Files.md) format. |
| `geometry_sha256` | A hash of the objects and build volume only, so a moved camera keeps it and a moved object changes it. |
| `rebuildable`, `not_rebuildable_because` | Whether the record can make the part again, and if not, why. |

`rebuild` loads the record's scene, runs the same export into a temporary folder and compares the hashes. `verify` checks the files where the record says they are, relative to the record's own folder, so a record written elsewhere with `record=PATH` still finds them (`verify(record, directory)` looks by name in `directory` instead). Records hold no absolute paths: files are named relative to the record, and a multi-material export's `base` is a file name. From a shell, each exits 0 on a match and 1 otherwise:

```bash
python -m fluidform.build_record verify part.stl.build.json
python -m fluidform.build_record rebuild part.stl.build.json
```

Things to know:

- Scene files keep each object's `printed` flag, so a `printed_only=True` export rebuilds the same part.
- A record can rebuild only what a scene file can store. A `CustomSDF`, a `MeshObject`, a fluid or a [grid edit](Grid-Edits.md) makes `rebuildable` false and is named in `not_rebuildable_because`; the hashes and statistics are still recorded, so `verify` still works.
- STEP files carry the write time and path in their `FILE_NAME` header line, so STEP hashes leave that line out.
- A rebuild matches byte for byte with the same FluidForm and library versions. Across versions, compare the mesh statistics instead.

## Freezing a fluid

`scene.freeze_fluid(fluid_system, filename=None, resolution=128, bounds=None)` meshes the current surface of a `FluidSystem` and optionally writes it to a file. See [Fluid Simulation](Fluid-Simulation.md).

## See also

- `Examples/Basic/example_mesh_import.py`
- `Examples/Basic/example_export.py`
- `Examples/Features/example_voxelizer.py`
- [Printability](Printability.md) for checks to run before exporting a part for printing.
