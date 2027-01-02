# Mesh Import and Export

FluidForm models are distance functions, not triangles. This page covers the four bridges between the two:

| Direction | Tool | Output |
|---|---|---|
| Mesh in | `MeshObject` | A `GeometryObject` built from an STL, OBJ or other mesh file. |
| Mesh out | `MarchingCubes` | STL or 3MF (or any format trimesh writes). |
| CAD out | `Scene.export_step` | STEP AP214. |
| Voxels out | `SceneVoxeliser` | NumPy arrays, CSV, PNG slices. |

All four classes and methods are available from the top level: `from fluidform import MeshObject, MarchingCubes, SceneVoxeliser`.

CT and MRI scans come in as volumes rather than meshes: see [Medical Imaging](Medical-Imaging.md).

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
| `MarchingCubes.mesh_scene(scene, resolution=128, printed_only=False, tolerance=None, voxel=None, method="marching_cubes")` | A `trimesh.Trimesh`, or `None` when the scene has no surface. |
| `MarchingCubes.export_sdf_to_stl(scene, path, resolution=128, printed_only=False, record=False, tolerance=None, voxel=None, method="marching_cubes")` | The same mesh, after writing it to `filename`. |
| `MarchingCubes.export_multi_material_stl(scene, path, resolution=128, printed_only=False, record=False, tolerance=None, voxel=None, method="marching_cubes")` | A list of the files written, one per material: `{path}_mat0.stl`, `_mat1.stl`, ... |
| `MarchingCubes.export_3mf(scene, path, resolution=128, printed_only=False, record=False, tolerance=None, voxel=None, z_up=True, method="marching_cubes")` | The path written: one 3MF file with an object per material. See [3MF](#3mf). |

| Parameter | Meaning |
|---|---|
| `resolution` | Samples along the longest axis of the export box. Cells are cubes, so the other axes get fewer samples. |
| `voxel` | The cell size in mm, instead of `resolution`: `voxel=0.05` samples every 0.05 mm, whatever the part's size. |
| `tolerance` | Simplify the mesh: edges collapse while the surface stays within this many mm of the sampled SDF. See [Large and fine exports](#large-and-fine-exports). `None` keeps every triangle. |
| `method` | `"marching_cubes"`, or `"dual_contouring"` (experimental) to keep sharp edges and corners. See [Sharp edges](#sharp-edges). |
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

A headless scene is enough for exports; no window is opened. Use `mesh_scene` when you want the trimesh object to write another format yourself, for example `mesh.export("part.obj")`.

`export_multi_material_stl` groups objects by colour, rounded to two decimal places. Two objects of the same colour go into the same file.

### Large and fine exports

Marching cubes spends triangles evenly, so a fine lattice at print resolution makes a very large, very dense mesh. Two things keep it manageable:

* **Blocks.** A grid over 256 cells along any axis is meshed in blocks of 128 cells. Memory follows the block, not the part. A coarse pass skips blocks no surface can reach, and the blocks are welded at their seams into one watertight mesh, equivalent to the one-piece mesh: the same number of triangles and the same volume and area to about one part in ten million, though not vertex for vertex (the order differs, and a few vertices at the seams sit apart). Smaller grids are meshed in one piece, exactly as before.
* **`tolerance`.** Each block's mesh is simplified by quadric edge collapse. An edge collapses only when the new vertex, and the centroid and edge midpoints of every triangle it changes, stay within `tolerance` of the sampled surface. The mesh stays watertight and keeps its genus. Flat and gently curved regions thin out, while tight curves keep their triangles. A sphere meshed at 128 drops from 126k to 5k triangles at `tolerance=0.01`, and every sampled surface point stays within 0.0102 mm of the exact sphere. A gyroid keeps about a fifth of its triangles. Seam vertices never move, so blocks still meet exactly, and the seams stay at full density.

```python
from fluidform import Scene, Box, Gyroid, MarchingCubes

part = Box(center=(0.0, 5.0, 0.0), bounds=(5.0, 5.0, 5.0))
part.intersection(Gyroid(period=4.0, thickness=0.6), k=0.0)
scene = Scene(objects=[part], headless=True)

fine = MarchingCubes.mesh_scene(scene, voxel=0.1)
light = MarchingCubes.mesh_scene(scene, voxel=0.1, tolerance=0.01)
print(len(fine.faces), "->", len(light.faces), "triangles; watertight:", light.is_watertight)
```

The tolerance is measured against the sampled grid, not against the formula, so it adds to the grid's own error: marching cubes cuts a sharp edge off by about a third of a cell on average, and up to about three quarters (see [Sharp edges](#sharp-edges)), and a wall under about 1.5 samples across is partly lost before simplification starts. The mesher logs a warning when more than a tenth of the surface is on such walls or gaps, with a finer `voxel` to use. It cannot see a wall thinner than one sample that the grid missed altogether.

The tolerance bounds distance, not surface area. A simplified mesh may zigzag inside the tolerance, and a coarse marching-cubes mesh measures a thin wall's area low to begin with. On a gyroid part at 96 samples, against a mesh at half the spacing: the unsimplified mesh has 2.0% less area, a quarter-cell tolerance 0.5% less (with 6% of the triangles), and a half-cell tolerance 0.8% more (3% of the triangles); a thinner-walled lattice reached 3% more at half a cell. Volume stayed within 1.5%. Where the area matters (a heat exchanger's surface, say), keep the tolerance to a quarter of a cell or less.

Simplification is NumPy and takes about 9 µs per input triangle on an Apple M-series machine. It works in rounds, each sweeping the whole mesh, and stops after a round that removes under 1% of what is left: later rounds cost as much and remove less still. On the parts measured that leaves up to 4% more triangles, and saves most of the time on a lattice that barely simplifies at a fine tolerance. For the meshes from before this stop (at 0.2%), wrap the export in `fluidform.mesh_simplify.stopping(0.002)`; `stopping(0)` runs until no edge can collapse. Build records keep the value, so a record rebuilds the same mesh, and records from before rebuild with 0.002.

### Sharp edges

Marching cubes puts its vertices on the sampling grid's lines, so an edge or corner that lies between them is cut off. `method="dual_contouring"` puts a vertex inside each cell instead, where the surface's faces meet, so edges and corners stay sharp. It is experimental, and marching cubes stays the default.

```python
from fluidform import Scene, Box, Cylinder, MarchingCubes

plate = Box(center=(0.0, 5.0, 0.0), bounds=(20.0, 5.0, 15.0))
plate.subtraction(Cylinder(center=(3.0, 5.0, 2.0), radius=6.0, height=30.0), k=0.0)
scene = Scene(objects=[plate], headless=True)

mesh = MarchingCubes.export_sdf_to_stl(scene, "plate.stl", resolution=128, method="dual_contouring")
print("watertight:", mesh.is_watertight)
```

On a box turned off the grid's axes, meshed at 48, the true edges are 0.34 cells from the marching cubes mesh on average and 0.77 at worst. With dual contouring they are 0.0002 and 0.02. With `tolerance=0.01` the same box comes down to 28 triangles.

* **Cost.** It reads the SDF again around every surface crossing. Meshing takes a few times as long, about 3 s for a million triangles.
* **The mesh** is closed, and every edge has two triangles. Where a wall or gap is about as thin as a cell, some triangles fold over (fewer than with marching cubes) and a few pass through each other, which marching cubes never does: up to 2% of them on thin-walled lattice parts at 128. A smaller `voxel` clears most of them.
* **Shallow creases**, under about 25 degrees, are meshed as curved surfaces.
* **Grid edits** (`shell`, `offset`, ...) exist only as samples, so the edges they make don't get sharper.

### 3MF

`export_3mf` writes one 3MF file. It has one mesh object per material, named after its objects and coloured with their colour (a `basematerials` group that slicers read as the part's material). The unit is millimetres. 3MF's build plate is the XY plane with +Z up, so the parts are turned a quarter turn about X to stand Z-up; `z_up=False` keeps FluidForm's Y-up. The meshes are indexed and compressed, so a 3MF file is a fraction of the size of the STL. The same scene always gives the same bytes, so [build records](#build-records) can check a rebuild.

```python
from fluidform import Scene, Box, Gyroid, Sphere, MarchingCubes

cube = Box(center=(0.0, 5.0, 0.0), bounds=(5.0, 5.0, 5.0), name="Lattice cube")
cube.intersection(Gyroid(period=4.0, thickness=0.6), k=0.0)
ball = Sphere(center=(14.0, 5.0, 0.0), radius=3.0, color=(1.0, 0.0, 0.0), name="Ball")
scene = Scene(objects=[cube, ball], headless=True)

MarchingCubes.export_3mf(scene, "parts.3mf", resolution=96, tolerance=0.02)
```

### Several files from one sampling

Each export samples the scene's distance field on a grid before it meshes. Exporting the same scene to STL, then 3MF, then STEP samples the same grid three times. A `SampledDomain` holds the grid and the samples, so the exports that are given it sample once between them:

```python
from fluidform import Scene, Box, Gyroid, MarchingCubes, SampledDomain

cube = Box(center=(0.0, 5.0, 0.0), bounds=(5.0, 5.0, 5.0))
cube.intersection(Gyroid(period=4.0, thickness=0.6), k=0.0)
scene = Scene(objects=[cube], headless=True)

domain = SampledDomain(scene, resolution=128)          # or voxel=0.1
MarchingCubes.export_sdf_to_stl(scene, "cube.stl", domain=domain)
MarchingCubes.export_3mf(scene, "cube.3mf", domain=domain)             # no new samples
scene.export_step("cube.step", domain=domain, analytic=False)          # none here either
print(domain.samples_taken, domain.samples_reused)
```

The files are byte for byte what the exports write without a domain. `resolution`, `voxel` and `printed_only` are set on the domain, and the exports use the domain's.

- **The grid.** Sample `(i, j, k)` is at `domain.origin + (i, j, k) * domain.step`. `domain.shape` is the number of samples along each axis. Samples are at the grid's vertices and the cells are cubes.
- **The samples.** `domain.sdf` is the signed distance at every sample as a read-only `float32` array. `domain.value(points)` interpolates it at world points.
- **Memory.** A domain keeps what the exports ask for: 4 bytes a sample, so 64 MB for a 256³ grid, and one such array per material for a multi-material export. A grid meshed in blocks keeps the blocks near the surface. `domain.clear()` frees the samples.
- **A domain is a snapshot.** It belongs to the scene as it was when the domain was made. After an object moves, is added or is switched off, or after a grid edit, an export given the old domain raises `ValueError`. Make a new one.

The saving is the sampling time of the second and later exports. Without a GPU that is about a second per export of a gyroid cube at 256³ (three exports: 7.6 s without a domain, 5.5 s with one, on a 4-core Mac mini). With a GPU, sampling is a few hundredths of a second and the saving is not measurable. Meshing, simplification and writing are done per file as before.

## Exporting STEP

```text
scene.export_step(path, resolution=128, analytic=None, record=False, tolerance=None, voxel=None, method="marching_cubes") -> bool
```

There are three modes:

| Mode | When | Result |
|---|---|---|
| Analytic | Every object is an unmodified `Box`, `Sphere`, `Cylinder`, `Cone`, `Torus`, `Pipe` or `Capsule`. | Exact B-rep solids: planes, spheres, cylinders, cones and tori. |
| Mixed (`analytic="mixed"`) | You ask for it. | Exact solids for the objects the analytic mode can write, and the rest (a lattice, a CSG body) as tessellated solids, in the same file. |
| Tessellated | Anything else: other primitives, CSG, lattices, meshes, grid edits. | The mesh written as a faceted solid, with coplanar triangles merged into larger faces. |

`analytic=None` picks the analytic mode when it is possible. `analytic=False` forces the tessellated mode. `resolution`, `voxel`, `tolerance` and `method` apply to the meshed part only and mean the same as for `MarchingCubes`. The method returns `True` when a file was written. `record=True` also writes a [build record](#build-records).

The analytic mode has no exact solid for a cone that comes to a point, a round cone with unequal ends (only the capsule is written), a torus whose tube reaches its axis, or a pipe with no bore. Those are skipped and named, like an unsupported type.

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

### A lattice part's envelope as editable CAD

Build the envelope from supported primitives and the lattice as its own object, then export with `analytic="mixed"`. The envelope opens in CAD as exact, editable faces, and the lattice sits beside it as a faceted body. They are separate bodies that overlap where they meet; union them in CAD if one body is wanted. With grid edits pending, the part can't be split, so it is written tessellated.

```python
from fluidform import Scene, Pipe, Cylinder, Gyroid

tube = Pipe(height=20.0, radius=9.0, thickness=2.0, center=(0.0, 10.0, 0.0), name="Tube")
core = Cylinder(radius=8.5, height=20.0, center=(0.0, 10.0, 0.0))
core.intersection(Gyroid(period=5.0, thickness=0.6), k=0.0)
scene = Scene(objects=[tube, core], headless=True)

scene.export_step("tube.step", resolution=64, analytic="mixed", tolerance=0.05)
```

Imported into a CAD package, the tube above is one solid of four exact faces (two cylinders, two annular caps) at its exact volume. Every triangle of the lattice becomes a face of its own, and CAD packages limit how many a body may have. One package read a 52k-triangle lattice and refused a 138k one. Keep a lattice bound for CAD to tens of thousands of triangles with `resolution` and `tolerance`, and send the full-resolution lattice to the printer as [3MF](#3mf).

## Voxelising a scene

```text
SceneVoxeliser(scene, resolution=128, padding=0.05)
```

`voxelise()` samples the scene on a `resolution`³ grid and records which cells are solid and which object owns each one.

The grid covers the build volume when the scene has one, and the objects' bounding box otherwise, grown by `padding` (a fraction of the size). There are `resolution` cells along every axis, so cells are cubes only when the box is a cube.

| Key of the `voxelise()` result | Value |
|---|---|
| `solid` | Boolean array, shape `(N, N, N)`. |
| `obj_ids` | Integer array: index of the owning object for each cell. |
| `colors` | Float array, shape `(N, N, N, 3)`: the owning object's colour. |
| `gmin`, `gmax` | Corners of the grid, in mm. |
| `cell` | Cell size along X, Y, Z. |
| `resolution` | `N`. |

| Method | Meaning |
|---|---|
| `voxelise()` | Run the sampling. Returns the dictionary above. The other methods raise `RuntimeError` until it has been called. |
| `to_numpy_rgba()` | An `(N, N, N, 4)` `uint8` array: colour, with alpha 255 in solid cells and 0 elsewhere. |
| `to_csv(path)` | One row per solid cell: `x, y, z, r, g, b`. |
| `to_slice_png(output_dir, axis='z', resolution=None, colormap='material')` | One PNG per layer along `axis` (`'x'`, `'y'` or `'z'`), written into `output_dir`. `resolution` is the image size in pixels and defaults to the grid resolution. `colormap` is `'material'` (object colours) or `'solid'` (white on black). Returns the list of files. Needs Pillow. |
| `show(angle=35, elevation=25, size=800, open_viewer=True)` | Draw a still preview and return it as a PIL image. `open_viewer=True` also opens it in the system image viewer. |

```python
import numpy as np
from fluidform import Scene, BuildVolume, Box, Gyroid, SceneVoxeliser

block = Box(center=(0.0, 10.0, 0.0), bounds=(10.0, 10.0, 10.0), color=(0.8, 0.5, 0.2))
block.intersection(Gyroid(period=10.0, thickness=0.6, center=(0.0, 10.0, 0.0)), k=0.0)

scene = Scene(
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[20.0, 20.0, 20.0]),
    objects=[block],
    headless=True,
)

vox = SceneVoxeliser(scene, resolution=48)
result = vox.voxelise()

solid = result["solid"]
volume = int(solid.sum()) * float(np.prod(result["cell"]))
print(f"{int(solid.sum())} solid cells, about {volume:.0f} mm^3")

vox.to_csv("voxels.csv")
vox.to_slice_png("slices", axis="y")
preview = vox.show(open_viewer=False)
preview.save("voxels.png")
```

## Exports and grid edits

When a scene holds [Grid Edits](Grid-Edits.md) (offset, shell, smoothen, grid booleans), `MarchingCubes`, `export_step` and `SceneVoxeliser` read the edited grid, so the export matches what is on screen. In that case:

- The export box is the grid's box, not the build volume.
- `export_step` always uses the tessellated mode.
- Detail is limited by the grid's cell size as well as by `resolution`.

## Build records

Pass `record=True` to `export_sdf_to_stl`, `export_multi_material_stl`, `export_3mf` or `scene.export_step` and FluidForm writes a JSON build record beside the export: `part.stl.build.json` for `part.stl`, or `part.build.json` for the files of a multi-material export. Give a path instead of `True` to write it elsewhere.

```python
from fluidform import MarchingCubes, build_record

MarchingCubes.export_sdf_to_stl(scene, "part.stl", resolution=128, record=True)

build_record.verify("part.stl.build.json").ok     # True: the file on disk is the one recorded
build_record.rebuild("part.stl.build.json").ok    # True: the scene rebuilds the same file
```

| Record field | Meaning |
|---|---|
| `software` | FluidForm's version and git commit, `git_dirty` when the checkout had uncommitted changes, Python, the platform, and the versions of NumPy, SciPy, scikit-image, trimesh and wgpu. |
| `export` | The export kind (`stl`, `stl-multi`, `3mf`, `step`) and its arguments; `tolerance` and `voxel` only when they were set. |
| `files` | Each file's name, its `path` relative to the record's folder, its size and SHA-256, and for an STL or 3MF its triangle count, volume, area, bounding box and whether it is watertight. |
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

`scene.freeze_fluid(fluid_system, path=None, resolution=128, bounds=None)` meshes the current surface of a `FluidSystem` and optionally writes it to a file. See [Fluid Simulation](Fluid-Simulation.md).

## See also

- `Examples/Basic/example_mesh_import.py`
- `Examples/Basic/example_export.py`
- `Examples/Features/example_voxelizer.py`
- [Printability](Printability.md) for checks to run before exporting a part for printing.
