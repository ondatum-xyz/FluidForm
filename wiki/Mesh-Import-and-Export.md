# Mesh Import & Export

FluidForm can round-trip between explicit meshes and implicit SDFs in both directions: import a mesh and treat it as an SDF alongside your other geometry, or export any SDF scene (native or imported) back out to a mesh.

## Importing a mesh: `MeshObject`

```python
from fluidform.mesh_object import MeshObject

bunny = MeshObject(
    mesh_path="Examples/Models/Stanford_Bunny_sample.stl",
    grid_res=128,
    material=Material(color=[0.85, 0.75, 0.65], roughness=0.2)
)
```

`MeshObject(mesh_path, grid_res=64, **kwargs)` — a `GeometryObject` subclass with `bakeable=False` (it's always evaluated from its own baked grid, not the shared analytic SDF cache). Loading is via [trimesh](https://trimesh.org/), so any format trimesh supports by extension works — STL, OBJ, PLY, glTF/GLB, 3MF, etc. (a `trimesh.Scene` result, e.g. from glTF, is concatenated into one mesh). On construction it voxelises the mesh into a `(grid_res, grid_res, grid_res)` Taichi field — `voxelize_mesh()` tries a `scipy.ndimage`-accelerated narrow-band computation first, falling back to a dense pass; exact narrow-band voxelisation needs the `rtree` package for `trimesh.proximity.signed_distance`.

`grid_res` is the resolution the mesh is baked at — higher preserves more detail but costs more memory and voxelisation time up front. 64 is a reasonable default; the bunny example above uses 128 for finer detail.

Once loaded, a `MeshObject` behaves like any other `GeometryObject` — union/intersect/subtract it with primitives, assign a material, put it in a `Scene`'s `objects=[...]` list. `Examples/Basic/example_mesh_import.py` demonstrates `bunny ∪ Sphere` with a smooth fillet (`k=3`).

`obj.export_mesh(file_path)` re-exports the originally loaded mesh (format inferred from the extension) — this is a passthrough of the source mesh, not a re-bake of the current SDF (for that, see marching cubes export below).

## Exporting SDFs to mesh: `MarchingCubes`

```python
from fluidform.marching_cubes import MarchingCubes
MarchingCubes.export_sdf_to_stl(scene, "bunny_export.stl", resolution=128)
```

`MarchingCubes.export_sdf_to_stl(scene, filename, resolution=128)` (static method) — samples the scene's composite SDF into a `resolution³` grid, runs `skimage.measure.marching_cubes` at level `0.0`, and writes an STL via trimesh. This works for **any** scene — native primitives, lattices, imported meshes, or combinations — since it operates on the evaluated SDF, not the original representation. Bounds are the objects' bounding box (clipped to `scene.build_volume` if one is set) plus 5%. Grid edits (`scene.shell`, `offset`, `bool_*`, filters) are exported too: while any are pending, the mesh comes from the baked SDF grid, as rendered, over the grid's bounds.

`MarchingCubes.export_multi_material_stl(scene, base_filename, resolution=128)` groups objects by rounded material color and writes one STL per group (`{base_filename}_mat{N}.stl`) — useful for multi-material/multi-color slicers that expect separate mesh files per material rather than one colored mesh.

`Examples/Basic/example_mesh_import.py` demonstrates the full round trip: STL in → voxelised SDF → CSG with native primitives → STL back out. Press `E` in that example to trigger the export; press `H` to toggle an overhang-angle heat-map overlay (red = faces that would need support structures in FDM/SLM printing) — useful for checking printability before exporting.

## Exporting to a voxel grid instead

If you need a raw solid/color voxel grid rather than a mesh — for a slicer pipeline, a custom exporter, or point-cloud tooling — see `SceneVoxelizer` in [Fields & Point Clouds](Fields-and-Point-Clouds) and `Examples/Features/example_voxelizer.py`.
