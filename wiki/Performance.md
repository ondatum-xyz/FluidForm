# Performance

This page explains what a frame costs in the path tracer and which settings change it. It gives few numbers: frame times depend on the scene, the GPU and what else the machine is doing. The figures quoted are from `Docs/SDF_IR.md` and say where they were measured.

## What a frame costs

Each sample sends one ray per pixel. A ray is marched: the renderer evaluates the scene's distance formula at a point, steps forward by that distance, and repeats until it hits a surface or leaves the scene. At the hit it sends shadow rays to the lights and a bounce ray onward, each marched the same way.

So the cost of a frame is roughly:

```
pixels x samples x rays per sample x march steps x cost of one distance evaluation
```

| Factor | Set by |
|---|---|
| Pixels | `res`, or the window size. |
| Samples | One per frame. More frames give less noise, not a slower frame. |
| Rays per sample | `scene.rt_max_bounces` (default 3) and the number of lights. |
| March steps | The geometry. Rays that graze a surface, thin lattice walls and twisted or roughened shapes take more steps. |
| Cost of one evaluation | How many objects the ray has to test and how expensive each formula is. |

`Docs/SDF_IR.md` records that changing how rays find their objects moved the cost of a sample by under 5% on its test scene: the march and the shading are the cost, not the tree traversal.

## What the renderer does for you

### Bounding volume hierarchy

Objects with a finite bounding box go into a binary tree, built on the CPU by median split and rebuilt when the scene changes. A ray only evaluates the objects whose boxes it passes through, nearest first.

Objects without a finite box, such as a lattice that has not been intersected with a solid, cannot go in the tree. Every ray evaluates them at every step. Bound a lattice by intersecting it with the shape it fills.

### Per-tile and per-ray object lists

Camera rays use a list of candidate objects made for each 8 x 8 pixel tile. Bounce, shadow and glass rays collect a short list of the objects along their own path. A ray with more candidates than the list holds walks the tree instead. None of this needs setting up.

### Shared code and live parameters

Objects with the same structure share one compiled function and differ only in their numbers. This has two effects:

| Change | Cost |
|---|---|
| A parameter: a centre, a radius, a lattice period, a material, a light | A buffer write. The next frame shows it. |
| An object's `enabled` flag | A buffer write. |
| The structure: an object added or removed, an operator added, the SDF cache switched | The scene's shader is rebuilt and recompiled. The README puts the compile at a second or two. |

For an animation, change parameters and call `scene.sync_objects_to_gpu()`. Do not rebuild objects each frame.

### The frame budget

While the camera moves, the window draws a one-bounce preview and aims to keep each frame under 14 ms. When a full frame would take longer, it draws every 2nd, 3rd or 4th pixel instead. Once the camera stops, it refines at full resolution and stops working when the image has converged. See [Rendering](Rendering-Modes.md).

`Docs/SDF_IR.md` reports 93 to 97 frames per second while moving and 40 for the three-bounce refinement frames, at 1920 x 1080 over 64 objects on Metal with other work running.

## The SDF cache

The SDF cache bakes the scene's distance field into a 256 x 256 x 256 grid (64 MB). The renderer then reads the grid instead of evaluating the formulas.

```python
from fluidform import Scene, BuildVolume, Sphere

balls = [Sphere(center=(x * 6 - 9, 5, z * 6 - 9), radius=3.5)
         for x in range(4) for z in range(4)]
blob = balls[0]
for b in balls[1:]:
    blob = blob.union(b, k=1.5)            # one object, sixteen smooth unions

scene = Scene(build_volume=BuildVolume(center=(0, 5, 0), size=(40, 10, 40)),
              objects=[blob], sdf_cache=True)
print(scene.sdf_cache)                     # True
scene.sdf_cache = False                    # back to the exact formula
scene.start()
```

| Item | Detail |
|---|---|
| Turn on | `Scene(sdf_cache=True)`, `scene.sdf_cache = True`, or Render tab, SDF Cache, Enabled. |
| Default | Off. |
| Region | The scene's bounding box plus a small margin, clamped to the build volume. |
| When it bakes | At the first frame that needs it, and again after `sync_objects_to_gpu()`. |
| Cost of a ray | No longer depends on how complicated the cached objects are. |
| Cost of an edit | A full rebake. |

Trade-offs:

- The grid has a fixed resolution. Sharp edges are rounded slightly and details smaller than a cell are lost. This shows most in reflections and through glass. A larger build volume means larger cells.
- Some objects are never cached and are drawn exactly beside the grid: fluids, point clouds, reference geometry, imported meshes and fine lattices.
- Switching the cache on or off rebuilds the shader.

Use it for a still scene made of many overlapping, expensive shapes. Leave it off for scenes that are already fast, for close-up renders with sharp edges, and while animating.

The grid edits (`offset`, `shell`, `smoothen`, `fillet` and the grid booleans) work on this grid and switch the cache on. Switching it off discards them. See [Grid Edits](Grid-Edits.md).

### Finer where the surface is: `grid_detail`

The cache makes a march step one lookup whatever the scene, which is what a scene of many large, overlapping objects needs: its frame time otherwise follows the number of object boxes a ray is inside. The price is a surface softened at the grid's pitch, and a finer grid grows with the cube of the refinement. `Scene(sdf_cache=True, grid_detail=4)` (or `scene.grid_detail = 4`) keeps the grid and adds, only in the cells the surface passes through, bricks of samples at a quarter of its pitch. The renderer reads a cell's brick when it has one, so the surface and its normals are drawn at the fine pitch, for memory that grows with the surface's area.

| 13-object assembly, 900 x 900 | memory | ms / sample, 1 bounce | ms / sample, 2 bounces |
|---|---|---|---|
| 1.5 mm grid | 254 MB | 25 | 39 |
| 2 mm grid | 107 MB | 21 | 33 |
| 2 mm grid, `grid_detail=4` (0.5 mm at the surface) | 107 + 800 MB | 31 | 52 |
| 0.5 mm grid | 6.9 GB | not run | not run |

The detail bake evaluates the objects at every fine sample of the near-surface cells (150 s for the assembly above, after an 8 s grid bake), so it suits a scene that is looked at more than it is edited. Grid edits (`offset`, `shell`, grid booleans) work on the grid alone and drop the bricks; the next bake from the objects restores them. The layer's size follows the surface's area, so a lattice that fills the grid would ask for several GB: a layer past `scene.grid_detail_max_bytes` (2 GB by default) is left out with a warning and the grid is drawn alone. The bake takes each object's field as a distance bound; where a field overstates distance (a strong twist or bend) a surface cell can be missed and is drawn from the grid alone.

### `cell_lists`

`Scene(cell_lists=True)` has no effect and raises a `DeprecationWarning`; it will be removed. It belonged to an earlier renderer. The per-tile and per-ray lists described above replace it and are always on.

## Resolution and samples

Frame time scales with the pixel count. Noise falls with the square root of the sample count, so halving the noise takes four times the samples.

```python
from fluidform import Scene, Sphere

scene = Scene(headless=True, res=(480, 270),
              objects=[Sphere(center=(0, 0, 0), radius=1.0)])
draft = scene.render_image(samples=16, bounces=2)
final = scene.render_image(samples=256, res=(1920, 1080), bounces=4)
print(draft.shape, final.shape)
```

`Docs/SDF_IR.md` gives 0.1 to 1.2 s for 256 samples at 256 x 256 on Metal, across its test scenes.

## Meshing and export

Exports, the voxeliser, the printability checks and `analyse_lattice` all start by sampling the scene's distance on a grid (`scene_sampling.sample_grid`). With a wgpu adapter and a grid of 200,000 samples or more, that runs on the GPU: each GPU thread works out its own sample's position, every object is folded into the union there, and only the finished grid comes back. The values are bit for bit the NumPy path's on Metal (other backends may differ in the last bit). Without an adapter the same grid is sampled in NumPy, in chunks of about a million points; an export samples only the bricks of it near the surface (the narrow band, [Mesh Import & Export](Mesh-Import-and-Export.md)), which writes the same mesh two to five times faster on the advanced examples at 256 and 512 (`Tests/bench/bench_narrow_band_export.py`).

Marching cubes then runs on the CPU (scikit-image). Past 256 cells along an axis the mesh is built in blocks ([Mesh Import & Export](Mesh-Import-and-Export.md)), so memory follows the block, not the part.

Measured on an Apple-silicon Mac (Metal) for four objects, one of them a gyroid-filled box, with `Examples/Benchmark/bench_grid_sampling.py`:

| Grid (longest axis) | Samples | Sampling on the GPU | `mesh_scene` (sampling + marching cubes) |
|---|---|---|---|
| 128 | 0.8 M | 0.003 s | 0.06 s |
| 256 | 6.2 M | 0.016 s | 0.27 s |
| 512 | 49.5 M | 0.10 s | 1.4 s |

So with a GPU, marching cubes is most of an export's time, and it grows with the cube of `resolution`: doubling it costs about eight times as long. `voxel=` sets the spacing in mm instead. `tolerance=` simplification adds its own time on top, which grows with the triangle count. Sampling in NumPy takes about 0.4 s at 256 and 4 s at 512 for the same scene, so without a GPU the sampling is the larger share.

Run the script on your own machine; `--backend numpy` times the NumPy sampling path for comparison.

## Tips

| Symptom | Try |
|---|---|
| Slow while orbiting | A smaller window. Check for unbounded objects. |
| Slow to clear up | Fewer bounces. Opaque scenes need 2 or 3; stacked glass needs more. |
| Slow with a bare lattice | Intersect the lattice with a solid so that it has a bounding box. |
| Slow with many overlapping custom shapes | `sdf_cache=True`. |
| A pause on every edit | You are changing structure. Keep the objects and change their parameters. |
| Slow export | Without a GPU, sampling dominates: lower `resolution` or pass `voxel=`. With one, marching cubes dominates; it grows with the cube of the resolution. |
| Slow start | Work done before the first frame is the script's own: mesh import, grid bakes, printability reports. Lower `MeshObject(grid_res=...)` or skip the reports. |
| Slow stills | Lower `res` and `samples` while composing; raise them for the final image. |

## Measuring

`Tests/bench/` and `Tests/bench_sdf_ir_*.py` hold the benchmark scripts the figures in `Docs/SDF_IR.md` came from. `Examples/Benchmark/` holds scenes built to stress the renderer. Measure on your own machine before and after a change; shared machines give noisy timings.
