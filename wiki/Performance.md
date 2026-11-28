# Performance

FluidForm's performance model rests on three pillars: BVH spatial acceleration, an optional SDF bake grid, and level-of-detail (LOD) for lattices. All of it applies underneath the WGSL path tracer (see [Rendering](Rendering-Modes)).

## BVH acceleration

`_build_bvh()` builds a median-split BVH (O(N log N)) over the scene's objects, stored in a Taichi field (`bvh_nodes`). Every hot path — visibility, shading, shadows — traverses this tree (stack-based, 16-deep, AABB-culled) instead of testing every object's SDF for every ray, turning per-ray object tests from O(N) into O(log N). `num_bvh_nodes` is a Python `int`, so whether the BVH branch exists at all is baked in at Taichi compile time, not decided per-frame.

A fast **refit** path (`_refit_bvh()`) updates node bounds without a full rebuild for frames where only fluid particles moved — since fluid geometry changes every frame but doesn't need the BVH's *topology* rebuilt, only its bounds refreshed.

## Sphere tracing tuning

- **Over-relaxation** — the march step multiplies by 1.2× once the current distance estimate exceeds 1.0, bounded by `1.5×` the previous step, to close distance faster in open space without overshooting near a surface.
- **Shadow rays** use the BVH too, with a minimum step of `max(d, 0.05)` and early exit the moment full occlusion is detected — shadow rays don't need the same precision as primary rays.

## The SDF cache grid

A 256³ voxel grid (`sdf_grid`) that can hold a baked SDF for faster-but-fuzzier evaluation than the exact analytic path. In practice it's **off by default and rarely engaged** — `sync_objects_to_gpu()` forces `use_sdf_cache[None] = 0` on every sync because the analytic path is preferred (grid trilinear interpolation visibly fuzzes reflections and fine lattice detail). It only activates for voxel-requiring operations (`offset`/`shell`/`smoothen`/certain booleans via `_require_grid`) or if you explicitly enable **SDF Cache** in the Render tab. Baked objects (`MeshObject`, `Spline`/`Sweep`/`Polyhedron`/`RevolutionSolid`) always use their own dedicated bake grid regardless of this global toggle — this only affects whether *analytic* primitives additionally get grid-cached.

### Finer where the surface is: `grid_detail`

The cache makes a march step one lookup whatever the scene, which is what a scene of many large, overlapping objects needs: its frame time otherwise follows the number of object boxes a ray is inside. The price is a surface softened at the grid's pitch, and a finer grid grows with the cube of the refinement. `Scene(sdf_cache=True, grid_detail=4)` (or `scene.grid_detail = 4`) keeps the grid and adds, only in the cells the surface passes through, bricks of samples at a quarter of its pitch. The renderer reads a cell's brick when it has one, so the surface and its normals are drawn at the fine pitch, for memory that grows with the surface's area.

| 13-object assembly, 900 x 900 | memory | ms / sample, 1 bounce | ms / sample, 2 bounces |
|---|---|---|---|
| 1.5 mm grid | 254 MB | 25 | 39 |
| 2 mm grid | 107 MB | 21 | 33 |
| 2 mm grid, `grid_detail=4` (0.5 mm at the surface) | 107 + 800 MB | 31 | 52 |
| 0.5 mm grid | 6.9 GB | not run | not run |

The detail bake evaluates the objects at every fine sample of the near-surface cells (150 s for the assembly above, after an 8 s grid bake), so it suits a scene that is looked at more than it is edited. Grid edits (`offset`, `shell`, grid booleans) work on the grid alone and drop the bricks; the next bake from the objects restores them. The layer's size follows the surface's area, so a lattice that fills the grid would ask for several GB: a layer past `scene.grid_detail_max_bytes` (2 GB by default) is left out with a warning and the grid is drawn alone. The bake takes each object's field as a distance bound; where a field overstates distance (a strong twist or bend) a surface cell can be missed and is drawn from the grid alone.

## Compile-time costs, not runtime

`ti.init(arch=ti.gpu, offline_cache=True)` runs automatically the first time `Scene` needs it. `offline_cache=True` persists compiled kernels to disk, so the **first** run after installing or editing `fluidform/` source is slow (full JIT compile), and every run after that is fast. The WGSL renderer compiles its shaders on first use too — a one-time cost per process, not per frame. See [Installation](Installation) and [Rendering Modes](Rendering-Modes).

## What actually costs GPU time

Roughly, in order of impact for a typical scene:
1. The path tracer's per-bounce cost (more bounces and more samples mean a slower, cleaner frame)
2. Fine-period, high-thickness-gradient TPMS lattices evaluated at full detail across the whole frame
3. Large numbers of un-BVH-friendly overlapping objects (the BVH helps most when objects are spatially separated; deeply overlapping AABBs degrade toward linear)
4. Fluid particle count (`FluidSystem.max_particles`) — more particles means more neighbor lookups per step

If a scene is unexpectedly slow, check the Bounces setting first, then lattice period/LOD settings, before assuming it's a primitive-count problem — the BVH usually makes primitive count itself a non-issue.

## See also

- [Rendering](Rendering-Modes) — the path tracer this all sits underneath
- [Architecture](Architecture) — internals, for anyone extending the renderer itself
