# Performance

FluidForm's performance model rests on three pillars: BVH spatial acceleration, an optional SDF bake grid, and level-of-detail (LOD) for lattices. All of it applies underneath both render tiers (see [Rendering Modes](Rendering-Modes)).

## BVH acceleration

`_build_bvh()` builds a median-split BVH (O(N log N)) over the scene's objects, stored in a Taichi field (`bvh_nodes`). Every hot path — visibility, shading, shadows — traverses this tree (stack-based, 16-deep, AABB-culled) instead of testing every object's SDF for every ray, turning per-ray object tests from O(N) into O(log N). `num_bvh_nodes` is a Python `int`, so whether the BVH branch exists at all is baked in at Taichi compile time, not decided per-frame.

A fast **refit** path (`_refit_bvh()`) updates node bounds without a full rebuild for frames where only fluid particles moved — since fluid geometry changes every frame but doesn't need the BVH's *topology* rebuilt, only its bounds refreshed.

## Sphere tracing tuning

- **Over-relaxation** — the march step multiplies by 1.2× once the current distance estimate exceeds 1.0, bounded by `1.5×` the previous step, to close distance faster in open space without overshooting near a surface.
- **Shadow rays** use the BVH too, with a minimum step of `max(d, 0.05)` and early exit the moment full occlusion is detected — shadow rays don't need the same precision as primary rays.

## The SDF cache grid

A 256³ voxel grid (`sdf_grid`) that can hold a baked SDF for faster-but-fuzzier evaluation than the exact analytic path. In practice it's **off by default and rarely engaged** — `sync_objects_to_gpu()` forces `use_sdf_cache[None] = 0` on every sync because the analytic path is preferred (grid trilinear interpolation visibly fuzzes reflections and fine lattice detail). It only activates for voxel-requiring operations (`offset`/`shell`/`smoothen`/certain booleans via `_require_grid`) or if you explicitly enable **SDF Cache** in the Render tab. Baked objects (`MeshObject`, `Spline`/`Sweep`/`Polyhedron`/`RevolutionSolid`) always use their own dedicated bake grid regardless of this global toggle — this only affects whether *analytic* primitives additionally get grid-cached.

## Lattice LOD

The **Lattice LOD** controls (Render tab) reduce TPMS evaluation cost with camera distance — a Factor scaling how aggressively detail drops off, and Near/Far distances defining the falloff range. Useful on scenes with dense fine-period lattices where full-resolution evaluation at every pixel, at every distance, isn't visually necessary.

## Compile-time costs, not runtime

`ti.init(arch=ti.gpu, offline_cache=True)` runs automatically the first time `Scene` needs it. `offline_cache=True` persists compiled kernels to disk, so the **first** run after installing or editing `fluidform/` source is slow (full JIT compile), and every run after that is fast. Switching into Ray Trace mode compiles that kernel on first use too — a one-time cost per process, not per frame. See [Installation](Installation) and [Rendering Modes](Rendering-Modes).

## What actually costs GPU time

Roughly, in order of impact for a typical scene:
1. Ray Traced mode's per-bounce path tracing (multiple bounces × samples, vs. Reflections mode's single pass)
2. Fine-period, high-thickness-gradient TPMS lattices evaluated at full detail across the whole frame
3. Large numbers of un-BVH-friendly overlapping objects (the BVH helps most when objects are spatially separated; deeply overlapping AABBs degrade toward linear)
4. Fluid particle count (`FluidSystem.max_particles`) — more particles means more neighbor lookups per step

If a scene is unexpectedly slow, check render tier first, then lattice period/LOD settings, before assuming it's a primitive-count problem — the BVH usually makes primitive count itself a non-issue.

## See also

- [Rendering Modes](Rendering-Modes) — the two render tiers this all sits underneath
- [Architecture](Architecture) — internals, for anyone extending the renderer itself
