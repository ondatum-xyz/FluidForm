# Architecture

This page is a short map for anyone extending FluidForm itself, not just using it. The authoritative, detailed version lives in the repo at [`Docs/ARCHITECTURE.md`](https://github.com/GibbinsJosh/FluidForm/blob/main/Docs/ARCHITECTURE.md) — read that for the full module-by-module breakdown, the RISC data-driven dispatch overhaul, and test structure. This page is the orientation pass.

## Layers

```
Examples / user scripts
        │
Scene / Renderer (SceneRenderer.py) + Controls UI (fluidform/controls/)
        │
Geometry Objects (Primitives, Infills, MeshObject, GeometryObject, References)
Physics Layer (fluidform/Physics/)     Fluid Simulation (FluidSystem.py)     Voxelizer
        │
Taichi GPU backend (CUDA / Metal / Vulkan)
```

## The core idea

Every shape's SDF is a `@ti.func` — a GPU-side function from a world-space point to a signed distance (negative inside, zero on the surface). Booleans compose SDFs directly:

```
union(a, b)        = min(a, b)
subtraction(a, b)  = max(a, -b)
intersection(a, b) = max(a, b)        ← conservative bound, not an exact SDF
smooth_union(a, b) = smin(a, b, k)    ← polynomial smooth-min
```

`intersection`'s `max(d1, d2)` is a valid conservative lower bound for sphere tracing (the tracer never overshoots), but it isn't the true Euclidean distance to the intersected surface — it can underestimate, so the tracer approaches more slowly than optimal near an intersection seam. This is a known, accepted tradeoff, not a bug.

Rendering is sphere tracing: step the ray by `d = SDF(p)` each iteration; since `d` is a conservative lower bound, the ray can never step through a surface. An adaptive LOD minimum step kicks in past a within-scene depth threshold to avoid wasting iterations on sub-pixel lattice detail deep in a scene (see `Docs/ARCHITECTURE.md` for the exact mechanism and a past bug it fixed).

## Where things live

| Layer | Files |
|---|---|
| Geometry | `GeometryObject.py` (base + CSG + transforms), `Primitives.py`, `Infills.py`, `MeshObject.py`, `References.py` |
| Rendering | `SceneRenderer.py` — `Scene`, `Camera`, `BuildVolume`, the visibility/shading/RT kernels, BVH build |
| UI | `ControlsWindow.py` (thin re-export shim) → `fluidform/controls/` (`window.py` + one `*_tab.py` per tab) |
| Simulation | `FluidSystem.py` (particles), `Field.py`/`PointCloud.py` (density fields, point rendering) |
| Data | `Voxelizer.py` (scene → voxel grid), `MarchingCubes.py` (SDF → mesh) |
| Engineering physics | `fluidform/Physics/` — a standalone, Taichi-independent NumPy library (gas models, isentropic flow, shock relations, heat transfer, pipe hydraulics, combustion, nozzle design) used to derive geometry parameters from first principles, e.g. feeding a computed nozzle profile into `RevolutionSolid`. Not wired into rendering — it's a parameter-generation toolkit that happens to live in the same package. |

## Testing

`Tests/` covers SDF correctness per primitive, BVH-vs-linear-scan agreement, visibility/shading pass correctness, RT convergence, render-quality-tier agreement, and LOD diagnostics — see `Docs/TESTING.md` in the repo for how to run suites and the current coverage map. `run_tests.py` runs each suite in its own subprocess (one `ti.init` per suite) with a timeout, since Taichi only supports one GPU context per process.

## Extending FluidForm

Adding a new primitive, a new render mode, or a new physics module are all covered step-by-step in `Docs/ARCHITECTURE.md` under "Extending the Library" — that's the better reference if you're about to write one, since it walks through the exact registration points (type ID table, dispatch switch, controls tab wiring) rather than just describing them.

## Further reading

- [Performance](Performance) — the BVH/SDF-cache/LOD mechanisms from a user-facing "why is my scene slow" angle
- [Core Concepts](Core-Concepts) — the `GeometryObject`/`Material`/`Scene` API from a usage angle
