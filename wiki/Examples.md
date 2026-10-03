# Examples

`Examples/` has three tiers. Run anything from the project root:

```bash
python Examples/<Basic|Advanced>/<example_name>.py
```

`Examples/README.md` in the repo covers the same ground; this page is the wiki-side copy, kept in sync with what's actually present in the folder.

## `main.py` — the top-level demo

The scene rendered in the [README](https://github.com/GibbinsJosh/FluidForm#readme)'s hero images: three boxes (red glass, copper, cyan glass) each combined with a Gyroid sheet lattice via exactly one CSG op each — the reference example for the one-op-per-object rule (see [Boolean CSG & Transforms](Boolean-CSG-and-Transforms)).

## Basic — functionality reference

One script per capability area — start here to see what FluidForm can do.

| File | What it demonstrates |
|---|---|
| `example_primitives.py` | Every built-in primitive in a 4×5 reference grid: core shapes, rounded/ellipsoidal variants, curves/cuts, and CSG/modifier showcases |
| `example_lattices.py` | Every TPMS infill in a 4×4 grid — skeletal, sheet, cylindrical/polar warping, novel containers (sphere/torus/pipe ∩ gyroid) |
| `example_pipes.py` | 3×3 gallery of tube/path primitives — basic pipes, angular segments (`Pipe ∩ Box`), Helix, branching `Sweep` with a smooth-union weld, variable-radius hollow `Spline` |
| `example_mesh_import.py` | Stanford Bunny STL → 128³ SDF grid, mesh + primitive CSG, export back to STL via marching cubes (press `E`); overhang heat-map overlay (press `H`) |
| `example_lens_refraction.py` | Biconvex, plano-concave and ball lenses in front of a world-fixed `RefImage` test chart, starting in Ray Trace mode; the biconvex lens glides toward the chart via attribute mutation + `sync_objects_to_gpu()` from a custom loop — the per-frame update example |
| `example_references.py` | Gizmos, reference planes, and reference lines clipped to the build chamber |

## Advanced — engineering design & beauty

Complex, polished showcases.

| File | What it demonstrates |
|---|---|
| `example_heat_exchanger.py` | A single Gyroid field carves one block into non-mixing hot/cool channel labyrinths plus the copper membrane between them — a true TPMS-partitioned crossflow heat exchanger |
| `example_injector_head.py` | `Thread` across every supported standard (ISO metric, UNC/UNF, NPT, BSP, AN), CSG-tapped bores, a full rocket injector head assembly |
| `example_procedural_tree.py` | 10-level recursive fractal tree from tapered `LineSegments`, emissive glass leaves, BVH holding frame rate across hundreds of primitives |
| `example_glass_materials.py` | Clear/frosted/tinted/metallic materials side by side; `surface_roughen()` for frosted/iced glass with no texture maps |
| `example_lenses.py` | 8-lens optical gallery via SDF CSG — biconvex, plano-concave, plano-convex, meniscus, ball, vesica, cut-sphere dome, cut-hollow-sphere bowl |
| `example_field_infill.py` | `PointCloudField` Gaussian-splat density modulating Gyroid infill thickness — thin near sources, thick away from them |
| `example_fluid_system.py` | SPH-style particle fluid poured into a glass container acting as an SDF collision boundary |
| `example_fluid_gyroid.py` | Fluid particles falling through a Gyroid-infilled box, the lattice acting as both geometry and physics obstacle |
| `example_pointcloud.py` | 100k-point procedural spiral galaxy via `PointCloud` |
| `example_voxelizer.py` | Full scene → solid voxel grid on GPU, interactive rotating point-cloud viewer, CSV export |
| `example_polyhex_meshing.py` | Implicit SDF → hybrid hex/polyhedral volume mesh, rendered as wireframe |
| `example_reference_image.py` | Picture-in-picture reference-image overlay with pan/zoom/opacity, for tracing profiles or matching materials |

## Benchmark

`Examples/Benchmark/` holds performance-regression scenes used by the test suite (`ComplexGyroid.py`, `GlassGrid.py`, `GyroidCoordinates.py`, `MetalGrid.py`, `example_risc_ops.py`, `UnitTest_scene_renderer.py`) — not written as user-facing examples, but useful references for stress-testing a scene or reproducing a specific performance scenario.

## Models

`Examples/Models/` holds the sample mesh assets used by the import examples (e.g. `Stanford_Bunny_sample.stl`).

## Regenerating the showcase renders

The hero images at the top of the README and this wiki's [Home](Home) page aren't hand-captured screenshots — they're produced by [`Renders/generate_renders.py`](https://github.com/GibbinsJosh/FluidForm/blob/main/Renders/generate_renders.py), a headless script that builds the `main.py` demo scene, runs it in Ray Traced mode to convergence, and writes a PNG per theme with no window opened:

```bash
python Renders/generate_renders.py                       # both themes, full quality
python Renders/generate_renders.py --res 1280 720 --samples 16   # faster draft
```

The Dark render is written as a transparent RGBA cutout — no backdrop, floor, or bounding box, just the geometry — so it sits cleanly on a page in either light or dark viewer theme instead of showing a solid rectangle. `compute_alpha_mask()` gets this right for glass: it masks on whether the primary ray hit *any* object (a second `render_visibility` pass), not on pixel color, so a glass box stays opaque even though its color legitimately shows background through refraction.

Useful as a template for generating your own headless renders of a scene — see `render_high_quality()` in that file for the accumulate-until-converged loop, `compute_alpha_mask()` for a hit-based transparency cutout, and `save_png()` for the pixel-buffer-to-PNG conversion (Taichi's field layout needs a transpose + vertical flip to come out right-side-up).
