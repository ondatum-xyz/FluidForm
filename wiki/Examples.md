# Examples

`Examples/` has three user-facing tiers plus benchmarks. Run anything from the project root:

```bash
python Examples/<Basic|Advanced|Features>/<example_name>.py
```

`Examples/README.md` in the repo covers the same ground with longer descriptions; this page is kept in sync with what's actually in the folder. `python Tests/run_examples_headless.py` smoke-runs every example without opening windows.

**Startup** is cold (first run, kernels compiled) / warm (loaded from Taichi's offline cache), to the first rendered frame, measured headlessly on Apple Silicon. Ray Trace mode compiles separately on first toggle (controls panel → Render → Ray Traced), adding roughly a minute.

## Suggested learning order

1. `Basic/example_primitives.py` → 2. `Basic/example_booleans.py` → 3. `Basic/example_transforms.py` → 4. `Basic/example_materials.py` → 5. `Basic/example_lattices.py` → 6. `Basic/example_noise.py` → 7. the rest of `Basic/` → 8. `Advanced/example_conformal_cooling.py` → 9. `Advanced/example_heat_exchanger.py` → 10. the rest of `Advanced/` and `Features/`.

## Basic — building blocks

One concept per script, short and fast to start.

| File | What it demonstrates | Startup |
|---|---|---|
| `Basic/example_primitives.py` | Twenty built-in shapes, one of each, on the plate: basic solids, rounded, rings and prisms, cut and special | 5.7 s / 0.9 s |
| `Basic/example_booleans.py` | Hard/smooth union, subtraction, intersection, hollow-by-subtraction vs `thicken()` — one CSG op per object | 3.9 s / 0.7 s |
| `Basic/example_transforms.py` | `center=`, quaternion `orientation=`, mirroring, bend, shear, twist (about the object's centre), linear/grid/circular patterns, `tile()` | 4.8 s / 0.9 s |
| `Basic/example_materials.py` | Dielectric roughness sweep, metals, glass (clear/tinted/frosted/high-IOR), emitters — presets and raw kwargs | 3.4 s / 0.7 s |
| `Basic/example_lattices.py` | Skeletal and sheet TPMS infills, GyroidShell, a lattice in a sphere, cylindrical and polar Gyroids | 9.3 s / 1.0 s |
| `Basic/example_noise.py` | `surface_roughen` settings side by side, and on parts (cast block, bar, twisted-then-roughened pillar) | 8.0 s / 1.1 s |
| `Basic/example_pipes.py` | Four ways to make a tube: `Pipe` (upright and tilted), `Helix`, `Spline` (variable-radius hollow coil, smooth-unioned branch), `PipeNetworkBuilder` | 16 s / 4.5 s |
| `Basic/example_grid_edits.py` | Grid edits on a baked scene: fillet (joints included), a grid boolean drilling holes, shell; sliced to show the wall | 8.9 s / 1.6 s |
| `Basic/example_printability.py` | Overhang test part, 45° limit: overhang overlay, `PrintabilityAnalyser` report, orientation search, support pillars | 6.7 s / 6.7 s |
| `Basic/example_export.py` | STL, exact STEP and JSON export, then the scene reopened from the JSON | 3.9 s / 1.3 s |
| `Basic/example_slicing.py` | Slice planes: a skinned gyroid ball cut in half; states and the distance-map visual | 4.5 s / 0.8 s |
| `Basic/example_evolving_section.py` | One `TransitionSection`: round duct budding to 16 channels that glide to a rectangular grid; wall and channels as two bands, sectioned by a slice plane | 5.3 s / 1.1 s |
| `Basic/example_fractal_manifold.py` | One equal-path `FractalManifold` tree: inlet to 16 tubes on the plate; prints the generation radii and checks Murray's law at each split | 3.8 s / 0.8 s |
| `Basic/example_threads.py` | `Thread` across metric, UNC/UNF, NPT, BSP and AN standards, a CSG-tapped hole with its matching bolt, tilted via `orientation=` | 4.6 s / 0.8 s |
| `Basic/example_mesh_import.py` | Stanford Bunny STL → 128³ SDF, upright on the plate, STL export (`E`), overhang heat-map (`H`) | 5.0 s / 1.6 s |
| `Basic/example_references.py` | Gizmos, datum planes clipped to the build chamber, construction lines, a `RefImage` in the scene and the same picture as a window overlay | 10.6 s / 1.1 s |

## Advanced — engineering-scale scenes

Several coordinated parts, derived geometry, presentation-quality rendering.

| File | What it demonstrates | Startup |
|---|---|---|
| `Advanced/example_heat_exchanger.py` | Graded-gyroid counterflow heat exchanger: hot, cold and wall domains are thresholds of one field, so the fluids can't mix; printable housing, volute headers, section cut, gusseted mounting frame with counterbored bolt bosses, closed cells sealed at build time. `main.py` is a shim for it | 7.9 s / 2.4 s |
| `Advanced/example_coral_cores.py` | Coral heat-exchanger cores from `EvolvingSection`: one channel budding into 64 lobed channels inside a flaring skin (one circuit + shell), a coral maze grown from a single channel, and a two-circuit vortex labyrinth whose interface grows spirals on spirals and untwists again (add `tri` for a 3-way-splitting core, `chain` for budding into a maze in every bud, or `disc` for budding that fills a circle). Sectioned by slice planes (drag slice 1 along the axis to watch the section evolve); prints a per-station report (pieces per fluid, wetted perimeter, wall thickness, wall lean) | 17 s / 4.8 s (default 3 cores; more with `--sections`) |
| `Advanced/example_coral_vent.py` | Vent adapter with a coral core: one hot channel buds into 64 laid out to fill a circle, then the 64 glide (optimal assignment, no collisions) to an 8 x 8 rectangular grid while the housing morphs from a round duct to a rounded rectangle; bolted round flange and rectangular frame; the hot inlet enters through the housing's side (smooth bend, pointed roof and floor, web to the bed), 170 mm long; prints the section report. `--sections` adds a filmstrip | 11 s / 2.9 s |
| `Advanced/example_fractal_mixer.py` | Mock diagnostic micromixer: sample and reagent each fed through a fractal distributor (4 levels, 16 jets, equal paths, Murray radii); the two banks face each other across a 3 mm chamber, staggered, so every jet has the other fluid for neighbours; one clear cartridge body with luer-style collars, front half cut away. Prints jet Re and a diffusive mixing-time estimate (and how much too big the model is to mix) | 6.6 s / 1.0 s |
| `Advanced/example_scramjet_injector.py` | Axisymmetric scramjet that prints as it stands (nozzle on the bed): 12° spike with the lip on the Mach 6 cone shock, a gyroid lattice precooler core, graded gyroid jackets in the spike and cowl that pre-cool the air at the walls, an annular combustor round a full-length centre-body, and a plug nozzle. Hydrogen enters a threaded fitting on a mounting flange, climbs a pylon, runs through the jackets, the lattice and a cowl hairpin, and leaves through four swept injector struts with fractal channel trees. Close cutaway; `--air` shows the airflow coloured by temperature, `--overview` frames the engine, `--rt` ray traces. Prints a first-order precooler and heat-balance estimate | 9.0 s / 2.7 s |
| `Advanced/example_conformal_cooling.py` | Printed mould core insert with a spiral cooling channel at constant depth under the moulding surface, derived risers/galleries, graded gyroid interior, fittings and the ejected moulding | 5.9 s / 1.0 s |
| `Advanced/example_mechanical_assembly.py` | Parametric spur-gear reducer: split housing with exploded lid, meshing involute gears, keyed shafts, 62xx bearings, threaded bolts — all derived from module, tooth counts and shaft size | 5.0 s / 1.0 s |
| `Advanced/example_pipe_engineering.py` | Five sectioned pipework pieces from standard tables: manifold with tees and elbow, DN50/PN16 flanged spool, coil in a shell, round-to-rectangular duct with a bend, vessel nozzle with reinforcement pad; prints wall and area checks | 4.2 s / 0.9 s |
| `Advanced/example_mesh_lattice_mould.py` | Imported bunny SDF → skin + graded Gyroid lattice part, and a two-half casting mould with sprue, vents and registration keys; `--export` writes STLs | 6.5 s / 1.7 s |
| `Advanced/example_am_showcase.py` | Support-free bearing bracket on a build volume with overhang overlay, even skin round one load-graded Gyroid filling plate, legs and housing, non-printed reference parts; four direct-SDF objects | 9 s / 1.2 s |
| `Advanced/example_radial_engine.py` | Nine-cylinder radial engine, front-on: crankcase, nose case, prop shaft, nine cylinders with a gyroid cooling jacket graded densest at the head (`--fins`, `--compare`), copper intake runners and exhaust loops snaking to a manifold ring, base plate and bracket. Parts folded into one 40° sector each; pipe routes generated per sector | 7.9 s / 1.3 s |
| `Advanced/advanced_rocket_engine.py` | Rocket engine, quarter-sectioned: injector head (oxidiser dome, fuel plenum, 19 coaxial elements, `Thread` AN/NPT ports) bolted with studs and an O-ring to a copper chamber and bell with a gyroid cooling jacket graded densest at the throat, closeout and coolant manifolds. Each part is one `direct_sdf` object; `--exploded` lifts the head | 14 s / 1.5 s |

## Features — single-subsystem demos

| File | What it demonstrates | Startup |
|---|---|---|
| `Features/example_field_infill.py` | `PointCloudField` density modulating Gyroid thickness | 20 s / 1.2 s |
| `Features/example_fluid_gyroid.py` | Recirculating gyroid packed-bed filter rig: particle fluid through a funnel and lattice into a sump, lattice as render geometry and collision obstacle, Darcy drag kernel | 44 s / 2.5 s |
| `Features/example_lens_refraction.py` | Biconvex, plano-concave and ball lenses in front of a world-fixed `RefImage` test chart, in Ray Trace mode; the biconvex lens glides toward the chart via attribute mutation + `sync_objects_to_gpu()` — the animated-scene pattern | 80 s / 1.8 s (includes the Ray Trace compile) |
| `Features/example_lenses.py` | 8 lens profiles from CSG with a red backdrop sphere to show refraction | 5.5 s / 0.9 s |
| `Features/example_pointcloud.py` | Procedural spiral galaxy rendered with `PointCloud` | 3.8 s / 0.8 s |
| `Features/example_voxelizer.py` | Scene → solid voxel grid on GPU, statistics, CSV export, rotating point-cloud viewer | ~9 min / 10 s (voxeliser kernels are slow to compile) |
| `Features/example_polyhex_meshing.py` | Implicit SDF → hybrid hex/polyhedral volume mesh, rendered as wireframe | ~100 s every run (volume meshing runs before the window opens) |
| `Features/example_procedural_tree.py` | 10-level recursive tree from tapered `LineSegments`, emissive glass leaves, BVH across hundreds of primitives | 23 s / 5.2 s |

## Benchmark

`Examples/Benchmark/` holds performance-regression and stress scenes (`ComplexGyroid.py`, `GlassGrid.py`, `GyroidCoordinates.py`, `MetalGrid.py`, `example_risc_ops.py`, `UnitTest_scene_renderer.py`) — not maintained as user-facing examples and not run by the smoke runner, but useful for stress-testing or reproducing a performance scenario.

## Models

`Examples/Models/` holds the sample mesh assets used by the import examples (e.g. `Stanford_Bunny_sample.stl`).

## Regenerating the showcase renders

The hero images at the top of the README and this wiki's [Home](Home) page aren't hand-captured screenshots — they're produced by [`Renders/generate_renders.py`](https://github.com/GibbinsJosh/FluidForm/blob/main/Renders/generate_renders.py), a headless script that builds the heat exchanger scene (`Examples/Advanced/example_heat_exchanger.py`, imported through the `main.py` shim), runs it in Ray Traced mode to convergence, and writes a PNG per theme with no window opened:

```bash
python Renders/generate_renders.py                       # both themes, full quality
python Renders/generate_renders.py --res 1280 720 --samples 16   # faster draft
```

The Dark render is written as a transparent RGBA cutout — no backdrop, floor, or bounding box, just the geometry — so it sits cleanly on a page in either light or dark viewer theme instead of showing a solid rectangle. `compute_alpha_mask()` gets this right for glass: it masks on whether the primary ray hit *any* object (a second `render_visibility` pass), not on pixel color, so a glass box stays opaque even though its color legitimately shows background through refraction.

Useful as a template for generating your own headless renders of a scene — see `render_high_quality()` in that file for the accumulate-until-converged loop, `compute_alpha_mask()` for a hit-based transparency cutout, and `save_png()` for the pixel-buffer-to-PNG conversion (Taichi's field layout needs a transpose + vertical flip to come out right-side-up).
