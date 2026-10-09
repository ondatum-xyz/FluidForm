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
| `Basic/example_primitives.py` | Every built-in primitive in a 4×5 reference grid, plus a few modifier/CSG combinations | 20 s / 1.3 s |
| `Basic/example_booleans.py` | Hard/smooth union, subtraction, intersection, hollow-by-subtraction vs `thicken()` — one CSG op per object | 4.5 s / 0.9 s |
| `Basic/example_transforms.py` | `center=`, quaternion `orientation=`, mirroring, shear, twist, linear/grid/circular patterns, `tile()` | 4.9 s / 0.9 s |
| `Basic/example_materials.py` | Dielectric roughness sweep, metals, glass (clear/tinted/frosted/high-IOR), emitters — presets and raw kwargs | 3.3 s / 0.7 s |
| `Basic/example_glass_materials.py` | Glass in depth: clear, frosted, tinted and metallic; `surface_roughen()` for frosted/iced glass | 5.3 s / 0.9 s |
| `Basic/example_lattices.py` | Every TPMS infill in a 4×4 grid — skeletal, sheet, cylindrical/polar warping, novel containers | 21 s / 1.3 s |
| `Basic/example_noise.py` | `surface_roughen` settings, shear/twist domain warps, Gyroid in Cartesian/cylindrical/polar coordinates | 25 s / 1.8 s |
| `Basic/example_pipes.py` | Tube/path primitives — pipes, angular segments (`Pipe ∩ Box`), Helix, branching `Sweep`, variable-radius `Spline` | 69 s / 46 s (slow even when cached) |
| `Basic/example_threads.py` | `Thread` across metric, UNC/UNF, NPT, BSP and AN standards, a CSG-tapped hole with its matching bolt, tilted via `orientation=` | 6.3 s / 1.2 s |
| `Basic/example_mesh_import.py` | Stanford Bunny STL → 128³ SDF, mesh + primitive CSG, STL export (`E`), overhang heat-map (`H`) | 7.5 s / 1.7 s |
| `Basic/example_references.py` | Gizmos, datum planes clipped to the build chamber, construction lines | 9.1 s / 1.0 s |
| `Basic/example_reference_image.py` | Picture-in-picture reference-image overlay with pan/zoom/opacity | 3.0 s / 0.7 s |
| `Basic/example_lens_refraction.py` | Biconvex, plano-concave and ball lenses in front of a world-fixed `RefImage` test chart, in Ray Trace mode; the biconvex lens glides toward the chart via attribute mutation + `sync_objects_to_gpu()` — the animated-scene pattern | 72 s / 1.8 s (includes the Ray Trace compile) |

## Advanced — engineering-scale scenes

Several coordinated parts, derived geometry, presentation-quality rendering.

| File | What it demonstrates | Startup |
|---|---|---|
| `Advanced/example_heat_exchanger.py` | Graded-gyroid counterflow heat exchanger: hot, cold and wall domains are thresholds of one field, so the fluids can't mix; printable housing, volute headers, section cut. `main.py` is a shim for it | 9.4 s / 1.3 s |
| `Advanced/example_fractal_heat_exchanger.py` | Fractal liquid-liquid heat exchanger: one inlet branches six times (Murray's-law diameters, equal path lengths) into 64 tubes and back, inside a shell-side counterflow. Built on the `FractalManifold` SDF; prints a laminar ΔP / area / hA estimate; printable housing with rounded-cone roofs, inclined teardrop ports and a bolt-down stand | 18 s / 1.9 s |
| `Advanced/example_coral_cores.py` | Coral heat-exchanger cores from `EvolvingSection`: one channel budding into 64 lobed channels inside a flaring skin (one circuit + shell), a coral maze grown from a single channel, and a two-circuit vortex labyrinth whose interface grows spirals on spirals and untwists again (add `tri` for a 3-way-splitting core, `chain` for budding into a maze in every bud, or `disc` for budding that fills a circle). Sectioned by slice planes (drag slice 1 along the axis to watch the section evolve); prints a per-station report (pieces per fluid, wetted perimeter, wall thickness, wall lean) | ~35 s cold (default 3 cores; more with `--sections`) / ~3 s |
| `Advanced/example_coral_vent.py` | Vent adapter with a coral core: one hot channel buds into 64 laid out to fill a circle, then the 64 glide (optimal assignment, no collisions) to an 8 x 8 rectangular grid while the housing morphs from a round duct to a rounded rectangle; bolted round flange and rectangular frame; prints the section report. `--sections` adds a filmstrip | ~15 s / ~3 s |
| `Advanced/example_fractal_mixer.py` | Mock diagnostic micromixer: sample and reagent each fed through a fractal distributor (4 levels, 16 jets, equal paths, Murray radii); the two banks face each other across a 3 mm chamber, staggered, so every jet has the other fluid for neighbours; one clear cartridge body with luer-style collars, front half cut away. Prints jet Re and a diffusive mixing-time estimate (and how much too big the model is to mix) | 13 s / ~2 s |
| `Advanced/example_scramjet_injector.py` | Scramjet mock-up: inlet ramp, isolator, combustor, nozzle; hydrogen runs upstream through a fractal cooling panel in each wall (16 channels, collector and distributor), up a pylon, and into an injector bar whose planar fractal manifold ends in 16 base orifices. `build_scramjet_scene(cut="bar"|"panel"|"side")` picks the section; `--air` shows the airflow (hidden by default). Prints a first-order regenerative-cooling check (heat sink vs load) | ~13 s / ~2 s |
| `Advanced/example_coral_heat_exchanger.py` | Complete printable coral exchanger (`--core maze` or `--core labyrinth`): analytic end sections, flat bottom cap with flush face-seal port bores, 50° conical top plenums onto coaxial (maze) or side-by-side (labyrinth) pipe stubs, housing grown from the fluid regions; core sized so walls lean ≤ 40°. Prints a design summary | long cold compile / ~3 s |
| `Advanced/example_conformal_cooling.py` | Printed mould core insert with a spiral cooling channel at constant depth under the moulding surface, derived risers/galleries, graded gyroid interior, fittings and the ejected moulding | 7.4 s / 1.1 s |
| `Advanced/example_mechanical_assembly.py` | Parametric spur-gear reducer: split housing with exploded lid, meshing involute gears, keyed shafts, 62xx bearings, threaded bolts — all derived from module, tooth counts and shaft size | 5.7 s / 1.2 s |
| `Advanced/example_pipe_engineering.py` | Five sectioned pipework pieces from standard tables: manifold with tees and elbow, DN50/PN16 flanged spool, coil in a shell, round-to-rectangular duct with a bend, vessel nozzle with reinforcement pad; prints wall and area checks | 4.9 s / 0.8 s |
| `Advanced/example_mesh_lattice_mould.py` | Imported bunny SDF → skin + graded Gyroid lattice part, and a two-half casting mould with sprue, vents and registration keys; `--export` writes STLs | 9 s / 2 s |
| `Advanced/example_am_showcase.py` | Support-free bearing bracket on a build volume with overhang overlay, closed skin, zoned + field-driven variable-density infill, non-printed reference parts | 52 s / 2.1 s |
| `Advanced/example_fluid_gyroid.py` | Recirculating gyroid packed-bed filter rig: particle fluid through a funnel and lattice into a sump, lattice as render geometry and collision obstacle, Darcy drag kernel | 106 s / 3.0 s |
| `Advanced/example_radial_engine.py` | Nine-cylinder radial engine, front-on: crankcase, nose case, prop shaft, nine cylinders with a gyroid cooling jacket graded densest at the head (`--fins`, `--compare`), copper intake runners and exhaust loops snaking to a manifold ring, base plate and bracket. Parts folded into one 40° sector each; pipe routes generated per sector | 7.5 s / 1.0 s |
| `Advanced/advanced_rocket_engine.py` | Rocket engine, quarter-sectioned: injector head (oxidiser dome, fuel plenum, 19 coaxial elements, `Thread` AN/NPT ports) bolted with studs and an O-ring to a copper chamber and bell with a gyroid cooling jacket graded densest at the throat, closeout and coolant manifolds. Each part is one `direct_sdf` object; `--exploded` lifts the head | 14 s / 1.2 s |

## Features — single-subsystem demos

| File | What it demonstrates | Startup |
|---|---|---|
| `Features/example_field_infill.py` | `PointCloudField` density modulating Gyroid thickness | 20 s / 1.2 s |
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
