# Examples

Every script in `Examples/` is a complete scene. Run one from the repository root:

```bash
python Examples/Basic/example_primitives.py
```

Each opens a window with the controls panel. The docstring at the top of each script explains the scene. `Examples/README.md` has a longer description of each one and its start-up time.

| Folder | Contents |
|---|---|
| `Examples/Basic/` | One idea per script. Start here. |
| `Examples/Features/` | One subsystem per script. |
| `Examples/Advanced/` | Whole engineering parts, with reports and off-screen renders. |
| `Examples/Benchmark/` | Scenes for measuring the renderer. Not written as examples. |
| `Examples/Models/` | Sample meshes. |

To run every example without opening a window:

```bash
python Tests/run_examples_headless.py
```

## Basic

A suggested order is top to bottom.

| Script | Shows |
|---|---|
| `example_primitives.py` | Twenty built-in shapes standing on the plate. The first script to run. |
| `example_booleans.py` | Hard and smooth union, subtraction and intersection; a hollow sphere made two ways. |
| `example_transforms.py` | Position, rotation, bend, shear, twist, the linear, grid and circular patterns, and `tile()`. |
| `example_materials.py` | One sphere in every material family: rough to glossy, metals, glass, emitters. |
| `example_lattices.py` | Skeletal and sheet TPMS lattices, a `GyroidShell`, a clipped lattice, and lattices in cylindrical and spherical coordinates. |
| `example_noise.py` | `surface_roughen` at several settings, alone and stacked on a twist. |
| `example_pipes.py` | Four ways to make a tube: `Pipe`, `Helix`, `Spline` and `PipeNetworkBuilder`. |
| `example_evolving_section.py` | A `TransitionSection` vent adapter: one round channel becomes a grid of 16. |
| `example_coral_cores.py` | Heat-exchanger cores whose cross-section divides along their length. |
| `example_fractal_manifold.py` | A `FractalManifold` tree that splits one inlet into 16 equal-length tubes. |
| `example_pipe_fittings.py` | A flanged spool, a coil in a shell, a round-to-rectangular duct and a vessel nozzle, sized from standard tables. |
| `example_threads.py` | The `Thread` primitive: six thread standards, a tapped hole and its bolt. |
| `example_mesh_import.py` | The Stanford Bunny STL imported as an SDF and stood on the plate. Needs `Examples/Models/Stanford_Bunny_sample.stl`. |
| `example_references.py` | Gizmos, datum planes, construction lines and reference images. |
| `example_grid_edits.py` | `fillet`, a grid boolean and `shell` on a baked bracket. |
| `example_slicing.py` | A slice plane through a ball with a gyroid core. |
| `example_printability.py` | The overhang overlay and `PrintabilityAnalyser` on a test piece. |
| `example_min_feature.py` | `scene.check_min_feature` on thin walls and narrow gaps. |
| `example_export.py` | Writes STL, STEP and a scene file to `exports/`, then opens the scene file. |

Command line arguments:

| Script | Argument | Effect |
|---|---|---|
| `example_coral_cores.py` | `budding`, `maze`, `labyrinth`, `tri`, `chain`, `disc` | Which cores to show. Any number of names. Default: `budding maze labyrinth`. |
| | `--sections` | Also show cross-section strips. |

## Features

These take no arguments unless noted.

| Script | Shows |
|---|---|
| `example_field_infill.py` | A `PointCloudField` that thickens a gyroid where it is needed. |
| `example_fluid_gyroid.py` | Particle fluid running through a gyroid packed bed. |
| `example_lens_refraction.py` | Three glass lenses in front of a test chart; one lens moves, driven from the script's own render loop. |
| `example_lenses.py` | Eight lens shapes made by CSG. |
| `example_glass_media.py` | Tinted glass, absorbing resin, opal and smoky quartz (`set_medium`). `--render PATH [--quick]` path-traces it to an image. |
| `example_denoise.py` | The lamp-lit room at 16 samples, as traced and denoised side by side (needs the `denoise` extra). `--render PATH [--quick]` writes the comparison; the window opens with the Denoise toggle on. |
| `example_lamps.py` | A gyroid block and a glazed ball lit only by a lamp and a strip light (emissive objects). `--render PATH [--quick]` path-traces it to an image. |
| `example_pointcloud.py` | A spiral galaxy drawn with `PointCloud`. |
| `example_voxelizer.py` | A scene turned into a voxel grid, with statistics and a CSV file. |
| `example_polyhex_meshing.py` | An SDF turned into a hex and polyhedral volume mesh. |
| `example_procedural_tree.py` | A ten-level branching tree made of `LineSegments`. |
| `example_structural_optimisation.py` | A topology-optimised bridge beside a stress-graded gyroid beam ([Structural Optimisation](Structural-Optimisation.md)). It runs the optimisation first, which takes a minute or two; `--report`, `--render PATH` and `--printable` are optional. |
| `example_flow.py` | Coolant through an S-shaped passage, solved and drawn on its walls, as streamlines, on a slice or as a cloud ([Flow Through a Part](Flow-Through-a-Part.md)). Needs the [Streamwise](https://github.com/ondatum-xyz/Streamwise) solver. `--heat`, `--lines`, `--slice`, `--volume` and `--render PATH` are optional. |
| `example_nozzle_flow.py` | Air through a converging-diverging nozzle to Mach 2, with the shock pattern in its jet ([Flow Through a Part](Flow-Through-a-Part.md)). Needs the [Streamwise](https://github.com/ondatum-xyz/Streamwise) solver. `--render PATH` is optional. |
| `example_production_finishes.py` | One part as designed and with the FDM, powder bed, resin and machined finishes. |
| `example_production_limits.py` | One awkward part checked against FDM, powder bed and CNC limits: tinted violations, and the part as a mill leaves it. |
| `example_surface_textures.py` | A knurled knob, a hex-tiled block, raised lettering and an engraved ball ([Surface Textures](Surface-Textures.md)). `--render PATH` and `--stl PATH` are optional. |
| `example_ct_vertebra.py` | A lumbar vertebra from an open CT scan, read with `fluidform.medical` and printed as a model with a 1 mm solid skin and a gyroid core ([Medical Imaging](Medical-Imaging.md)). Downloads the 24.7 MB CC0 scan once; `--phantom` uses a synthetic CT instead. `--report`, `--export DIR`, `--render PATH` and `--dicom DIR --roi ...` (your own scan) are optional. |

## Advanced

Each is a real part, designed against a conventional baseline. With no arguments each opens the viewer. Most also print an engineering report or write an image or an STL without a window. These scenes take longer to start than the basic ones.

| Script | Part |
|---|---|
| `example_heat_exchanger.py` | A gyroid counterflow heat exchanger for a water loop. |
| `example_midsole.py` | A right-foot running-shoe midsole (heel cup, arch, rocker) whose TPU lattice is graded from a pressure map: at the same mass its heel carries 2.5x the load of a uniform lattice before it bottoms out. |
| `example_coral_vent.py` | A 64-point fuel-gas injector whose channel divides like coral. |
| `example_manifold.py` | A hydraulic valve manifold with solver-routed channels. |
| `example_micromixer.py` | A micromixer chip with two interleaved planar trees. |
| `example_generative_bracket.py` | A topology-optimised Ti-6Al-4V engine bracket (GE's 2013 challenge), printed without support, against one milled from billet. Optimises once (about 5 minutes) and caches the result. |
| `example_conformal_cooling.py` | An injection-mould core insert with a conformal cooling channel, against a machined, baffle-cooled one: a 3.7x more even moulding surface and a 1.33x shorter cycle. |

Command line arguments:

| Script | Argument | Effect |
|---|---|---|
| `example_heat_exchanger.py` | `--report` | Print the comparison and exit. |
| | `--render PATH`, `--quick` | Write an image of the half-section. |
| | `--openfoam DIR`, `--run` | Write OpenFOAM cases of a core section (and run them in Docker). See [Flow and Thermal Validation](Flow-and-Thermal-Validation.md). |
| | `--cfd-report DIR` | Print solved cases against the model. |
| `example_midsole.py` | `--cut` | Cut the sole lengthwise along the line of pressure peaks. |
| | `--compare` | Print the comparison with uniform lattices and EVA. |
| | `--render PATH`, `--quick` | Write an image of the cut sole, its cut face tinted by solid fraction. |
| | `--pressure CSV` | Grade from a measured pressure-plate grid. |
| `example_coral_vent.py` | `--sections` | Also show cross-section strips. |
| | `--render PATH`, `--quick`, `--samples N` | Write an image of the head cut lengthwise. |
| `example_manifold.py` | `--part-only` | Show the part without the flow volume beside it. |
| | `--stl PATH` | Write an STL. |
| | `--batch N`, `--stl-dir DIR` | Generate N variants as STLs. |
| | `--render PATH`, `--quick` | Write an image of the manifold in smoky glass. |
| `example_micromixer.py` | `--report` | Print the report. |
| | `--render PATH`, `--quick` | Write an image; `--quick` for a faster draft. |
| | `--stl PATH` | Write an STL. |
| `example_generative_bracket.py` | `--report` | Print the comparison with the machined bracket. |
| | `--render PATH`, `--quick` | Write an image of the bracket beside the glass baseline. |
| | `--stl PATH` | Write an STL of the bracket as printed. |
| | `--reoptimise` | Rerun the optimisation instead of reading the cache. |
| `example_conformal_cooling.py` | `--report` | Print the report. |
| | `--map PATH` | Also write the two moulding surfaces' temperature maps, side by side, as a PNG. |
| | `--render PATH`, `--quick`, `--samples N` | Write an image of the cooling channel, through the insert cut on its axis. |
| | `--stl PATH` | Write an STL. |

Each script's docstring gives the exact usage.

## Renders

Four renders are kept in the repository under `Renders/`.

![The advanced examples, each path traced with one cutaway](https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Renders/advanced_examples.jpg)

The advanced examples above are one contact sheet, `Renders/advanced_examples.jpg`. Every advanced script's `--render PATH` stages its part the same way: 1600 x 1000, the path tracer in full mode, a dark backdrop with no floor or build-volume box, the part's own material colours and one cutaway. `--quick` gives an 800 x 500 preview. `python Renders/generate_advanced_gallery.py` renders them all, one after another (about an hour), and tiles the sheet; `--quick` does the same in minutes, and `--sheet-only` re-tiles renders already made.


| Image | Scene |
|---|---|
| ![Heat exchanger, Classic theme](https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Renders/Light.png) | `Advanced/example_heat_exchanger.py`, Classic theme. |
| ![Heat exchanger, Dark theme](https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Renders/Dark.png) | The same scene, Dark theme. |
| ![Chain coral core](https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Renders/coral/chain_dark.png) | The `chain` core from `Basic/example_coral_cores.py`. |

## Writing your own

Start from the script closest to what you want. The usual shape of a script:

1. Build objects from [Primitives](Primitives.md) and [Infills & Lattices](Infills-and-Lattices.md).
2. Combine them. See [Boolean CSG & Transforms](Boolean-CSG-and-Transforms.md).
3. Give them [Materials](Materials.md).
4. Put them in a `Scene` with a `BuildVolume` and call `scene.start()`. See [Quickstart](Quickstart.md).
