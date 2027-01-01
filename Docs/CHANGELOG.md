# FluidForm — Changelog

Most recent work at the top. Dates are approximate (derived from git log). The plans that older entries cite
(`Docs/plans/`, `Docs/RELEASE_ROADMAP.md` and the roadmap's phases) are in the repository as of `v0.5.0`.

---

## Unreleased

- **Sharp edges in exported meshes (experimental).** `method="dual_contouring"` on `mesh_scene`, the STL, multi-material
  STL and 3MF exports and `export_step` keeps edges and corners that marching cubes cuts off
  (`fluidform.dual_contouring`): on a rotated box the true edges are 0.0002 cells from the mesh on average, against 0.34.
  Meshes are closed and manifold, in blocks too, and `tolerance=` and build records work with it. Marching cubes is
  still the default and its output is unchanged. Suite: `dual_contouring`.
- The manual said marching cubes rounds a sharp edge by up to a fifth of a cell. It is about a third on average and
  three quarters at worst.
- **Structural design loop: remote masses, a first-mode estimate, fill fractions and a choice of solver**
  (`fluidform.physics`, suite `physics_design_loop`).
  `RemoteMass(region, mass, point, acceleration)` is a new load: a mass in kg at a point (a carried component's
  centre of gravity) hung from the part's surface in one or more regions (its fastener holes) by a distributing
  coupling that adds no stiffness (an RBE3). Its force and moment are spread over the surface's nodes with
  least-squares weights, so the nodal forces sum to m a with no moment about the point.
  `natural_frequencies(grid, loads, material, stiffness=, mass=)` (`physics/modal.py`) finds the lowest natural
  frequencies of the supported part with its own lumped mass and the remote masses, by LOBPCG preconditioned with
  the static solver's multigrid; a cantilever with a tip mass is within 0.6 % of the exact frequency at eight
  voxels across. `optimise_topology(..., solver=)` and `TopologyProblem(solver=)` take `"cpu"` (the default,
  unchanged), `"streamwise"` (the GPU solver, when installed: `streamwise_solve`) or a callable, and warm-start
  each iteration with any of them. `voxelise`, `analyse` and `optimise_topology` take `partial=True`: voxels the
  surface crosses carry the share of them the part fills (`VoxelGrid.fraction`) in stiffness, weight and volume.
  `optimise_topology(min_frequency=, frequency_every=)` reports the design's first mode
  (`TopologyResult.frequency`) and warns below the floor; it does not enforce it (optimality criteria carry one
  constraint), but `TopologyProblem.frequency` returns the value and its gradient for an optimiser that does.

## 0.7.0 (1 January 2027)

A minor release. Liquid flow through a part is solved and shown on the live model, lines, slices and clouds can be
drawn over any render, the window has its own name, icon and light mode, and a memory leak with topology-optimised
shapes is fixed. Nothing was removed; the one default that changed is the name of an unnamed `Scene`, below.

- **The window has FluidForm's name and icon** (`fluidform/app_identity.py`, suite `app_identity`). On macOS
  that is the Dock icon and the menu bar; the label over the Dock icon still says Python, as do Activity Monitor
  and `ps`, because the process is Python's own app. On Windows it is the window icon and the taskbar group; on
  Linux the window icon (X11), the window class and the Wayland app id. Windows and Linux are untested on
  hardware. Nothing changes when FluidForm runs inside another application, a failure never stops the window
  from opening, and headless scenes don't load any of it. `Docs/brand/make_icon.py` draws the icon,
  in a dark and a light version; macOS and Windows get the one matching the system's setting. A `Scene`
  with no `name` is now titled "FluidForm" (it was "Implicit Engine"), which STEP exports carry as the part name.
- **The controls panel has a light mode** and follows the system's setting, as do the selection card, the loading
  screen and the Dock icon, including when it changes while the window is open (macOS and Windows; dark elsewhere
  and in headless scenes). The accents are the icon's
  sky blue and orange, not teal and amber. The scene's own `theme` is separate and unchanged.
- **A long logo** in the panel's header, on the loading screen and at the top of the README, drawn by `Docs/brand/make_wordmark.py` in the icon's colours, for light
  and dark pages.
- **Liquid flow through a part** (`fluidform.physics.flow`, experimental, suite `flow`): `flow.analyse(part, 3.0, along="y")`
  solves it with the Streamwise solver, straight from the model, and `flow.show_flow(part, result)` colours the walls the
  fluid touched by pressure or heat. `flow.show_lines` draws streamlines with pulses that keep the flow's pace,
  `flow.show_slice` the speed, pressure or temperature on flat slices, and `flow.show_volume` the whole field as a cloud;
  `flow.show_panel` adds a Flow tab to the controls panel for all three. The solver, [Streamwise](https://github.com/ondatum-xyz/Streamwise), is a package of its own, installed separately; nothing else imports it.
  `Examples/Features/example_flow.py`; manual page Flow Through a Part. `example_nozzle_flow.py` draws supersonic air through a
  nozzle: a result can name what it is coloured by, such as Mach number.
- **`RevolutionSolid` is made in seconds, not hours, at a fine `grid_res`** (224: 3 s), with the same grid.
- **Topology-optimised shapes no longer fill the memory.** Every GPU evaluation of one compiled it again and kept another
  copy of its grid, about 12 MB a call on the generative bracket: gigabytes in seconds. The same for a milled part's leftover material.
- **Overlays** (`scene.overlays`): `LineSet`, `FieldSlice` and `FieldVolume` objects drawn over the render, in the window
  and in saved images. Solid parts hide them and glass doesn't; animating them doesn't restart the path tracer.
- **Auto-orbit has a speed**: hold `O` and turn the wheel, use the Render tab's Orbit Speed slider, or set
  `camera.orbit_speed` (a multiple of the default, 0.1 to 10 from the window). A tap on `O` still toggles it.

## 0.6.0 (16 December 2026)

A minor release. Flow and heat-transfer cases export to OpenFOAM, and the results read back; topology
optimisation takes several load cases at once; images render on a transparent background, lit by a procedural
studio. A `CustomSDF` can be one Python function that runs on NumPy and the GPU, and the built-in shapes are
written the same way. Sampling without a GPU, mesh export, simplification, the printability checks and
`analyse_lattice` are faster, and `SampledDomain` lets several exports share one sampling. Names are settled for
1.0; the old ones still work and warn.

**Upgrading from 0.5.0.** What can change a script's behaviour; each has an entry below.

- Renamed, with a `DeprecationWarning` until 1.0: the `voxelize` / `optimize` spellings, and `filename=` /
  `file_path=` (now `path=`).
- Removed: `fluidform.init()`, `Scene.set_render_tier()` and `Scene.sync_uniforms()`, which did nothing, and the
  Slang backend with its `slang` extra.
- `Scene(rt_enabled=...)` and `Scene(cell_lists=...)` still do nothing, and now warn.
- A composition is `bakeable` only if every operand is, whichever one the CSG method was called on.
- Simplified exports keep up to 4% more triangles (the tolerance is unchanged). `min_fraction=0.002` gives the old
  meshes.
- Renders of scenes with `sdf_cache=True` or grid edits change slightly, and objects that can't be baked are no
  longer drawn from the grid.
- `PrintabilityAnalyser(resolution=)` now has an effect; it was ignored.

- **Removed: the Slang backend.** `fluidform.ir.slang_emit`, `fluidform.ir.slang_run` and the `slang` extra
  (`slangpy`) are gone. Nothing in the library used them: shapes evaluate on NumPy and WGSL, as before.
- **`evaluate(points, backend="auto")`.** On the GPU when there is an adapter (and the shape compiles
  there), else on NumPy. The FEA voxeliser, the production check and the advanced examples used their own
  copies of that choice and now use this; the FEA voxeliser's NumPy fallback runs on the thread pool, with
  the same distances bitwise.
- **Example: a generative engine bracket** (`Examples/Advanced/example_generative_bracket.py`, suite
  `example_generative_bracket`). This is the Ti-6Al-4V bracket from GE's 2013 jet-engine bracket challenge:
  four 0.375 in bolts, a clevis for a 0.75 in pin, and the challenge's four load cases. It is
  topology-optimised on a half model, for all four cases together, and printed without support. It is
  compared on the same voxel FEA (1 mm) with a bracket milled from billet, with the same interfaces, that is
  sized until its peak stress sits just under the allowable. The printed bracket is 2.1x lighter (368 g vs
  776 g) and 1.42-2.27x stiffer in every case (1.21-2.02x on 1.5 mm voxels), and both brackets are under
  min(F_ty, F_tu / 1.5). The interfaces and load directions are representative and documented as such. The
  optimisation (about 5 minutes) is cached as an `.npz` in `~/.cache/fluidform`.
- **Flow and thermal validation (#308).** `fluidform.openfoam` writes OpenFOAM v2312 cases from SDFs:
  `export_flow_case` (laminar `simpleFoam`, the solid snapped out of a `blockMesh` box, temperature as a passive
  scalar from isothermal walls) and `export_cht_case` (counterflow `chtMultiRegionSimpleFoam`: two fluids and
  the wall between them, regions zoned by `snappyHexMesh` and split with coupled interfaces), each with
  `Allrun`, function objects for pressure, bulk temperature, wall temperature and heat flux, and
  `fluidform_case.json`. `run_case` runs one in the `opencfd/openfoam-default` Docker image;
  `read_flow_results` / `read_cht_results` read pressure drop, NTU, h, UA = q / LMTD back. The heat exchanger
  example gains `--openfoam DIR [--run]` and `--cfd-report DIR`; on a section of its core (0.125 mm wall cells), CFD
  gives a UA 29% above the porous-medium model's and a pressure drop 36-46% above it, with a mesh study across three meshes (manual page Flow and Thermal Validation; reference results in
  `Examples/Advanced/cfd_reference`). Suite `issue308_openfoam`.
- **Faster GPU point evaluation and grid sampling.** Points upload packed, work buffers are kept between calls
  and results are copied back once, bit for bit the same. On an Apple M-series machine: 4 million points in 21-30
  ms (79-88 ms before) and a 256³ grid 1.3-2.5x faster; small calls are unchanged. The buffers hold at most about
  290 MiB a device; `wgsl_run.release_buffers()` frees them. Points that aren't `(N, 3)` now raise a `ValueError`.
- **Faster topology optimisation.** The FEA multigrid factorises its coarsest level with an ordering for symmetric
  matrices and coarsens 3D parts further: 1.3-4.3x faster on the four cases measured. Where the hierarchy is deeper
  the densities differ slightly (by at most 3.1e-3 there, with no voxel crossing 0.5).
- **Eleven studio materials** in `MaterialsLibrary`: `anodised_aluminium`, `anodised_graphite`,
  `blasted_titanium`, `pa12_white`, `brass`, `satin_copper`, `tinted_resin`, `studio_glass`, `smoked_glass`,
  `hot_fluid` and `cold_fluid`.
- **Topology optimisation over several load cases.** `optimise_topology` and `TopologyProblem` take a list
  of `LoadCase`s and optional `weights`. The objective is the weighted sum of the compliances, and the
  history records each case's compliance. The new `case_weights` gives 1 / each case's compliance on the
  filled space. `TopologyResult` carries `cases` and `weights`, and `case` is the first case.
  `TopologyResult.distance` and `to_object` gain two clean-ups for a part to be made. `one_piece` keeps the
  largest piece. `printable` hangs a 45 deg cone under every overhang that the interpolated surface still
  has, adding material only.
- **Names settled for 1.0: British spelling, and `path` for a file.** The old names keep working until 1.0
  and raise a `DeprecationWarning` that names the replacement.

  | Old | New |
  |---|---|
  | `SceneVoxelizer` | `SceneVoxeliser` |
  | `SceneVoxelizer.voxelize()` | `SceneVoxeliser.voxelise()` |
  | `MeshObject.voxelize_mesh()` | `voxelise_mesh()` |
  | `PrintabilityAnalyser.optimize_orientation()` | `optimise_orientation()` |
  | `MarchingCubes.export_sdf_to_stl(filename=)`, `export_3mf(filename=)` | `path=` |
  | `MarchingCubes.export_multi_material_stl(base_filename=)` | `path=` |
  | `MeshObject.export_mesh(file_path=)` | `path=` |
  | `Scene.freeze_fluid(filename=)` | `path=` |

  A file passed by position is unaffected. A subclass that overrides `voxelize_mesh` should override
  `voxelise_mesh` instead: the constructor calls the new name. The module `fluidform.voxelizer` keeps its
  name. The names for sampling density (`resolution`, `cell`, `voxel`) and their defaults are unchanged.
- **Already-deprecated aliases go in 1.0.** `fluidform.api` now warns on import (it was silent), and the
  warning for the CamelCase module names from 0.2.0 (`fluidform.SceneRenderer` and the rest) says so. The
  `[wgpu]` extra, a no-op since wgpu became a core dependency, goes at the same time; two error messages
  that told users to install it now say `pip install wgpu`.
- **The midsole looks like one, and its comparison is fairer.** `Examples/Advanced/example_midsole.py` is reshaped
  as a right-foot midsole about US men's 9 (272 x 107 mm): a heel cup with a 10 mm rim, a medial arch wall, a
  rocker (14 mm toe spring, bevelled heel) and an outline that curves in at the arch. The old sole was mirrored (a
  left foot in the renderer's right-handed frame); medial is now +x, for the built-in map and for `--pressure`
  grids. `compare()` no longer lets a column compress past densification (the old "3.6x the peak strain" came
  from strains above 1): a bottomed-out column stops there, and the headline is the load each heel carries before
  it bottoms out, 2.5x the uniform lattice's at the same mass (1.9x the runner's peak against 0.75x). It also
  reports the heel's sink and the energy stored at heel strike (1.8x EVA's at the same peak compression). `--cut`
  and `--render` cut the sole along the line of pressure peaks (a live parameter, the same shader) and the render
  tints the cut face by solid fraction through `get_material`; the TPU is dark blue, roughness 0.6. The `midsole`
  suite (S1-S15) checks the footprint, heel cup, rocker, cut, comparison, the docstring's numbers and the render.
- **`SampledDomain`: several exports from one sampling.** STL, 3MF and tessellated STEP of one scene each
  sampled the same grid. `SampledDomain(scene, resolution=..., voxel=..., printed_only=...)` holds the
  export grid (`origin`, `step`, `shape`; samples at the vertices of cubic cells) and keeps each set of
  samples a reader asks for; pass it as `domain=` to `MarchingCubes.mesh_scene`, `export_sdf_to_stl`,
  `export_multi_material_stl`, `export_3mf` or `Scene.export_step` and the second and third export sample
  nothing. The files are byte for byte the ones written without a domain. `domain.sdf` is the field as a
  read-only array and `domain.value(points)` interpolates it. A domain is a snapshot: reading it after the
  scene changed (an object moved or switched off, a grid edit) raises `ValueError`. Material groups and the
  blocks of a large grid are kept the same way. Measured on a gyroid cube at 256³, STL + 3MF + mesh: 7.6 s
  to 5.5 s on NumPy; no measurable change with a GPU, where sampling is already a few hundredths of a
  second. `Tests/test_sampled_domain.py`. The analyses
  (`SceneVoxeliser`, the feature-size check, `analyse_lattice`, `physics.voxelise`) do not take a domain
  yet: they sample at cell centres over other boxes.
- **Conformal-cooling example: a solid core, a picture of the channel, a temperature map.** The graded
  gyroid inside the core and its two powder drains are gone. `compare()` now solves the insert with its
  interior left hollow, the limit any lattice approaches: it saves at most 71 cm^3 (11 % of the melt,
  5.9 of 53 h) and moves the hottest surface by under 0.1 K, so it isn't worth the powder risk. The
  printed insert is now 5.10 kg (4.92 with the lattice); the spread (9.6 K against 35.7 K, 3.7x), the
  cycle (15.4 s against 20.5 s, 1.33x) and the pressure drop (1.79 bar) are unchanged. `--render`
  shows the whole channel through smoky, nearly clear steel cut on the core's axis, with teal water and
  no tray. `--report --map PATH` writes both moulding surfaces' temperatures, laid flat and side by side
  on one scale. The tests check the docstring's table against `compare()`.
- **CPU grid sampling no longer builds every point at once.** `scene_sampling.sample_grid` on NumPy made the
  whole point array (48 bytes a sample, 6 GB at 512³) before evaluating it in chunks. Each chunk now makes
  its own points. The values are the same to the last bit; peak memory for a 240³ sample fell from 1,055
  to 198 MiB.
- **CI: pull requests no longer wait on the Windows software rasteriser.** The Direct3D 12 (WARP) job took
  1 h 45 min to 2 h 20 min a run and timed a suite out at random; on a pull request it now stops after the
  adapter and grid checks, and runs in full on pushes to `main`, weekly and on demand. The `advanced_renders`
  suite, which checks how the six advanced examples stage their renders, built every example twice and
  printed the manifold's fatigue report each time; it builds each once and skips the report (about half the
  time; what is left is the manifold's routing).
- **Threaded NumPy sampling without a GPU.** Large CPU evaluations (`sample_grid` and `sample_points` on
  NumPy, so the grid bake, meshing, printability and the voxeliser without an adapter; the detail bake;
  `GeometryObject.evaluate`; the production check's fallback) run in 256k-point chunks on a pool of
  `min(4, cpu_count)` threads (`fluidform.cpu_parallel`; `FLUIDFORM_CPU_THREADS` or
  `cpu_parallel.set_workers` changes it, 1 turns it off). NumPy's ufuncs release the GIL: 1.4-1.6x faster
  on 2M points and on 256^3 grids of complex scenes, with lower peak memory, and bitwise the same result.
  Inputs under 512k points run as before. A scene holding a `CustomSDF` stays on one thread unless the class
  sets `THREAD_SAFE = True` (its `sdf_numpy` is user code that may keep state).
- **Tests say when they did not run.** A suite that can do nothing without a wgpu adapter now exits 77 and
  `Tests/run_tests.py` reports it as SKIP; a suite that leaves some checks out prints a `[SKIP]` line for each
  and is reported as PASS with the count. Before, both counted as plain passes: with no adapter twelve suites
  passed having checked nothing. `--no-skips` fails a run on either (`--allow-skip NAME` exempts a suite), and
  the CI jobs that have an adapter use it. A new `no-gpu` job in `ci.yml` runs the per-PR suites with no
  adapter, which no job did before; `FLUIDFORM_NO_GPU=1` hides the adapter on a machine that has one. Thirteen
  suites are tagged `needs_gpu` (the tag was documented and passed to CI, but no suite carried it); the unused
  `macos` and `timing` tags are gone.
- **Fixed without a GPU adapter:** `Scene.precompile()` raised instead of doing nothing, which stopped the
  whole STL/3MF export suite at its first call. Six suites that failed there now pass: `export`,
  `issue99_grid_edit_export`, `issue89_references_render` and `controls_panel` (their render checks are
  skipped and counted), `light_env` (its guard tested that wgpu imports, not that it finds an adapter) and
  `coral_vent` (S7's NumPy branch asked for more surface samples than its 200,000 points can give).
- **The heat exchanger is the same part on both backends.** Its closed-cell and island scans used 0.3 mm
  spacing on NumPy and 0.2 / 0.25 mm on the GPU, so the plugs and erasers differed and the NumPy part kept two
  islands that the suite's S9 check rejects. Both backends now scan at the finer spacing (the suite takes
  about 3.5 min without an adapter).
- **Faster mesh export.** 3MF: the model text is formatted with one `%` over a repeated row
  template (the same text), and models over a million vertices and triangles are deflated on a
  thread pool in blocks joined into one deflate stream, with the zip entry written by FluidForm
  (`zipfile` can't take pre-compressed data). The file holds the same text, is the same size to
  within a few hundred bytes, and small models give the same bytes as before. STL from
  `MarchingCubes` is written in chunks on a few threads, byte for byte what trimesh wrote, without
  trimesh's cache hashing the whole mesh first.
- **Fixed: `PrintabilityAnalyser(resolution=)` was ignored.** Every value gave the same 64-cell grid. It now
  sets the grid (64 is still the default, so default results are unchanged; a value under 4 or not an integer
  raises). The analyser also samples the scene as rendered, so a part that was offset or shelled on the grid
  is analysed as edited, not as it was before.
- **Fixed: `bakeable` depended on which operand a CSG method was called on.**
  `Box.intersection(Gyroid(period=2))` counted as bakeable while the reverse did not, so with the SDF cache on
  the box-first form was drawn from a grid that can't resolve it. `bakeable` is now a property: a composition
  is bakeable only if every operand is.
- **Fixed: non-bakeable objects were baked into the SDF grid anyway**, and the renderer took the minimum of
  the grid and *every* object. The grid kept an aliased copy of a fine lattice or a mesh in the picture, and
  after a grid edit the unedited objects filled the edit back in: a shelled part rendered and exported solid
  whenever the scene also held a reference, a mesh or a fine lattice. The grid now holds the bakeable objects
  only and the others are evaluated beside it (`Scene.grid_objects()`, `Scene.analytic_objects()`), as the wiki
  already described. The first grid edit on a scene with non-bakeable geometry logs which objects it leaves
  alone. `Scene.has_analytic_layer` is now a read-only property.
- **The renderer's grid lookup is plain trilinear** (it was smoothstep-weighted, up to 0.17 of a voxel from
  the trilinear surface of the same samples). `GridSDF`, the exporter's marching cubes and the simplifier
  already read a grid that way, so a cached or edited scene is now drawn where it is exported. The detail
  bake's test for "the grid misses the field here" uses the same lookup; at factor 2 it used to find no error
  on smooth surfaces because smoothstep and trilinear agree at the midpoints it sampled. A point on a top
  face of the grid reads the last cell instead of giving a small weight to a sample past the grid. Renders of
  scenes with `sdf_cache=True` or grid edits change slightly.
- **Grid re-distancing (`fillet`, `smoothen`) no longer falls back silently.** The GPU path was skipped
  without a word for a grid over 128 MiB a buffer, or on any error, and the NumPy path then needed 114 bytes
  a voxel (over 14 GiB at 512³). The size limit is now the device's, a fallback logs a warning with the
  reason, and the NumPy path works the seeds' offsets out at the seeds only: 28 bytes a voxel, the same
  result bit for bit.
- **A detail layer that can't fit is given up before it is baked.** With more candidate cells than
  `grid_detail_max_bytes` holds, 4,096 of them are sampled first and the bake stops there if they say the
  layer would pass the limit by a quarter (it used to bake up to the limit and then drop the lot).
  `GridStore.sample_wgsl` takes any number of points (it failed above 4,194,240, one dispatch).
- **FEA says when the part is in pieces.** A lattice with walls thinner than a voxel breaks into specks at
  the analysis resolution; the solve then had no solution and ran to its iteration limit ("is the part held by
  its supports?"). Solid voxels that no face-to-face path joins to a support are now left out with a warning
  that counts them and says whether load was on them (`FEAResult.unsupported`, also in `summary()`), and a
  solve that still runs out of iterations on walls under four voxels thick says so.
- **Advanced examples: the STL is the same on NumPy and the GPU.** `export_stl` in the micromixer,
  manifold and conformal-cooling examples sampled exactly on the part's flat faces, where the field is 0 on
  NumPy and ±1e-8 in the GPU's float32, and marching cubes cut the two differently (8,332 triangles apart on
  the micromixer at 0.1 mm). Such a sample now counts as outside on both, and the sample planes sit half a
  step off round coordinates.
- **Mesh simplification stops after a round that removes under 1%** (`mesh_simplify.simplify`,
  `min_fraction`, was 0.2%). Each round sweeps the whole mesh, so a lattice that barely simplifies at a
  fine tolerance spent most of its time on rounds that removed almost nothing: a 128³ gyroid lattice at
  `tolerance=0.05` now runs 4 rounds instead of 11, for 2% more triangles. Other parts measured keep up to
  4% more triangles. The tolerance guarantee is unchanged (stopping sooner only collapses fewer edges).
  `min_fraction=0.002`, or `with mesh_simplify.stopping(0.002):` round an export, gives the old meshes;
  build records keep the value (`simplify_min_fraction`), and records from before rebuild with 0.002.
- **`analyse_lattice` is faster and uses less memory.** The strut and pore sizes come from one distance
  transform per band of radius; each now runs block by block with a halo of the band's reach, on four
  threads, so memory follows the block and not the grid. A gyroid at `resolution=256`: 168 s to 69 s and a
  peak of 7.8 GiB to 3.0 GiB (128: 9.3 s to 4.0 s; its peak rises from 1.2 to 1.5 GiB). Every voxel's
  thickness is what it was.
- **Faster printability checks.** `FeatureSizeChecker` measures each flagged region inside its own
  bounding box (`ndimage.find_objects`) instead of scanning the whole grid once per region, and
  `PrintabilityAnalyser.optimise_orientation` samples the SDF and works out its normals once instead of
  once per candidate direction. On a 256-cell gyroid and Schwarz P lattice the feature-size check goes
  from 60 s to 11 s, and a 50-direction orientation search from 5.4 s to 0.38 s on the CPU (2.6 s to
  1.1 s with a GPU). Results are bitwise identical.
- **Docs: `ARCHITECTURE.md` and `ROADMAP.md` describe the code as it is.** The last third of
  `ARCHITECTURE.md` described the pre-0.4 Taichi renderer and said the grid was the unconditional render path;
  it is replaced by a short section on the baked SDF grid as it works now (off by default, what turns it on,
  what a rebake discards, which objects are not baked). The physics section described `fluidform/physics/` as
  planned; it lists the modules. An orphaned table is gone. `ROADMAP.md`'s two sparse-grid phases, which gave
  a Taichi limitation as the reason not to build one, are replaced by one note with the measured reason.
- **Optional `edt` extra.** `pip install "fluidform[edt]"` adds the `edt` package (LGPL-3.0-or-later,
  optional only) for the Euclidean distance transforms of `FeatureSizeChecker` and `analyse_lattice`
  (`fluidform/_edt.py`); without it scipy's run as before. With it the lattice feature-size check takes
  2.2 s. `analyse_lattice` gains about 10%: most of its time is the nearest-centre transform, which needs
  scipy's indices. On unit voxels (`analyse_lattice`) the distances are bitwise scipy's; on anisotropic
  voxels they are float32, within about 1e-7 relative.
- **Mesh simplification is about a third faster, with the same meshes.** A round picks its collapses with one
  minimum over each vertex's neighbours where it listed every candidate edge's ring, sorts once for the
  tie-break, and reads the grid by flat index. A million-triangle gyroid at half a cell of tolerance: 13.0 s to
  8.5 s; the output is bit for bit what it was. Each round can remove only about 15% of the mesh (collapses
  made together must not touch), which NumPy cannot improve on: more speed needs a compiled kernel.
- **The mesher warns when the grid is too coarse for the part's walls.** A wall or gap under about 1.5
  samples across is partly lost by marching cubes. `mesh_scene` and the exporters now log a warning when
  more than a tenth of the surface is on such walls, with a finer `voxel` to use.
- **Docs: what an export `tolerance` does and does not bound.** It bounds distance to the sampled grid's
  surface, not to the formula and not surface area. The manual gives measured area and volume changes
  against a finer mesh (most of the "area growth" under simplification was the unsimplified coarse mesh
  measuring thin walls low) and advises a quarter-cell tolerance where area matters.
- **Fewer, stronger advanced examples.** `Examples/Advanced/` keeps the six that are worth studying
  (heat exchanger, coral vent, manifold, micromixer, conformal cooling and midsole), and gains the engine
  bracket above. Removed with their tests: `am_showcase` (the printed link
  was 1.6x lighter, under the 2x rule), `cold_plate` (a flat version of the heat exchanger's lattice),
  `mechanical_assembly`, `porous_implant` and `scan_to_casting`. `example_ct_vertebra.py` moves to
  `Examples/Features/` as the medical library's demo.
- **A `CustomSDF` from one Python function.** Define `sdf_formula(self, p, k)` with the functions of the new
  `fluidform.formula` module (`length`, `max`, `select`, `vec2` ...) and the one function is both forms of
  the shape: it runs on NumPy arrays for the CPU and is traced into the WGSL the GPU runs, so the two can't
  disagree. `p` is a vector (`p.x`, `p.xz`), `k` the `sdf_params()` tuple, and each `sdf_inputs()` shape an
  extra argument (a function from a point to a distance). A choice on the point is `select(f, t, cond)`; a
  Python `if` there, a NumPy function or `p[:, 0]` raises a `TraceError` that names the class and says what
  to write. Values that are neither the point nor a parameter (an attribute, a loop count) are baked in, so
  a Python loop over one unrolls and changing one recompiles. `WGSL` plus `sdf_numpy` still work and are
  the way to write a loop whose count depends on the point. The manual's Custom SDFs page leads with the
  new form. `Tests/test_custom_sdf.py` C10 and C11.
- **Every closed-form SDF node has one definition.** The lattices (the TPMS family, `CurvilinearGyroid`,
  `GridLattice`), the domain operators (`Twist`, `Shear`, `Bend`, `Tile`, the patterns, `Shell`), the gizmo,
  the fractal manifold's tree and the value noise are now formulas in `fluidform/ir/formulas.py`: run on
  NumPy they are the reference evaluator, traced they are the WGSL. About 700 lines of hand-written NumPy
  and WGSL twins are gone. NumPy results are the same to the last bit, except `Shear` (it was a BLAS
  `matmul`; now within 1.3e-13 relative), and rendered images are unchanged. NumPy evaluation is 2% faster
  for lattices, 16% for the operators and about twice as fast for `FractalTree` and `Roughen`; a `Tile` on
  one infinite axis is 17% slower (2 ms per two million points). Only the nodes that read buffers or loop
  a run-time number of times keep hand-written rules.
- **Domain libraries inside the package.** The top-level `fluidform` package is the geometry core;
  `fluidform.medical` and `fluidform.physics` are domain libraries beside it, listed in
  `fluidform/_libraries.py`. Core never imports a library: `import fluidform`, building, sampling and
  exporting load neither, and the new suite `library_boundary` enforces it (in a fresh interpreter, and by
  reading every core module's imports). `fluidform/medical.py` becomes the package `fluidform/medical/`
  (`readers`, `volume`, `scan`), with the same public names. A new extension hook, `fluidform.extensions`,
  is how a library plugs into core: panel sections and scene-file object types, found lazily from
  `_libraries.py` and from the `fluidform.extensions` entry-point group for third-party code. The Build tab's
  Structure section moves to `fluidform/physics/panel.py` and is drawn through the hook, unchanged. Every
  0.5.0 import keeps working (`from fluidform import ScanObject`, `from fluidform.medical import ...`,
  `import fluidform.Physics`). The manual and the API reference group the two under "Libraries"; the
  hook and the rule are documented in Architecture.
- **Removed: three no-ops kept for old scripts.** `fluidform.init()` (and `fluidform._runtime.ensure_init`),
  `Scene.set_render_tier()` and `Scene.sync_uniforms()` did nothing since 0.4.0, and the first two warned that
  they would go. Delete the calls.
- **Deprecated: `Scene(rt_enabled=...)` and `Scene(cell_lists=...)`.** They have done nothing since 0.4.0 and
  now raise a `DeprecationWarning` when passed; they will be removed. The examples no longer pass them.
- The `taichi_step5` suite is named `scene_queries` (`Tests/test_scene_queries.py`): it tests scene queries
  and the grid bake, and nothing of Taichi.

### Transparent backgrounds and a procedural studio

- `Scene.render_image(alpha=True)` returns RGBA with the background transparent: alpha is
  each pixel's coverage, the colour straight (not premultiplied). `save_image` writes it to
  PNG and WebP (`quality=` for WebP and JPEG) and refuses JPEG.
- `Scene.shadow_catcher`: an invisible floor (`shadow_catcher_height`, default the bottom of
  the scene's box) that shows only the shadow the scene casts, as alpha, scaled by
  `shadow_catcher_strength`. Parts sit on the page instead of floating.
- `Scene.set_studio_environment()` and `fluidform.studio`: softboxes over a gradient,
  computed in NumPy and installed as the HDRI, in four presets (`product`, `dramatic`,
  `soft`, and `sweep` for glass and clear resin) or from your own `Softbox` list. Studio lighting with no HDRI file.
- The renderer's configuration grew from 160 to 168 floats (`wgsl_scene.CFG_LEN`); in an
  alpha render the denoiser guide's normal sum carries the coverage in its fourth component.
  The transparent-background code is compiled only into alpha pipelines.

## 0.5.0 (9 December 2026)

A minor release, and the first to be published on PyPI (`pip install fluidform`). Lattices become production
data: large and fine meshes export in blocks, as 3MF and as exact STEP; build records make an export
traceable and repeatable; `analyse_lattice` measures what was built. Structural optimisation is back as FEA,
stress-graded lattices and topology optimisation. Parts can show a production method's surface finish and be
checked against its limits; height-map textures are displaced into the shape; CT and MRI scans load as
SDFs. The path tracer gains coloured and cloudy glass, emissive objects as lights, and denoising with Intel
Open Image Denoise. Vulkan and Direct3D 12 are tested in CI, the minimum dependency versions move up
(Python 3.11, Pillow 13), and the manual builds as a documentation site with an API reference.

- **Lattice export (#309).** Large and fine meshes: a grid over 256 cells per axis is meshed in blocks of 128
  (memory follows the block, empty blocks skipped, seams welded watertight into a mesh equivalent to the one-piece one), `voxel=` sets
  the cell size in mm, and `tolerance=` simplifies by quadric edge collapse checked against the sampled SDF
  (`fluidform.mesh_simplify`, NumPy; watertight, genus kept). `MarchingCubes.export_3mf`: one coloured, named
  object per material, millimetres, Z-up, deterministic bytes. `export_step` writes `Cone` (frustum), `Torus`,
  `Pipe` and `Capsule` exactly, and `analytic="mixed"` writes the exact envelope with the lattice as a tessellated
  body in one file. Fixed: the analytic sphere's south half faced inward and the cylinder's side face used its
  bottom edge the wrong way round, so CAD read a sphere of no volume and an open cylinder. Suite
  `issue309_lattice_export`.
- **Build records (#310).** `record=True` on `MarchingCubes.export_sdf_to_stl`, `export_multi_material_stl`
  and `Scene.export_step` writes `<file>.build.json`: FluidForm's version and git commit, library versions,
  the export settings, the scene, and each file's hash and mesh statistics. `fluidform.build_record.verify`
  checks files against a record and `rebuild` makes them again from it (byte for byte for every export kind;
  `python -m fluidform.build_record`). A record names what it can't rebuild (a `CustomSDF`, a mesh, grid edits).
  Records name their files relative to themselves (no absolute paths), so `verify` works wherever the record is
  written. `scene_io` gains `scene_to_dict` / `scene_from_dict`, and scene files now keep each object's `printed`
  flag (absent in older files: printed), so a `printed_only` export rebuilds too. Suite `issue310_build_record`.
- **Lattice metrology (#311).** `analyse_lattice(target, region, resolution)` returns a `LatticeReport`:
  solid fraction and porosity, surface area per total and per solid volume, pore-size and strut-thickness
  distributions (local thickness, `SizeStats`), interconnectivity and closed pores. The surface is meshed
  one voxel past the region and clipped at its faces, so no boundary shell of area is lost (the slab's area
  is exact, the gyroid minimal surface within 0.2% of Schoen's constant). Checked against a slab,
  a sealed sphere, Schoen's gyroid area constant, the manual's gyroid fractions and a grid lattice
  (suite `issue311_lattice_metrics`); documented under "Measuring a lattice" in Infills and Lattices.
- **Porous implant design studies (#314).** `Examples/Advanced/example_porous_implant.py`: a graded
  skeletal-gyroid bone scaffold (50% to 66% porosity, rim to core) and a lattice interbody cage in
  Ti-6Al-4V, each zone solved for its porosity and measured with `analyse_lattice` against typical
  published targets (`--report`; suite `porous_implant`). Design studies, not medical devices.
- **Lattice cold plate (#313).** `Examples/Advanced/example_cold_plate.py`: a printed copper cold plate whose
  gyroid is graded towards the die (58% to 66% porosity), measured with `analyse_lattice`, with a reduced-order
  thermal and hydraulic report against a skived-fin plate (`--report`: each wall a full-height fin fed from the
  base, the lid unheated; at the same 1 L/min the lattice has about 9% lower thermal resistance at about 2.2 times
  the pressure drop, but at the same pressure drop the skived plate is lower), printability checks, and `--stl`
  with a build record. Suite `cold_plate`; in the advanced gallery.
- **Structural optimisation: analysis, stress-graded lattices and topology optimisation (#114).**
  `fluidform.physics` now analyses parts under load and puts material where the loads need it, on the CPU
  (NumPy and SciPy). `analyse(parts, case)` is a voxel finite-element solve (8-node bricks, matrix-free, conjugate
  gradients with a geometric multigrid preconditioner) giving displacement, von Mises stress, safety factor (each
  voxel against its own part's yield strength) and compliance; it is checked against beam theory, Kirsch and Lamé. `grade_lattice(part, lattice, case, safety=2)`
  sizes a TPMS infill from place to place with Gibson-Ashby laws fitted by periodic homogenisation of one unit cell,
  so its walls stay `safety` below yield, with an optional solid skin and `keep` regions that are solid in both the
  analysis and the exported part. `optimise_topology(space, case,
  volume_fraction=0.3)` is SIMP with a density filter, Heaviside projection and optimality criteria, and with
  `build_direction=` Langelaar's overhang filter keeps the design printable without supports. Both take `Gravity`,
  each voxel's self-weight following its graded or design density. Both results are
  ordinary objects (`to_object()`) that render, combine and export. `show_stress(part, result)` colours a part by
  its stress, and the Build tab's new Structure section analyses parts that have a `load_case` (solving in the
  background with a progress readout, and clearing a part's results when it is edited), shows peak stress, safety
  factor and deflection, and toggles that overlay. New manual page: Structural Optimisation; new
  example `Examples/Features/example_structural_optimisation.py`; suites `issue114_s2_fea`, `issue114_s4_lattice`,
  `issue114_s5_topology` and `issue114_s6_overlay`.
- **Production finishes (#221).** `obj.set_finish(...)` renders a part as it would come out of a machine:
  `FDMFinish` (layers extruded from the mid-layer section so slopes step, a groove at each layer line, perimeter
  loops and an alternating raster on exposed skins), `PowderBedFinish` (fine layers, grain, heavier on downskins),
  `ResinFinish` (very fine layers) and `MachinedFinish` (ball-end scallops on faces turned toward the tool). Render
  only: the renderer wraps the object's tree in a new `ir.nodes.Finish` node (NumPy and WGSL), while `to_ir()`,
  `evaluate`, the bakes and every export keep the designed surface. Scene files save the finish. The node's
  bounds and Lipschitz bound are in `ir.analysis`; the field is continuous (no jumps at layer planes, band edges
  or skin edges, normals over a wide floored tetrahedron), so dividing by the bound gives the tracer a true lower
  bound, checked by brute force on parts with edges and by grazing-ray traces to 5 um. New page
  `wiki/Production-Finishes.md`, new example `Examples/Features/example_production_finishes.py`, new suite `wgsl_finishes`.

- **Production limits (#221).** Each finish carries its method's limits: `max_overhang`, `min_wall`, `min_gap`,
  `check_trapped` (powder and resin), and for `MachinedFinish` the tool radius and `max_depth`.
  `obj.check_production()` samples the part on a grid in the finish's frame and returns a
  `production.ProductionReport`: overhangs, thin walls, narrow gaps, closed voids that trap powder or resin, and
  for a mill the undercuts, corners and slots sharper or narrower than the ball and anything past its reach.
  After a check the renderer tints the violations and draws a milled part as the tool leaves it (a leftover
  `GridSDF` unioned with the design). The design never changes; `obj.as_made()` returns the part as made, as a
  new object, to export on purpose. `obj.optimise_for_production()` returns a version the method can make: the
  build direction (or tool axis) needing the least added material, then repairs on the check's grid (overhangs
  filled self-supporting, closed voids roofed, thin walls thickened, narrow gaps widened or closed, drain holes
  for trapped powder or resin, a mill's corners and undercuts), re-checked and repaired up to three times; the
  repairs are grid patches on the analytic design, and the original object is unchanged. New module
  `fluidform/production.py`, new example `Examples/Features/example_production_limits.py`, new suite
  `production_limits`.
- **Surface textures: height maps displaced into the shape.** `obj.displace(pattern, depth, size, mapping)` moves a
  part's surface along its normal by `depth` times a height map, so grips, knurls, tiles and lettering are real
  geometry that exports to STL. `fluidform.textures` makes the maps: `knurl`, `ribs`, `hexagons`, `dimples`,
  `voronoi` (all tile seamlessly), `text` (IBM Plex Sans) and `image` (a picture file or array). Mappings: `planar`
  (faces toward an axis), `triplanar` (every face, blended at edges) and `cylindrical` (whole tiles of a pattern
  round an axis; text and pictures keep their width). A new IR node, `Displace`, runs on NumPy and WGSL; near the
  surface it divides by a bound on the texture's slope, and the result is checked to be a 1-Lipschitz lower bound on
  the true distance. Scene files store patterns, text (the default font by name, not path) and image files, with
  their `blurred()` / `inverted()` steps replayed in order, so they reload to the bit. New manual page: Surface
  Textures; example `Examples/Features/example_surface_textures.py`; suite `displacement_maps`.
- **Ready for PyPI: `pip install fluidform`.** `.github/workflows/release.yml` publishes with trusted publishing
  (no API token) when a `vX.Y.Z` tag is pushed. It builds once, smoke-tests the wheel on Linux, macOS and Windows
  (Python 3.11 and 3.14, no GPU), uploads to TestPyPI and installs from there, then uploads to PyPI behind an
  approval and creates the GitHub Release from the changelog section. Run by hand, it is a dry run that stops after
  TestPyPI and uploads `X.Y.Z.devN` there, so the tag's later upload of `X.Y.Z` isn't refused; the TestPyPI install
  checks the wheel's SHA-256 against the one built, PyPI and the Release run only on a tag push, and every action is
  pinned to a commit SHA. `Tests/ci_release.py` checks the tag against the version and the changelog. The README's links and
  images are absolute, so they work on PyPI's project page. `setup.cfg` gains project URLs and keywords, and declares the licence as a PEP 639 expression
  (`license_expression = Apache-2.0`, built with setuptools 77 or newer) in place of the deprecated classifier. The README
  and the manual's Installation page now say `pip install fluidform`, from 0.5.0, and how to install a tag until then. New suite `release`. Publishing needs the
  owner's one-off PyPI setup (`Docs/RELEASE_ROADMAP.md`, Phase 5).
- **Python 3.11 or newer; Python 3.10 is no longer supported.** 3.10 reached end of life in October 2026, and
  Pillow 13, which carries the fixes for Pillow's 2026 security advisories, needs 3.11. `python_requires` is
  `>=3.11`; CI tests 3.11 (at the minimum dependency versions) and 3.14, and the Metal runner and
  `Tests/ci_local.sh` use the 3.14 framework build (its `--min` job finds a Python 3.11, the `python_requires`
  floor, as CI's does). Two minimum versions rise to the first releases with Python 3.11
  wheels: `lxml>=4.9.3`, `rtree>=1.0.1`. The Pillow floor rises from 10.0 to `Pillow>=13.0`, the first release
  not covered by any of the 2026 advisories, so the minimum-versions job tests it. The development pins in
  `requirements.txt` move to Pillow 13.0.0 and Pygments 2.20.0, which clears all 61 Dependabot alerts on main. 0.4.x is the last series for 3.10.
- **Vulkan and Direct3D 12 are tested.** `.github/workflows/gpu-software.yml` runs the GPU suites and the golden
  images on GitHub's hosted runners with software adapters: Mesa's lavapipe (Vulkan, Linux) and Microsoft's WARP
  (Direct3D 12, Windows), weekly, on pushes to main and on pull requests. `Tests/gpu_adapter_check.py` checks the
  adapter, a traced sphere and a render, then the scene grid stage by stage. Found on the way: wgpu's default
  Direct3D 12 compiler, FXC, builds shaders that lose the device, so `wgsl_run` now compiles with DXC when
  `dxcompiler.dll` is installed (Windows SDK, wgpu's resources or `FLUIDFORM_DXC_PATH`) and, when it isn't, warns
  if the adapter is Direct3D 12 (never when Vulkan is forced or chosen); a machine with no GPU falls back to a
  software adapter; the goldens allow 0.1% of pixels past the per-pixel limit on those backends
  (`FLUIDFORM_GOLDEN_PIXEL_SLACK`), each by at most 0.25 (`FLUIDFORM_GOLDEN_PIXEL_SLACK_MAX`); `wgsl_hdri`'s sky
  check is looser on software adapters only; and `run_tests` shows a failing suite's stderr. New suite `gpu_backends`.

- **Medical imaging input (#312).** `fluidform.medical`: `read_dicom` (a series; built-in reader for
  uncompressed files, pydicom for compressed ones) and `read_nifti` / `write_nifti` (NIfTI-1 built in, nibabel
  for the rest) give an `ImageVolume` in the patient frame (LPS, mm, CT in HU) with `crop`, `resample` and
  `smooth`. `ScanObject` thresholds one into a distance grid (sub-voxel surface from the intensity, within half
  a voxel of a CT phantom's exact distance), with `keep_largest`, `fill_holes`, a band (`upper`) and `copy`
  sharing the grid; it renders, takes lattices and CSG, and exports. `pip install fluidform[medical]` adds the
  optional readers. `Examples/Advanced/example_ct_vertebra.py`: a lumbar vertebra from an open CC0 CT as a
  print model with a 1 mm skin and a gyroid core. A gantry-tilted (sheared) DICOM stack is resampled onto an
  axis-aligned grid from its slices' positions; mixed orientations are refused; `PixelSpacing` is [row, column].
  Out to four voxels the distance is to the grid's own zero set (its marching-cubes mesh), and the voxels next to
  it are checked exactly, so every value is a lower bound on the distance to the surface the grid holds. A missing optional reader raises an `ImportError` naming the
  `medical` extra. Manual page Medical Imaging; suite `issue312_medical`.
- **Denoised path-traced renders with Intel Open Image Denoise.** `render_image(denoise=True)` / `save_image` (or
  "balanced" / "fast") and, in the window, `scene.rt_denoise` (the Render tab's Denoise toggle) clean up a
  path-traced picture from a few samples. The path kernel can also sum each pixel's first-surface albedo and normal
  (`PathSession(aov=True)`, binding 15, compiled in only when asked for, so other renders' kernels are unchanged);
  `PathSession.denoise` hands OIDN the linear radiance with those guides and shows the result through the usual tone
  map and overlays. A live session denoises at 16, 32, 64 ... samples and when it settles, and holds the last
  denoised picture in between. New module `fluidform.denoise`, on OIDN's GPU device where it has one (Metal on Apple
  silicon: about 0.15 s for 1600 x 900, against 1 s on the CPU). Optional extra `denoise` (`pyoidn>=2.5`); without
  it `denoise=True` raises `ImportError` with the install line. The Metal CI job installs the extra. New example
  `Examples/Features/example_denoise.py` (render `Renders/denoise.jpg`) and suite `denoise`.

- **Emissive objects light the scene directly in the path tracer.** An opaque object with `emissivity` above 0 is now
  a light the path tracer samples: at each diffuse hit one ray is aimed at a uniform point in a picked emitter's
  bounding box (picked by brightness times box area), and that light sample and the surface's own cosine-weighted
  bounce are combined by the power heuristic (next-event estimation with multiple importance sampling), so a
  small lamp lights a scene in a few dozen samples instead of a speckle of fireflies. A coated surface samples
  its diffuse lobe; metals, glass and the coat keep their own rays. The emitters ride in the environment rows
  (`WgslScene._emitter_rows`, two per emitter) and follow `set_tree` and `set_hidden` at the next restart; scenes
  without emitters draw no extra random numbers and render as before. New example
  `Examples/Features/example_lamps.py` (render `Renders/lamps.jpg`) and suite `emissive_nee`: the closed-form
  irradiance under a sphere lamp, the same converged image as BSDF rays alone, and about 5x less noise at 16
  samples.

- **Coloured and cloudy glass: volumetric media in the path tracer.** `GeometryObject.set_medium(attenuation_distance,
  scatter, anisotropy, color)` fills a glass object with a medium, stored on `Material` as three new fields (saved in
  scene files; older files load with none). `attenuation_distance` absorbs along the path (Beer-Lambert: `color` is
  what is left after that many mm), so thick parts are deeper in colour than thin ones; `scatter` (per mm) and
  `anisotropy` (Henyey-Greenstein `g`) scatter light inside it, sampled by free-flight distance, with each
  scattering lit directly by the lights and sun (next-event estimation, extinction along the way out). Glass with
  no medium is still tinted once, as before. Scattering has its own bounce budget (`volume_bounces`, 64 per path, apart from `max_bounces`), and a path
  cut off while still inside a medium adds nothing rather than the backdrop, so few bounces read slightly dark,
  never too bright. The WGSL shader's material table has a fifth row per object for it;
  the deterministic glass preview (`WgslScene.render(glass=True)`) applies the absorption. New example
  `Examples/Features/example_glass_media.py` (render `Renders/glass_media.jpg`) and suite `volumetric_scattering`:
  Beer-Lambert through a slab against `color ** (L / d)`, a white-furnace test (scattering neither makes nor loses
  light) and single scattering against a NumPy integral.

- **A documentation site, with an API reference.** `mkdocs.yml` builds the manual in `wiki/` and an API reference
  generated from the docstrings (mkdocstrings) into one MkDocs site, which `.github/workflows/docs.yml` builds with
  `--strict` on pull requests and publishes to GitHub Pages (https://fluidform.xyz) from main, on a GitHub-hosted runner (`pip install -r requirements-docs.txt`,
  then `mkdocs serve`). The manual's links are now relative `.md` links (they were GitHub-wiki links),
  `wiki/Home.md` is `wiki/index.md`, and the sidebar is the site's nav. The 22 public classes with no docstring
  (`Scene`, `GeometryObject`, `Box`, `Gyroid`, `MeshObject`, `MarchingCubes` and others) have one, and nine
  older docstrings were straightened so their parameter lists parse. The new `docs_site` suite checks that
  the nav lists every page, that the reference covers `fluidform.__all__`, that every public name has a docstring,
  and that the manual's links resolve. The modules imported on their own have pages too: `fluidform.physics`,
  `fluidform.textures` and `fluidform.denoise`, with build records (`fluidform.build_record`) on the export page;
  `docs_site` checks each of their public classes and functions has one entry and a docstring.

- **The twelve advanced examples render as a set, on one contact sheet.** Every `Examples/Advanced` script now has
  `render(path, quick=False)` behind `--render PATH [--quick]`, staged alike: 1600 x 1000 at 256 samples (800 x 500
  at 24 with `--quick`), the path tracer in full mode, a dark backdrop with no floor, grid or build-volume box, the
  part's own material colours and one cutaway. The coral injector is restaged: the head cut lengthwise through its
  middle row of tips, turned to lie along the frame's diagonal, flange to face. The micromixer lies flat, landscape,
  inlets on the left; the conformal-cooling insert's steel is a shade darker so its cut face and lattice separate.
  `Renders/generate_advanced_gallery.py` renders all twelve (with this release's porous implant, cold plate and
  CT vertebra), one process each, and tiles
  `Renders/advanced_examples.jpg`, now in the README and the wiki's Examples page. A new `advanced_renders` suite
  checks the sheet lists every advanced example and each `render()` stages its scene the same way (nothing traced).

- **The scan-to-mould example is now one story: scan to casting.** `example_mesh_lattice_mould.py` is renamed
  `Examples/Advanced/example_scan_to_casting.py`, with its suite `example_scan_to_casting`, and drops the SLS lattice
  bunny: it was under 2x per gram against the wrong baseline, and the midsole shows grading better. The bunny stays
  as the part, a scan with no drawings. Its base is faced 1 mm in to a flat datum face (A), and the casting carries
  2 mm of machining stock over exactly that face's outline (the scan read at the point projected onto the face's
  plane, so the field stays as Lipschitz as the scan's); the riser stands on the stock and comes off with it. The
  riser is sized for 1.2x the feed metal it needs, not 1.0x: still 45 mm, now 78 cm^3 against 59 needed, where it
  held 60. `--render [--quick]` path-traces the mould opened: the drag on the plate, the cope turned over beside it
  (`orientation`), both cut through the gating, and the as-poured casting lifted out, in sand and aluminium on a dark
  backdrop. The suite drops the lattice sections and adds the datum face (S3) and the render setup (S6).

- **The SCARA link is compared with one milled from plate, and says plainly what printing buys.**
  `Examples/Advanced/example_am_showcase.py`'s baseline is now the link a machinist would make: 6061-T6 plate,
  pocketed hubs, and the lightest I-section (3 mm walls) as stiff as the printed link in sag, twist and in-plane
  bending, its twist by Vlasov with the hubs holding its ends against warping. Mass is a tie (475 g against 472 g)
  and so is the inertia about the shoulder; the milled link, sized by twist, is stiffer in sag (first mode
  148 Hz against 107). No fair milled baseline reaches 2x, because the hubs (237 g pocketed) are fixed by the
  interfaces, so the docstring says so and makes the case on the closed section: the I-section keeps 3 % of its
  twist stiffness if its hub joints let it warp (37x less than the printed link), it runs at eight times the
  peak stress, and the cables can't run inside it. The report adds the inertia, the first mode and the
  free-warping twist. `--render` path-traces the link in dark bronze anodising, cut away, with the actuators as
  glass. S8 of the `example_am_showcase` suite checks the new headline, S11 the render setup.

- **The gearbox beats a cast housing that has fins too.** The cast-iron baseline in
  `Examples/Advanced/example_mechanical_assembly.py` is now cast with fins, as a real one would be: plates that
  wrap its sides, roof and end walls, 6.6 mm at the edge with 1 deg of draft per face, 25 mm tall on a 24 mm
  pitch, a fin under each bore that doubles as the end wall's rib, written once in WGSL and once in NumPy like the
  rest. Its heat model and seat stiffness count them (iron's k, the same channel and fin-efficiency model). The
  duty is reframed as mass-critical (a carried electric drive, a robot joint, an eVTOL actuator's first stage).
  The headline is now 3.4x lighter at the same 5.4 kW rated power, both housings limited by their input bearing;
  the printed housing's thermal rating is 1.8x the finned casting's (it was 2.5x against the bare one).
  `--render` is one path-traced three-quarter view, lid on, the quarter cut, the gears in colour. S10 of the
  `example_mechanical_assembly` suite checks the new headline, and S13 the render setup.

- **The hydraulic manifold states its fatigue rating, and renders.** `Examples/Advanced/example_manifold.py`
  now checks infinite life with the pressure cycled 0 -> 210 bar each shift (Goodman): the printed Y, Lame hoop
  stress times Kt 2.5 against AlSi10Mg's as-built endurance limit, reaches a factor of 0.75, so the part is rated
  for infinite life to about 150 bar of cycling and 210 bar static; the drilled block's cross-holes take about
  490 bar. The report prints both, and the docstring says what would lift the printed rating (machined bores or a
  thicker trunk wall). The routing section of the docstring now describes the L-BFGS-B router it actually runs.
  `--render` path-traces the body in smoky glass with the oil inside it opaque. New S10 and S11 in the
  `manifold` suite.

- **The conformal-cooling insert says what its lattice buys.** `compare()` also solves the insert with its core
  printed solid: the lattice costs no cooling (hottest surface 46.6 C and a 15.4 s cycle either way, since the
  heat goes from the skin straight into the spiral) and melts half the cavity's steel, 21 of 41 cm^3 less, about
  1.8 h of a single-laser machine and 0.17 kg. The docstring's new "Why the lattice" section says so, with the
  residual-stress argument left qualitative; `--render` sets the full look. Two new checks in S8 of the
  `conformal_cooling` suite.

- **The heat exchanger goes back to its October design, and prints clean.** `Examples/Advanced/example_heat_exchanger.py`
  returns to the design before the 21 Nov rewrite (axial hot ports, tangential cold ports into pointed header
  collars, the cradle and plate), keeping the shell-and-tube report. The core is one gyroid at a single 7 mm cell:
  the cell-doubling round the cold headers is gone, and so is the ownership bias, which swept the field through
  the gyroid's extrema and left blobs of wall floating in the stream. Each port's zone is now capped: its own
  fluid fills it and a 0.8 mm wall shell closes the other fluid's channels where they meet it. The full-hot zone
  is a steep-norm ball with 50 deg cones, each cold header's zone dips into the core as a 60 deg V roof, and the
  hot channels lean wider towards the hot ports without pinching off. A new builder pass, `_relieve_islands`,
  finds any patch of wall that would start in mid-air and fills a print-angle ball round it with the fluid round
  it (only where one fluid fills the ball, so the circuits can't join); the seal plugs reach 0.6 mm past their
  pockets. The `heat_exchanger` suite passes all 50 checks: wall at least 0.40 mm, overhangs within 3.36 mm of
  support, no islands, no void over 8 voxels, and 2.39x the shell-and-tube's UA at the duty (1.20x pessimistic).
  The plug slots carry the erasers (sign +-2), so the WGSL and NumPy still come from one formula.

- **The midsole is compared with the soles it replaces.** `Examples/Advanced/example_midsole.py --compare` sets
  the graded TPU lattice beside three soles of the same outline and stack under the same pressure map: a uniform
  lattice of the same mass compresses 3.6x as much where the foot presses hardest and bottoms out over 8 % of the
  plan; a uniform lattice stiff enough there is 1.5x the mass (289 g against 197 g); and an EVA sole tuned for
  the same peak compression is lighter (114 g) but sinks 3.9x unevenly, where the graded sole sinks 30 %
  everywhere the foot loads it. `--pressure grid.csv` grades the sole from a measured pressure-plate grid,
  fitted with the shader's Gaussians, and `--render` draws the medial half cut heel to toe on a dark backdrop.
  Checks S10-S12 of the `midsole` suite.
- **Faster grid sampling and meshing.** `scene_sampling.sample_grid` on the GPU no longer uploads a point per
  cell or reads each object's distances back to take the union in NumPy: `wgsl_run.sample_grid_union` works out
  each cell's point in the shader and keeps the running union and owner id on the GPU, reading back only the
  result. The values are bit for bit the old path's on Metal (the point is one `fma`, a single rounding).
  Marching cubes no longer runs trimesh's vertex merge, which never merged anything (Lewiner's output already
  shares its vertices) and was about 60% of meshing time; the exported bytes are unchanged. On an Apple-silicon
  Mac, for a four-object scene with a gyroid lattice (`Examples/Benchmark/bench_grid_sampling.py`): sampling
  256³ 0.38 s → 0.016 s, 512³ 4.2 s → 0.10 s; `mesh_scene` 256³ 1.13 s → 0.27 s, 512³ 5.9 s → 1.4 s;
  `SceneVoxelizer` at 256 1.35 s → 0.20 s. Suite `scene_sampling` (S8).
- **Experimental modules.** `fluidform.physics` and `fluidform.denoise` are marked experimental: their APIs
  may change between minor releases, and they may move to separate packages, with the old imports kept
  working, with a deprecation warning, for at least one release.

## 0.4.2 (30 November 2026)

A patch release after 0.4.1. Scene files now keep every operator and record their format (format 2; format 1 files
still load), `Scene.grid_detail` sharpens the SDF cache where the surface is, and a batch of load, import and UI
fixes from the release review. One default changes: scenes open in the new low-resolution render mode
(`render_mode="low"`); pass `render_mode="full"` for the path-traced look. The AM showcase is now a printed SCARA
arm link, the advanced examples were reviewed (the micromixer gains printed threads, a snaking outlet
channel and wider fork blends), and the repository has the files outside contributors need.

- **Advanced examples: fixes from a critical review.**
  - **Headless renders keep their glass again.** Since the low-resolution mode became the default, every example's
    `--render` drew transparent parts opaque: the micromixer came out as a blank white slab. The `--render` paths of
    the heat exchanger, conformal cooling, coral vent, micromixer, gearbox and mould examples now set
    `render_mode = "full"`; their windows still open in "low".
  - **`example_organic_mixer.py` is now `example_micromixer.py`** (test `Tests/test_micromixer.py`, suite
    `micromixer`).
  - **The micromixer's ports are threaded and its outlet channel snakes.** All three 1/4-28 ports have printed
    right-hand UN threads: the inlets print finished (4.5 mm of thread and a flat floor), and the outlet, whose
    floor faces down as it prints, gets 3.1 mm of thread under its crown, to be drilled, faced and tapped on.
    The narrow channel folds into a 4-leg snake across the middle two thirds of the chip's width, below the taper:
    level legs under 52 deg gable roofs, joined by smooth half-round bends (quarter bends in from and out to the
    flow axis). Low on a bend both its walls face down as it prints, so its section is pointed at 52 deg inside and
    outside; the pitch fits two points and 0.6 mm of resin at each bend's heart. 66 mm of channel in 8 mm of chip,
    enough to reach 99 % mixed with every stripe twice as thick as modelled; the chip is 11 mm shorter. At Re 2.3
    the bends' Dean number is about 1, so they add length, not stirring; the docstring and report say so. The tests
    check the threads' pitch, groove width, hand and length, the resin between legs and at each bend's heart, and
    the snake's length.
  - **The micromixer's forks blend 4x wider** (`BLEND` 2.5 to 10). Each fillet is kept inside its bend, between the
    parent's and branch's centrelines, and within the parent's width across the tree's plane: a fillet that wide
    anywhere else swells the tubes' flanks into overhangs or reaches the other fluid's layer. Fewer sampled
    ceilings break 45 deg than before (0.012 % against 0.078 %).
  - **The coral injector's mixing gain counts the head.** Both injectors are measured from the inlet flange: 418 mm
    (the 276 mm head, where fuel and air are still apart, then 142 mm) against 948 mm, 2.3x, not the 6.7x measured
    from the tips. The docstring and report add a flashback note: nothing can burn inside the head, the outlet flow
    runs at about 12x methane's laminar burning velocity, and boundary-layer flashback is the burner's to handle.
  - **The gearbox leads with what its report shows:** 2.7x lighter at the same rated power (5.3 kW, where the 6204
    input bearing limits both housings), with 2.4x the heat shed as headroom that bigger bearings would use. The
    docstring's "about 3x lighter" and contact safety factor of 2.4 are corrected (2.7x; 1.57), and the report
    says the cast baseline has no fins.
  - **`example_pipe_engineering.py` is removed.** Its printed header fed its outlets less evenly than the fabricated
    one (a 66% spread in loss against 1%) and told the manifold's story less well. The pipe fittings stay in
    `Examples/Basic/example_pipe_fittings.py`.
- **A low-resolution render mode for quick previews.** `scene.render_mode = "low"` (or `Scene(render_mode="low")`,
  or Look: Low on the Render tab) draws every surface opaque, non-metallic and without clearcoat, and ends each
  path at its first hit: direct light plus ambient, no glass, refraction or reflections. With no bounced light to
  fill them, cast shadows keep half the light and the ambient is 3 times its full-look weight. A pixel's
  inside settles in about 4 samples, so the window goes idle quickly; `render_image` follows the mode too. It is the
  default: the materials are not changed, and `"full"` gives back the path-traced look exactly. A reference
  image keeps its opacity. The path kernel reads the mode from `C[158]` (`PathSession.low`). Checks L1-L7 of
  the new `low_res_mode` suite.
- **The AM showcase is now a printed SCARA arm link.** `Examples/Advanced/example_am_showcase.py` replaces the
  bearing pedestal with the inner link of a SCARA arm in AlSi10Mg (LPBF). It replaces a link built from 6061-T6
  stock (hub rings and a 50 x 30 x 3 tube) with the same interfaces: axes 200 mm apart, 56 mm deep, 42 H7 and
  32 H7 pilot bores with 8 and 6 M4 holes, both flanges on one face, finished in one setup. The link is a hollow
  bone: a thin-walled shaft (2.1 to 1.9 mm, a web splitting it into two cells) that necks into both hubs and
  swells and slims between them, slim hub tubes with filleted flanges and rounded rims, and large blends between
  them. The cables run inside through ports into the cells, and nothing goes through the walls. It prints
  standing on end with no support: teardrop keels under the hubs and flanges, bores printed with a pointed roof
  and bored, holes drilled after, and the ports drain the cells into the bores. A Timoshenko cantilever
  integrated over sections sampled from the SDF reports 475 g against 753 g (1.6x lighter), 1.02x the sag,
  1.07x the twist and 1.31x the in-plane stiffness. The actuators and the cable bundle are unprinted references
  on the finished part. `Tests/test_example_am_showcase.py` is S1-S10 (parity, bores and stock, drilled holes,
  overhang, layer support, walls, powder, the comparison, Lipschitz, mounting, cutaway and bounds).
- **Examples.** The multilamination micromixer (now `example_micromixer.py`): the outlet port moves from the chip's
  side to its bottom face, on the inlets' axis, so the chip sits inline (its threads, snake and fork blends are above).
  `example_fractal_mixer.py` and its suite are removed: the organic mixer covers the same ground. The scan-to-mould
  example (`example_mesh_lattice_mould.py`) pours the bunny upside down: the open 55 x 82 mm riser on its back is now
  a blind, dome-topped 45 mm riser in an insulating sleeve, with a printed pencil core, standing on the base face
  (cut off when the base is faced); the ingates rise into the head, and the vents move from the ear tips to the
  pose's one air trap (under the chin) and the base face. The metal poured falls from 1,173 g to 849 g. The suite
  checks the cavity in the new pose, measures the sleeved riser's modulus and checks its sleeve clears the casting.
  The hydraulic manifold (`example_manifold.py`): its bores rippled, with a crease and a step at every 2 mm node
  where a channel bent, narrowed or changed its crown. The bores are now swept: the section plane turns smoothly
  between the nodes along a Hermite centre line, with the radius and crown blended, so the walls are smooth. The
  crown fades two nodes further up a climb (a crown shrinking uphill flattened the ceiling past 45 deg), and the
  router plans for that crown. Channels narrow to their smaller port over half the free curve, up from a quarter.
  The router's bend cap stiffens with its clearance penalty. Deep in the metal the holes are capped a millimetre
  past the wall. `Manifold.LIPSCHITZ` goes from 1.1 to 1.35: on the inside of the bends down into the valve pads,
  the plane distance overestimates (measured 1.27, inside the pads' metal).
- **`Scene.grid_detail`: a finer SDF cache where the surface is.** With `sdf_cache=True` a march step is one grid
  lookup however many objects the scene has, but the surface is only as sharp as the grid's pitch, and a finer grid
  costs memory and bake time with the cube of the refinement. `Scene(sdf_cache=True, grid_detail=f)` (or
  `scene.grid_detail = f`) keeps the grid and adds bricks of samples at 1/f of its pitch in the cells the surface
  passes through (`grid_store.GridDetail`, `grid_store.bake_detail`); the renderer's lookup reads a cell's brick
  when it has one, and the grid normal's tap shrinks to the brick's pitch. Memory grows with the surface's area,
  not the volume. On a 13-object engine assembly (520 x 930 x 460 mm, formulas of up to 2,300 nodes), a 2 mm grid
  with `grid_detail=4` draws the surface at 0.5 mm in 107 MB + 800 MB (1.45 M bricks); a uniform 0.5 mm grid
  would be 6.9 GB. At 900 x 900 a sample takes 31 ms at one bounce, against 25 ms on a plain 1.5 mm grid (254 MB).
  The detail bake took 150 s there, after an 8 s grid bake. The bricks describe the objects: a grid edit (offset,
  shell, a boolean) drops them, and exports, grid edits and `sample_sdf_grid` read the grid as before.
  `scene_sampling.grid_values` takes the layer as `detail=`, and the WGSL sampler matches it to float32 rounding.
  A layer that would pass `scene.grid_detail_max_bytes` (2 GB by default) is left out with a warning: a lattice
  that fills the grid has surface in nearly every cell. Default 1: nothing changes for existing scenes. Checks
  S6-S8 of the `grid_store` suite.
- **Scene files keep every operator (format 2).** `save_scene` wrote only an object's last union/subtraction/
  intersection and dropped twist, bend, shear, patterns, `tile`, `surface_roughen`, `as_surface` and `thicken`, so
  `box.union(a).subtraction(b)` reloaded without `a`, with no warning. Each object now saves its whole operator chain
  (CSG operands nested, as they were when composed) and `load_scene` replays it. An object that can't be saved
  exactly (a CSG operand of an unsaved class, an `.SDF` of its own) is skipped with a warning naming why, rather than
  written as the wrong shape, and `can_save()` reports it. Format 1 files still load; the format 1 CSG fields are
  still written for older FluidForm versions.
- **`Link` loads back.** The loader passed `ring_r`/`tube_r` where the constructor takes `ring_radius`/
  `tube_radius`, so every saved `Link` was dropped on load.
- **Lattices load with their coordinate mode, `invert` and field-driven type.** `set_cylindrical()`/`set_polar()`,
  `invert=True` and `set_field_driven()`/`set_field_type_driven()` were lost on load.
- **Scene files record `format_version`.** `fluidform_version` is now the release that wrote the file (it was a
  fixed `"1.0"`), and `load_scene` warns on a file newer than it reads. `Tests/test_scene_io.py` checks that every
  saved class and operator reloads with the same SDF.
- **Flat meshes import.** A mesh with no thickness on one axis (a plane, an open sheet) got no grid padding along
  it, so evaluating the `MeshObject` raised `ZeroDivisionError`. Each axis is now padded by at least 5% of the longest
  one; a mesh whose vertices are all at one point raises a `ValueError` naming the file.
- **`Scene(lights=...)` warns past 3 lights.** A scene has 3 light slots and extra lights were dropped silently. The
  lights given replace the theme's first slots; the theme's lights fill any left.
- **`voxelizer_output.csv` is no longer tracked.** A 2.8 MB output of `Examples/Features/example_voxelizer.py` had
  been committed at the repository root; the example now writes it under `exports/`.

- **Grid edits show in the viewer.** `Scene.offset`, `shell`, `smoothen`, `fillet`, the `bool_*` edits and the
  filters changed the baked grid, but an edit made before the first frame was thrown away by the viewer's first sync,
  and one made after it never reached the renderer. `render_image` and `ray_cast` discarded pending edits too. All
  three now keep and draw them; `closest_point` still measures the objects, and its docstring says so.
- **`tile(count_*=n)` and `apply_pattern_grid` make `n` copies for even `n`.** An even count made `n + 1` (the
  clamp rounded the half-count up on both sides). Even counts now put the extra copy on the negative side; odd
  counts are unchanged. The IR bounds follow.
- **Scene files keep `enabled`.** A disabled object reloaded enabled.
- **`lookup_thread` and `list_threads` import from `fluidform`.** They were only in `fluidform.primitives`.
- **`PointCloud(color=...)` works.** It raised `TypeError` (two values for `color`); it now means the same as
  `theme_color=`.
- **The Material tab keeps clear coat.** Editing any material field in the panel rebuilt the material without
  `coat` and `coat_roughness`.
- **`HexPrism` and `Vesica` `aabb_hint` contain the solid.** `HexPrism.radius` is the inradius (the docstring said
  circumradius), so the hint was 13% short along X; the `Vesica` hint was too short along Y.
- **Docstrings corrected:** `RoundCone.height` (distance between the sphere centres), `CutHollowSphere.thickness`
  (half the wall), `Scene.start()` (no precompile loop), `push_undo_state()` (call it after a change, not before:
  pushing before breaks `redo()`), and material presets that don't exist in three `primitives.py` examples.
- **No Taichi left in the tooling.** `requirements.txt` no longer pins `taichi`; `Renders/generate_renders.py`
  and `generate_coral_renders.py` run without it; HDRI and reference images load through `imageio.v2` (no
  deprecation warning).
- **Examples:** docstrings no longer point at a Ray Trace mode, a Direct tier or `E`/`H` keys that 0.4.0 removed.

- **Ready for outside contributors.** `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, issue templates and
  a pull request template. Pull requests from forks run on a GitHub-hosted runner, never on the self-hosted Mac
  (`Docs/TESTING.md`). `Docs/RELEASE_ROADMAP.md` lists what is left before the repository is made public.
- **`Renders/generate_cinematic_orbit.py` runs on the current renderer** (it still imported Taichi). Writing the
  `.mp4` needs `imageio[ffmpeg]`, and the script says so.

## 0.4.1 (23 November 2026)

A patch release after 0.4.0, with no breaking changes. It fixes distance bounds and bounding boxes, makes tessellated
STEP files far smaller, closes the speed gaps 0.4.0 left, and adds Python 3.14. Plan: `Docs/plans/0.4.1.md`.

- **Python 3.14 (#251).** Every dependency ships 3.14 wheels for macOS arm64, Linux and Windows, and the full suite
  passes on 3.14.2. The supported range is 3.10-3.14, and CI's newest leg (tests and smoke) is now 3.14.
- **Lidinoid and Neovius no longer overestimate distance (#186).** Their gradients reach 2.42 and 7.0, so the old
  scale factors (0.5 and 0.25) gave Lipschitz constants of 1.21 and 1.75. 1.2% and 13.7% of rays stepped through a
  wall, which showed as bright specks in the Neovius golden. The factors are now 0.41 and 0.14 (constants 0.99 and
  0.98), and no rays tunnel. Scenes made only of these two lattices render about 24% slower; other lattices are
  unchanged. Their goldens were regenerated. `Tests/test_issue186_tpms_bounds.py` checks every Cartesian TPMS.
- **Tighter scene box for parts placed in a local frame (#177).** `Polyhedron`, `RevolutionSolid`,
  `FractalManifold` and evolving sections were bounded by a rotation-safe cube 5-8x too big by volume. They now get
  their exact box, or the 8 placed corners when rotated. The scene box, slice range, export grid and voxelizer are
  2-3x tighter, so meshes are finer at the same resolution. Renders are unchanged; the WGSL BVH already used the
  8-corner box.
- **Tessellated STEP merges coplanar faces (#202).** Edge-connected marching-cubes triangles on one plane are written
  as a single planar face with its holes. A shelled cube at resolution 128 goes from 261,688 faces (202 MB) to 1,612
  (8.9 MB), and OpenCascade reads the resolution-64 cube in 1.2 s instead of 555 s. Anything that doesn't merge
  cleanly stays as triangles. Curved TPMS lattices barely shrink, because they have almost nothing flat.
  `write_mesh_step(..., merge_coplanar=False)` gives the old output.
- **The point-cloud field splat runs on the GPU.** `PointCloudField` splats with a WGSL compute pass using exact
  fixed-point atomics: 500k points take 15 ms instead of 290 ms, and 50k take 9 ms instead of 29 ms. Results match
  the NumPy splat to 6.5e-7. Points float32 can't place exactly go to the float64 NumPy path. `field.BACKEND`
  chooses "auto", "wgsl" or "numpy"; clouds under 20k points stay on NumPy.
- **Faster NumPy fallback for spline and wireframe bakes.** Without a GPU, the 204k-segment polyhex wireframe bakes
  in 34.5 s (was 63 s), and a dense 3,160-segment spline in 1.2 s (was 2.1 s). The grids are bit-identical.
- **Coral examples start 2-3x faster.** The section generators now do per-station work once per station, not once
  per point: `example_coral_vent` builds in 13 s (was 40 s) and `example_coral_cores` in 7 s (was 14 s). The printed
  reports and the labyrinth's baked tables are unchanged.
- **No spurious matmul warnings (#184).** numpy 2's Accelerate matmul raised false divide-by-zero and overflow
  warnings in `_bisect_disc`, the section generators (printed at coral startup) and `FractalTree`. Those
  projections are now written out. Tests run them with warnings as errors.
- **Deep boolean chains render.** `walk` and `structural_key` in `fluidform/ir/nodes.py` are iterative. A chain
  about 500 levels deep used to raise `RecursionError`; 600 now renders. Past about 1,000 levels the recursive
  bounds analysis is the next limit. Deep CSG compiles fast on WGSL: a 60-deep chain draws its first frame in about
  2.5 s, against 29 minutes to over 108 minutes on Taichi (#241).
- Comments and docstrings that described the Taichi renderer are updated or removed.

New suites: `field_splat`, `section_stations`, `issue184_bisect_disc_warnings`, `issue186_tpms_bounds`,
`issue177_leaf_boxes` and `issue202_step_merge`.

---

## 0.4.0 (22 November 2026)

FluidForm no longer uses Taichi. `taichi` is out of the dependencies and the package imports and runs with it
absent: rendering is the WGSL path tracer on wgpu, and everything else (evaluating, baking, voxelising, meshing,
exporting, the fluid step) is NumPy through the SDF IR. Scripts mostly keep working: pass tuples where they passed
`ti.Vector` (a `ti.Vector` is still accepted), and drop `[None]` from scene reads. Plan steps 5-9 of
`Docs/plans/after_0.2.0.md`; step 5 landed as PR #287, the rest together in one PR.

- **Taichi is no longer a dependency.** `taichi` leaves `install_requires`; nothing in `fluidform` imports it, and
  the wheel installs, builds a lattice part and exports a watertight STL in a venv without it (`Tests/ci_smoke.py`).
  `fluidform.init()` and `Scene.set_render_tier()` are deprecated no-ops that warn, and go in the next release;
  `Scene.sync_uniforms()` does nothing. `version_banner()` reads "FluidForm X · wgpu Y". `Utilities/precompile.py`
  and `Utilities/clear_cache.py` are deleted: there is no kernel cache to warm or clear (the WGSL shaders compile
  in a second or two when a scene first renders).
- **Vectors are `Vec`.** `fluidform.Vec` is a float64 NumPy array subclass with `.x/.y/.z/.w`, `.r/.g/.b`,
  swizzles and `norm()`/`normalized()`/`dot()`/`cross()`/`to_numpy()`/`to_list()`; `vec3`, `vec4` and
  `as_vec(value, n=None)` make one. Every vector attribute (`center`, `bounds`, `orientation`, colours, grid
  bounds) is stored as a `Vec` and accepts a tuple, list, array, or anything with `to_numpy()` (so a `ti.Vector`
  from old code still works, without FluidForm importing Taichi). All examples and docs pass tuples.
- **`Material` is a dataclass.** Same fields (`color`, `alpha`, `metallic`, `roughness`, `ior`, `diffusivity`,
  `emissivity`, `radiance`, `coat`, `coat_roughness`); `color`/`radiance` are `Vec`. A `get_material(p)` override
  is NumPy: `(N, 3)` world points in, a `Material` with single or per-point fields out; the renderer bakes it.
- **User Taichi SDF classes raise `DirectSDFError`.** A class that overrides `SDF` (a 0.3 `direct_sdf` class, an
  `@ti.func SDF`), or an `.SDF` set on an object, raises `fluidform.ir.from_objects.DirectSDFError` (a
  `TypeError`) when it enters a `Scene`, is a CSG operand, or `to_ir()` is called. Write the shape as a
  `CustomSDF` (WGSL plus a NumPy twin) or compose it from library shapes: `Docs/DIRECT_SDF_TO_IR.md`. The
  library's own `@ti.func`/`@ti.kernel` code and `ir/taichi_lower.py` are deleted; the IR (`obj.to_ir()`,
  `obj.evaluate(points)`, `scene_sampling`) is the only evaluator.
- **Scene state is plain attributes.** Every former Taichi field on `Scene` is an ordinary attribute, so the
  `[None]` reads are gone: `scene.use_sdf_cache`, not `scene.use_sdf_cache[None]` (likewise `show_bbox`,
  `show_floor`, `show_field_volumetric`, the theme colours and the rest; scalars are numbers, colours and the
  grid bounds `Vec`). `scene.lights[i]` is a `SceneLight` (`.pos .color .intensity .type`), `scene.slices[i]` a
  `SceneSlice` (`.data .state .visuals`). Renamed or replaced: `hdri_pixels` → `scene.hdri_image` (an `(H, W, 3)`
  array, or `None`); `sdf_grid` is a NumPy array (`scene.grid_store.array`; `GridStore(shape)` with `.array` and
  `.set()`); `overhang_skip` and the feature mask are arrays. Removed: `scene.uniforms`, `scene.max_objects`, and
  the deferred `_init_set`/`_after_alloc`/`_flush_init` field writes. The `Camera` wraps a plain `CameraState`;
  `position()/lookat()/up()/fov()`, `curr_*`, `pos`, `target`, `set_view`, `reset_camera` and orbit/pan/zoom work
  as before. `controls/canvas.py` keeps the `DrawList`, its constants and `bin_bands` (`UIOverlay` and the Taichi
  raster are gone; the panel rasterises on wgpu).
- **Utilities return NumPy.** `PointCloudField.field` is a float32 array (the RBF splat is NumPy); `PointCloud`'s
  `points`/`colors` are arrays and `current_count` a `Count` (an int that still reads and writes as
  `count[None]`). `PolyHexGrid.count_voxels()` returns `(hex, poly, layer)` and `extract_visualization_lines()`
  returns `(verts, colors)` (the old output-field arguments are optional NumPy arrays). The baked tables of
  `Polyhedron`, `Spline`, `LineSegments`, `Sweep`, `RevolutionSolid`, `MeshObject` (`mesh_sdf_grid`), the
  evolving sections and `RefImage` (`texture`, `(H, W, 4)`) are arrays.
- **`spatial_hash` is removed, and so is `FluidSystem`'s Taichi mirror.** `FluidSystem` runs on NumPy only
  (`positions`, `velocities`, `particle_colors`, `count`); `pos`/`vel`/`colors`/`taichi_mirror` are gone, `grid`
  is a `CellGrid` (no `build()`), and `num_particles` is a read-only `Count`. `fluidform/spatial_hash.py`, which
  only the mirror used, is deleted.
- **`RasterisedLoads.to_taichi()` → `solver_arrays()`** (NumPy).
- **The voxeliser's `show()` is a still preview.** `SceneVoxelizer.show(angle, elevation, size, open_viewer)`
  returns a Pillow image of the voxels (and opens it in the system viewer unless `open_viewer=False`) instead of
  a rotating Taichi window.
- **The viewer no longer polls every 2 s.** It re-reads the scene on input, when a change marks it dirty, or every
  0.25 s (`_view_t`/`VIEW_POLL_S` replace `_full_t`/`FULL_POLL_S`); there are no GPU field reads left to poll.
- **Fixed: `TransitionSection` used a round envelope instead of its own shape.** `EvolvingSection` and
  `SectionStrip` looked for the section's Taichi `envelope_dist`, deleted with the closures, so a vent adapter
  clipped to a circle; they now find `envelope_dist_py`.
- **Performance.** The fluid update is about 16 ms → 0.75 ms a step, and poly-hex meshing about 800 → 100 ms,
  on NumPy. `Spline`, `LineSegments` and `Sweep` bake their distance grids in a WGSL compute pass when wgpu
  finds a GPU (`fluidform/segment_bake.py`: a BVH walk per cell, as the Taichi kernel did): 5-30 ms a bake, e.g.
  16 ms for a 128³ spline where Taichi took ~30 ms warm (0.2-0.4 s with its cache) and the first NumPy port 16 s.
  Without a GPU they fall back to an exact coarse-to-fine NumPy bake: 0.5-5 s (3-4x faster than that first port on
  128³ grids, about 1.5x slower on very dense segment sets). Slower than Taichi: a 500k-point `PointCloudField`
  splat about 12x slower than warm Taichi, and the
  `FingeringSection` station bake (the coral labyrinth) about 20 s at construction. Startup no longer pays a kernel
  JIT, so most examples start in 3-15 s on every run, where they took tens of seconds to minutes cold;
  `example_pipes` (about 3 s), `example_procedural_tree` (about 4 s; it shares one grid across its three finest
  levels) and `example_polyhex_meshing` (about 5 s; its wireframe without duplicate edges, and a NumPy BVH build)
  start in seconds with a GPU and take about 15 s, 25 s and 75 s on the NumPy fallback. Those that do
  their own geometry work before the window opens now do it in NumPy and are slower than warm Taichi:
  `example_coral_vent` about 80 s and `example_coral_cores` about 30 s
  (section reports), `example_printability` about 30 s (orientation search); measured headlessly under load.
  `DiscSplittingSection` and `TransitionSection` evaluate 4-7x faster on NumPy (a BLAS matmul for the leaf centres,
  and the disc field only where it is used).
- **Examples, case studies and docs are Taichi-free.** Tuples instead of `ti.Vector`, no `import taichi`,
  `ti.init` or `fluidform.init()`; `example_coral_cores.section_report` samples its sections on NumPy;
  `example_polyhex_meshing` uses the NumPy return values; the micromixer case study's per-point mixture colour is
  a NumPy `get_material`. README, `Docs/ARCHITECTURE.md`, `Docs/TESTING.md`, `Docs/SDF_IR.md` and
  `Docs/DIRECT_SDF_TO_IR.md` describe the Taichi-free library.
- **Taichi no longer evaluates scene SDFs (plan step 5, PR #287).** A user class with its own Taichi `SDF` (a
  `direct_sdf` class, or an `.SDF` function set on an object) now raises a `DirectSDFError` (a `TypeError`) naming `CustomSDF` and
  `Docs/DIRECT_SDF_TO_IR.md` when it enters a `Scene` or a CSG operation; the `Native` IR node is gone. Removed
  with it: the Taichi fallbacks of `closest_point`, `surface_normal`, the grid bake, printability, the voxelizer,
  marching cubes, `freeze_fluid`, the fluid obstacle step and `physics.loads`; the type-id dispatch, `obj_buffer`,
  the GPU BVH, cell lists and IR entries in `scene_renderer.py`; the `FLUIDFORM_IR=0` / `ir.set_routing` opt-out;
  and the hand-written `@ti.func SDF`s of the analytic primitives and lattices (`GeometryObject.SDF` lowers
  `to_ir()` for a kernel that still calls it). The scene box is `Scene.scene_aabb` (NumPy). A scene with grid
  edits beside objects the grid can't hold now exports and samples as min(grid, objects), as it renders, where
  `sample_grid(rendered=True)` used to return None. `Scene.add_object` loses its 128-object cap. `bake.keep_thin` (0.3.1) goes with the `direct_sdf` bake it served. About 5,900 lines out.

---

## 0.3.1 (22 November 2026)

Rendering fixes for thin walls on WGSL (#286) and the red out-of-volume tint (#285). Shadows in lattice scenes
are darker where light used to leak; bakes of `direct_sdf` parts keep walls thinner than a grid cell.

- **The test runner cleans up after every suite.** `Tests/run_tests.py` gives each suite its own temp folder
  (`TMPDIR`, `TEMP` and `TMP` point at it) and deletes it when the suite ends, whether it passes, fails or times
  out. At the start of a run it also deletes `fluidform-test-*` folders over an hour old that a killed run left.
  Tests that wrote with `tempfile` and never removed it had left about 25 GB in the user temp folder over a week
  of runs: `issue99_grid_edit_export` alone left a 200 MB STEP file each run, which is what filled the CI
  machine's disk. That test and `issue98_printability_controls` now also clean up when run on their own.
- **WGSL: no light or rays through thin walls (#286), and the red out-of-volume tint (#285).** A shadow ray that
  ran out of steps counted as lit, so light leaked through lattices (`infill_*` up to 5,800 pixels off a converged
  reference); it now counts as shadowed and the march runs up to 256 steps (`SHADOW_STEPS`, a runtime loop bound:
  no extra compile). The trace kernel closes in on a sample under the surface after one over it with secant steps,
  so its hits lie on over-estimating fields (the scene grid). `bake.keep_thin` keeps walls thinner than a cell in a
  bake: a wall the vertex samples step over (both ends outside) has its vertices pushed half a cell under it, so a
  0.8 mm wall baked at 0.42 mm cells no longer lets camera rays or light into the cavity behind it. Solid parts and
  walls two cells thick bake to the same samples as before. `oob_mode` 1 (Red, the default) now tints geometry
  outside a box or cylinder `BuildVolume` red on WGSL (`Editor.red`). Supersedes the Taichi-only
  `fix/issue218-shadow-convergence`. Tests: `Tests/test_wgsl_thin_wall.py`, `test_wgsl_editor` E7.
- **A graded lattice midsole replaces the CPU cooler example (plan step 6).** `Examples/Advanced/example_midsole.py`
  is a running-shoe midsole whose core is one strut gyroid graded from a plantar pressure map: each point gets the
  solid fraction that compresses by the same strain under its own peak pressure (E/E_s ~ phi^2), never below a
  printable 1.3 mm strut. The whole sole is one `CustomSDF` (WGSL plus NumPy, no Taichi, 1-Lipschitz) with live
  parameters, renders in about 5 s headless, and `--cut` shows the grading in section. `Tests/test_midsole.py`
  checks WGSL/NumPy parity (2e-5), that the solid fraction drawn is the one asked for, strut size, the Lipschitz
  bound and the skins. The CPU cooler (its example, `Tests/test_cpu_cooler.py` and `CaseStudies/cpu-cooler/`) is
  removed: its closed-form port was slow to render (about 12 s a sample) and not a clear example.
- **The coral labyrinth core mixes harder.** The vortex labyrinth in `Basic/example_coral_cores.py` now twists 1.25 turns (was 1.0) through a
  0.55 mm wall (was 0.7), in a 240 mm core (was 230, the length the 45 degree lean limit needs). Its interface peaks
  at 7.2x the plain interface's length (was 5.4x), still one piece per fluid at every station, with the thinnest wall
  about 0.4 mm. A sweep found no more headroom: at swirl 1.5 the stripes pinch a fluid into pieces, and more swirl
  needs a longer core. `build_coral_objects(wall=None)` now takes each core's own wall (`CORE_WALL`); the labyrinth's
  tightest vortices bound the sphere-tracing step to about 1/8 of the true distance, so they render slower. The
  `coral_cores` suite now builds each core at its own wall and takes 0.35 mm as the labyrinth's thinnest wall.
- **The radial engine and rocket engine examples are removed.** `Examples/Advanced/example_radial_engine.py`
  (#142), `Examples/Advanced/advanced_rocket_engine.py` (#150), `Renders/generate_rocket_engine_render.py` and
  their tests (`issue142_radial_engine`, `issue150_rocket_engine`) are deleted rather than ported to `CustomSDF`
  (plan step 6): they were not good examples. The CPU cooler, the last `direct_sdf` example, is replaced by the
  midsole rather than ported.
- **New example: an auto-routed hydraulic manifold (`Examples/Advanced/example_manifold.py`).** A two-station
  ISO 4401-03 valve manifold whose oil channels are routed by a solver, after LEAP 71's ManyManifolds process. Each
  channel starts as a smooth curve between its ports. L-BFGS then minimises length and bending, with penalties for
  clearance between nets, the valve bolt holes and a 1.5 D least bend radius, over five rounds, resampling the curve
  between rounds. Channels of one net share a trunk and branch in a Y. Bores hold the larger port size and narrow
  near the smaller port. They grow a teardrop crown where they run flatter than 45 deg, joints get a cap spun
  about the vertical, and each crown runs 0.6 mm past its node so neighbouring crowns close over a bend, so no
  ceiling overhangs and the bore has no notches at the nodes. Struts drop from the tube undersides, sized by tube radius and spaced
  by slope; port bosses get keels and the pads sit on 45 deg hoppers. Side ports are ISO 6149 O-ring boss ports sized
  to the fitting: a spot-faced boss with a printed teardrop pre-bore drawn inside the tap-drill circle, kept a wall
  clear of other nets by the router. Four feet on the base, placed clear of the bores, carry M8 holes tapped from
  below. Against the same envelope drilled from 6061 it
  is 2.7x lighter (462 g vs 1233 g) and loses 2.4x to 8.8x less pressure per path (Churchill friction plus Darby 3-K
  fittings, with bends less than two diameters apart counted as one). `--stl` writes the print-ready part (flow volumes subtracted) and `--batch N --stl-dir` routes and
  exports N random port sets, about 21 s each. One `CustomSDF`; needs scipy. `Tests/test_manifold.py`.
- **A `CustomSDF` body that only indexes `k` now reads the parameter buffer in place.** The WGSL emitter used to
  copy every parameter into a private `var k = array<f32, N>` on each call; for a large shape (the manifold has
  about 1,000 parameters) the array spilled out of registers. Evaluation is about 12x faster and compiling about 5x.
  `k[expr]` is rewritten to a direct buffer read, nested and computed indices included. A body that uses `k` any other
  way (passes it to a helper, say) keeps the copy.
- **The fractal mixer example is now a real cartridge with a measured claim.** `example_fractal_mixer.py` is
  rebuilt as one `CustomSDF` (NumPy and WGSL agree to 6e-6, Lipschitz 1): two 5-level fractal trees feed 32 jets
  each into the crests and troughs of a 45° corrugated band. A resistance network (Hagen–Poiseuille plus Darby
  3-K fittings, Monte Carlo over a 0.02 mm diameter tolerance) shows 2.1x more uniform jet flow and about 50x less
  arrival-time spread than a same-volume centre-fed plenum; a diffusion model shows 2.3x faster mixing in a 17x
  shorter run than a 1/4-28 PEEK tee. 1/4-28 flat-bottom ports are printed undersize for tapping and the body
  prints without support (45° ceilings, no islands, every void drains). `--report`, `--render` and `--stl` flags.
  `Tests/test_fractal_mixer.py` is respecified as S1-S10 (parity, tiling, circuits, ports, overhang, voxel island
  scan, feature sizes, both 2x claims, Lipschitz).

- **Fixed: an imported mesh's field is no longer a band radius too shallow deep inside.** Beyond the
  exact band (4 voxels from the surface), `MeshObject` stored only the distance to the band, so every
  deeper value came out short by most of the band radius. An inward offset, shell or skin of an imported
  mesh therefore landed that much too deep, and the field stepped back up where the band ended (on the
  128^3 bunny, -3.2 mm at the band edge rising to -1.2 mm 4.7 mm deep). The fill now adds the band
  radius less one voxel diagonal, which provably keeps it a lower bound (`_fill_beyond_band` has the
  argument). On a radius-2 test sphere with 0.1 voxels, deep values were 0.26-0.44 short (the band radius
  is 0.41); now 0.10-0.21 (a voxel diagonal is 0.18), and never over. The field is monotone going inwards, and its measured Lipschitz
  constant drops from 4.8 to 1.18. This changes every deep inward offset of an imported mesh.
  `Tests/test_issue86_mesh_import_sdf.py`: the deep inward offset against trimesh's brute-force
  distance, and monotonicity along an inward ray.
- **The mesh lattice and mould example is a real application with a measured 2x (plan step 6).**
  `Examples/Advanced/example_mesh_lattice_mould.py` makes the scanned bunny into an SLS PA12 lattice part
  (a 2 mm skin round a graded skeletal gyroid, two escape holes, two M4 insert bosses) and a binder-jet
  sand mould for an A356 casting (shrinkage-grown cavity with machining stock, Bernoulli-tapered sprue,
  standard ceramic foam filter, bottom-gated runner and ingates, Chvorinov riser, vents and keys), and
  prints a report against the conventional ways. The lattice part is 2.6x lighter than the solid
  sintered bunny and at least as stiff per gram. Metal enters the cavity at 0.40 m/s, under Campbell's
  0.5 m/s, against 1.54 m/s (3.9x) in a top-poured block mould. Each part is one `CustomSDF` reading the
  bunny. Off the import grid the mould takes the larger of the nearest grid value and the box bound,
  because `MeshObject`'s own fallback steps down at the grid's edge. `Tests/test_example_mesh_lattice_mould.py`
  is rewritten as a spec'd S1-S8 suite: NumPy = WGSL and bounds; measured Lipschitz; no sealed powder on
  two voxel grids and exactly one labyrinth with the holes plugged; one solid, strut and skin thickness,
  insert bosses; the 2x mass and stiffness per gram; the cavity, stock, one metal body, ingates and
  filter seat; mould drainage, 20 mm sand walls and keys; the gating velocity against the baseline, and
  riser feeding.
- **The coral vent becomes a coral injector, with a model, real interfaces and a spec'd test.**
  `Examples/Advanced/example_coral_vent.py` is now a 64-point fuel-gas injector and premix head for a 40 kW DN80
  duct burner. It has an EN 1092-1 DN80 PN16 flange (OD 200, 8 x M16), a G1/4 side port printed as a teardrop inside the tap drill (so the seal face comes out whole), and
  an outlet frame with 8 M5 holes printed at 3.7 mm and a face printed 0.5 mm proud. `compare()` runs a
  reduced-order model against a drilled 4-arm, 16-hole spider: eddy diffusion with Churchill friction and jet
  credit for the spider, Darby 3-K fittings, Bajura regain and equal-pressure tree flows. The head mixes about
  7x faster (142 mm against 948 mm to a 5% CoV), spreads the fuel over its tips about 100x more evenly, and
  loses about a third of the fuel pressure. The inlet zone, flange and frame are 1-Lipschitz. `Tests/test_coral_vent.py`
  is rewritten as S1-S9: parity, section generator, report, partition, interfaces, function, printability
  (sampled face overhang, 45° layer check, island scan), the headline, and Lipschitz. Library fix: the
  `DiscSplittingSection` crotch web used to vanish in one step when it closed, leaving a bare segment between
  the children, and the field jumped (up to 68 mm per mm). Now the segment is lifted off over the rest of
  its split window, in all three twins (Taichi, NumPy, WGSL), and the axis rate counts the lift.
  `SplittingSection`'s pointed crotch had the same jump (51-134x its reported axis rate) and gets the same fix,
  lifted over the rest of the split's progress so symmetric re-merges lower it again; `web_close` must now be
  in (0, 1). The lift's axis rate counts only where the lifted web is the nearest surface, so the far field
  keeps its rate. New check S3f in `evolving_section`. The IR bounds of a section solid with no envelope now
  grow with the band's own lean (they used the envelope's slope, which such a solid doesn't have).
- **The AM showcase is a real part: a printed bearing pedestal.** `Examples/Advanced/example_am_showcase.py` is now
  an AlSi10Mg LPBF pedestal for a 608 bearing that replaces a 6061-T6 machined one with the same interfaces (22 H7
  seat, M5 ISO 4762 counterbores on 100 x 28, axis 70 above the face). Two truss legs, a 1.2 mm skin round a BCC
  lattice graded at the leg ends; support-free by construction (overhangs within 45 deg, an undersize teardrop
  bore bored round, face stock, no islands, drain holes, no sealed pockets). A 2D Timoshenko frame model with
  Gibson-Ashby core stiffness, Euler buckling, Roark ring ovalisation and VDI 2230 head pressure reports 108 g vs
  280 g (2.6x lighter) and 2.2x the weakest radial stiffness (`--report`); `--render PATH` path-traces it headless.
  `Tests/test_example_am_showcase.py` is rewritten as specs S1-S10 (parity, seat, screws, overhang, islands,
  walls, sealed pockets, frame model, Lipschitz, cutaway).
- **The organic micromixer example becomes a printable multilamination chip with a headline.**
  `Examples/Advanced/example_organic_mixer.py` is now a 1 : 3 sample/reagent mixer chip, scored against a PEEK tee
  feeding the same 0.5 x 0.5 mm channel at 200 uL/min. The Fourier stripe-segregation model (Crank, sec. 4.3)
  says it is about 110x shorter to 99 % mixed (40 mm vs 4.3 m) and about 6x faster. Each fluid splits down a
  Murray tree whose leaf radii are solved for equal path pressure. The leaves flatten into 17 alternating slots,
  and a taper squeezes the 28 mm sheet to the narrow channel. The chip has 1/4-28 flat-bottom ports with
  undersize pilots (check the fitting maker's drawing before cutting), and prints upright with no support: every
  ceiling is within 45°, it has knife-edge slot walls and a teardrop outlet. It is pump-driven, because the trees
  lose only a few pascals, too little to meter the ratio. `--report`, `--render` and `--stl` flags. It has four
  `CustomSDF` parts, all 1-Lipschitz. New suite `organic_mixer` (`Tests/test_organic_mixer.py`, S1–S10: parity,
  ports, flood-filled connectivity and stripe order, minimum walls, sizes, overhang, islands, drainage, headline,
  Lipschitz) replaces `example_organic_mixer`. The old research geometry the micromixer case study renders moved
  to `CaseStudies/micromixer/organic/organic_geometry.py`.
- **The gearbox example now has a printed AlSi10Mg housing measured against a cast-iron one.**
  `Examples/Advanced/example_mechanical_assembly.py` puts the same 14:34, m3 gears, shafts and 6204/6206 bearings
  in two housings. One is a 6 mm-wall grey-iron casting (`--cast`). The other is printed, with a 3 mm skin and
  30 mm fins trimmed back around the bosses, an oil gutter, a sump with a flush drain, M8 cap screws (ISO 4762)
  into blind taps, and M16x1.5 plugs. Bearing seats, taps and the plug print undersize with 0.5 mm stock. Bores
  have teardrop crowns and no face overhangs past 45 deg. `--report` compares them: 2.7x lighter (1.91 vs
  5.16 kg) and 2.5x the thermal rating (13.4 vs 5.3 kW). The heat balance is ISO/TR 14179 with Churchill-Chu and
  Bar-Cohen-Rohsenow convection and fin efficiency; losses use Ohlendorf mesh loss plus SKF bearing and seal
  losses. The gears are rated to simplified ISO 6336 and the seats deflect 6.0 um against a 7.9 um limit. The
  report says the 6204 input bearing limits the gearbox to 5.4 kW until larger bearings are fitted. `--render`
  writes a headless path-traced image. `Tests/test_example_mechanical_assembly.py` (S1-S12) adds the gear
  undercut, interfaces and stock, overhang, islands, minimum wall, sealed pockets, the comparison with the cast
  housing, and Lipschitz checks.
- **The conformal cooling example is now a real tool against a named baseline.** The core insert
  (`Examples/Advanced/example_conformal_cooling.py`) is printed in maraging steel 1.2709 for a 2.5 mm PP tray and
  compared with the machined H13 insert it replaces, which has two baffled wells fed by drillings and the same holes
  and ports. `compare()` / `--report` solves steady, cycle-averaged 3D conduction at 1 mm cells on the voxelised SDFs,
  with Dittus-Boelter films, Churchill friction plus 3-K fittings, and the standard cooling-time formula set by the
  hottest surface point. Result: 3.7x less surface temperature spread under the plastic (9.6 K vs 35.6 K), a hottest
  spot of 46.6 C vs 78.6 C, a 1.33x shorter cycle (15.4 s vs 20.5 s) and a 1.79 bar pressure drop at 4 L/min. The
  channel is a single 6-turn spiral 7 mm under the surface, with a Ø4.1 teardrop bore and a 50 deg crown drawn in
  true offsets from its path, so the crown points up round the fillet too. It drops down the axis to the outlet. The
  interfaces come from the tables: G1/8 ports with spot faces, M8 tapped from the back, Ø8 H7 dowels and Ø3 H7
  ejector holes. All are printed undersize; `machined=False` gives the part as printed and `--stl` exports it. The
  gyroid sits under a 50 deg roof and drains through two Ø5 holes. `--render out.png` path-traces the cutaway
  headless. Measured Lipschitz constant 1.09 (declared 1.2). The suite
  `example_conformal_cooling` is replaced by `conformal_cooling` (`Tests/test_conformal_cooling.py`, S1-S10, about
  1 min): parity, bounds, one water volume from port to port with 2 mm of steel to every other void, fits, undersize
  holes, face overhangs, a voxel island scan, no sealed pockets, gyroid sheet thickness, the 2x headline and Lipschitz.
- **`Advanced/example_pipe_engineering.py` is now a printed distribution header.** A DN50 PN16 cooling-water header,
  one inlet to three DN25 outlets, printed in one piece in 316L, beside the fabricated header it replaces (Sch 40 run,
  welded cap, three set-on branches with weld-neck flanges: nine welds). Same EN 1092-1 flanges in the same places;
  inside, 50 deg swept laterals, a run that narrows after each branch, and the last outlet as the run turning up
  (no dead end). A Darcy / 3-K model (Churchill 1977, Darby 2001, Crane TP-410) gives 2.3-3.9x less pressure lost to
  every outlet. Printable standing as installed with no supports: teardrop bores, a keel on a windowed web, flanges
  on 45 deg chins and cones, gasket faces with 1 mm stock and tapped holes printed undersize. Each header is one
  `CustomSDF`; `--render` path-traces it headlessly, `--stl` exports it. New suite `pipe_engineering`
  (`Tests/test_pipe_engineering.py`): NumPy = WGSL, one sealed circuit with 3 mm walls, the flange interfaces, no face
  over 45 deg, no islands, no sealed pockets, the 2x headline, Lipschitz, bounds. The five-piece example becomes
  `Basic/example_pipe_fittings.py` (four pieces, the manifold dropped) and its suite `example_pipe_fittings`.
- **The mesh lattice and mould example is ported to `CustomSDF` (plan step 6).** The lattice bunny, drag and
  cope (`Examples/Advanced/example_mesh_lattice_mould.py`) are written in WGSL plus NumPy and read the imported
  bunny as their input (`sdf_inputs`), with no Taichi. With one shared bunny, the port matches the old Taichi
  geometry to 5e-5 mm, which is the mesh grid's own f32 interpolation. (Two imports of the same STL differ by
  3e-4 mm, so the voxeliser isn't bit-deterministic.) New suite `example_mesh_lattice_mould`
  (`Tests/test_example_mesh_lattice_mould.py`): NumPy = WGSL, bounds, the skin, lattice, powder holes and
  cutaway, and the mould's cavity, block, parting plane, keys, sprue and vents.
- **A `CustomSDF` can read other shapes' distances (plan step 6).** `sdf_inputs()` lists them (GeometryObjects or
  IR nodes, in the object's frame). In WGSL `PFX_in0(q)`, `PFX_in1(q)`, ... are their distances at any point,
  callable from `HELPERS` too, and `sdf_numpy(p, k, in0, ...)` gets one function per input. Underneath, the
  `Custom` IR node has an `inputs` tuple of child nodes, and an IR `CHILDREN` field may now hold a tuple of
  nodes. The inputs' params stay live and come after the node's own in the buffer. The bake and scene-field
  passes reach inside. This is what the mesh lattice and mould example needs: a skin and a graded Gyroid built
  from the imported mesh's distance. `Tests/test_custom_sdf.py` C8: a library input, a nested `CustomSDF`
  and a mesh input, NumPy = WGSL, live input params, placement.
- **The gearbox example is ported to `CustomSDF` (plan step 6).** Every part of
  `Examples/Advanced/example_mechanical_assembly.py` is written in WGSL plus NumPy, with no Taichi (the bolt and
  plug threads stay `Thread` primitives). The port matches the old Taichi geometry to 1e-5, except where the old
  one was wrong: the gear flanks use a stable form of the involute (the old f32 one was noisy to 1e-4), the housing
  no longer bulges 1.25 mm below the bed, its bounds take in the flange, and the lid's bounds no longer clip the
  wheel's hump. New suite `example_mechanical_assembly` (`Tests/test_example_mechanical_assembly.py`): NumPy =
  WGSL, bounds, the gears, no overlaps, lid and housing line up, the threads.
- **The AM showcase is ported to `CustomSDF` (plan step 6).** Its four parts
  (`Examples/Advanced/example_am_showcase.py`) are written in WGSL plus NumPy, with no Taichi. The port matches the
  old Taichi geometry to 5e-6. `Tests/test_example_am_showcase.py` evaluates on WGSL (NumPy without wgpu) and
  checks NumPy = WGSL.
- **The conformal cooling example is ported to `CustomSDF` (plan step 6).** The core insert, graded gyroid,
  coolant, fittings and moulding (`Examples/Advanced/example_conformal_cooling.py`) are written in WGSL plus NumPy,
  with the design's dimensions as WGSL constants, and no Taichi. The port matches the old Taichi geometry to 6e-6.
  New suite `example_conformal_cooling` (`Tests/test_example_conformal_cooling.py`): NumPy = WGSL, bounds, the
  water where the circuit is, no overlaps, the cutaway.
- **The coral vent example is ported to `CustomSDF` (plan step 6).** Its parts
  (`Examples/Advanced/example_coral_vent.py`) are written in WGSL plus NumPy, with no Taichi. The port matches the
  old Taichi geometry to 8e-6, except at the plane where the budding core hands over to the transition: the old
  field jumped there, and the two now overlap by 1 mm so it is continuous. `Tests/test_coral_vent.py` evaluates on
  WGSL (NumPy without wgpu) and checks NumPy = WGSL.
- **The organic micromixer example is ported to `CustomSDF` (plan step 6).** Its two branching trees, the
  mixing channel and the chip (`Examples/Advanced/example_organic_mixer.py`) are written in WGSL plus NumPy, with
  no Taichi. The port matches the old Taichi geometry to 6e-7. New suite `example_organic_mixer`
  (`Tests/test_example_organic_mixer.py`): NumPy = WGSL, bounds, ports, layers and slots where the design puts
  them, no overlaps, the slots tile the channel edge.
- **The pipe engineering example is ported to `CustomSDF` (plan step 6).** Its five pieces of pipework
  (`Examples/Advanced/example_pipe_engineering.py`) are written in WGSL plus NumPy, with the design's dimensions as
  WGSL constants, and no Taichi. The port matches the old (f32) Taichi geometry to 1e-4 mm, its rounding on a 2 m layout. New suite
  `example_pipe_engineering` (`Tests/test_example_pipe_engineering.py`): NumPy = WGSL, bounds, bores open and walls
  solid, no overlaps, the engineering checks.
- **The coral cores example moves from Advanced to Basic (`Examples/Basic/example_coral_cores.py`), with a spec'd
  test.** Advanced examples have to beat a conventional part by at least 2x on a modelled metric, and these cores,
  modelled as oil coolers against a 1/4"-tube shell-and-tube in the same envelope, don't. Model: Shah & London laminar
  developing flow with apparent friction, epsilon-NTU, TEMA fouling. The vortex labyrinth came out about 7x worse
  (UA ~5.6 vs ~39 W/K, with passages no finer than ~12 mm hydraulic diameter in its 48 mm disc). The budding core,
  tuned to 256 Murray channels in a square shell, came out about 1.4x better per volume against a Kern-method baseline,
  and about 2x only with a Bell-Delaware derate. Unchanged otherwise, it stays as the `EvolvingSection` feature demo.
  New `Tests/test_coral_cores.py` (suite `coral_cores`): WGSL/NumPy parity, pieces per fluid per station, wall
  thickness and lean, a voxel island scan, no sealed pockets, partition, and the distance bound against an EDT.
  `example_coral_vent.py`, `test_coral_vent.py`, `test_evolving_section.py` and `Renders/generate_coral_renders.py`
  import it from its new place.

- **The gyroid heat exchanger example is ported to `CustomSDF` and brought up to the manifold's bar.** Hot fluid,
  cold fluid, wall and housing are four `CustomSDF`s whose WGSL and NumPy come from one Python formula, so they
  agree to about 1e-5. The parts print as they stand, with no support. Outside faces are at 50-55 deg, bores have
  teardrop crowns, and the layer scan finds no islands and no overhang wider than 2 mm. Port ownership no
  longer biases the gyroid (sweeping it through its levels left blobs whose walls hung in the air): in each cold
  header the hot channels turn cold, but the sheets stay as fins behind a 0.8 mm plate, and each hot port owns the
  end of its dome beyond a steep plane. The ports are G1/2 and G3/8 threads (ISO 228-1, ISO 1179-1 spot faces),
  printed full form: a right-hand Whitworth groove (55 deg, rounded crest and root) cut into the housing only, so
  the fluids stop inside the minor diameter. The horizontal hot threads keep a teardrop crown that stops 2 mm inside
  the face, so the seal face stays whole. The faces have 0.5 mm of machining stock, and four M5 counterbores bolt the
  part down from above.
  `--report` compares it with a compact 316L shell-and-tube exchanger on the same duty. The gyroid uses Wakao &
  Kaguei plus Ergun; the baseline uses Hausen or Gnielinski for the tubes and Kern for the shell. At equal pumping
  power it gives 5.1x the UA per kilogram, or 2.3x with the gyroid's heat transfer halved and its pressure drop
  doubled. `--render` path-traces it headlessly. `Tests/test_heat_exchanger.py` (suite `heat_exchanger`, S1-S13)
  replaces `test_heat_exchanger_geometry.py` and `measure_hx_support.py`.
- **The fractal mixer example is ported to `CustomSDF` and made smaller and more aggressive (plan step 6).** Its
  chamber and cartridge block are `CustomSDF`s (WGSL plus NumPy, no Taichi); the cartridge is that block minus the
  two trees and the chamber, built with `subtraction(..., k=0)`. The port matches the old Taichi geometry to 2e-6.
  The default design now has 5 levels (32 jets per bank, 64 in all), a 1.6 mm slot, a 24 mm tree width and an 8 mm
  outlet: the cartridge goes from 57 x 76 x 36 mm to 41 x 62 x 28 mm, the lamination half-width from 3.1 to 1.5 mm
  (diffusive mixing about 4x faster) and the residence time from 107 s to 31 s. `Tests/test_fractal_mixer.py` now
  uses `evaluate()` instead of a Taichi kernel.
- **User shapes without Taichi: `CustomSDF` and the `Custom` IR node (plan step 6).** A `direct_sdf` class no
  longer has to be a `@ti.func`. Subclass `fluidform.CustomSDF`, set `WGSL` (the body of
  `fn(p: vec3<f32>, b: u32) -> f32`, with the parameters as `k[i]`) and optional `HELPERS`, and write `sdf_params()`,
  `sdf_numpy(p, k)` and `sdf_bounds()`. The shape is exact (no bake), its parameters are live (changing one never
  recompiles), IR operators (twist, offset, smooth union...) compose on top, and the mesh export, voxelizer,
  `closest_point` and `evaluate()` all use it. `EXACT = True` says the field is the true distance outside the solid,
  which lets a smooth union get a bounding box; `LIPSCHITZ` feeds the safety analyses. It has no Taichi or Slang
  form, so a scene that also holds an unported `Native` object still needs the Taichi fallbacks for the Taichi-only
  paths; port a whole example at once. The 13 examples are ported in later PRs.

- **The backdrop and the light it casts are separate (#255).** Classic's path-traced scenes washed out because the
  pale camera-visible backdrop doubled as an emitting dome: every escaped bounce and the ambient term read it at
  full strength, plus a 0.4 skylight on top (about 1.28 per channel), and ACES saturated. Now `background()` is
  what the camera sees (no skylight added), and escaped bounces and the ambient term read `light_background()`:
  the colour background scaled by `Scene.light_env_scale` (theme key `light_env`; an HDRI is unscaled) plus the
  skylight. A path that has only refracted still sees the backdrop, so glass in front of it reads true. Classic
  sets `light_env` 0.15 and cuts its skylight 0.4 to 0.12: on the test spheres the pixels above 0.9 luminance fall
  from 96% to under 2%, and copper reads as copper. New `Scene.set_light_env` and `Scene.set_exposure` (a
  multiplier before the tonemap; an Exposure section on the Lighting tab). Other themes are unchanged
  (`light_env` 1.0) apart from the camera-visible background losing the skylight. The WGSL environment rows gain
  a fifth fixed row, so the lights start at row 5.

---

## 0.3.0 (14 November 2026)

WGSL is the only renderer. Breaking for code that reached into Taichi's renderer: `backend="taichi"` raises, `set_render_tier` only warns (removed in 0.4), `rt_enabled` (property), `relaxed_tracing` and `set_render_mode` are gone, and a scene the WGSL renderer can't draw (a `direct_sdf` part with no bounds to bake) raises instead of opening the old window. `direct_sdf` parts are drawn from a baked grid, so approximate to one grid cell, until the `Custom` IR node lands. Taichi is still a dependency (removed in 0.4).

- **Taichi is no longer a renderer (plan step 4).** `scene_renderer.py` drops from 9,584 to about 5,970 lines:
  the 16 render kernels (visibility, the path and motion kernels, the overlay composites, the tonemaps, the
  overhang and feature overlays), the shading and ray-BVH helpers only they called, the G-buffer and
  accumulation fields, the boot-screen kernel hooks, `compile_profile`, `set_render_mode`, `rt_enabled` (the
  property; the constructor argument is accepted and ignored) and `relaxed_tracing`. `Scene.ray_cast` now
  sphere-traces on the WGSL scene (`WgslScene.trace_ray`); a hit on a baked grid is resolved to its object.
  The Render tab loses the tier choice. What stays in Taichi is the `.SDF` evaluation behind the grid bake,
  `closest_point`, the voxeliser and marching cubes (plan steps 5-9). The WGSL path tracer is the only backend: a window
  that can't open it (no wgpu adapter, rendercanvas or glfw) and a scene it can't draw (a `direct_sdf` part with no
  bounds to bake over) now raise with the reason, where they used to open Taichi's GGUI window. `Scene(backend="taichi")`
  raises, `FLUIDFORM_BACKEND=taichi` is ignored with a warning, `Scene.render_image` needs wgpu, and a headless scene
  that can't render raises on its first render (building, exporting and voxelising it need no wgpu).
  `Scene.set_render_tier` is a deprecated no-op that warns (removed in 0.4). The Build tab no longer switches
  tier. The reference image (`import_reference_image`, the Reference tab) is blended in by the WGSL window's present
  pass, under the panel, in the same box as before (`Scene.reference_box`); `render_image` does not draw it. Picking
  on a scene with the SDF cache on works again: a hit on the baked grid is resolved to the object whose surface is
  there (it found no object before). Tests: the suites that pinned the removed kernels retire (`ibl`, `ray_bvh`, `nee_mis`,
  `issue61_precompile_ir_dedup`, the shadow half of `shadow_grid_fallback`, the Taichi BVH half of
  `certified_bounds`, `issue89` R6) and `ray_cast` gets `Tests/test_ray_cast.py`.
- **Tests: ten suites re-pointed to the WGSL renderer and the Taichi render suites retired (plan step 3c).**
  `refimage_srgb`, `scene_undo`, `scene_object_helpers`, `issue101_glass_see_through`, `issue26_slice_contour_gradient`,
  `fluid_sdf`, `issue135_overhang_colour_bar` and `issue98_printability_controls` render through
  `Scene.render_image(backend="wgsl")` (or the WGSL `trace`). 17 suites and 6 benches that tested Taichi's kernels
  (mode switching, RT convergence, the visibility and shading passes, the compile budgets, the LOD diagnostics, relaxed
  tracing, the direct SDF cache, the IR render checks) are deleted, with the mapping in
  `Docs/plans/3c_test_mapping.md`. New checks where WGSL had a hole: a pick after the camera moves (`wgsl_viewer` V4)
  and a Whitworth thread case (`sdf_ir_nodes`).
- **Tests: the WGSL suites no longer use Taichi's renderer as their reference (plan step 3c).** NumPy formulas,
  a brute-force march and analytic references replace it in `wgsl_editor`, `wgsl_grid`, `wgsl_hdri`, `wgsl_path`,
  `wgsl_refs`, `wgsl_viewer`, `wgsl_bake`, `wgsl_printability`, `sdf_ir_wgsl` and `sdf_ir_wgsl_scene`; the golden
  harness is WGSL only (`SceneSpec.renderer`, `order_sensitive` and the Taichi `render_scene` are gone).
- **`Thread` docs corrected for `external=False`.** The docstring and wiki said to subtract an internal thread to
  tap a hole; its field is the nut form (solid outside the bore), so subtracting it keeps only the plug. They now say
  to subtract an ordinary external `Thread` (as `example_threads.py` does) or intersect with the internal form.
  No behaviour change.
- **`set_sdf_bounds` is the WGSL bake's box.** A `direct_sdf` class with no `grid_min`/`grid_max` or
  `bounds_min`/`bounds_max` used to be refused by the WGSL window (and fall back to Taichi); if it has declared a
  world box with `set_sdf_bounds`, that box is baked over (the attribute boxes still win; the declaration is
  dropped when the object moves or its SDF changes). `Tests/test_wgsl_bake.py` B9.
- **Tests: WGSL coverage ahead of retiring Taichi's suites (plan step 3c).** New `wgsl_march` (a roughened sphere
  and a close-up Box-Gyroid against a brute-force march); `wgsl_path` P6-P8 (tone map finite and in [0, 1], the
  build plate and every theme through `Scene.render_image`); `thread_external` and `thread_internal` goldens.
  The retirement map is `Docs/plans/3c_test_mapping.md`.
- **Glass keeps its tint where it overlaps an opaque part (WGSL).** Glass is tinted when a ray leaves it,
  and a ray that met an opaque surface first was never tinted. Two baked `direct_sdf` parts that touch (a
  fluid in a channel of the printed body) overlap by a fraction of a cell, since trilinear samples shrink the
  thin channel and grow the solid round it, so a glass fluid drew pale: about 87% of a test rod's blue was
  lost. The path tracer and the window's glass shading now carry the tint of the glass a ray is in, and apply
  it at an opaque hit inside it. Exactly fitting parts render as before. `Tests/test_wgsl_bake.py` B8.
- **The scramjet example is removed** (`Advanced/example_scramjet_injector.py` and its suite,
  `scramjet_injector`). `PlanarFractal`'s tests (P1-P4) move to `Tests/test_fractal_manifold.py`; the
  organic micromixer still uses it.
- **Headless scenes render on WGSL.** `Scene(headless=True).render()` ran Taichi's pipeline; it now runs
  the WGSL path tracer, as the window does, through a `Viewer` with no OS window
  (`viewer.HeadlessWindow`), made on the first `render()`, `precompile()` or pick. Each `render()`
  accumulates samples; the new `Scene.frame_image()` reads the frame back as float32 (H, W, 3), top row
  first. A script's edits (objects, materials, lights) reach the next frame, and setting `res` resizes the
  render. `FLUIDFORM_BACKEND=taichi` or `backend="taichi"` keeps Taichi; with no wgpu adapter, or a
  `direct_sdf` part with no box, a headless scene falls back to Taichi (`backend="wgsl"` raises instead).
  `Tests/test_wgsl_headless.py`.
- **`direct_sdf` classes draw in the WGSL window.** A Taichi-only part is baked into a distance grid
  (`fluidform/ir/bake.py`): sampled once by its Taichi SDF over its bounds (or the object's
  `grid_min`/`grid_max`, `bounds_min`/`bounds_max`), the box tightened to the surface first, 8M samples a
  part. Operators and CSG with library shapes around it stay exact. The 13 advanced examples that opened
  the Taichi window now open the WGSL one; only a `direct_sdf` part with no box at all still falls back.
  The heat exchanger example initialises Taichi in `__main__` again. A class's `get_material(p)`
  override (the micromixer's CFD colouring) is baked too:
  `bake.paint` samples it on Taichi over the part's box (64³ by default) and the WGSL renderer interpolates
  the material (`wgsl_scene.VolumePaint`); before this the WGSL window drew such a part in its base material.
  `Tests/test_wgsl_bake.py`.
- **A Scene's field draws in the WGSL window.** A field-driven lattice (`set_field_driven`,
  `set_field_type_driven`) lowers to the new `FieldThickness` / `FieldBlend` IR nodes, which the scene gives
  its `PointCloudField` while the Field tab's Geometry Influence is on (`ir/scene_field.py`); on NumPy,
  Taichi and WGSL they match `Scene.rendered_sdf` to 1e-5. The window follows the Field tab (strength without
  a recompile) and `update_field` (`PointCloudField.version`), Show Volumetric draws the field's heat map
  over the scene, and exports sample the driven lattice. As in Taichi's renderer, the shell and the grid
  lattice ignore the field. With no scene field a field-driven lattice is now the stripped lattice, as the
  renderer always drew it (the IR had made a `+10` skeletal lattice a sheet). Every scene in the examples now
  opens the WGSL window. `Tests/test_wgsl_field.py`.
- **The WGSL path tracer marches as far as the scene reaches.** `t_max` was a fixed 1000 units, so a scene
  seen from farther away (the 2 m pipe-engineering row) drew only its floor. `PathSession` and
  `path_trace` now default to `WgslScene.reach(cam)`, the farthest corner of any bounded object (at least
  1000), as Taichi clips its march to the scene's box; Ctrl+click picking uses it too.

---

## 0.2.0 (12 November 2026)

`pip install "fluidform @ git+https://github.com/ondatum-xyz/FluidForm@v0.2.0"`.

The window renders with WGSL on wgpu: a progressive path tracer that compiles in about a second, with
the controls panel, picking, the build volume and slices, HDRI, fluids and point clouds. Fluids
simulate on NumPy. `Scene.render_image()` / `save_image()` make headless images. Taichi stays a
dependency for this release (headless kernels, the Taichi window behind `backend="taichi"`, voxel
bakes); `Docs/plans/taichi_removal.md` lists what is left. New dependencies: `wgpu`, `rendercanvas`,
`glfw`. This section also holds everything since 0.1.1 (the `v0.1.2` tag added the EOS AlSi10Mg
material conditions without a version bump).

- **Every golden image is a WGSL render.** `SceneSpec.renderer` defaults to "wgsl" (128 samples, seed 0);
  the 34 goldens Taichi rendered were regenerated. 25 of the 33 old ones already matched within tolerance;
  the infills and `warp_twist_shear` were darker under WGSL (Taichi's coarse shadow march misses thin walls)
  and the old goldens carried 8-sample noise. `csg_subtract_intersect` now renders what its name says, box
  minus sphere intersected with a cylinder, as chained CSG on one object (its old Taichi closure had dropped
  the subtraction). Seeded per scene, no golden depends on the order scenes run in, so `mesh_bunny` is no
  longer order-sensitive. `test_wgsl_path` P4 checks the goldens against a render with another seed.
- **The Build tab's overlays in the WGSL window.** The overhang tint (`show_overhang`) and the
  minimum-feature tint (`check_min_feature`) are drawn on the camera ray's hit and blended over the
  displayed colour, as Taichi's `apply_overhang_overlay` / `apply_feature_overlay` do; the tab no longer
  switches render tiers for them. `Tests/test_wgsl_printability.py`.
- **Fluids simulate on NumPy and render in the WGSL window.** `FluidSystem`'s state is NumPy arrays
  (`positions`, `velocities`, `particle_colors`, `count`); `update` steps gravity, the floor, the box and the
  obstacle there, with the obstacle's distance from its IR (`GeometryObject.evaluate`, on the GPU past 20k
  particles), matching the Taichi kernel's result to 1e-4 over 40 steps. An obstacle only Taichi can evaluate
  (a class with a Taichi `SDF`) still steps in the kernel. `spawn_cube` takes a `seed` (`FluidSystem(seed=...)`)
  and stops at `max_particles`; new `set_particles(positions, velocities=None, colors=None)`. The Taichi fields
  (`pos`, `vel`, `colors`, `num_particles`, `grid`) are now a copy kept current while `taichi_mirror` is on (the
  default); write particles with `set_particles`, not into those fields. The WGSL window steps fluids each frame
  (pause, speed and the Fluid tab apply) with the copy off, and re-reads them into the scene only when they
  changed (`FluidSystem.version`), so a paused fluid converges. `example_fluid_gyroid`'s rig (collision, bed
  drag, pump) is NumPy too. Point clouds draw in the WGSL window as well, re-read when they change
  (`PointCloud.version`, bumped by `add_points`, `clear` and `load_from_numpy`). New suite `fluid_numpy`.
- **`Scene.render_image()` and `save_image()`: headless images without reaching into the renderer.**
  `render_image(samples=64, res=None, camera=None, bounces=None, seed=0, backend=None)` returns float32
  (H, W, 3), top row first, from the WGSL path tracer (any resolution, repeatable per seed) where it can draw
  the scene, else Taichi's (`backend="taichi"`, at the scene's `res`). `save_image(path, **kw)` writes it.
- **The window is the WGSL path tracer on wgpu (stage 4 and the default flip of
  `Docs/plans/taichi_removal.md`).** A windowed `Scene` opens a rendercanvas (glfw) window on the WGSL
  renderer's device (`fluidform/viewer.py`): `PathSession` renders progressively (a governed preview while the
  camera moves), `SceneSync` keeps it in step with the scene's objects, materials, lights, HDRI, build volume,
  slices and pick, and the controls panel and selection HUD rasterise on wgpu (`WgpuOverlay`) and blend over
  the picture as before (byte-identical outside the panel to Taichi's `set_image`, now tested). The window
  answers to the same `Camera.update` and panel code through GGUI's surface (`running`, `get_events`,
  `is_pressed`, `get_cursor_pos`), and adds what GGUI lacked: wheel zoom (wheel over the panel scrolls it) and
  resizing. Ctrl+click picks through a WGSL trace. `Scene.start()`, `precompile()`, `render()` and `show()`
  delegate to it, so example scripts are unchanged; the WGSL renderer compiles in about a second instead of
  Taichi's tens of seconds. `Scene(backend="taichi")` or `FLUIDFORM_BACKEND=taichi` keeps the GGUI window; a
  scene the WGSL renderer can't draw yet (a field, a `direct_sdf` part) opens it by
  itself, with a log line (without importing glfw, whose library next to Taichi's own GLFW crashes GGUI). Headless scenes are unchanged (Taichi). The Render tab shows the sample count and
  bounces in place of the Direct/Ray Traced dial, which the WGSL window doesn't need. `wgpu`, `rendercanvas` and
  `glfw` are now dependencies. `from_scene` reads the view without `sync_uniforms` (a Taichi field read costs
  2-15 ms on Metal): Python-side state every check, the Taichi-held parts (lights, slices, skylight, HDRI,
  reference visibility) after an edit in the tab that owns them, a key press, `set_skylight`/`load_hdri`, or
  every 2 s while the camera is still. New suite `wgsl_viewer`. Known: Taichi's wheel bundles its own GLFW,
  so macOS prints "Class GLFW... is implemented in both" at start-up (harmless; it goes with Taichi).

- **The WGSL renderer hides disabled objects and references, and colours the reference objects.**
  `WgslScene.set_hidden` (`from_scene` passes `enabled` and `show_references`) needs no rebuild or recompile;
  the Gizmo's axis colours and a RefImage's texture are mirrored as material paints (`AxesPaint`, `ImagePaint`).
  Fix: the clearcoat's Fresnel term clamps its `pow` base (lavapipe returns NaN for a negative one). New suite
  `wgsl_refs`.
- **The WGSL path tracer refines its hits and draws clearcoats.** A ray that steps across a surface closes in
  on it by secant steps, and a camera ray that runs out of steps within half a pixel of a surface hits it, as
  Taichi's path tracer does; `Material.coat` / `coat_roughness` are mirrored (direct light and the sampled coat
  reflection; MAE 0.0054 against Taichi). The `grid_offset_box` and `sdf_cache_composite` WGSL goldens were
  regenerated (one or two edge pixels; MAE 1e-5).
- **The WGSL renderer takes an HDRI.** `Environment.hdri` / `hdri_exposure` (read from `hdri_pixels` by
  `from_scene.wgsl_inputs`) light the sky, escaped rays and the ambient term as `Scene.sample_hdri` does;
  `PathSession.update(env=...)` swaps it. Within MAE 0.0015 of Taichi's path tracer. New suite `wgsl_hdri`.
- **The WGSL renderer draws the editor's view: build volume, slices, clip and pick.** `wgsl_scene.Editor`
  (`WgslScene.set_editor`, `PathSession.set_editor`, `from_scene.editor(scene)`) cuts every object by the
  active slice planes and, with `oob_mode` 0, the build volume, so hits, shadows and normals all see the cut;
  draws the volume's frame and floor, the slice planes and slice contours on the camera ray (matching Taichi's
  `composite_overlays` to MAE 1e-4); and tints the picked object on the display without restarting the
  accumulation. Compiled in only when used: a path sample without them costs what it did. New suite
  `wgsl_editor`.
- **Golden scenes for the baked grid, rendered by WGSL.** Six new goldens (`grid_offset_box`, `grid_shell_cut`,
  `grid_fillet_plate`, `grid_bool_two_material`, `sdf_cache_composite`, `grid_analytic_layer`) cover grid edits,
  the cache, materials of grid hits and the analytic layer. `SceneSpec` gains `sdf_cache`, `edit` and `renderer`;
  these goldens are the WGSL path tracer's (128 spp, seed 0, regenerable alone) because Taichi's grid render
  differs from its own analytic render (MAE 0.030 on a cached, unedited composite). `test_wgsl_path` ties them to
  Taichi: the cached composite through WGSL matches the Taichi `composite_three` golden (MAE 0.0051). No existing
  golden changed.
- **Fix: the WGSL path tracer could step through a grid solid.** Its `|d|` march now takes a sign change between
  steps as a hit (a metallic grid box rendered as a disc, rings on spheres). Analytic scenes are unchanged.
- **The WGSL renderer draws the scene's baked grid.** `WgslScene(trees, grid=scene_grid(scene),
  grid_store=scene.grid_store)` renders grid-edited and `sdf_cache` scenes: the grid is one more object, with
  Taichi's two modes (grid only, or with the analytic layer), the nearest object's material for a grid hit and
  voxel-wide grid normals. A cached, unedited scene path-traces as the analytic one; a shelled one is within
  MAE 0.008 of Taichi's grid render. `wgsl_run` now asks the adapter for its storage-buffer and buffer-size
  limits. New suite `wgsl_grid`.
- **The baked grid on the CPU: `Scene.grid_store`.** A `GridStore` holds the scene's SDF grid as a NumPy array
  for grid edits, booleans, exports and the WGSL renderer; `sdf_grid` stays the Taichi copy the render kernels
  read. A bake drops the CPU copy (read back on demand), an edit writes through, and a version count means the
  wgpu buffer (`GridStore.buffer`) is uploaded only after a change. An edit no longer reads the 64 MiB field
  back first. `wgsl_scene.SCENE_GRID_FN` is `sample_sdf_grid` in WGSL (agrees with Taichi to 3e-7); the WGSL
  renderer doesn't draw the grid yet (Docs/plans/baked_grid_wgsl.md).
- **Fix: a grid edit on a part resting on the plate could lose its underside on the CPU backend.** The grid's
  room past the build volume (#174) had no margin, so a fillet's grown surface sat exactly on the grid's bottom
  face and float rounding decided whether re-distancing saw it; the room now includes the usual 2-voxel margin.
- **CI runs locally.** `Tests/ci_local.sh` runs `ci.yml`'s package and test jobs (CPU backend, CI's skip
  tags) in venvs of its own, optionally the minimum-versions run (`--min`) and `gpu-metal.yml` (`--gpu`);
  `--head` tests the last commit in a throwaway worktree.
- **The WGSL window follows the window's size.** `PathSession.resize` reallocates the accumulation and display for a
  new size; `window_path.py` debounces size changes, maps surface to render pixels in the shader and keeps the
  panel layer at a fixed capacity.
- **WGSL path tracer: no resolution drop when the camera stops; per-tile primary-ray lists; a faster
  panel path.** A pixel now shows its own samples (the coarse passes used to show only the stride-aligned
  ones, a 4x4-block image right after a move) and a governed move's last frame is faded out into the
  accumulation. The camera ray uses per-tile leaf lists. `Fonts.width` is cached (Pillow's `getlength` was
  the panel's hottest call) and `Overlay.read_region` copies only the panel's pixels; the window spike
  reads no GPU buffer for its sample readout. Moving frames at 1920x1080 over 64 objects: 14 fps with
  Taichi's two full samples, 93-97 fps with `budget_ms=14`.
- **WGSL path tracer: frame governor, and any camera change restarts.** `PathSession(budget_ms=...)`
  renders a moving frame as one 1-bounce sample at the finest stride that fits the budget (measured,
  1 to 4), dropping the preview samples when the camera stops. A camera that differs from the last
  frame's now always restarts accumulation (a wheel zoom used to keep accumulating stale samples when the
  caller did not flag it as moving). The window spike's 26 fps was rendercanvas's default `max_fps=30`;
  the panel is only re-uploaded when it changes.
- **The WGSL path tracer has an interactive loop.** `WgslScene.session(...)` returns a
  `PathSession` whose accumulation, tone-mapped display and per-tile convergence stay on the GPU;
  `frame(cam, target)` follows `Scene.render`'s Ray Trace schedule (restart on a scene or camera
  change, two samples a frame while the camera moves, 4x4, 2x2 and full-resolution passes, adaptive
  skipping of converged 8x8 tiles, idle once everything has converged), kept in `ir/progressive.py`.
  4.3 ms per moving frame at 640x400 on Metal, 14 ms at 1280x800.
- **A path tracer on the WGSL backend.** `WgslScene.path_trace` renders what
  `Scene.render_raytrace_sample` does (jitter, diffuse global illumination, metal and glass
  scatter, Russian roulette, direct light with shadows, skylight) on the IR scene, with seeded
  per-pixel random streams. No bias against the committed goldens on plain-solid scenes; scenes
  with thin occluders differ because the Taichi shadow march is coarser (see `Docs/SDF_IR.md`,
  "Path tracing"). 256 samples at 256x256 take 0.1-1.2 s on Metal. Renderer parity, stage 3 of
  `Docs/plans/taichi_removal.md`; Taichi is still the renderer.
- **Grid edits (offset, shell, smoothen, fillet, booleans, filters) run without Taichi kernels.**
  `grid_ops` edits the baked grid as a NumPy array: re-distancing is jump flooding on the GPU
  (2.3 s for a smoothen against 7.6 s on Taichi CPU; SciPy fallback), the rest NumPy/SciPy.
  Against the Taichi kernels: offset, shell, median identical; gaussian/mean within 2e-5;
  booleans 5e-7; smoothen/fillet within 0.3 voxel. The 260 MB jump-flood fields are gone;
  booleans and resampling are about 3x slower than the kernels (NumPy lookup), to be moved
  to the GPU.
- **Mesh import voxelises without Taichi.** `MeshObject`'s exact-distance band and pseudonormal
  sign passes run as WGSL compute (NumPy fallback), and the exact distance transform that fills
  the rest of the grid is a three-pass GPU transform (scipy beyond 512 voxels per side). Same
  grids as the Taichi version (max difference 5e-5, no sign differences); a 82k-face mesh at 128³
  takes 0.3 s warm, a 256³ grid 0.6 s (2.0 s with scipy's transform). The six triangle fields and
  the scratch field are no longer allocated.
- **WGSL evaluation of more than 4.19M points.** `wgsl_run` dispatched one workgroup per 64
  points and a dispatch is limited to 65535 workgroups, so an export above ~160³ samples failed
  with a wgpu validation error. Evaluation now goes in chunks of 2M points.
- **Exports sample grid edits without a Taichi kernel.** `scene_sampling.sample_grid(rendered=True)`
  reads the baked grid (shell, offset, smoothen, booleans) with a NumPy port of the renderer's
  smoothstep-trilinear lookup, so mesh export and voxelisation of an edited scene no longer need
  `_sample_rendered`/`fill_voxel_grid`. The edits themselves are still computed by Taichi kernels;
  a scene that mixes edits with non-bakeable objects keeps the Taichi sampler.
- **`SceneVoxelizer` voxelises through the IR.** Solid, owner ids and colours come from
  `scene_sampling` with no Taichi fields or kernels (the same voxels as the Taichi path on
  the test scene; in overlaps the owner is the object with the lowest value). Grid edits and
  Native objects keep the Taichi kernels.
- **Printability analysis runs on NumPy.** `PrintabilityAnalyser` samples the scene through
  `scene_sampling` and classifies overhangs with a NumPy port of its Taichi kernel (same
  voxels and report on the test scenes); the Taichi fill kernel is the fallback for grid edits
  and Native objects.
- **STL/mesh export samples the scene without Taichi when it can.** `scene_sampling.sample_grid`
  evaluates the objects' IR trees on NumPy (small grids) or WGSL (large ones) and
  `MarchingCubes.mesh_scene` uses it, falling back to the Taichi kernels for grid
  edits and objects with a user `direct_sdf` part.
- **`GeometryObject.evaluate(points, backend="numpy"|"wgsl")`.** Samples an
  object's SDF through the IR without Taichi (float64 on NumPy, or on the GPU
  through wgpu); an object with a user `direct_sdf` part raises
  `NotImplementedError`. First step of the move off Taichi
  (`Docs/plans/taichi_removal.md`).
- **WGSL: no `pow()` of a negative base.** Schlick's Fresnel term and the
  cylindrical/spherical gyroid took `pow` of a value that rounding can push
  just below zero. Metal tolerated it; software Vulkan (lavapipe) returned NaN
  and a glass pixel rendered black.
- **Per-point step guard for twists about different axes (SDF IR).** A root
  stack of twists, about any axes, over a child with no warp is guarded per
  point: the point and the step's radius go through each twist in turn, so the
  guard follows the local stretch instead of the worst case over the bounds.
  Marching a ribbon twisted about x then y takes 53 steps per ray on average
  instead of 123 (`Tests/bench_sdf_ir_guard.py`). The field is unchanged
  except where the constant guard was far too short; twists under CSG and
  shears over twists keep the constant guard.
- **Fluid and section fixes found by the IR (issues #224, #225).**
  `EvolvingSection`'s own twist is now `section_twist` (the `twist=` argument
  is unchanged): the old `twist` attribute shadowed `GeometryObject.twist`,
  so `apply_twist` failed without IR routing. `FluidSystem`: the cell grid has
  an origin (`FluidSystem(origin=)`; default `(-20, 0, -20)` on a grid at least
  40 cells wide in x and z, else 0), so particles at negative coordinates now
  form a surface instead of being invisible; the far value is a lower bound on
  the distance to a particle rather than a flat 2.0, so sphere tracing can no
  longer step past a surface by more than the blend width; `SpatialHash.build`
  now runs its prefix sum serially (it was racing: wrong cell offsets in most
  builds on a multi-threaded CPU) and sorts each cell by particle index, so the
  order-dependent smooth union is repeatable. Rendered fluid surfaces are
  unchanged where they were correct; the far-field value near the blobs and the
  negative half of the box differ.
- **SDF IR phase 3: the renderer uses the IR (Docs/SDF_IR.md).** For
  IR-built objects (closures are unchanged): (1) a fully-IR object reads its
  values from `Scene.ir_params`, so moving/resizing a warped object renders
  after a sync with no recompile (it used to stay where it was baked);
  (2) its BVH leaf is bounded by the IR bounds of what was uploaded, so rays
  can be culled against it; (3) twisted/sheared fields are scaled by 1/L
  near the solid and replaced by the bounds distance away from it, which
  fixes tunnelling (17% of hits on thin twisted ribbons, now ~0); (4) CSG
  followed by a warp, chained CSG and composed operands render their whole
  SDF instead of the obj_buffer slot's base ∘ operand (the twist after a
  union was dropped; the other two raised at sync). Also fixed: undo's
  `del obj.SDF` left IR ops behind for the next CSG op to stack onto.
- **SDF IR phase 2: the operators build IR (Docs/SDF_IR.md).** `union`,
  `subtraction`, `intersection`, `apply_twist`, `apply_shear`, `as_surface`
  and `thicken` record IR ops instead of wrapping `.SDF` in closures;
  `obj.to_ir()` returns the tree, and `.SDF` is lowered from it with values
  baked in. Box, Sphere and Cartesian Gyroid bases become IR nodes; every
  other class (and tile/bend/pattern/roughen closures) becomes a `Native` node
  wrapping the same Taichi function as before. The resulting SDFs are bit-for-
  bit identical to the closures' (`Tests/test_sdf_ir_routing.py`); renderer
  dispatch and CSG bookkeeping are unchanged. `FLUIDFORM_IR=0` or
  `fluidform.ir.set_routing(False)` restores the closures. New IR nodes:
  `Shear`, `Shell`, `Native`.
- **SDF IR prototype (phase 1, Docs/SDF_IR.md).** `fluidform/ir/`: shapes as
  trees of immutable nodes (Sphere, Box, Gyroid, Transform, Twist,
  Union/Subtract/Intersect) with a NumPy reference evaluator, a cached Taichi
  lowering whose values live in a parameter field (changing them doesn't
  recompile; `specialize=True` bakes them in), and conservative bounds and
  Lipschitz constants derived from the tree. Agrees with the existing SDFs to
  under 1e-6 (`Tests/test_sdf_ir.py`); not used by the renderer yet. Finding:
  twisted SDFs overestimate distance (|∇| up to 1.3 in the tests).
- **Release prep: licence, public API, module names, library behaviour
  (roadmap Phases 1–2).** Licensed under Apache-2.0. Everything public is
  importable from `fluidform` itself (`from fluidform import Scene, Box,
  Gyroid`), resolved lazily so `import fluidform` doesn't import Taichi;
  `fluidform.api` stays as an alias. Modules renamed to lowercase
  (`scene_renderer`, `primitives`, `geometry_object`, `assets.library`, ...);
  the old CamelCase names still import through a finder in
  `fluidform/__init__.py` with a `DeprecationWarning`. Taichi is no longer
  initialised at import: `ensure_init()` runs on first construction of
  anything that allocates fields, and `fluidform.init(**ti_init_kwargs)` picks
  the backend. Library messages go through `logging.getLogger("fluidform")`
  instead of `print` (a windowed `Scene` attaches a console handler;
  `fluidform.enable_console_logging()` for scripts).
  `Scene.import_reference_image` raises `FileNotFoundError` instead of
  printing and returning.

- **Print check: flag features below a minimum size (#208).** New
  `FeatureSizeChecker(scene, min_feature_size)` in `Printability.py`
  voxelises the scene (resolution automatic, about three voxels across the
  minimum, or given) and reports walls thinner than the minimum and gaps
  narrower than it, as masks, connected regions (kind, voxel count, bounding
  box, approximate thickness), a printed summary and a CSV of the flagged
  voxels. It is a morphological opening by a ball of the minimum diameter on
  exact distance transforms (anisotropic voxels fine); convex edges and
  corners of thick parts are forgiven (`corner_tolerance`), and a part
  clipped by the grid is not flagged at the border. Accuracy is about one
  voxel; `resolution_ok` / `recommended_resolution` warn when the minimum is
  under two voxels. `check_grid(solid, gmin, cell)` runs on any boolean grid.
  `scene.check_min_feature(size)` runs it on the printed objects and tints the
  viewport (Direct quality): thin walls magenta, narrow gaps cyan
  (`Scene.apply_feature_overlay`, same G-buffer pass as the overhang overlay,
  no cost when off). The Build tab gains a Minimum Feature section (Min Size,
  Check, Show Flagged Features, readouts). New example
  `Examples/Basic/example_min_feature.py`. Tests: issue208.

- **Coral vent: shorter, with a side-mounted hot inlet (#191).** The vent is
  170 mm long instead of 260. The old length was set by the budding stage,
  not the glide: its walls lean steepest in the first splits, so budding now
  takes 17-68% of the length (`BUD`) and the glide 68-98% (`MORPH`); the
  steepest wall is 38° from the axis (the house limit is 40°). The hot
  channel no longer enters through the bottom face: it comes in through the
  side of the housing near the round end, through a short boss that stands
  clear above the round flange (which is untouched), crosses the cold
  annulus in its own wall, turns up on a 9 mm radius and joins the trunk.
  Everything faces down at 50° or more: the pipe is a hexagon section with a
  pointed roof and floor, the trunk's foot is a cone, and a thin web under
  the pipe stands on the bed (and on the flange past the skin). The pipe, wall and web take
  under 8% of the round inlet's area; the bottom face is cold-only. New
  `VentPart` keeps hot, wall and cold as separate direct-SDF parts that never
  overlap. Tests V10-V12: layer-by-layer printability (with a planted
  overhang), connectivity from the side port to all 64 outlets and from the
  round inlet to the rectangular outlet, no closed cells (with a planted
  one), the flange intact, the bed. Interleaved against the old file: cold
  start 9.3 s -> 11.3 s, warm 2.5 s -> 2.9 s, about 12% more per frame.
  The top frame's flat underside (an existing overhang) is outside this change.

- **Scramjet example: a more open air inlet (#193).** The lattice's graded
  gyroid is now wider-mouthed where the air enters: the wall shifts further
  towards the hydrogen (`AIR_OPEN` 0.35 -> 0.42) and thins over the same
  depth (`INLET_THIN`), so the air takes about 39% of the volume just under
  the top face instead of 31% (+26%) and the passages ease back to equal
  shares deeper in. The wall stays >= 0.4 mm (S15 now samples 2 mm under the
  face too; S19 pins the air share). Making the cells themselves bigger at
  the face was tried and dropped: the warp thins the wall to 0.3 mm.
- **Scramjet example: temperature-coloured airflow, a closer camera, a
  leaner compile (#193, stage 4 of 4).** Steel and saturated-blue hydrogen
  materials; `--air` colours the airflow per point by temperature (`FLAME`
  ramp: the recovery temperature at the inlet, cooled at the walls by the
  inner and outer jackets (`JACKET_COOL`, `JACKET_BL`) and across the lattice
  core, then `T_COMBUSTION` under the struts); `--rt` ray traces; the default
  camera is now a close cutaway of the core and struts (`--overview` for the
  whole engine). Both fuel fittings' bores now run straight up through the
  stub's top (they had a closed dome, a roof the layer test caught). The air
  part is a lean object with no hydrogen code, the strut, inlet, external and
  channel features sit in gating boxes, and the inlet's section is baked into
  2D fields. The airflow's burn-temperature blend had its edges reversed
  (everything rendered at the combustion colour); fixed. New suite check S23.
  Interleaved against the old example: cold start 4.2 s -> 9.0 s, warm start
  1.1 s -> 2.7 s, Direct 21 -> 38 ms/frame, Ray Trace cold compile 50 s ->
  134 s (20 -> 65 ms/sample). The new hardware (struts, fittings, inlet)
  costs that; baking it into local 3D grids is the next step if it matters.
- **Scramjet example: swept injector struts, a side fuel inlet, a flange
  and threaded fittings (#193, stage 3 of 4).** The 12 injector orifices are
  replaced by four struts across the combustor, 90° apart, each a 3.4 mm
  plate with a `PlanarFractal` inside it: a feed leaves the nozzle's layer A
  inside the cowl wall, runs down the strut at 63° and forks twice across
  the span into four vertical leaves that open on the trailing edge. A
  level trailing edge would bridge the span and a pointed one is a knife
  edge, so it rises at 55° from the centre-body: the strut's lowest point is
  on the wall and every layer of it grows from there. The leaves stay vertical
  (one perpendicular to a 55° edge is 35° from horizontal), so the edge cuts
  them at different heights: they pass different shares of the fuel (printed
  at startup). The on-axis bore's port on the bed face is gone: the fuel
  comes in through a threaded fitting on a flange at the nozzle exit, down
  its vertical bore and along a conduit rising 55° through the casing and
  across the nozzle in a swept pylon to the axis. The flange is a ring on the
  bed with eight bosses and vertical holes; a second threaded fitting taps
  layer B's foot. The threads are helical with a lower flank 55° from
  horizontal. The suite gains S21 and S22; S2-S5, S10 and S13 are adapted
  (S2c cuts the one series circuit at six stations, as before).

- **Scramjet example: gyroid wall jackets, a hairpin cowl, a wider air
  inlet (#193, stage 2 of 4).** The spike, cowl, combustor and nozzle
  walls are cooled by jackets: a layer of coolant behind a 0.8 mm skin
  with a gyroid sheet inside it (3.2 mm period, 0.45 mm sheets thickening
  to 0.65 mm at the lip, the throat and the injector station). The cavities
  are polygons of revolution baked into the meridional grid (WALL_T is now
  11.5 mm: skin, layer A, 0.8 mm septum, layer B, outer skin); only the
  gyroid sheet is evaluated in 3D. The circuit is now spike jacket ->
  inner header -> core -> outer header -> cowl layer A up -> a hairpin
  (the septum ends under a pointed chamber that joins A and B, just behind
  the lip) -> layer B down the whole cowl, combustor and nozzle -> 12
  crossover tubes at the nozzle exit -> the nozzle's layer A up -> 12
  injectors. A septum can only turn the coolant at its top (a free edge
  pointing down hangs in the air), so the nozzle exit turns through
  crossover tubes into a separate layer A. The sheet runs only in the
  uniform layers (not the roofs or the chamber), which keeps the jackets
  free of sealed pockets. The lattice core's air passages are now wider
  than the hydrogen's at the inlet face (the wall is shifted towards the
  hydrogen, easing off over 8 mm) so the air meets no sudden contraction.
  The estimate adds the combustor and nozzle load. The suite gains S2c
  (the circuit is one series: cutting it at any of six stations disconnects
  the port from every orifice), S19 and S20, and checks every jacket
  cavity's roof slope.

- **Scramjet example: a gyroid lattice precooler replaces the 12 vanes
  (#193, stage 1 of 4).** The precooler is now a slanted slab of gyroid
  lattice filling the straight annulus, its two faces cones 63° from
  horizontal. Air and hydrogen are the two sides of ONE gyroid field
  thresholded into air, wall and hydrogen (the "one field into parts"
  pattern of `example_heat_exchanger.py`). Hydrogen comes down the spike's
  12 channels into a ring header (a diamond section, sides 63° from
  horizontal) at the slab's bottom inner corner, climbs through the
  lattice against the air, and leaves through a second ring header at its
  top outer corner into the cowl's inner layer: the circuit order (spike ->
  precooler -> cowl -> injectors) is unchanged, now counter-flow. The grade
  is a smooth warp of the gyroid's coordinates (period 3 mm at the hot top
  face to 4 mm at the cold bottom, 0.55 mm walls), not a blend of two
  lattices, which left ~170 sealed pockets. A gyroid cut by a face that
  looks down ends in knife edges that no layer can support, so the bottom
  face is a solid cone with small holes: over its last 3 mm the air's side of
  the wall thickens, and hydrogen is capped to wall short of both faces.
  The headers' pockets in the duct have a 0.7 mm wall and open into the
  lattice only in a band at their widest, which keeps their roofs
  self-supporting. Closed cells are found by a scan of the core at build
  time and plugged (`_seal_closed_cells`, as `_Seal` in the heat exchanger).
  `precool_estimate` now takes the lattice's wetted area, fluid fractions
  and hydraulic diameter layer by layer from the gyroid itself, cuts the
  air's drop from the old 31 K to ~98 K (of a fuel-limited 313 K), and
  states the air-side pressure penalty: 65 duct dynamic heads, which chokes
  this duct (the printable face is an orifice plate). The suite gains S15-S18
  (the lattice's partition, 0.4 mm walls, one network per fluid, the grade,
  capped faces, the estimate against the voxelised lattice) and adapts S2,
  S5, S6, S10-S12 to the headers and the core.

- **Saved scenes keep their theme (#176).** `save_scene` read the
  background from the GPU uniforms, which are zero until the first render,
  so a scene saved straight after building wrote a black background, no
  gradient and no theme, and `load_scene` rebuilt it darker. It now saves
  `settings.theme`, `use_gradient`, and `background_color` only when one
  was set explicitly. Files written before this (zero background, no theme)
  load with the default Classic look. New suite
  `issue176_scene_theme_roundtrip`.

- **`export_step` writes STEP for everything (#175), and STEP files are
  now in millimetres.** For CSG parts, lattices and grid edits the
  "tessellated path" printed *STEP export not available via trimesh*,
  wrote a PLY instead, left `<name>.step.tmp.stl` behind and returned
  False. It now writes the marching-cubes mesh as B-rep solids (every
  triangle a planar face with shared edges, one solid per body, cavities
  as voids) via the new `StepWriter.write_mesh_step`, from the new
  `MarchingCubes.mesh_scene` (no temp file), and returns True only when a
  STEP file was written. Separately, every STEP file — analytic ones too —
  declared its length unit as `SI_UNIT($,.MILLI.)`, which isn't
  millimetres: CAD tools fell back to metres and opened FluidForm parts
  1000x too large. Fixed to `SI_UNIT(.MILLI.,.METRE.)`. Tessellated STEP
  is dense (a shelled cube at the default resolution 128 is 262k faces,
  ~200 MB) and slow to import; prefer STL for printing. New suite
  `issue175_step_tessellated` (OpenCascade read-back when OCP is
  installed).

- **Grid edits work on parts resting on the plate (#174).** The SDF grid
  was clamped to the build volume, so a part on the plate had no grid
  below it and an edit that grows the surface (fillet, offset+, shell,
  smoothen+) corrupted its underside: after `fillet(1.5)` the space under
  the part read as solid. The clamp is now widened by the edit's growth,
  so the grid reaches below the plate as far as the edit needs, and STL
  export of a grid edit samples the whole grid instead of clipping it to
  the build volume (a shelled part on the plate exports closed, its wall
  `thickness/2` below the plate). `example_grid_edits.py` no longer lifts
  its bracket 3 mm off the plate. New suite `issue174_grid_plate`.

- **Pyramid, Pipe and Octahedron: one exact SDF each (#172) — Pipe's
  rendered wall moves.** The GPU dispatch and each primitive's own `SDF()`
  disagreed; both now match brute-force ground truth.
  - `Pipe`: the dispatch treated `radius` as the outer radius. It is the
    **mean** (mid-wall) radius, as `Pipe.SDF`, `aabb_hint`, the wiki and
    the examples have it, so rendered/exported pipes grow outward by
    `thickness/2`.
  - `Pyramid`: `Pyramid.SDF` was a plane bound at twice the documented
    base; it now uses the dispatch's exact SDF (`base_size` = full side of
    the square base, so the rendered size is unchanged) and `aabb_hint` is
    tight. Both paths also gained the base face IQ's `sdPyramid` ignores:
    points under or just inside the base were up to 1.6 units off.
  - `Octahedron.SDF` compiles (it had a `return` inside a non-static `if`).
  New suite `issue172_primitive_sdfs`; `primitive_dispatch_parity` has no
  KNOWN exceptions left. Cold compile unchanged (3.4 vs 3.5 s, noise).

- **`RoundedCylinder` is now the size it says (#171) — existing scenes
  change.** It used IQ's sdRoundedCylinder verbatim, whose outer radius is
  `2*radius` and whose height grows by `2*rounding`:
  `RoundedCylinder(radius=3, rounding=1, height=8)` was 12 across and 10
  tall. `radius` and `height` are now the outer dimensions, with the
  rounding inset, in the primitive's `SDF`, the GPU dispatch (type 20) and
  `aabb_hint`. Scenes that compensated by halving `radius` should restore
  it. New suite `issue171_rounded_cylinder`; the `rounded_cylinder` golden
  was regenerated.

- **FluidForm declares its version on start-up.** The first `Scene` in a
  process, headless or windowed, prints
  `[FluidForm] FluidForm <version> · Taichi <version> · <backend>` to the
  console (under the ASCII banner when windowed), and the loading card
  shows `v<version>` beside the wordmark. The line comes from
  `fluidform.SceneRenderer.version_banner()`, which reads
  `fluidform.__version__`.

- **Spline construction ~90x faster (#178).** `Spline.__init__` built its
  Catmull-Rom spine, tangents, parallel-transport frames and BVH with
  Python-scope `ti.Vector` maths and wrote its fields one element at a
  time. It is now NumPy float64 (the uniform path evaluates every span x
  subdivision in one batch; adaptive subdivision stays recursive) with
  `from_numpy` uploads, after the first field write so a Spline is still
  one SNode tree (#94). Output is bit-identical to the old code on every
  case tested; `Tests/test_issue178_spline_numpy.py` (suite
  `issue178_spline_numpy`) pins it against a frozen copy of the old
  class in `Tests/_spline_reference.py`. `Sweep` gets the same speed-up.
  Metal, M-series, `offline_cache=False`, median of 3:

  | Case | Before | After |
  |---|---|---|
  | 80-pt open spline, subdivisions=40 (3,160 segments) | 17.1 s | 0.20 s |
  | 80-pt closed spline, subdivisions=40 (3,200 segments) | 18.1 s | 0.22 s |
  | `example_pipes.py` headless warm start | 3.7 s | 1.4 s |
  | `example_pipes.py` headless cold start (cache off) | 15.2 s | 12.8 s |

- **Scramjet example redesigned: axisymmetric, hydrogen-precooled, printable
  as it stands.** `Advanced/example_scramjet_injector.py` replaces the
  rectangular duct with a round engine, axis along the build direction and
  nozzle exit on the bed. A 12° spike puts its lip on the Mach 6 conical
  shock (a Taylor-Maccoll solve at build time). It has an internal
  contraction, a precooler of 12 hollow vanes, an annular isolator and
  combustor round a full-length centre-body (so no tail cone hangs) and a
  plug nozzle. Hydrogen cools the spike and cowl walls and the captured
  air, then burns: it runs up the plug's axis, through a 12-way star, down
  the spike's skin, across the air inside each vane, up and over a pointed
  hairpin behind the lip, and out of 12 injectors at 30° to the axis. The
  12 paths are identical, so they're equal by symmetry. Channels are at
  least 55° from horizontal, vane undersides slope at 55°, there are no
  horizontal bores and nothing hangs. Three direct-SDF parts (airflow,
  hydrogen, structure), disjoint by construction and quarter-cut inside
  their SDFs. The axisymmetric polygons, the channel centreline and the
  vane outline are baked once into a 0.1 mm meridional grid and read back
  bilinearly. `precool_estimate` replaces `cooling_estimate`: the air's
  drop across the precooler (~30 K), the hydrogen's rise through spike,
  precooler and cowl (100 -> ~420 K), and the heat sink against the load
  (2.8x), every assumption stated. The `scramjet_injector` suite keeps
  `PlanarFractal`'s P1-P4 and replaces the example's checks: parts never
  overlap; hydrogen is connected port to all 12 orifices (centrelines and
  voxels); skins; airflow from the lip to the exit; layer-by-layer
  printability and no closed cells, each with a planted self-check; flat on
  the bed; bounds; the shock angle against NACA 1135. Cold startup 5.8 ->
  4.3 s; warm 1.0 -> 1.2 s (the bake); Direct frame time unchanged (~20 ms
  at 1280x720). No example uses `PlanarFractal` now.

- **Heat exchanger: no closed cells.** New test H15 voxelises the printed
  solid (housing + gyroid wall) at 0.2 mm and fails on any pocket of space
  that can't reach a port, i.e. would trap unfused powder or be dead
  volume to the flow; it checks itself on a planted void. It found three
  on main (16.9, 1.06 and 1.02 mm³). Fixed two ways: a `skin_band` (1.5 mm)
  where the gyroid fades to wall against the housing, filling the slivers
  that clipping the gyroid to the core cuts off; and a build-time seal
  (`_seal_closed_cells`) that scans the field and plugs any remaining
  pocket of either fluid that can't reach its own port with wall, so it
  holds for any dimensions (H15b checks a 5 mm-cell design; cell sizes
  5-9 mm, a narrower waist, smaller and longer cores all checked clean).
  Needs scipy (skipped with a warning without it). Cost: cold startup
  6.1 -> 7.9 s, warm 1.1 -> 2.4 s (the scan reruns each start), Ray Trace
  cold compile ~124 -> ~133 s; Direct frame time unchanged.

- **Heat exchanger: a real mounting plate.** The four eye lugs on thin
  bars are replaced by a frame the saddle feet stand on: a rounded rim
  round two lightening windows, beams along the bolt lines, and at each
  corner a raised boss counterbored for an M5 socket-head cap screw, with a
  gusset rising from it into the plenum's keel. The holes now sit outside
  the body's widest point, so the part bolts down from above (it used to
  need nuts underneath). Prints without support (H12 passes). The support
  measure (`Tests/measure_hx_support.py`, H13) now counts the mounting
  plate as part of the design rather than as support: cradle support is
  19,300 mm³. H6 and H14 are rewritten for the new mount. Cold startup
  5.9 -> 6.1 s.

- **New Basic example `example_fractal_manifold.py`**: one equal-path
  `FractalManifold` tree (16 tubes, 50° branches) that prints its
  generation radii and checks Murray's law at each split. 3.8 s cold.

- **New Basic example `example_evolving_section.py`**: one
  `TransitionSection` (round duct, 16 budded channels gliding to a
  rectangular grid as the envelope morphs to a rounded rectangle), wall and
  channels as two bands, cut lengthwise by a slice plane. 5.3 s cold.

- **AM showcase rebuilt as four direct-SDF parts** (one per material:
  skin, lattice core, steel bearing and shaft, black shield and screws),
  down from 17 objects. The skin is the part shrunk by its thickness, so
  one Gyroid fills plate, legs and the bearing housing, graded in closed
  form by distance to the loads (bearing seat, leg feet, bolts). It
  replaces the four Box-and-lattice CSG zones, the two lattice types and
  the PointCloudField (`Features/example_field_infill.py` still shows
  field driving). The bearing seat is round (was a truncated teardrop); the housing keeps its keel. Cold startup 40 s -> 9 s; the framing no longer crops the
  boss. New suite `example_am_showcase` probes the parts.

- **Four new Basic examples**, for capabilities that had none:
  `example_grid_edits.py` (fillet, grid boolean, shell on a baked scene),
  `example_printability.py` (overhang overlay, `PrintabilityAnalyser`,
  orientation search, support pillars), `example_export.py` (STL, exact
  STEP, JSON save and reload) and `example_slicing.py` (slice planes). New
  suite `example_basic_new` probes the first three. Found along the way,
  filed as #174 (grid edits on plate-resting parts), #175 (`export_step`
  tessellated path writes PLY) and #176 (`save_scene` drops the theme).

- **Cone renders correctly (GPU dispatch sign error).** The renderer's
  `_sdf_cone` computed `q - (k1 + k2 t)` where Inigo Quilez's sdCappedCone
  and `Cone.SDF` use `q - k1 + k2 t`, so every Cone drew as a ghost disc
  or a broken block. New suite `primitive_dispatch_parity` checks the
  dispatch against each primitive's own `SDF(p)` for every dispatched type;
  Pyramid, Pipe and Octahedron still disagree and are reported as known
  mismatches until fixed.

- **Basic examples: ten focused scripts, each framed by its own camera.**
  `example_glass_materials.py` is merged into materials and noise (it also
  shared one material between three objects, so the box's tint recoloured
  the spheres), `example_reference_image.py` into references (one
  `import_reference_image()` call), and `example_lens_refraction.py` moves
  to `Features/` (it needs Ray Trace mode and an 80 s first compile).
  `Advanced/example_fluid_gyroid.py` moves to `Features/` too. Reworked:
  primitives (20 pure primitives, no modifier row), lattices (a 3 x 4 grid
  with `start()`, no 20-object node-and-beam cage), noise (surface noise
  only; shear and twist live in transforms, warped gyroids in lattices) and
  transforms (adds `apply_bend`, and says correctly that twist, bend and
  shear pivot about the object's centre while patterns repeat about the
  origin). Every Basic example now sets a camera on its subject, uses
  `Scene(...).start()` unless it animates, and quotes measured startup
  times.

- **Basic pipes example: 56 s -> 16 s cold, 43 s -> 4.4 s warm.** Almost
  all of the old start was two 80-point `Spline`s (about 22 s each to
  build, every run); ten points make the same smooth coil. The example now
  teaches four ways to make a tube (`Pipe`, `Helix`, `Spline`, and
  `PipeNetworkBuilder`, which had no example) and drops the `Pipe ∩ Box`
  segments (a booleans topic) and `Sweep` (it stamps its profile once per
  path segment, so a ring profile comes out ribbed). The hollow Spline's
  inner curve now runs past both ends, so the tube is open rather than
  capped. Geometry is in `build_pipe_objects()`, probed by the new
  `example_pipes` suite.

- **Advanced examples framed so the subject reads.** `example_coral_vent.py`
  cut its lengthwise section on z = 0, which runs between two rows of the
  8 x 8 channel grid, so the section showed almost no hot channels; it now
  cuts through the row nearest the axis, from a camera that shows the whole
  vent and the outlet face. `example_scramjet_injector.py` now frames the
  whole flowpath, and hides the airflow by default: Direct mode drew its
  near-clear glass as an opaque slab over the panel and the injector tree
  (`--air` shows it; Direct frame 26.5 -> 21.5 ms). Cameras pulled back or
  re-aimed in `example_conformal_cooling.py`, `example_mesh_lattice_mould.py`
  and `example_fractal_mixer.py` (subject cropped) and
  `example_pipe_engineering.py` (now looks along the row). Startup lines
  re-measured; cold compile unchanged.

- **Examples docs match the files again.** `example_fractal_heat_exchanger.py`
  and `example_coral_heat_exchanger.py` (both removed earlier) are gone
  from Examples/README.md, wiki/Examples.md, Docs/ARCHITECTURE.md and
  wiki/Primitives.md. Their test suites imported the deleted modules and
  could not run: `fractal_heat_exchanger` is now `fractal_manifold`
  (`Tests/test_fractal_manifold.py`, the library checks F1–F4, F6, F7;
  the example's checks are dropped), and `coral_heat_exchanger` is removed.
  `Renders/generate_coral_renders.py` renders the cores only, and the two
  orphaned exchanger renders are deleted. Every startup time in the README
  and wiki is re-measured (headless, 1280x720, Metal, cold with
  `offline_cache=False`).

- **Structural optimisation, S1: materials and load cases (#114).** A new
  `fluidform.Physics`: `MechanicalMaterial` (E, ν, yield, density) with a
  library (PLA, PETG, PA12, AlSi10Mg, Ti-6Al-4V, 316L), assigned as
  `obj.mechanical`; and `LoadCase` with `FixedSupport`, `Force`,
  `Pressure` and `Gravity` on SDF regions, rasterised onto the nodes of a
  voxel grid (`VoxelGrid.from_voxelizer`) as nodal forces and fixed-DOF
  masks for the coming GPU solver (S2). Units mm, N, MPa. No solver yet.

- **Nine-cylinder radial engine example (#142).**
  `Examples/Advanced/example_radial_engine.py`: crankcase, nine cylinders
  with a graded gyroid cooling jacket (or fins, or one of each half),
  copper pipework snaking from every head to a manifold ring, prop shaft,
  base plate. Five `direct_sdf` parts, each folded into one 40-degree
  sector, so it starts in 7.5 s cold and 1 s warm.

- **One rocket engine example (#150).** `advanced_rocket_engine.py` is now
  the whole engine: an injector head (oxidiser dome, fuel plenum, 19
  coaxial elements, `Thread` AN fuel/oxidiser inlets and an NPT port)
  bolted with studs and an O-ring to a regeneratively cooled chamber and
  bell (copper liner, gyroid jacket graded densest at the throat,
  closeout, coolant manifolds), quarter-sectioned, with `--exploded` and a
  slow orbit. Each part is one `direct_sdf` object with the cutaway inside
  its SDF, so the scene is 10 objects, not 27: cold start 58 → 14 s and
  warm 37 → 1.2 s (headless, Metal). `example_injector_head.py` is removed;
  its thread survey lives in `Basic/example_threads.py` (#151).
  `build_engine(exploded=False, cut=True)` and the render script keep working.

---

## 0.1.1 (10 October 2026)

`pip install "fluidform @ git+https://github.com/ondatum-xyz/FluidForm@v0.1.1"`.

- **`fluidform.api` re-exports `MaterialsLibrary` and `Material`.** The
  material presets (aluminum, the glasses, ...) and the material struct were
  reachable only through `fluidform.Assets.Library`, an internal module;
  downstream code that needed a preset had to reach past the API surface.

- **Physics package removed; rocket example made standalone.**

FluidForm is an SDF geometry, rendering and export library; the rocket
propulsion analysis it carried is gone.

- **Direct glass is opaque again (reverses #146 / #101).** Direct is the
  low-cost tier: shade the first surface with a material tint and Fresnel
  environment reflection, then stop. Following up to four glass surfaces
  more than doubled the heat exchanger frame cost (28 → 61 ms at 960×540)
  and added ~0.95 s to cold compilation. Remove the glass-specific template
  argument, material flag and segment loop so glass and opaque scenes share
  one Direct kernel instance. The Ray Traced camera-motion preview uses
  the same opaque first-hit shading; progressive Ray Traced rendering keeps
  its existing refraction and transparency. Regression tests cover both
  tiers and material changes without another Direct compilation. The paired
  Metal benchmark now measures **61.64 → 26.97 ms** at 960×540 (56% less
  frame time); see `Docs/archive/DIRECT_GLASS_PERFORMANCE.md` (in git history).

- **New `TransitionSection` and example `Advanced/example_coral_vent.py`: a
  round coral core becomes a rectangular one.** A vent adapter: one channel
  buds into 64 filling a circle, the 64 glide to an 8 x 8 rectangular grid
  while the envelope morphs from a circle to a rounded rectangle. Channels
  are matched to sites by Hungarian assignment (least total squared move),
  so the straight paths never cross: the closest two channels get on the
  way is 2.04 mm wall to wall (2.4 mm at the start). Walls 0.72-0.82 mm,
  lean 35.5° at 260 mm, cold fluid one piece at every station. Needed a
  general **envelope shape**: a section can supply `envelope_dist(p, s)`
  (distance-like field and its rate) in place of a radius; `EvolvingSection`
  and `SectionStrip` use it, and `section_report` follows. The envelope is
  the circle and rounded rectangle blended by the move's progress and
  inflated by a tabulated, conservative curve so it always holds every
  channel. Bolted round flange and rectangular frame. Tests: `coral_vent`.
- **New `DiscSplittingSection`: budding that fills a circle** (`example_coral_cores.py disc`).
  `SplittingSection`'s channels sit on a grid and fill a rectangle, leaving
  the corners of a round skin empty; rotating the split direction per level
  doesn't help (measured: no better packing than the square grid), so this
  lays the 64 channels out by recursive equal-area bisection of the disc
  and buds along that hierarchy (every parent is the centroid of its two
  children). Same 2-way pointed crotches (prints axis-up), 1 -> 64
  channels, cold fluid one piece throughout, walls 0.64-0.86 mm, wall lean
  25° at 170 mm so the core is 120 mm. No folding is possible, so the field
  is the exact distance to all channels (loops at run time: 23 s -> 7.9 s
  cold compile for three bands). Test: S13 in `evolving_section`.
- **New examples `Advanced/example_fractal_mixer.py` and
  `Advanced/example_scramjet_injector.py`, and `PlanarFractal`.**
  `PlanarFractal` (in `fluidform.FractalManifold`) is the H-tree's flat
  cousin: a trunk forking in two `levels` times in one plane into
  `2**levels` leaf channels on a uniform pitch, Murray radii, a folded SDF
  that costs O(levels) with the level loop at run time; it matches a
  brute-force union of its segments to 5e-6 mm. The mixer: two staggered
  16-jet `FractalManifold` banks face each other across a lamination
  chamber in a clear cartridge, with a first-order jet-Reynolds and
  diffusive-mixing estimate. The scramjet: a flowpath with a fractal cooling
  panel in the top and bottom walls (hydrogen runs upstream), a pylon feed,
  and a `PlanarFractal` injector bar with 16 base orifices; `cut=` picks the
  section. What the tests caught: the coolant and injector fluids overlapped
  at the feed's end (they are one fluid: now stated), and the coolant port's
  bore stops flush with the skin, not through the collar. Tests:
  `fractal_mixer`, `scramjet_injector` (S2 walks every one of the 32
  panel channels from the port to its orifice).
- **EvolvingSection compile time cut about 3x, and two new growth rules.**
  The generators' loops (splitting levels, the maze's 3 x 3 cells, the
  labyrinth's trilinear corners) now run at runtime over per-level fields
  instead of unrolling with `ti.static`, and `level_distance` takes the
  caller's `F / |∇F|` (no second generator evaluation). Measured cold, with
  a fresh kernel cache: three maze bands 21.8 s -> 5.5 s, three labyrinth
  bands 18.1 -> 11.2 s, a budding band 6.1 -> 4.2 s, the default coral
  gallery ~110 s -> 34 s, and the maze exchanger's RT kernel ~7 min -> 112 s
  (labyrinth 198 s). `level_distance(p, s, i, d)` gained the `d` argument.
  New `ChainSection`: one channel buds into `arity**levels`, then every bud
  grows its own maze in its own cell (mirror-image mazes in the bud's folded
  frame); each fluid stays connected, it prints axis-up, it can't retract.
  `MazeSection` gains `straightness` and `grain`. Plain Truchet tilings were
  not added: their arcs close into loops, which breaks the one-piece-per-
  fluid guarantee that every other rule here keeps. Example:
  `example_coral_cores.py chain`. Tests: S3e, S12 in `evolving_section`.
- **Coral exchangers, continued.** New `MazeSection`: a spanning tree grows
  tip-first from a hub (and retracts, with `symmetric`), hot is a thickened
  tree and cold the maze walls, so both stay connected by construction;
  exact distance from a 3 x 3 cell lookup. `SplittingSection` gains
  `arity` 3/4 (kaleidoscopic folds), `symmetric` re-merge and pointed 2-way
  crotches (a rhombus web, so the arch over a split closes at a finite
  slope). New example `Advanced/example_coral_heat_exchanger.py`
  (`--core maze|labyrinth`): flat bottom cap with face-seal bores, 50°
  conical plenums onto coaxial or side-by-side stubs, housing from the grown
  fluid regions, core length sized for ≤ 40° wall lean. `example_coral_cores.py`
  gains the maze core and a `tri` option. What the tests caught: housing
  skin offsets capped the port stubs shut (lids; now clipped at the stub
  tops), 3-way splits seal off pockets of the cold fluid unless finished
  channels keep ≥ 2 walls + 0.4 mm between them, and merges are unprintable
  axis-up (hence no budding exchanger). Plenums must overlap the core by
  0.5 mm or the touching faces render a seam. Tests:
  `coral_heat_exchanger`, `evolving_section`.
- **New `fluidform.EvolvingSection` and example `Advanced/example_coral_cores.py`.**
  Solids whose cross-section evolves continuously along an axis, from
  pluggable 2D section generators: `SplittingSection` (a channel budding
  into `2**levels`, folded like `FractalManifold`, Murray radii) and
  `FingeringSection` (a two-fluid interface twisted by nested vortex twist
  maps, so each fluid stays one connected region in every section). Walls
  are offsets in the section, so they're the stated thickness in every
  printed layer. `FingeringSection`'s field is only distance-like right at
  the interface (the naive estimate overshot by up to 245 mm), so it bakes
  exact in-section distances to its wall faces; against EDT ground truth no
  part overshoots by more than 0.1 mm (`Tests/test_evolving_section.py`,
  suite `evolving_section`). The example's section report caught, and the
  core lengths now avoid, walls leaning up to 62° from the axis (unprintable
  axis-up) at the original 110 mm length.
- **New `fluidform.FractalManifold` and example
  `Advanced/example_fractal_heat_exchanger.py`.** `FractalManifold` is a
  `direct_sdf` branching manifold: an inlet bifurcating `levels` times into
  `2**levels` tubes (optionally mirrored into a collector), lengths shrinking
  by 2^-1/2 per level (equal path lengths, tubes on a uniform grid) and radii
  by Murray's law. Its SDF folds space across each level's mirror plane, so
  it evaluates `levels + 2` capsules instead of `2**(levels+1)`; with
  blending off it matches a brute-force union to 1e-5 mm. The example wraps
  a 6-level, 64-tube tree in a wall, a shell-side cold fluid and a printable
  housing, and prints a laminar estimate (17 Pa at 1 L/min, against 245 Pa
  for a uniform-diameter tree of the same volume). Tests:
  `Tests/test_fractal_heat_exchanger.py` (suite `fractal_heat_exchanger`),
  including a layer-by-layer support check that caught, and led to
  replacing, a hip roof whose corner edges overhung at 40°.
- **New example `Basic/example_threads.py` (#151).** A short introduction to
  the `Thread` primitive: one external thread per standard family, a tapped
  hole cut by CSG with a matching bolt, and a tilted thread via `orientation=`.
- **New example `Advanced/example_pipe_engineering.py` (#123).** Engineering
  pipework rather than a primitive tour: a DN50 manifold with DN25 tees
  (weld fillets outside, bores subtracted after the union) and a 1.5D
  long-radius elbow, a DN50 / PN16 weld-neck flanged spool, a copper coil in
  a DN150 shell, a round-to-rectangular duct with a bend, and a DN250 vessel
  with a DN50 nozzle, reinforcement pad and saddles. Sectioned with slice 0
  at z = 0 so the bores show, and prints Barlow wall checks and a simplified
  nozzle area-replacement check. `Basic/example_pipes.py` is unchanged.
- **Removed `fluidform/Physics/`** (about 4,300 lines): gas models, isentropic
  flow, shock relations, Bartz heat transfer, pipe hydraulics and injector
  sizing, combustion (`PropellantThermo`, `CombustionCEA`), Rao nozzle
  design and `EngineOptimizer`. Nothing in the library imported it, and no
  project using FluidForm did either. With it go the `cea` extra
  (rocketcea), and with it the Cantera-backed `EquilibriumCombustion` merged
  briefly in #111, so FluidForm depends on neither. Its git history keeps it.
- **Physics will return for structural optimisation:** a new
  `fluidform/Physics/` aimed at the geometry FluidForm builds (materials,
  load cases, voxel finite-element analysis, stress-graded lattices). See
  `Docs/ROADMAP.md` → *Structural Optimisation*.
- **`Examples/Advanced/advanced_rocket_engine.py` stands alone.** It imports
  only FluidForm geometry: fixed, plausible dimensions and a small inline
  `bell_profile()` (cylindrical chamber, filleted convergent cone, throat
  arcs, parabolic bell) replace the design calculations and the printed
  design summary. It now has a proper chamber barrel, and its wall bakes at
  `grid_res=64` (was 48), which removes most of the terracing on the bell.
  The scene is named "Rocket Engine Cutaway".
- **Heat exchanger: 28% less printing support (#100).** The H-shaped spine
  flange is gone. The saddle feet now stand on the print bed themselves, and
  only the four bolt lugs and a narrow bar tying each to its plenum's foot
  remain of the flange. The keel rib is 3 mm wide (was 4). The support
  volume (the housing below the core's equator, less a plain round shell
  with the same fittings) falls from 40,600 to 29,100 mm³. The flange alone
  was 19,300 mm³ of that. The housing still prints as it stands (H12, layer
  by layer) and bolts down with the same clearances (H6, H7). New H13 (support
  budget) and H14 (lugs tied to feet) checks, and `Tests/measure_hx_support.py`
  to measure it. Renders regenerated.
- **Tests and CI:** the `physics` and `equilibrium_combustion` suites are
  gone; CI runs `test_undo_stack` and `test_pipe_network` and installs only
  numpy.
- **Printability: the build plate isn't an overhang (#130).** The overhang
  overlay painted the underside of a part resting on the plate red, as the
  worst overhang; it now gives downward faces within a layer height of the
  plate the self-supporting tint. `PrintabilityAnalyser.analyse()` measures
  "on the bed" from the build plate too (new `BuildVolume.plate_height()`,
  the volume's lowest face along the build direction) instead of the part's
  lowest point, so a part raised off the plate now has its underside
  counted, as the overlay shows it. `optimize_orientation()` keeps the
  drop-to-bed rule through the new `analyse(drop_to_bed=True)`, whose bed
  height is now taken from the projected surface: off a cell boundary its
  bottom edges were counted (about 10% of a box's surface). The overlay
  kernel takes two new arguments, `plate_h` and `plate_tol`. New
  `issue130_plate_overhang` test suite.
- **Rays no longer pass through surfaces (#127, #132).** The Direct and
  Ray Traced marchers took a hit only at |d| < 0.001 and always stepped
  forward by |d|. An SDF that over-estimates distance even slightly (an
  imported mesh's trilinear grid: by 0.002-0.008; fBm displacement such as
  `surface_roughen`: by far more) stepped the ray past the surface, and it
  walked on through the interior: it hit the back wall from inside (a
  back-facing normal, so a black speck) or came out the far side (a
  pinhole). A sign change between two samples now means the surface lies
  between them, and the ray closes in on it with up to `REFINE_TRIPS` (5)
  secant steps. Camera rays that run out of steps within half a pixel of a
  surface (grazing rays, which crept toward it at |d| = 0.002-0.05) count
  as hits. Stanford Bunny (Direct, 960x540): 393 pinholes and 1,014 black
  pixels → 10 and 64, all on the silhouette; `example_noise`'s fine-grain
  sphere: 12% of its pixels see-through → 2 pixels. Exact SDFs render as
  before. Cold compile: Direct +5%, Ray Traced +3%. New
  `issue127_132_march_overshoot` test suite.
- **`Scene.load_hdri` decodes LDR images from sRGB (#134).** 8-bit
  environment images (PNG/JPEG) were divided by 255 but not decoded, so
  the renderer's own gamma encode was applied on top: washed-out sky, too
  much ambient light. They are now decoded to linear before resampling.
  16-bit PNGs, which weren't normalised at all (values up to 65535), are
  now handled too. Float HDR/EXR input is unchanged. Scenes that light
  with an LDR map get darker and more saturated; raise `hdri_exposure` if
  one now looks too dark. New `issue134_hdri_srgb` test suite.
- **Build tab: an overhang colour bar (#135).** Printability's three colour
  swatches are replaced, while the overlay is on, by a colour bar from a
  vertical face (0°, "Self-supporting") to a flat ceiling (90°, "Needs
  support"), with the self-supporting limit marked and labelled; it moves
  with the Max Overhang slider. The bar is sampled from the overlay's own
  colour function: the overlay kernel's colours moved into one `@ti.func`
  (`_overhang_tint`, constants `OVERHANG_OK/NEAR/OVER`) that
  `apply_overhang_overlay` and the new `overhang_ramp(n, threshold)` both
  run, so the two can't drift apart. The panel raster gains a linear colour
  ramp primitive (`DrawList.ramp`, `Panel.colour_bar`); GGUI and test GUIs
  keep a text legend. New `issue135_overhang_colour_bar` test suite.
- **`RefImage` decodes its image from sRGB.** The texture was used as a
  linear albedo straight from the file's sRGB bytes, so the renderer
  gamma-encoded it twice: blacks and dark tones came out mid-grey and
  colours washed out, most visibly in Ray Trace mode. RGB is now decoded
  to linear on load (alpha untouched). New `refimage_srgb` test suite.
- **Direct mode sees through glass (#101).** The Direct tier (and the Ray
  Traced camera-motion preview, the same kernel) shaded the light a glass
  surface transmits as the environment, so whatever was behind it read as
  missing: in the heat exchanger, the lattice behind the fluid and wall
  glass. The ray now continues, refracted, through up to
  `MOTION_GLASS_SEGMENTS` (4) surfaces, tinted on each exit as in the path
  tracer; past them it falls back to the environment as before. The loop
  is compiled only into a `glass` instance of `render_raytrace_motion`
  (new compile-time argument, chosen by `Scene._motion_glass`, which
  `sync_objects_to_gpu()` / `sync_materials()` set when any material has
  alpha < 0.99): scenes without glass compile and run as before. Scenes
  with glass: Direct cold compile +0.95 s (2.7 → 3.7 s on a small scene),
  and the heat exchanger's Direct frame 28 → ~61 ms at 960x540. New
  `issue101_glass_see_through` test suite.
- **`Examples/Basic/example_lens_refraction.py` replaces
  `example_dynamic_spheres.py`.** Three glass lenses in front of a
  `RefImage` test chart (`Library/Images/Lens_test_chart.png`), starting in
  Ray Trace mode; a biconvex lens glides toward the chart and back, so it is
  still the example of per-frame updates via `sync_objects_to_gpu()`.
- **Grid edits are exported (#99).** `Scene.shell/offset/bool_*` and the
  filters only change the baked SDF grid, and every export evaluated the
  objects, so a shelled part was written solid. While edits are pending,
  `MarchingCubes.export_sdf_to_stl` meshes the grid (as rendered, new
  `Scene.rendered_sdf`) over the grid's bounds; `export_multi_material_stl`
  shares the edited grid out by nearest material group; `export_step`
  defaults to its tessellated path (which, as before, writes a PLY: trimesh
  can't write STEP), and the Build tab offers STL instead of STEP; the
  Voxelizer fills from the grid and no longer calls `sync_objects_to_gpu()`,
  which discarded the edits for rendering too. `printed_only()` leaves the
  objects alone while edits are pending (it can't separate them out of the
  grid, and its syncs discarded the edits) and says so. A growing edit
  (`offset(+mm)`, `shell(t)`) on a fresh bake refits the grid with room
  for the growth instead of clipping the surface at the grid's edge, and
  an edit that reaches the edge anyway warns. New `issue99_grid_edit_export`
  test suite.

- **New example `Advanced/example_mesh_lattice_mould.py` (#122).** The
  imported bunny's SDF made into a skin-and-Gyroid lattice part (graded wall,
  powder-escape holes) and a two-half casting mould (sprue with pouring cup,
  ear vents, registration keys), with `--export` writing each part to STL.
- **Exporting one part of a scene samples that part's bounds.**
  `MarchingCubes` sized its grid from the BVH root, which still holds
  objects switched off by `printed_only()`, so a part in a wide scene got a
  fraction of the resolution. It now bounds the enabled objects (unless one
  is unbounded or a fluid). New `issue122_single_part_export` test suite.

---

## 0.1.0 (2 October 2026, first tagged version)

The first version other projects can install from a tag:
`pip install "fluidform @ git+https://github.com/ondatum-xyz/FluidForm@v0.1.0"`.

- **Packaging:** the version is set once, in `fluidform/__init__.py`
  (`fluidform.__version__`). `setup.cfg` now lists every runtime dependency
  with a minimum version (adds numpy, scipy, scikit-image, Pillow and
  imageio; Taichi is capped below 1.8), an optional `cea` extra for
  `rocketcea`, and Python 3.10+. The wheel holds only the `fluidform`
  package: `Tests` was being installed as a top-level package too.
- **Repo:** `fluidform.egg-info/` is no longer tracked (and `build/`,
  `dist/` and `*.egg-info/` are ignored); `requirements.txt` drops its stale
  editable self-reference.
- **Docs:** `Docs/RELEASE_ROADMAP.md`, the plan from here to a public PyPI
  release. The README's Python requirement is now 3.10+, the only version
  tested.
- Includes everything below, up to and including the #98 Build tab and the
  ray-trace Bounces slider.

---

## October 2026 (non-core controls and features removed)

Cut the panel to the controls almost every scene needs, and removed the
features behind the least useful ones from the renderer.

- **Removed features:** God Rays (`set_god_rays()`, the sky-mask/radial-blur
  kernels and two full-resolution buffers), adaptive lattice LOD
  (`lod_enabled/near/far/factor`, `lod_uniform`), SSAO (`ssao_*`,
  `render_ssao`) and the Direct-tier `q0_light_scale` / `q0_ambient_scale`
  trims. The SDF functions keep their trailing `d_total` argument (now
  ignored) so `MarchingCubes` and user kernels keep their signatures.
  `Examples/Benchmark/example_lod.py` and the `ssao` suite are deleted.
- **Panel only** (still set by the theme, and settable from code): background
  colours and sky gradient, ambient colour, and per-light editing of the fill
  and rim lights. The Lighting tab is now Theme, Key Light, Ambient, plus HDRI
  once `load_hdri()` has been called.
- **Camera views:** the Camera section gains Front / Back / Left / Right /
  Top / Bottom / Iso presets (`Camera.set_view(name)`, `Camera.VIEWS`). They
  keep the current target and zoom, and the active one is highlighted.
  Preset jumps and Reset Camera now restart Ray Trace accumulation; before,
  a click in the panel never counted as camera motion, so old and new
  viewpoints blended.
- **Object tab:** each object is a single row with its Enabled toggle inline,
  replacing a collapsible section whose only content was that toggle.
  Clicking a name selects the object (with `material_selection`), replacing
  the "Select for Material tab" button.
- **Heat exchanger (`main.py`):** the cold manifold now blends into the
  lattice. The cold ownership zone's corners and edges are rounded, so the
  ownership bias no longer creases the cold fluid where the header fades into
  the lattice. Inside each plenum, the header cavity now meets the core over
  a 2 mm fillet (0.35 of the cold-port radius; 0.5 fails the header ceiling's
  self-supporting check). The collar design is unchanged. Burying the header
  inside the core was tried and rejected: at the current 48 mm plenums it
  choked the hot stream's path through the plenum to 15 mm², against the
  169 mm² minimum.
- **Cold compile** (Box ∩ Gyroid scene, cache off, 3 interleaved runs each):
  Direct 5.28 s → 4.81 s (−9 %), Ray Trace 65.2 s → 60.4 s (−7 %). The
  per-leaf LOD branch was inlined into every SDF evaluation site.

---

## October 2026 (custom-drawn controls panel)

The controls panel, selection HUD and loading screen are now drawn by
FluidForm instead of with Taichi GGUI widgets. GGUI exposes no styling (ImGui
is linked statically into Taichi, with no exported symbols), so the panel
renders its own SDF shapes and FreeType text (IBM Plex, bundled) into an
overlay layer. That layer is blended in during the f32→RGBA8 conversion
`canvas.set_image` already performs. Same window, same process, every backend.

- **Look:** rounded translucent panel, section cards, pill-shaped controls,
  segmented choices in place of cycle buttons, an inline HSV colour picker,
  and spring animations that run on wall time.
- **Precision:** click any value to type it, Shift-drag for fine control,
  ←/→ to nudge, units next to the numbers, and section summaries while
  collapsed.
- **Cost (1280×720, sphere scene, Metal, median frame):**

  | Panel state | Old GGUI panel | New panel |
  |---|---|---|
  | Hidden | 19.2 ms | 19.3 ms |
  | Visible, Render tab | 20.2 ms | 19.3 ms |
  | Visible, Lighting tab | 22.5 ms | 19.3 ms |

  The old panel re-read Taichi fields every frame. The new one runs its tab
  code only on input, during an animation, or on a 4 Hz idle poll.
- **Cold compile:** +0.13 s precompile and +0.04 s over the first frames, only
  for scenes with `show_controls` or `material_selection`. Other scenes
  compile nothing new.
- The public API is unchanged: `Scene(show_controls=True)`, the tab set, and
  `ControlsWindow`. Tabs keep their `draw(gui, renderer, state)` shape, and
  `widgets.py` falls back to plain GGUI calls for non-native GUIs.

---

## August 2026 (tier-0 cold compile: 14.4 s → 4.8 s)

Reported symptom: the SDF tree builds in under a second but the visualiser
takes minutes before any geometry is visible, and dropping render quality to 0
doesn't help. Quality was never the lever — it changes trace *parameters*,
while startup cost is Taichi JIT compiling the kernel graph, which must finish
before a single pixel appears.

### What actually drives compile time

Profiling this repo (Metal, cold cache) showed it does **not** scale with
object count — the issue #61/#82 runtime `obj_buffer` dispatch already
flattened that:

| Scene | Cold compile |
|---|---|
| 30 identical spheres | 6.0 s |
| 250 identical spheres | 5.9 s (flat) |
| 19 *distinct* primitive types | 14.2 s |

It scales with **distinct primitive types**, because Taichi inlines every
`@ti.func` at its call site: each type adds a branch to `evaluate_primitive`,
which is inlined at ~16 sites across the render kernels. CSG doubles it;
grid-backed objects add a `ti.static` unroll each.

### Fix 1 — don't compile a kernel nothing reads (~7 s)

Tier 0 dispatched **two** full kernels: `render_visibility` and
`render_raytrace_motion`. Only the second produces the image — the first fills
the `vis_id`/`vis_depth` G-buffer, whose only consumers are object picking
(`material_selection`), SSAO (`ssao_enabled`) and the overhang overlay
(`show_overhang`). **All three default to off**, so on a default scene tier 0
compiled a ~7 s kernel, and re-traced the entire scene every frame, to fill a
buffer nothing read.

`Scene._needs_visibility()` now gates both the per-frame dispatch and the
`precompile()` warm. Skipping the *call* is what saves the compile: Taichi
traces a kernel on first invocation, so an uncalled kernel is never built.
Enabling any consumer compiles it then — the same lazy contract
`render_raytrace_sample` already has for RT mode. `pick_object_at` populates
the G-buffer on demand, so the public API stays correct however the Scene was
configured; the on-demand buffer was verified bit-identical to the always-on
one.

This is also a runtime win: tier 0 now does one primary trace per frame, not
two.

### Fix 2 — `ti.static`-gate the SDF-grid path (~2.3 s)

`use_grid` is a runtime field read, so Taichi built `sample_sdf_grid` — a 256³
trilinear fetch, 8 texture reads plus bounds handling — into
`_trace_primary_hit`'s IR even on scenes that never take the branch.
`sdf_cache` is off by default, so this was dead weight. `_sdf_cache_pref` is a
Python bool, so `ti.static` erases it entirely; the inner runtime `use_grid`
test stays for scenes that do opt in. Same pattern as #82's B1/B2.

The analytic block deliberately keeps a **single** textual call site (via a
`run_analytic` flag) — writing the two cases as separate `if`/`else` bodies
would inline `scene_sdf_with_id_bvh`, and the whole dispatch tree with it,
twice. That is exactly the cost #81's resolve-trip and #61's normal-stencil
loops were added to remove.

### Results

Same-session A/B on the 19-distinct-type scene, cold cache, two runs each:

| | Visibility | Reflections | Total |
|---|---|---|---|
| before | 7.44 / 7.28 s | 6.96 / 7.05 s | **14.46 / 14.40 s** |
| after | skipped | 7.42 / 7.04 s → 4.72 s with fix 2 | **4.77 s** |

**14.4 s → 4.8 s (3.0×).** The minimal scene's total first frame went 9.1 s →
2.9 s. Output is **bit-identical** to the previous renderer with the SDF cache
both off and on (`max_abs_diff == 0.0`).

### Two negative results — do not rebuild these

Both were measured before being built, which is why neither was built.

**Material-feature gating saves nothing.** Hard-gating the glass, metallic,
emissive and HDRI branches out of `render_raytrace_motion` measured 6.99 s vs
7.04 s. The reflections kernel's cost is its sphere trace, not its shading. As
an optimisation it would have added real risk — materials are runtime-editable
and kernels bake at first trace — for no measurable gain.

**Removing the resolve-trip saves nothing.** With the grid statically off,
`_trace_primary_hit`'s resolve trip is provably dead (`resolving = 1` only
fires on a grid-only hit, which cannot occur when the analytic path always
runs), so `ti.static`-gating it away looked like free money. Measured 5.00 s vs
5.08 s — no change. The remaining ~1.3 s gap to a minimal flat-shaded kernel is
diffuse, spread across many small helpers, with no single lever worth pulling.

### On the flat-shaded preview kernel (built, measured, removed)

A minimal preview kernel — 2 SDF inline sites, plain 96-step trace, Lambert
shading, no reflections/shadows/HDRI — was built first and measured 2.8 s
against the then-14.2 s pipeline. It was removed rather than shipped, because
once the two fixes above landed *inside* tier 0, the two kernels had the same
shape (2 inline sites each) and the preview measured only 3.52 s against tier
0's 4.72–5.16 s. Using it as a splash pass costs **8.61 s total** — nearly
double the time to a fully interactive lit view, since both compiles are paid.

Its value was diagnostic, not functional: it isolated the cost as structural
(inline sites and dead machinery) rather than shading-related, which is what
pointed at both fixes above. Recorded here so the idea is not re-proposed as a
"fast preview mode" without the measurements that rule it out.

### `Scene(verbose=True)` — compile-cost breakdown

None of the above is visible from a scene script, so `compile_profile()` /
`print_compile_profile()` report it directly: distinct types (with the class
names behind each type_id, including CSG aux operands that never appear in
`scene.objects`), CSG, grid-backed and fluid object counts, slicing,
sdf_cache/cell_lists, BVH size, and derived inlined-branch totals. Printed at
the top of `precompile()` when the Scene was built with `verbose=True`.

Every row is a compile-time constant baked at first kernel trace — Taichi's
kernel cache key comes from template arguments only, so changing these later
does not recompile (pre-existing behaviour, see issue #82).

### Tests

`test_tier0_compile_type_diversity` gates the 19-type scene at 9 s (measured
4.7 s; 14.4 s if either fix regresses). `test_visibility_gate_matches_consumers`
is a source-level check that no new G-buffer reader appears without
`_needs_visibility()` being updated — a correctness bug no timing test would
catch. `FLUIDFORM_BUDGET_TOTAL_S` stays at 10 s, now with ~3x headroom.

---

## April 2026 (Phase 9 revert + RT perf package)

### Sparse SDF grid reverted

Commit `a1a52f8` ("fix(renderer): restore PBR shading as default, drop sparse
grid") reverted RISC Phase 9's `ti.root.pointer` block-sparse `sdf_grid`
(see the Phase 9 entry further down for what was tried). Reason: pointer
SNodes are unsupported on the Metal and CPU backends this project ships on.
`sdf_grid` is a plain dense `ti.field(f32, shape=(256,256,256))` again;
`sdf_coarse`, `_narrow_band_world`, `_BLOCK_SIZE`, `_sdf_block` no longer
exist. This entry was added retroactively — the revert previously had no
CHANGELOG record of its own.

### RT perf tuning (commit `7c8cc9d`, previously undocumented)

Four RT-mode perf changes landed alongside a glass/CSG/theme correctness fix
but were never written up here — they were only visible via inline code
comments tagged "Apr 2026 perf package":

- **`rt_max_bounces` 8 → 3** (`SceneRenderer.py:603-610`). Beyond bounce 3,
  paths are almost always already Russian-roulette-killed and contribution
  is noise-dominated; ~2× speedup. Trade-off: glass with >3 surface
  crossings loses some inner reflections.
- **Russian-roulette kill threshold 3 → 1** (`SceneRenderer.py:4488-4495`),
  to match the reduced bounce budget — RR now kicks in from bounce 1 rather
  than bounce 3, relying on the 0.05 `rr_p` floor to keep glass paths alive.
- **`render_raytrace_motion`** (`SceneRenderer.py:4593` on): a stripped-down
  RT kernel used while the camera is panning/orbiting/zooming — 1 bounce, no
  NEE/shadow rays, HDRI-only direct lighting, so the live preview stays
  interactive.
- **Stride-aware motion mode** (`SceneRenderer.py:5227` on): camera-move
  frames render `render_raytrace_motion` at half-res (stride 2, ~4× fewer
  pixels), upscaled via `_rt_fill_blocks`. Tuned by feel per an inline
  comment ("bump to 2 if the user reports it dipping below ~20 FPS on heavy
  scenes") rather than measurement — a good candidate for profiler-backed
  verification once `ti.profiler` is wired up (see the performance session
  brief).

---

## April 2026 (RISC Phase 16 — NEE / MIS Integration)

### RISC Phase 16 — Power-heuristic MIS weights in RT direct-lighting loop

Completes the NEE / MIS groundwork from Phase 15 by wiring the PDF helpers
and power heuristic into `render_raytrace_sample` behind the `nee_enabled`
flag.

**How it works**

At each bounce in the RT kernel, direct lighting is computed for every light
source (`direct += ...`).  When `nee_enabled == 1`, the contribution is
scaled by the Veach power-heuristic MIS weight before accumulation:

```
h_mis  = normalize(view_dir + l_dir)
p_bsdf = _ggx_pdf(n, h_mis, view_dir, roughness)   # metallic
       | _lambert_pdf(n, l_dir)                      # diffuse
w_nee  = _mis_power_weight(1.0, p_bsdf)             # p_nee = 1 for delta lights
direct *= w_nee
```

For delta lights (directional / point), `p_nee = 1.0` and the BSDF PDF
`p_bsdf` is typically small (random BSDF scatter rarely aligns with a
specific direction), so `w_nee ≈ 1` and existing renders are unaffected.
The weight becomes meaningful when area lights are added (Phase 17): both
NEE and BSDF scatter can reach the same area source, and the power heuristic
prevents double-counting.

**Zero overhead when disabled**

`nee_enabled` defaults to 0; the MIS block is inside a conditional branch
so no PDF computations run in the default render path.

**Key changes:**

- `fluidform/SceneRenderer.py`: MIS weight block in `render_raytrace_sample`
  direct-lighting loop (after `direct` is computed, before accumulation).
- Tests: `Tests/test_nee_mis.py` Section M (M1–M7). Registered as `nee_mis`
  suite in `run_tests.py`.
- `Docs/ROADMAP.md`: Phase 16 ✅; stale Rendering/Fluid/Export roadmap
  entries updated to reflect Phases 10–16 completions.

ROADMAP Phase 16 ✅.

---

## April 2026 (RISC Phase 15 — RT Path Tracer Quality)

### RISC Phase 15 — Temporal EMA denoiser + MIS infrastructure

Two independent additions to the RT path tracer: a temporal denoiser that
smooths noisy single-sample previews, and the MIS PDF utilities needed for
full Next-Event Estimation in Phase 16.

**Temporal EMA denoiser**

New scalar control fields:

- `td_enabled` — i32, default 0 (denoiser off; existing behaviour unchanged)
- `td_alpha_motion` — f32, default 0.1 (orbit-mode EMA: ~10 frames to 63%)
- `td_alpha_static` — f32, default 0.05 (still-mode EMA: ~20 frames)

New kernel `_rt_tonemap_ema(alpha)`:

```
pixels_accum ← pixels_accum_prev × (1 − α) + new_tonemapped × α
```

Same ACES tonemap + γ2.2 pipeline as the existing `_rt_tonemap()`; the only
difference is the final EMA write instead of a hard overwrite.  The kernel is
called in two places in the RT render loop:

- **Orbit mode**: replaces `_rt_tonemap()` when `td_enabled == 1`, using
  `td_alpha_motion`.  Noisy single-sample orbit previews blur smoothly into a
  running history instead of flickering.
- **Static full-resolution mode**: replaces `_rt_tonemap()` when `td_enabled == 1`,
  using `td_alpha_static`.  Provides a smooth transition when the camera stops
  after motion (history of old, still-converging frames fades out gradually).

`td_enabled == 0` (default) → both code paths use the original `_rt_tonemap()`.
No overhead for scenes that do not enable the denoiser.

**MIS groundwork — PDF helpers**

Three new `@ti.func` methods for use by future MIS weight computation:

- `_lambert_pdf(n, l)` — cosine-weighted hemisphere PDF: `p = max(n·l, 0) / π`
- `_ggx_pdf(n, h, v, roughness)` — GGX VNDF PDF in solid-angle measure:
  `p = D(h) × (n·h) / (4 × (v·h))`, where `D` reuses the existing
  `distribution_ggx` function.
- `_mis_power_weight(pdf_a, pdf_b)` — Veach (1997) power heuristic (β = 2):
  `w = pdf_a² / (pdf_a² + pdf_b²)`; returns 0.5 for the degenerate zero case.

`nee_enabled` field (i32, default 0) is reserved for the Phase 16 activation
switch; the PDF helpers are present and tested, but MIS weights are not yet
applied to the direct-lighting loop (NEE integration is a Phase 16 task).

**Key changes:**

- `fluidform/SceneRenderer.py`: `td_*` and `nee_enabled` fields in `__init__`;
  `_rt_tonemap_ema()` kernel; `_lambert_pdf()`, `_ggx_pdf()`, `_mis_power_weight()`
  @ti.func helpers; temporal blend calls in orbit + static render paths.
- Tests: `Tests/test_rt_quality.py` Section L (L1–L9). Registered as `rt_quality`
  suite in `run_tests.py`.

ROADMAP Phase 15 ✅.

---

## April 2026 (RISC Phase 14 — Image-Based Lighting / HDRI)

### RISC Phase 14 — HDRI equirectangular environment lighting

Adds a 1024×512 GPU texture field to `SceneRenderer`, a Python-side loader,
and wires HDRI sampling into every shading path so the environment map acts as
both the sky background and the ambient light source.

**New fields in `SceneRenderer.__init__`**

- `hdri_pixels` — `ti.Vector.field(3, ti.f32, shape=(1024, 512))`: equirectangular
  colour data, uploaded once at `load_hdri()` time, persistent across frames.
- `hdri_enabled` — `ti.field(ti.i32)`, default 0; gates all HDRI code paths so
  scenes without an HDRI have zero overhead.
- `hdri_exposure` — `ti.field(ti.f32)`, default 1.0; uniform scale applied at
  every sampling point for EV adjustment.

**`scene.load_hdri(path)`**

Python-side loader that accepts any format supported by `imageio` (`.hdr`,
`.exr`, `.png`, `.jpg`) or PIL.  Resamples the image to 1024×512 and bulk-uploads
via `hdri_pixels.from_numpy(np.transpose(img, (1, 0, 2)))` (transposed so that
the field's `[x, y]` indexing maps to `[col, row]`).  Sets `hdri_enabled = 1`.

`scene.clear_hdri()` sets `hdri_enabled = 0` to revert to the solid background.

**`sample_hdri(rd)` @ti.func**

Standard equirectangular mapping: `θ = acos(clamp(rd.y, −1, 1))`,
`φ = atan2(rd.z, rd.x)`, mapped to `u ∈ [0,1]` and `v ∈ [0,1]`.  Pixel
coordinates clamped to field bounds.

**Sky override in `get_background()`**

At the top of `get_background()`, when `hdri_enabled == 1`, `bg_color` is
replaced with `sample_hdri(rd) × hdri_exposure` before any BBox/floor overlay
logic.  Covers all ray misses from standard, quality, and RT kernels.

**Ambient IBL wiring — three render paths**

| Kernel | Old | New (HDRI enabled) |
|---|---|---|
| Quick-render (`_render_shading_q0_kernel`) | `bg_color × albedo × 0.08` | `ibl_q × albedo × 0.08` |
| Quality-render (`_render_shading_q1_kernel`) | `bg_color × albedo × 0.2` | `ibl × albedo × 0.2` |
| RT path tracer (`render_raytrace_sample`) | `bg_color × F_env × 0.15` | `ibl_rt × F_env × 0.15` |

`ibl_*` is set to `sample_hdri(n) × hdri_exposure` (surface-normal direction) when
enabled, falling back to `bg_color` otherwise — so the HDRI doubles as both sky
and environment irradiance with no extra branches in the hot march loop.

**Key changes:**

- `fluidform/SceneRenderer.py`: HDRI fields in `__init__`; `load_hdri()`,
  `clear_hdri()` methods; `sample_hdri()` @ti.func; `get_background()` sky
  override; ambient IBL in Q0, Q1, and RT kernels.
- Tests: `Tests/test_ibl.py` Section K (K1–K9). Registered as `ibl` suite
  in `run_tests.py`.

ROADMAP Phase 14 ✅.

---

## April 2026 (RISC Phase 13 — STEP / BREP Export)

### RISC Phase 13 — Pure-Python analytic STEP writer

Adds `fluidform/StepWriter.py` and `Scene.export_step()` to produce ISO
10303-21 (AP214) STEP files from analytic primitive scenes, with zero
external dependencies.

**`fluidform/StepWriter.py`**

Implements `write_scene_step(objects, path, name="Scene")` and the
`_StepFile` helper class.  Each primitive type uses exact B-Rep geometry:

- **Box** — 8 shared `CARTESIAN_POINT` / `VERTEX_POINT`, 12 shared
  `EDGE_CURVE` (via an `edge_map` keyed on vertex pairs to avoid duplicates),
  6 `ADVANCED_FACE` with CCW-winding `PLANE` surfaces.
- **Sphere** — single `SPHERICAL_SURFACE`, shared equator `CIRCLE` edge,
  2 hemisphere `ADVANCED_FACE` (north `.T.`, south `.F.`).
- **Cylinder** — bottom/top `CIRCLE` edges, seam `LINE` edge traversed both
  forward and reversed in the side EDGE_LOOP, `CYLINDRICAL_SURFACE`.

`SUPPORTED_PRIMITIVES = frozenset({"Box", "Sphere", "Cylinder"})`.
Unsupported types (FluidSystem, MeshObject, …) are silently skipped;
`write_scene_step` returns `True` when ≥ 1 solid was written, `False`
if nothing was produced.

**`Scene.export_step(path, resolution=128, analytic=None)`**

Auto-selects the analytic path when all scene objects are in
`SUPPORTED_PRIMITIVES` (`analytic=None` default).  Falls back to
MarchingCubes + trimesh for mixed or mesh-heavy scenes.

**CadQuery investigation** — `cadquery` is absent from the deployment
environment; the pure-Python analytic writer is used as the primary path.
J7 in the test suite documents this and asserts the analytic primitives set.

**Key changes:**

- `fluidform/StepWriter.py`: new file.
- `fluidform/SceneRenderer.py`: `Scene.export_step()` method.
- Tests: `Tests/test_step_export.py` Section J (J1–J7). Registered as
  `step_export` suite in `run_tests.py`.

ROADMAP Phase 13 ✅.

---

## April 2026 (RISC Phase 12 — Fluid Particle → SDF Export)

### RISC Phase 12 — `Scene.freeze_fluid()` and `MarchingCubes` Phase 10 fixes

**`Scene.freeze_fluid(fluid, filename=None, resolution=128, bounds=None)`**

Snapshots a `FluidSystem`'s current particle cloud into a static STL mesh
by evaluating `fluid.SDF(p)` over a dense voxel grid and extracting the
zero isosurface with marching cubes.

- Bounds default to tight world-space AABB from live particle positions,
  padded by `radius + 0.5` (smooth-union influence reach).
- Watertightness advisory printed when the mesh has open edges (particles
  clipped at the sampling boundary).
- Returns the `trimesh.Trimesh` object regardless of whether `filename`
  was supplied; the caller can post-process or inspect the mesh directly.
- Requires `trimesh` and `scikit-image`; raises `ImportError` with
  an install hint if either is absent.

**MarchingCubes Phase 10 regression fix**

`MarchingCubes.export_sdf_to_stl` and `export_multi_material_stl` were
calling `scene_sdf_with_id(pos, 0)` and `get_object_sdf(obj_idx, pos)`
with two arguments after Phase 10 extended both signatures to three
(`d_total: ti.f32`).  Both call sites now pass `0.0` as the third
argument (LOD disabled for exports).

**Key changes:**

- `fluidform/SceneRenderer.py`: `Scene.freeze_fluid()` method added
  after `_copy_particles`.
- `fluidform/MarchingCubes.py`: two call sites patched with `d_total=0.0`.
- Tests: `Tests/test_fluid_export.py` Section I (I1–I5).  Registered in
  `run_tests.py` as the `fluid_export` suite.

ROADMAP Phase 12 ✅.

---

## April 2026 (RISC Phase 11 — Fluid Metaball SDF in Render Pipeline)

### RISC Phase 11 — FluidSystem wired into analytic SDF path

`FluidSystem` objects were previously invisible to the renderer — `type_id = -1`
caused `evaluate_primitive` to return `1e10` (no-op hit).  Phase 11 routes all
fluid systems through `type_id = 32` and a real metaball SDF evaluation.

**Key changes:**

- `sync_objects_to_gpu()` — added `FluidSystem` branch: `type_id = 32`,
  `params.x = fluid_idx` (index into `self.fluid_systems`), `params.y = radius`.

- `evaluate_primitive()` — `type_id == 32` handler unrolls `self.fluid_systems`
  via `ti.static(range(...))` and dispatches `fluid.SDF(p)` for the matching
  index.  The SDF is evaluated in world space (particle positions are absolute).

- `_build_bvh()` — `FluidSystem` AABB computed from live `pos` data padded by
  `radius + 0.35` (smooth-union influence reach).  Empty-particle fallback uses
  a 1³ placeholder so the BVH node always exists.

- `render()` — sets `_bvh_dirty = True` after each fluid physics step so the
  particle-cloud AABB is recomputed every frame.  Existing `_build_bvh()` call
  at the top of `render()` then rebuilds with fresh positions.

- Tests: `Tests/test_fluid_sdf.py` Section H (H1–H5). Registered in
  `run_tests.py` as the `fluid_sdf` suite.

ROADMAP Phase 11 ✅.

---

## April 2026 (RISC Phase 10 — Adaptive LOD for Lattice Infills)

### RISC Phase 10 — Adaptive LOD period scaling

Fine TPMS lattices (period < 4 mm) render via the analytic BVH path (non-bakeable
after the Phase 10 threshold increase). At camera distances beyond `lod_near`,
sub-pixel lattice channels waste sphere-march steps on detail the renderer cannot
resolve. Phase 10 coarsens the effective period proportionally to `d_total` so the
tracer takes larger steps at distance.

**Formula** (in `evaluate_primitive`, lattice type IDs 3–8 and 29–31):
```
p_eff = period × (1 + lod_factor × max(d_total − lod_near, 0) / lod_far)
lod_params = [p_eff, params.y, params.z, params.w]
```
With defaults (factor=0.5, near=5 mm, far=50 mm), the effective period is 1.5×
at 55 mm and 2.0× at 105 mm from the camera.

**Key changes:**

- `d_total: ti.f32` threaded through the five-function SDF call chain
  (`scene_sdf_with_id_bvh → get_object_sdf → evaluate_single_sdf → evaluate_primitive`).
  Convention: `0.0` = no LOD (baking, shadow/AO/secondary rays, API kernels);
  positive value = live primary march with LOD active.

- Four Taichi scalar fields in `SceneRenderer.__init__`: `lod_enabled`, `lod_factor`,
  `lod_near`, `lod_far`.

- `BAKEABLE_MIN_PERIOD` raised 2 mm → 4 mm in `Infills.py`. Lattices with
  period ∈ [2, 4) mm that were previously baked now use the analytic LOD path.

- `ControlsWindow`: "Lattice LOD" group in the Controls tab with checkbox and
  Factor/Near/Far sliders.

- Tests: `test_sphere_tracer_lod.py` Section G (G1–G5). Example: `Examples/example_lod.py`.

ROADMAP Phase 10 ✅.

---

## April 2026 (RISC Phase 9 — Narrow-Band Sparse SDF Grid)

> **⛔ Reverted** by commit `a1a52f8` — see the "Phase 9 revert + RT perf
> package" entry at the top of this file. Kept below as a historical record
> of what was implemented and why it didn't ship; none of this reflects
> current code.

### RISC Phase 9 — Narrow-Band Sparse SDF Grid

Replaced the dense 256³ SDF grid (64 MB, allocated unconditionally) with a
`ti.root.pointer` block-sparse layout. Only the ~5–30% of 8³-voxel blocks that
fall within the narrow band of the surface are activated, giving large memory
savings and a significantly faster bake for complex geometry.

**Key changes in `SceneRenderer.py`:**

- `sdf_grid` is now a sparse Taichi field:
  `ti.root.pointer(ti.ijk, (32,32,32)).dense(ti.ijk, (8,8,8)).place(sdf_grid)`.
  Addressable space is still 256³; only surface-adjacent blocks are resident.

- **Two-pass bake**: `bake_sdf_grid()` now calls `_sdf_block.deactivate_all()`,
  then `_bake_coarse_pass()` (32³ BVH queries → `sdf_coarse` dense field), then
  `_bake_narrow_band_pass(narrow_band)` (activates and fills cells where
  `|coarse SDF| < _narrow_band_world`). `_ensure_grid_clean` calls `bake_sdf_grid`
  unchanged.

- **`sdf_coarse`**: new dense 32³ field holding block-centre SDF values.
  Used to gate activation during baking and as a fallback for inactive blocks
  during rendering.

- **`_safe_grid_fetch` updated**: `ti.is_active(self._sdf_block, [bi,bj,bk])`
  guards fine reads; inactive blocks fall back to `sdf_coarse[bi,bj,bk]`,
  preventing spurious zero-crossings at band edges.

- **Boolean ops correctness**: `_grid_bool_min/subtract/max` switched from
  `ti.grouped` to `ti.ndrange` and updated to use coarse-grid fallback for both
  grids, preserving sparsity in the result via a narrow-band write gate.

- **Pre-allocated `sdf_scratch`**: dense 256³ scratch declared once in `__init__`,
  removing three per-call `ti.field` allocations in `gaussian`, `mean`, `median`
  that silently leaked memory with every operator invocation.

**Tests added to `bench_risc_voxel_path.py`**: `test_phase9_coarse_populated`,
`test_phase9_sparse_activation_ratio`, `test_phase9_sdf_scratch_prealloc`,
`bench_phase9_memory_estimate`. `test_grid_resolution` updated to use
`scene.grid_res` (sparse fields have no `.shape`).

ROADMAP Phase 9 — reverted, see above.

---

## April 2026 (RISC Phases 6 & 8)

### RISC Phase 6 — Compile-time teardown

All 13 `if self.use_sdf_cache` dual-path branches removed from render kernels.
`sample_sdf_grid` is now the unconditional primary SDF source in every
sphere-march inner loop. `scene_sdf_with_id_bvh` (and `evaluate_primitive`'s
32-way dispatch) is reached only inside `if has_analytic_layer` (non-bakeable
objects) or at per-pixel hit-ID resolution time — not on the hot per-step path.

`sync_objects_to_gpu` automatically sets `use_sdf_cache=1` for any scene with at
least one bakeable object; the `_auto_grid` flag is retained for API compatibility
but is no longer consulted. Static regression gate
`test_phase6_primary_path_is_grid` in `test_shading_compile_perf.py` fails if an
`if self.use_sdf_cache` branch reappears in render-kernel code.

ROADMAP Phase 6 ✅. ARCHITECTURE.md updated throughout.

### Phase 8 — RT Dynamic Scene Support

Previously, any `sync_objects_to_gpu()` call during RT mode cleared all
accumulated path-traced samples immediately, causing visible flashes when
editing materials, moving objects, or stepping the undo stack.

- `sync_objects_to_gpu()` now sets `_scene_dirty = True` instead of calling
  `_rt_clear()`. `render()` consumes the flag at the start of the RT path: it
  clears buffers and resets to stride=4, then begins a clean accumulation cycle
  from that frame boundary.

- **Animation mode** (`_anim_mode`): when `_scene_dirty` fires on two or more
  consecutive frames (live fluid, animated sliders), `_anim_mode` is set. The
  renderer pins at stride=4 and re-renders one single-sample frame per tick —
  identical to orbit preview quality — until the scene stabilises. Progressive
  refinement resumes automatically on the first static frame.

- `ControlsWindow._draw_material()`: removed direct `r._rt_clear()` call. The
  flag mechanism now handles the restart, so material slider edits produce a
  graceful coarse-then-sharp re-accumulation rather than an instant full wipe.

- `_restore_state()` (undo/redo) retains its explicit `_rt_clear()` — hard state
  changes should immediately discard stale geometry.

ROADMAP Phase 8 ✅ (partial — temporal reprojection deferred to Phase 15).

---

## April 2026 (performance fixes)

### Performance Regression Fixes

- **6fps → 60fps (frame-rate regression)** — `_draw_material` used direct `!=` comparison between
  Taichi GGUI slider values (f32) and Python material floats (f64).  The f32→f64 round-trip made
  `changed` True every frame even with no slider movement, triggering `sync_objects_to_gpu()` +
  `_rt_clear()` (GPU kernel zeroing 4 full-resolution accumulation buffers) + `_build_bvh()` on
  every render tick.  Fixed with `_f32_eq()` static helper (1e-6 epsilon) used for all 12 slider
  comparisons in `_draw_material`.

- **Compile-time regression** — `precompile()` warmup block forced eager compilation of
  `fill_voxel_grid` and `fill_printability_grid` (both call `scene_sdf_with_id_bvh`, the most
  expensive kernel) via 1×1×1 scratch fields.  Fixed by replacing struct-for over `ti.template()`
  with `ti.ndrange(nx, ny, nz)` with explicit dimension args; Taichi 1.7 can compile without a
  concrete field type, making the warmup block unnecessary.  Callers (`Voxelizer`, `Printability`)
  updated to pass explicit dimensions.

---

## April 2026 (session close)

### Queue Clear

All items in the priority queue (BUGS.md, TESTING.md sections 1–7, ROADMAP.md S-effort features)
are complete as of this session.  No actionable S-effort work remains.

**What would logically be next (medium effort, M-items from ROADMAP.md):**

1. **RT mode: dynamic scene support** — Add a `scene_dirty` flag so `sync_objects_to_gpu()`
   triggers a fast 1–4 spp low-res RT frame for immediate feedback rather than wiping
   accumulation entirely.  Also needed: per-frame animation path (fixed 4 spp, no reset).
   This unblocks interactive editing in RT mode.

2. **Adaptive LOD for lattice infills** — Increase effective TPMS period at camera distance
   so gyroid/Schwarz evaluations are cheaper for far geometry.  `lod_min` partially handles
   this; a proper version would scale `period` based on ray depth.

3. **Fluid metaball SDF in ray march pipeline** — Wire `FluidSystem.SDF()` into
   `render_visibility` so fluids render as a smooth SDF surface rather than billboards.
   Requires a BVH rebuild strategy for dynamic particle counts.

4. **Fluid particle→SDF export** — Freeze a fluid shape to a static SDF field for
   STL / marching-cubes export (needed for 3D-printable fluid shapes).

5. **STEP / BREP export** — Investigate CadQuery bridge; likely requires marching cubes
   as an intermediate step.

---

## April 2026

### Fluid Simulation
- **Interactive fluid controls in GUI** — `ControlsWindow` gains a **Fluid** tab (visible only when
  at least one `FluidSystem` is present in the scene).  The tab provides:
  - **Paused** checkbox — pause/resume automatic physics stepping (`fluid_paused`).
  - **Step** button (shown only when paused) — advances all fluid systems by one physics frame
    (`dt = 1/30 s × fluid_speed`) without unpausing.
  - **Speed** slider `[0.1, 3.0]` — writes `fluid_speed` for real-time slow-motion / fast-forward.
  - **Spawn Controls** — Count `[50, 1000]`, Height `[1.0, 15.0]`, Size `[0.5, 5.0]` sliders
    followed by a **Spawn Particles** button that calls `fs.spawn_cube(count, [0, height, 0], size)`
    on every fluid system.
  - **Reset Particles** button — calls `fs.reset()` on every fluid system (sets `num_particles = 0`).
  `FluidSystem` gains a `reset()` method that zeroes the particle count.
  Marked `[x]` in ROADMAP.md.

### Scene Management
- **Live material editor** — `ControlsWindow` gains a **Material** tab (always visible, after
  Controls / Slicing / Field).  When an object is Ctrl+Click-selected, the tab displays 12
  sliders covering all 8 `Material` fields: Color R/G/B, Alpha, Metallic, Roughness, IOR,
  Diffusivity, Emissivity, and Radiance R/G/B.  Any slider change immediately calls
  `obj.material = Material(…)`, `sync_objects_to_gpu()`, and `_rt_clear()` so both the
  raster and RT render paths see the updated material without restarting.  When no object is
  selected the tab shows "Ctrl+Click to select."  Marked `[x]` in ROADMAP.md.

- **Field.py — influence strength GUI slider** — `SceneRenderer` gains a `field_influence_strength`
  scalar field (default 1.0).  In `evaluate_single_sdf` the sampled field value is multiplied by
  this scalar before being clamped and applied as `thickness_mult` / `type_blend` for TPMS lattices.
  `ControlsWindow._draw_field()` now renders an **Influence Strength** slider `[0.0, 2.0]` that
  writes to `field_influence_strength[None]` each frame.  Setting the slider to 0 suppresses all
  field-driven thickness / blending variation; values above 1.0 amplify the effect.
  Marked `[x]` in ROADMAP.md.

### Infrastructure
- **CI workflow** (`.github/workflows/unit-tests.yml`) — GitHub Actions job that runs the three
  pure-Python test suites (`test_undo_stack.py`, `test_physics.py`, `test_pipe_network.py`) on
  every push and pull-request to `main`.  Installs only `numpy` and `scipy` (no Taichi, no GPU
  required); completes in well under 60 s.  GPU-dependent suites remain local-only given the
  hardware requirement and 60–180 s JIT compile times.
  Marked `[x]` in ROADMAP.md.

### Testing
- **`Tests/test_sphere_tracer_lod.py` — Section H: Gyroid ring-artifact regression**
  Added `test_gyroid_ring_artifact_close_camera()` (Section H) to the existing LOD diagnostic suite.
  Tests the `last_d`-based `hit_eps = min(last_d * 0.5, 0.001)` fix against close-camera ring artifacts.
  Renders a `Box ∩ Gyroid(period=5)` with the camera 3 units from the front face (the highest-stress
  configuration for the adaptive epsilon).
  H1: per-ring mean luminance deviation from overall mean must be < 25% (no concentric brightness banding).
  H2: ring artifact score (std of per-ring luminance means / overall luminance std) must be < 0.50
  (empirically the fixed `eps=0.001` approach exceeded 0.70 on this scene; the `last_d` fix achieves ~0.30).
  Marked `[x]` in ROADMAP.md.

### Features
- **Pipe network builder** (`fluidform/PipeNetwork.py`) — `PipeNetworkBuilder` class that takes
  a list of 3D nodes and edges and auto-generates oriented `Pipe` segments plus `Sphere` joints.
  Pure-Python geometry layer (`_compute_specs()`) computes heights, midpoint centers, and orientation
  quaternions (Y-axis → edge direction) without requiring `ti.init()`.
  `build()` wraps specs into Taichi `Pipe`/`Sphere` objects for scene use.
  `_direction_to_quat()` handles all degenerate cases (Y-aligned, Y-anti-aligned, arbitrary direction).
  Marked `[x]` in ROADMAP.md.

### Testing
- **`Tests/test_pipe_network.py`** (suite `pipe_network`, 60 s timeout) — 38 pure-Python tests:
  builder state (add_node/add_edge/clear/counts), error paths (wall_thickness validation,
  IndexError for bad edges, ValueError for self-loops, ValueError for non-3D positions),
  single-segment geometry (height, center, mean_radius, thickness, orientation),
  3-node chain (2 segments, 1 joint at shared node, orientation maps Y→+Y),
  triangle (3 segments, 3 joints, all heights and centers correct),
  `_direction_to_quat` (identity, 180° X, +X, +Z, diagonal, unnormalised, unit-norm guarantee,
  near-zero raises).

### Bug Fixes and Technical Debt (BUGS.md cleared)
- **[BUG-02]** Removed dead `isinstance(current, ti.lang.matrix.VectorType)` branch in
  `_restore_state` — the check was always `False` at runtime; the `__len__` branch below it
  handled the ti.Vector case correctly. Dead branch eliminated.
- **[BUG-03]** Fixed misleading comment on `r1 = ti.random()` in `render_ssao`: was labelled
  "cosine elevation" (implying cosine-weighted sampling); corrected to "uniform in [0,1]; used
  as cosine of polar angle → uniform hemisphere sampling". Sampling behaviour unchanged.
- **[BUG-04]** Removed unreachable `if ao_factor < 0.0: ao_factor = 0.0` guard in
  `render_ssao`. With `strength ∈ [0,1]` and `occluded/16 ∈ [0,1]`, `ao_factor` is always
  `≥ 0`. Dead branch eliminated.
- **[BUG-05]** Updated inaccurate `last_d` comment in `render_visibility`: was "true SDF value
  (before lod_min clamping)" — but `d` has already been modified by `apply_slicing()` and the
  build-volume BV `ti.max(d, d_bv)` clamp at that point. Comment now accurately lists all
  modifiers applied before the assignment.
- **[TD-01]** `UndoStack._stack` changed from `list` to `collections.deque(maxlen=max_depth)`.
  Eviction on `push()` is now O(1) (deque auto-evicts left on append) instead of O(N)
  `list.pop(0)`. Manual cap/evict logic removed.
- **[TD-02]** Added `current_index` property to `UndoStack`; replaced all
  `self._undo_stack._index` accesses in `Scene.undo()` / `Scene.redo()` with
  `self._undo_stack.current_index`. Encapsulation restored.
- **[TD-03]** Moved `from fluidform.SceneIO import ...` from inside `_snapshot_state()` and
  `_restore_state()` method bodies to module-level in `SceneRenderer.py`. Import was cached by
  Python so no runtime cost, but the in-method form read as conditional/lazy.



### Testing
- **`Tests/test_export.py`** (suite `export`, 180 s timeout) — 5 CPU-Taichi tests covering the export pipeline:
  watertight STL check (`trimesh.is_watertight`) for a sphere at res=32,
  volume accuracy within 5% of analytic (4/3)πr³,
  `export_multi_material_stl` with two distinct-colour objects → 2 STL files created,
  `to_slice_png` along z-axis → exactly N PNG files in output directory,
  `to_numpy_rgba` → shape (N,N,N,4) dtype uint8 with alpha∈{0,255}.
  Registered as `export` (180 s timeout) in `run_tests.py`.

### Bug Fixes
- **`TaichiCompilationError` in `precompile()` on Taichi 1.7 with `offline_cache=True`** —
  Taichi 1.7 eagerly AST-checks *all* `@ti.kernel` methods when the first kernel triggers JIT.
  The three `ti.template()` kernels (`fill_printability_grid`, `fill_voxel_grid`,
  `fill_voxel_colors`) failed because Taichi cannot struct-for-loop over a placeholder `Expr`.
  Fixed by calling each template kernel with minimal 1×1×1 scratch fields at the end of
  `precompile()`, giving Taichi the concrete type specialisation it needs to compile and cache them.

### Rendering
- **`rt_enabled` flag on `Scene`** — `Scene(rt_enabled=True)` starts in Ray Trace mode instead of Standard.
  Backed by a property that reads/writes `render_mode[None]` directly, so it stays in sync with
  `set_render_mode()` and the ControlsWindow toggle. Setter delegates to `set_render_mode()` for
  correct accumulator reset and RT buffer clear. Defaults to `False`; fully backward-compatible.

### Infrastructure
- **`precompile.py`** — standalone script that warms the Taichi offline cache for ALL kernels
  (visibility, motion preview, Standard, **and** Ray Trace). Run once after install, Taichi upgrade,
  or any `@ti.kernel`/`@ti.func` change. Subsequent runs start in milliseconds.

### Technical Debt Cleared
- **BUG-02** — Removed dead `isinstance(current, ti.lang.matrix.VectorType)` branch in `_restore_state`.
  The check was always `False`; the `__len__` branch below handled all cases correctly.
- **BUG-03** — Fixed misleading comment on `r1 = ti.random()` in `render_ssao`.
  Now correctly describes uniform hemisphere sampling (not cosine-weighted).
- **BUG-04** — Removed unreachable `if ao_factor < 0.0` clamp in `render_ssao`.
  `strength ∈ [0,1]` and `occluded/16 ∈ [0,1]` guarantee `ao_factor ≥ 0` always.
- **BUG-05** — Updated `last_d` comment in `render_visibility` to note that `d` has
  already been modified by `apply_slicing()` and the build-volume BV clamp before assignment.
- **TD-01** — `UndoStack` now uses `collections.deque(maxlen=32)` instead of a plain list.
  Eliminates the manual `pop(0)` eviction and cap logic.
- **TD-02** — Added `current_index` property to `UndoStack`; `undo()`/`redo()` print
  statements in `SceneRenderer` now use `current_index` instead of `_undo_stack._index`.
- **TD-03** — Moved `from fluidform.SceneIO import ...` from inside `_snapshot_state`/`_restore_state`
  method bodies to module-level imports in `SceneRenderer.py`.

### Bug Fixes
- **[BUG-01] CSG state now captured in undo snapshots** — `_snapshot_state()` in `SceneRenderer` now records
  `csg_type`, `csg_k`, and a full snapshot of `csg_other` (class, attrs, material), mirroring `SceneIO._serialise_obj()`.
  `_restore_state()` reconstructs `csg_other` via `_make_obj()` and re-applies the CSG operation so the Python-side
  object and the GPU `obj_buffer` are both correct after undo/redo.

### Testing
- **`Tests/test_ssao.py`** (suite `ssao`, 120 s timeout) — 6 CPU-Taichi tests covering the SSAO post-process kernel:
  disabled baseline (pixels unchanged when SSAO off), darkens-only (all hit pixels ≤ baseline after SSAO pass),
  background pixels unchanged (vis_id < 0 pixels not modified), strength=0 no-op (ao_factor=1 → identical to baseline),
  contact-shadow visibility (sphere-near-floor scene: hit-pixel mean luminance measurably lower after SSAO),
  and no NaN/Inf in pixel buffer after pass.
  Registered as `ssao` (120 s timeout) in `run_tests.py`.
  Also fixed ROADMAP.md: marked `test_scene_undo.py` as `[x]` (had been implemented but not checked off).
- **`Tests/test_scene_io.py`** (suite `scene_io`, 120 s timeout) — 9 CPU-Taichi tests covering the SceneIO
  round-trip pipeline: primitive attrs (Sphere center/radius, Box center/bounds), CSG relationships
  (`csg_type`, `csg_k`, `csg_other` class), all 8 material fields (color, alpha, metallic, roughness,
  ior, diffusivity, emissivity, radiance), skip-class `UserWarning` for MeshObject/FluidSystem/PointCloud,
  build volume / camera / lights field equality after round-trip, `sync_objects_to_gpu()` smoke test,
  graceful skip for unknown class names, and JSON validity.
  Registered as `scene_io` (120 s timeout) in `run_tests.py`.
- **`Tests/test_physics.py`** — 14 pure-Python tests covering all Physics modules:
  `IsentropicFlow` (area_ratio at throat = 1.0, P/P0 at M=2 ≈ 0.1278),
  `NormalShock` (M2 ≈ 0.5774 and P2/P1 = 4.5 at M=2),
  `PrandtlMeyerExpansion` (ν(M=2) ≈ 26.38°),
  `CaloricallyPerfectGas` (speed of sound, air at 300 K ≈ 347 m/s),
  `VanDerWaals` (repulsion dominates at high density),
  `friction_factor` (laminar f = 64/Re exact),
  `Orifice` (choked mass-flow monotone in P0),
  `NozzleDesign` Rao contour geometry checks,
  `BartzCorrelation` (h_g ∝ P0^0.8).
  Registered as `physics` (15 s timeout) in `run_tests.py`.
- **`Tests/test_undo_stack.py`** — 14 pure-Python tests covering: depth growth, oldest-eviction on overflow,
  undo on single-entry stack, undo→redo round-trip, push-after-undo truncates redo history,
  `can_undo`/`can_redo` at all border cases.  Registered as `undo_stack` (10 s timeout) in `run_tests.py`.
- **`Tests/test_scene_undo.py`** (suite `scene_undo`, 120 s timeout) — 8 Scene integration tests:
  geometry round-trip, CSG state round-trip (BUG-01 regression), material restore, RT accumulation
  reset, undo/redo pixel sanity. All pass on CPU Taichi.

### Refactoring
- **`UndoStack` extracted to `fluidform/undo_stack.py`** — no Taichi dependency; pure-Python test suites
  can now import it directly without triggering `ti.init`.

### Scene Management
- **Undo/redo stack** — `UndoStack` class (max 32 levels): `push()`/`undo()`/`redo()` + `can_undo`/`can_redo`.
  `Scene.push_undo_state()` snapshots all serialisable object attrs + materials via `_snapshot_state()`.
  `_restore_state()` applies in-place, calls `sync_objects_to_gpu()` + BVH rebuild + `rt_clear()`.
  Keyboard: `z` = undo, `y` = redo. Initial state seeded in `__init__`.
  MeshObject/FluidSystem/PointCloud stored as None (skipped). CSG state captured — see BUG-01 fix above.

- **Object picker** — Ctrl+click fires `pick_callback` → `Scene.pick_object_at(norm_x, norm_y)`.
  Reads `vis_id` G-buffer; identifies matching `self.objects[obj_id]`; prints info.
  GPU highlight: `_apply_highlight_overlay()` reads `pixels_accum` → `pixels_dof` with warm-yellow 50% tint.
  Press `x` to deselect. API: `scene.picked_object`, `scene.picked_object_id`, `scene.clear_pick()`.

### Rendering
- **SSAO** — `render_ssao()` kernel post-processes `render_standard_opaque`/`glass`;
  16 hemisphere rays per hit pixel; Gram-Schmidt tangent frame; surface bias `n * 0.02`;
  raster mode only (RT handles AO natively).
  API: `scene.ssao_enabled`, `scene.ssao_radius` (default 0.3), `scene.ssao_strength` (default 0.8).

- **Feature-adaptive hit threshold** — `hit_eps = min(last_d * 0.5, 0.001)` where `last_d` is
  the SDF value from the previous step. Fixes concentric ring artefacts on thin TPMS channels
  that the earlier distance-proportional (`d_total * k`) formula introduced.

- **RT adaptive sampling** — Welford online variance per RGB channel (`rt_m2` field).
  `_rt_mark_converged()` scanned every 8 full-res frames; pixels below `rt_adaptive_threshold`
  (default 0.001) skipped in `render_raytrace_sample`. All buffers zeroed in `_rt_clear()`.
  Expected 3–10× throughput gain on scenes with large uniform regions.

- **Depth of Field** — thin-lens model + screen-space CoC.
  RT: per-sample aperture-disk jitter; ray converged to `focal_distance` from camera. Physically accurate.
  Raster: `_apply_dof_blur()` Vogel-disk 16-sample CoC gather → `pixels_dof`.
  API: `scene.dof_enabled`, `scene.focal_distance`, `scene.aperture`.

- **SDF slice without build volume** — clips to BVH scene AABB when no build volume is present.

- **Remove recording mode** — Capture tab and `video_manager` removed from `ControlsWindow`.

### Geometry
- **IQ set 3** — `RoundCone` (type_id 26), `DeathStar` (27), `Vesica` (28).
  Python classes in `Primitives.py`; GPU helpers + evaluate_primitive dispatch; 189 smoke tests pass.

- **Additional TPMS types** — `FischerKoch` (29), `SplitP` (30), `GyroidShell` (31).
  Python classes in `fluidform/Infills.py`; GPU helpers + dispatch; coord_type fully supported.

- **SDF domain repetition / tiling** — `GeometryObject.tile(period_x, period_y, period_z, ...)`.
  Domain repetition via fract/clamp fold at compile time. O(1) GPU cost for any copy count.

### Export / Slicing
- **Slice-to-PNG export** — `SceneVoxelizer.to_slice_png(output_dir, axis, resolution, colormap)`.
  One PNG per layer; `material` (RGBA per-object colour) or `solid` (greyscale mask) modes.

- **Multi-material STL export** — `MarchingCubes.export_multi_material_stl(scene, base_filename, resolution)`.
  Groups objects by material colour; one STL per group.

- **STL export resolution control** — `resolution` kwarg on `export_sdf_to_stl` documented:
  64 = draft, 128 = standard, 256 = high, 512 = very high.

### Scene I/O
- **Scene serialisation to JSON** — `fluidform/SceneIO.py`: `save_scene()` + `load_scene()`.
  Serialises all primitives, materials, CSG trees, build volume, camera, lights.
  FluidSystem / MeshObject / PointCloud skipped with warning. Round-trip tested.

### Technical Debt
- `oob_mode` clipping in `render_visibility` — clips geometry to build volume via max() against BV exterior SDF.
- Type annotations on `GeometryObject` public API.
- Deleted `Vozelizer.py` orphan (replaced by `Voxelizer.py`).
- `ti.lang.matrix` compatibility fixes for `_sdf_pyramid`, `_sdf_octahedron`, `_sdf_cut_hollow_sphere`.

---

## February–March 2026

### Rendering
- **RT glass BSDF fix** — 8 bounces (was 5), refraction offset `0.001`; glass is transparent not metallic.
- **RT metal BSDF fix** — `fresnel_schlick(cos_i, F0)` throughput; correct energy-conserving conductor.
- **Lazy RT compilation** — first use of Ray Trace triggers one-time JIT; precompile() covers Standard only.
- **Orbit preview** — holds last settled `pixels_accum` frame during pan/zoom (no strided raster gaps).
- **RT orbit mode fix** — orbit renders one fresh single-sample RT frame per step; accumulation restarts on stop.
- **Progressive RT refinement** — stride 4 → 2 → 1; `_rt_fill_blocks()` during coarse phases.
- **TAA** — temporal frame accumulation when camera is stationary.
- **Adaptive LOD (d_scene fix)** — `lod_min` uses `d_scene` (within-scene depth), not `d_total`; prevents radial artifact.

### Performance
- **BVH GPU traversal** — stack-based O(log N) SDF evaluation via `bvh_nodes[]`.
- **Over-relaxation** — 1.2× step multiplier when `d > 1.0`.
- **Shadow optimisation** — BVH in `calc_soft_shadow_optimized`, min step size.
- **BVH dirty flag** — `_build_bvh()` is no-op on clean frames.

### Geometry
- **IQ set 1** — `RoundedBox`, `Ellipsoid`, `HexPrism`, `Octahedron`, `RoundedCylinder`, `Link`.
- **IQ set 2** — `Cone` (sdCappedCone), `TriangularPrism`, `CutSphere`, `CutHollowSphere`, `SolidAngle`.
- **Full type_id dispatch** — all 26 primitive types mapped in `sync_objects_to_gpu` + `evaluate_primitive`.

### Scene Management
- **Dynamic scene example** — `example_dynamic_spheres.py` (since replaced by `example_lens_refraction.py`).

---

## 2025

### Core Engine
- **Standard rendering mode** — cel-shading with 3-band tone quantisation.
- **Ray Trace rendering mode** — unidirectional path tracer, 8 bounces, ACES tonemapping.
- **FluidSystem** — FLIP/PIC particle fluid; billboard rendering; obstacle coupling.
- **Voxelizer** — GPU kernel → solid voxel grid; `to_csv()`, `to_numpy_rgba()`, `show()`.
- **RevolutionSolid** — analytic SDF for 2D (r,z) profile swept around Z axis.
- **Physics layer** — `gas_models`, `isentropic_flow`, `shock_models`, `heat_transfer`,
  `pipe_hydraulics`, `combustion`, `nozzle_design`, `optimization`.
- **Controls freeze fix** — GUI moved to separate tkinter `ControlsWindow`.
- **Examples consolidated** — 21 → 13 curated; `Examples/README.md` written.
