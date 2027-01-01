# FluidForm Examples

Run any example from the project root:

```bash
python Examples/<Basic|Advanced|Features>/<example_name>.py
```

| Folder | What's in it |
|---|---|
| `Basic/` | One building block per script — short, single-concept, fast to start. Start here. |
| `Advanced/` | Engineering-scale scenes: several coordinated parts, derived geometry, presentation-quality rendering. |
| `Features/` | Short demos of one subsystem (point clouds, voxeliser, volume meshing, …). |
| `Benchmark/` | Performance-regression scenes; not written as user examples. |
| `Models/` | Sample mesh assets (`Stanford_Bunny_sample.stl`: the Stanford Bunny, simplified to 15,630 triangles, courtesy of the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/)). |

**Startup times.** There is no kernel cache to warm: the render shaders
compile in a second or two on every start, so first and later runs take
the same time. The times below are to the first rendered frame, measured
headlessly on Apple Silicon (Metal) with other work running, so treat them
as upper bounds. Where an example takes longer, the extra is its own
geometry work (baking distance tables, running reports) in NumPy before
the window opens.

To smoke-test every example without opening windows:

```bash
python Tests/run_examples_headless.py
```

---

## Suggested learning order

1. `Basic/example_primitives.py` — the shape vocabulary
2. `Basic/example_booleans.py` — combining shapes
3. `Basic/example_transforms.py` — placing, rotating, warping and repeating
4. `Basic/example_materials.py` — how objects look
5. `Basic/example_lattices.py` — TPMS infills, the reason FluidForm exists
6. `Basic/example_noise.py` — surface noise (and `Features/example_surface_textures.py` for designed textures)
7. `Basic/example_pipes.py`, `Basic/example_evolving_section.py`, `Basic/example_fractal_manifold.py`, `Basic/example_pipe_fittings.py`, `Basic/example_threads.py`, `Basic/example_mesh_import.py`, `Basic/example_references.py` — routing, imported meshes, construction aids
8. `Basic/example_grid_edits.py`, `Basic/example_slicing.py`, `Basic/example_printability.py`, `Basic/example_min_feature.py`, `Basic/example_export.py` — editing, inspecting, checking and exporting a part
9. `Advanced/example_conformal_cooling.py` — your first full part built from custom SDFs
10. `Advanced/example_heat_exchanger.py` — the flagship
11. Everything else in `Advanced/` and `Features/` as interest takes you

---

## Basic — building blocks

### `Basic/example_primitives.py`
**Primitive Gallery** — twenty built-in shapes, one of each, standing on the
plate: basic solids, rounded shapes, rings and prisms, and cut and special
shapes (CutSphere, CutHollowSphere, SolidAngle, DeathStar, Polyhedron).
The recommended first script. Startup: about 10 s.

### `Basic/example_booleans.py`
**Boolean Operations** — hard and smooth union, subtraction (notched and
dimpled boxes), intersection (rounded die, lens), a hollow sphere by
subtraction and the same wall made with `thicken()`. Startup: about 3 s.

### `Basic/example_transforms.py`
**Transforms & Patterns** — `center=` translation, quaternion `orientation=`
rotation, a mirrored pair, `apply_bend`, `apply_shear`, `apply_twist`, and
the linear/grid/circular patterns and `tile()`. Twist, bend and shear pivot
about the object's centre; patterns repeat about the world origin.
Startup: about 4 s.

### `Basic/example_materials.py`
**Materials** — the same sphere in every material family: dielectric
roughness sweep, metals (presets and raw kwargs), glass (clear, tinted,
frosted, high-IOR) and emitters.
Startup: about 4 s.

### `Basic/example_lattices.py`
**TPMS Lattices** — skeletal and sheet forms of Gyroid, Schwarz P/D,
GridLattice, Fischer–Koch and Split-P, a GyroidShell, a lattice clipped to
a sphere, and a Gyroid wrapped round a cylinder (`set_cylindrical`) and
into spherical shells (`set_polar`). Startup: about 6 s.

### `Basic/example_noise.py`
**Surface Noise** — `surface_roughen` on one sphere five ways (gentle,
deep, fine grain, one octave), then on parts: a sand-cast block, a
fine-grained bar, and a twisted-then-roughened pillar (modifiers stack).
Startup: about 10 s.

### `Basic/example_pipes.py`
**Pipes and Paths** — four ways to make a tube: `Pipe` (upright, and
tilted with `orientation=`), `Helix`, `Spline` (a variable-radius hollow
coil, and two Splines smooth-unioned into a branch) and
`PipeNetworkBuilder` (nodes and edges in, connected pipes out).
Startup: about 3 s (the spline pipes' distance tables bake on the GPU; about 15 s in NumPy without one).

### `Basic/example_grid_edits.py`
**Grid Edits** — bake the scene to a voxel grid of distances and edit it:
`fillet` rounds every edge of a three-box bracket, joints included, a grid
boolean (`bool_subtract` with a second scene) drills two holes, and `shell`
hollows it; a slice shows the wall. Explains why fillet erases anything
thinner than twice its radius. Startup: about 17 s.

### `Basic/example_printability.py`
**Printability** — the classic overhang test (arms at 60°, 50°, 35° and flat)
on a build volume with a 45° self-supporting limit: the overhang overlay
shows the two arms that need support, `PrintabilityAnalyser` reports it,
searches 60 build directions and counts the support pillars.
Startup: about 30 s (the orientation search runs every start).

### `Basic/example_min_feature.py`
**Minimum feature size** — two blocks with a 0.3 mm slot between them, a
0.4 mm fin and a 0.5 mm pin, checked against a 0.8 mm printer minimum:
`scene.check_min_feature` tints thin walls magenta and narrow gaps cyan, and
returns a report.
Startup: about 15 s.

### `Basic/example_export.py`
**Export** — a locating pin written to `exports/` as STL (MarchingCubes),
exact STEP (`export_step`, plain Box/Sphere/Cylinder) and JSON
(`save_scene`), then reopened from the JSON with `load_scene`.
Startup: about 6 s.

### `Basic/example_slicing.py`
**Slice Planes** — a ball with a 1.5 mm skin round a gyroid core, cut in
half by slice 0; the docstring covers the four states and the distance-map
visual. Startup: about 5 s.

### `Basic/example_evolving_section.py`
**Evolving Section** — one `TransitionSection` as a vent adapter: a round
duct whose channel buds into 16, which then glide to a rectangular grid as
the duct morphs from a circle to a rounded rectangle. Copper wall (with
skin) and blue channels, as two `EvolvingSection` bands of the same
generator, cut lengthwise by slice 0. Prints how far the channels move and
the closest they come. `Advanced/example_coral_vent.py` is the full
version. Startup: about 4 s.

### `Basic/example_coral_cores.py`
**Coral Heat-Exchanger Cores** — cores from the new
`fluidform.evolving_section`, a solid whose 2D cross-section evolves
continuously along its length. *Budding coral*: one round channel pinches
and divides, again and again, into 64 lobed channels (Murray's-law
diameters) inside a flaring skin; one circuit plus a shell. *Vortex
labyrinth*: a two-fluid interface twisted by nested vortices into spirals
on spirals and back, so both ends are plain halves with one port per
fluid; each fluid provably stays one connected piece. Sectioned by two
slice planes: drag slice 1 up and down the cores to watch the section
evolve (`--sections` adds a filmstrip of slices too). A third core, *coral
maze*, grows a spanning-tree maze from a single channel and retracts it;
name cores on the command line (`budding`, `maze`, `labyrinth`, `tri` for a
3-way-splitting core, `chain` for one channel budding into 8 and then a
maze growing in every bud, and `disc` for 64 channels laid out to fill a
circle instead of a rectangle) to choose. At startup each core prints a report
per station: pieces per fluid, wetted perimeter, wall thickness and how far
the walls lean. A feature demo, moved from Advanced: as oil coolers against a
same-envelope shell-and-tube, the labyrinth measured about 7x worse and the
budding core about 1.4x (2x only with a Bell-Delaware derate), short of the
Advanced bar of 2x (the module docstring has the numbers). Startup: about 30 s (default 3 cores; more with `--sections`).

### `Basic/example_fractal_manifold.py`
**Fractal Manifold** — one equal-path `FractalManifold` tree (`mirror=False`):
an inlet that splits four times, H-tree fashion, into 16 tubes standing on
the plate, every branch descending at 50°. Startup prints the generation
table (count, length and diameter per level) and checks Murray's law,
r_parent³ = 2 r_child³, at every split. Startup: about 3 s.

### `Basic/example_pipe_fittings.py`
**Pipe Fittings** — four pieces of pipework sized from abridged ASME B36.10 /
EN 1092-1 tables and sectioned at z = 0 so the bores show: a DN50 / PN16
flanged spool, a copper coil in a DN150 shell, a round-to-rectangular duct
with a 90° bend, and a DN250 vessel with a DN50 nozzle, reinforcement pad and
saddles. Prints pressure-wall and nozzle-area checks at startup. Every part
is a `CustomSDF` (WGSL plus NumPy).

### `Basic/example_threads.py`
**Threads** — the `Thread` primitive: one external thread per standard
(ISO metric, UNC, UNF, tapered NPT, BSP, AN), a tapped M10 hole made by
subtracting a thread from a block with its matching bolt, and a tilted
tapped hole using `orientation=`. Startup: about 4 s.

### `Basic/example_mesh_import.py`
**Mesh Import Round-Trip** — the Stanford Bunny STL voxelised into a 128³
SDF and stood upright on the plate. The controls panel's Build tab has the
overhang overlay ("Show Overhangs") and "Export STL". Startup: about 14 s.

### `Basic/example_references.py`
**Reference Geometry** — Gizmos, datum planes clipped to the build chamber,
construction lines, a reference image fixed in the scene (`RefImage`) and the
same picture as a window overlay (`import_reference_image`, panned and faded
from the controls panel's Reference tab). Startup: about 4 s.

---

## Advanced — engineering-scale scenes

### `Advanced/example_heat_exchanger.py`
**Gyroid Counterflow Heat Exchanger**: a printed AlSi10Mg liquid-to-liquid
exchanger for a 2 L/min water loop. The core is one graded gyroid field: the
hot and cold labyrinths and the wall between them are thresholds of the same
field, so they can never mix. Hot water runs axially through G1/2 ports; cold
water drops through G3/8 ports into volute headers and runs against it. Each
port owns its end of the lattice without sweeping the gyroid through its
levels: in each cold header the hot channels turn cold, but the sheets stay as
fins, behind a 0.8 mm plate, and each hot port's end of the dome is all hot
behind a steep plane. The part prints as it stands, with no support: outside
faces are 50-55 deg, bores have teardrop crowns, no layer starts in the air,
and closed cells (trapped powder) are found and plugged at build time. Ports
are ISO 228-1 / ISO 1179-1 G threads, printed full form (the Whitworth
profile, right-hand; the fluids stop inside the minor diameter), with faced
bosses (0.5 mm stock); four M5 counterbores bolt it down from
above. `--report` compares it with a compact shell-and-tube exchanger (Wakao &
Kaguei plus Ergun for the gyroid; Hausen, Gnielinski and Kern for the
baseline): at equal pumping power about 5x the UA per kilogram (2.3x with the
gyroid's heat transfer halved and its pressure drop doubled). It is no
smaller: about 1.7x per litre. Rounded port values: check the standards.
`--render out.png` path-traces it headlessly. Four `CustomSDF`s; needs scipy.
`main.py` at the repo root is a shim for this file, used by
`Renders/generate_renders.py`. `Tests/test_heat_exchanger.py`. Build: about
12 s (mostly the closed-cell scan).

### `Advanced/example_midsole.py`
**Graded Lattice Midsole** — a printed TPU running-shoe midsole for a right
foot, about US men's 9 (272 mm long, 107 mm across the ball), shaped like a
real one: a heel cup with a 10 mm rim, a medial arch wall, an 8 mm drop, a
rocker (14 mm toe spring, bevelled heel) and an outline that curves in at the
arch. Its core is one strut gyroid, graded from a plantar pressure map: each
point gets the solid fraction that compresses by the same 30 % under its own
peak pressure (E/E_s ~ phi^2), so the struts are thick under the heel and the
ball and thin under the arch, never below a printable 1.3 mm. Against a
uniform lattice of the same mass, the graded heel carries 2.5x the load
before it bottoms out (the uniform one bottoms out under the runner's peak);
a uniform lattice that doesn't is 1.5x the mass; EVA tuned to the same peak
compression is lighter but sinks 3.9x unevenly. `--compare` prints the
table, `--cut` cuts the sole along the line of pressure peaks, `--render` a
path-traced picture of that cut with its face tinted by solid fraction, and
`--pressure grid.csv` grades from a measured pressure plate. One `CustomSDF`
(WGSL plus NumPy) whose numbers, the cut among them, are live parameters.
The built-in pressure map is illustrative (Gaussians shaped like published
maps). `Tests/test_midsole.py`.

### `Advanced/example_coral_vent.py`
**Coral Injector**: a 64-point fuel-gas injector and premix head for a 40 kW
duct burner. It bolts into a DN80 air line (EN 1092-1 PN16 flange) and hands
a fully fuelled stream to a rectangular burner (an outlet frame with 8 M5
tapped holes). Gas comes in through a G1/4 side port. One channel buds into
64 laid out to fill the circle (`DiscSplittingSection`); the 64 then glide
to an 8 x 8 grid of tips while the housing morphs from round to rectangular
(`TransitionSection`, matched by least total squared move). The report runs
a reduced-order model (eddy diffusion from Churchill friction, Darby 3-K
fittings, Bajura manifold regain) against a drilled 4-arm, 16-hole spider:
about 2.3x shorter mixing measured from the inlet flange (418 mm, of which
the head is 276, against 948 mm to a 5% CoV), the flow to each tip over
100x more even, and about a third of the fuel pressure drop.
Fuel and air stay apart inside the head, so nothing can burn in it; the
report gives the core-flow flashback margin (3 m/s against about 0.25 m/s),
and boundary-layer flashback is left to the burner.
Holes that get machined are printed undersize. It prints axis-up with no
support: hexagonal pipe and boss, a teardrop bore, a 45° chamfer under the
frame, walls leaning at most ~34°, and no sealed pockets. `--render path`
writes a headless path-traced image.
Every part is a `CustomSDF` (WGSL plus NumPy).
Startup: about 80 s (the section and flow reports run in NumPy every start; `report=False` skips them).

### `Advanced/example_manifold.py`
**Auto-routed Hydraulic Manifold**: a two-station ISO 4401-03 (CETOP 3) valve
manifold whose oil channels are routed by a solver, after LEAP 71's
ManyManifolds process. It has the same envelope, ports and valve pads as a
drilled 6061 block. Inside, each channel starts as a curve between its ports. It
is optimised by L-BFGS on length plus bending, with penalties for clearance
between nets, the valve bolt holes and a 1.5 D least bend radius. The curves are
resampled between rounds so they grow where they are pushed. Channels of one net
share a trunk and branch in a smooth Y; each bore holds the larger port size and
narrows near the smaller one. Bores grow a teardrop crown where they run flatter
than 45 deg, so they print without support. Struts drop from the tube undersides
by tube radius and slope; port bosses have keels and the pads sit on 45 deg
hoppers. Side ports are ISO 6149 O-ring boss ports (spot face, and a printed
pre-bore inside the tap-drill circle), and four feet on the base carry M8
holes tapped from below for mounting. The flow volumes are subtracted last, so `--stl` writes a print-ready
part. The report compares it with the drilled block: 2.7x lighter and 2.4-8.8x
less pressure lost per path (Churchill friction plus Darby 3-K fittings).
`--batch N` routes N random port sets (`random_spec`, about 21 s each) and
`--stl-dir` exports them. One `CustomSDF`; needs scipy. Routing takes about
25 s at startup.

### `Advanced/example_micromixer.py`
**Multilamination Micromixer Chip** — a resin-printed chip that mixes an
aqueous sample into a thicker reagent at 1 : 3, fed by two syringe pumps
through 1/4-28 flat-bottom ports. Each fluid splits down its own planar tree
(Murray radii, leaf radii solved for equal path pressure) into 8 and 9 leaves.
Each leaf flattens into a slot as wide as its share of the flow, so 17
alternating stripes enter a 28 mm sheet that a taper squeezes into a
0.5 mm channel. Scored with a Fourier stripe-segregation model against a PEEK
tee feeding the same channel: about 110x shorter to 99 % mixed, about 6x
faster. The outlet port is in the bottom face, on the inlets' axis, so the
chip sits inline. Prints upright with no support (every ceiling within 45°,
knife-edge slot walls, cone-crowned outlet bore and pilot). `--report` prints
the numbers, `--render` a path-traced picture and `--stl` the chip. Four
`CustomSDF` parts.
Startup: about 3 s.

### `Advanced/example_generative_bracket.py`
**Generative Engine Bracket**: the Ti-6Al-4V bracket from GE's 2013 jet-engine
bracket challenge, which holds a cowling during engine service. It has four
0.375 in bolts on a flat pad and a clevis for a 0.75 in pin, and is loaded by
the challenge's four cases (8000 lbf up, 8500 lbf horizontal, 9500 lbf at
42 deg, and 5000 lb in of torsion). It is topology-optimised with
`optimise_topology` (SIMP, with an overhang filter along the build direction)
on a half model of 3 mm voxels, for all four cases at once, each weighted by
the baseline's compliance. Its bosses and arms are keep regions. The density
becomes a smooth distance field that a `CustomSDF` reads and draws the exact
interfaces on. It prints with the mounting face down and no support. The pin
bore prints as a teardrop and the bolt holes 0.5 mm undersize; there are no
islands and no sealed pockets. The baseline is milled from billet with the
same interfaces, sized until its peak stress sits just under the allowable,
and analysed by the same voxel FEA at 1 mm. Against it the printed bracket is
2.1x lighter (368 g vs 776 g) and 1.42-2.27x stiffer in every case, with peak
stresses under min(F_ty, F_tu / 1.5) = 598 MPa. The ratios are re-checked on
1.5 mm voxels, because the FEA is not mesh-converged. Interfaces and load
directions are representative, since the challenge's drawing isn't public in
full; the docstring lists every assumption. `--report` prints the numbers,
`--render` a path-traced picture next to the glass baseline, and `--stl` the
part as printed. The optimisation takes about 5 minutes once and is cached
in `~/.cache/fluidform`. Startup after that: a few seconds.

### `Advanced/example_conformal_cooling.py`
**Conformal-Cooled Mould Core Insert** — the core insert of an injection
mould for a polypropylene tray, printed in maraging steel 1.2709, against the
machined H13 insert it replaces (two baffled wells fed by drillings). One
teardrop channel spirals up the drafted walls, round the top fillet and in
across the top 7 mm under the moulding surface, then drops down the axis to
the outlet. The core is solid: the report shows that hollowing its interior
would change nothing in cooling, so a lattice there isn't worth its powder
drains. The interfaces are real: G1/8 ports, M8 tapped holes from the back,
Ø8 H7 dowels and Ø3 H7 ejector holes, all printed undersize and finished to
size (`machined=False` gives the part as printed). It prints without support:
no face overhangs more than 45 deg, no islands, no sealed pockets. `--report`
runs the comparison: a 3D finite-difference conduction model at 1 mm, with
Dittus-Boelter water films, Churchill friction and the standard cooling-time
formula. Result: 3.7x less surface temperature spread under the plastic
(9.6 K vs 35.7 K) and a 1.33x shorter cycle (15.4 s vs 20.5 s), at 1.8 bar.
`--map out.png` adds the picture: both moulding surfaces laid flat, side by
side, on one temperature scale. `--render out.png` path-traces the channel
through the smoky steel, cut on the core's axis, and `--stl` exports the
print. Every part is a `CustomSDF` (WGSL plus NumPy).
`Tests/test_conformal_cooling.py`. Startup: about 6 s.

## Features — single-subsystem demos

### `Features/example_field_infill.py`
**Field-Driven Infill** — a `PointCloudField` bakes a Gaussian RBF density
into a voxel grid that modulates Gyroid thickness: reinforce only where
stress concentrators demand it. Startup: about 3 s.

### `Features/example_fluid_gyroid.py`
**Gyroid Packed-Bed Filter** — a recirculating rig: particle fluid from a
nozzle hits a deflector, runs down a funnel, trickles through a gyroid
packed bed in a glass housing and drains into a sump, from which a "pump"
recycles it. The lattice is both rendered geometry and the collision
obstacle; Darcy-style bed drag is a small per-frame NumPy step.
Startup: about 3 s.

### `Features/example_lens_refraction.py`
**Lens Refraction** — a biconvex lens, a plano-concave lens and a ball lens
in front of a test chart (a `RefImage` fixed in the scene: a grid with an
"F" behind each lens), so inversion, magnification and distortion of the
picture read at a glance.
Also the pattern for animated scenes: the biconvex lens glides toward the
chart and back (its "F" flips from inverted to upright) by attribute
mutation + `sync_objects_to_gpu()` from a custom loop.
Startup: about 3 s.

### `Features/example_lenses.py`
**Optical Lenses** — 8 lens profiles from CSG (biconvex, plano-concave,
plano-convex, meniscus, ball, vesica, dome, bowl) in front of a red sphere
so refraction is visible. Startup: about 4 s.

### `Features/example_glass_media.py`
**Glass Media** — what fills a glass object (`set_medium`): amber slabs 2, 5 and
10 mm thick tinted once (all one colour) and as absorbing resin (deeper the
thicker), an opal sphere that scatters light, and smoky quartz that scatters
mostly onward. `--render PATH [--quick]` path-traces it. Startup: about 4 s.

### `Features/example_denoise.py`
**Denoise** — the lamp-lit room of `example_lamps.py` at 16 samples per pixel,
as traced and cleaned up by Intel Open Image Denoise (guided by the albedo and
normal), side by side. Needs `pip install 'fluidform[denoise]'`. `--render PATH
[--quick]` writes the comparison; the window opens with the Render tab's Denoise
toggle on. Startup: about 4 s.

### `Features/example_lamps.py`
**Lamps** — a gyroid lattice block, a glazed ball and a floor in a dark room, lit
only by two emissive objects: a small warm lamp and a cool strip light. The path
tracer aims a ray at a lamp from every diffuse surface, so it settles in a few
dozen samples. `--render PATH [--quick]` path-traces it. Startup: about 4 s.

### `Features/example_pointcloud.py`
**Point Cloud Galaxy** — a procedural spiral galaxy generated in NumPy and
rendered with the `PointCloud` system. Startup: about 3 s.

### `Features/example_voxelizer.py`
**Voxelizer Showcase** — a multi-object scene converted to a solid voxel
grid in NumPy, fill statistics, CSV export, and a still
point-render preview in the system image viewer. Startup: about 3 s.

### `Features/example_polyhex_meshing.py`
**PolyHex Volume Meshing** — an implicit SDF converted to a hybrid
hex/polyhedral volume mesh, rendered as a wireframe.
Startup: about 5 s (the wireframe grid bakes on the GPU, about 75 s in NumPy without one; the meshing takes about a second).

### `Features/example_procedural_tree.py`
**Procedural Fractal Tree** — a 10-level recursive tree from tapered
`LineSegments`, with emissive glass leaves; BVH acceleration keeps hundreds
of primitives interactive. Startup: about 4 s (the branch grids bake on the GPU; about 25 s in NumPy without one).

### `Features/example_structural_optimisation.py`
**Structural Optimisation** — a 120 mm bridge block topology-optimised to 30% of
its material (`optimise_topology`) beside a cantilever beam filled with a gyroid
graded to a safety factor of 2 (`grade_lattice`). `--report` prints the numbers,
`--render PATH [--quick]` saves a picture, `--printable` keeps the bridge
self-supporting for printing upright. Startup: about two minutes (the
optimisation runs on the CPU first; `--quick` runs coarser, in about 40 s).

### `Features/example_flow.py`
**Flow** — water-glycol through an S-shaped cooling passage in a block, solved from the
model itself and drawn on the passage's walls, the block cut open to show them
(`fluidform.physics.flow`, which needs the [Streamwise](https://github.com/ondatum-xyz/Streamwise) solver). `--heat` colours by heat
instead of pressure; `--lines` draws streamlines with moving pulses, `--slice` the
speed on the cut and `--volume` the whole field. `--render PATH` saves a picture with its colour scale.
Startup: under a minute on an Apple M4 (the solve comes first).

### `Features/example_nozzle_flow.py`
**Nozzle Flow** — air at 12 bar through a converging-diverging nozzle, cut open: the
speed of sound at the throat, Mach 2 at the exit and the shock pattern in the jet. The
Flow tab switches between Mach number, pressure and temperature. Needs the Streamwise solver too.
`--render PATH` saves a picture. Startup: about a minute on an Apple M4 (the solve comes first).

### `Features/example_production_finishes.py`
**Production Finishes** — one part five times: as designed, then with the
FDM, powder bed, resin and machined finishes (`obj.set_finish(...)`): layer
steps and grooves, skin ridges, grain, ball-end scallops. Render only: the
exports keep the designed surface. Startup: about 5 s.

### `Features/example_production_limits.py`
**Production Limits** — one awkward part checked against FDM, powder bed and
CNC limits (`obj.check_production()`): overhangs, thin walls, narrow gaps and
trapped voids tinted, and the part as a 3 mm ball-end mill leaves it. Run with
`--optimise` to print what `optimise_for_production()` would change.
Startup: about 10 s.

### `Features/example_surface_textures.py`
**Surface Textures** — height maps displaced into the shape with
`displace()`: a knob with a diamond knurl wrapped round it, a block tiled
with hexagons on every face, raised lettering on a plate and a ball with
engraved cells. `--render PATH [--quick]` saves a picture; `--stl PATH`
exports the knob. See the manual's Surface Textures page.

### `Features/example_ct_vertebra.py`
**CT scan to a print model** — `fluidform.medical` reads an open CT series
(CC0, downloaded once, 24.7 MB) as Hounsfield units, crops one lumbar
vertebra and thresholds it into an SDF (`ScanObject`); the model is a 1 mm
solid skin round a gyroid core. `--phantom` uses a synthetic CT instead of
the download; `--report`, `--export DIR` and `--render PATH [--quick]` run
without a window; `--dicom DIR --roi ...` takes your own scan. See the
manual's Medical Imaging page.

---

## Benchmarks

`Benchmark/` holds performance-regression and stress scenes. They aren't
maintained as user examples and aren't run by `run_examples_headless.py`.
