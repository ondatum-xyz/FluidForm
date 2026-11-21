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
| `Models/` | Sample mesh assets (`Stanford_Bunny_sample.stl`). |

**Startup times.** The first run of an example compiles its Taichi
kernels; later runs load them from the offline cache. The times below are
first-run (cold) / cached (warm) to the first rendered frame, measured
headlessly on Apple Silicon (Metal). Ray Trace mode compiles separately the
first time you switch to it (controls panel → Render → Ray Traced), which
adds roughly a minute.

To smoke-test every example without opening windows:

```bash
python Tests/run_examples_headless.py
```

---

## Suggested learning order

1. `Basic/example_primitives.py` — the shape vocabulary
2. `Basic/example_booleans.py` — combining shapes (and the one-op-per-object rule)
3. `Basic/example_transforms.py` — placing, rotating, warping and repeating
4. `Basic/example_materials.py` — how objects look
5. `Basic/example_lattices.py` — TPMS infills, the reason FluidForm exists
6. `Basic/example_noise.py` — surface noise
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
The recommended first script. Startup: 5.7 s / 0.9 s.

### `Basic/example_booleans.py`
**Boolean Operations** — hard and smooth union, subtraction (notched and
dimpled boxes), intersection (rounded die, lens), a hollow sphere by
subtraction and the same wall made with `thicken()`. Each object carries
exactly one CSG op. Startup: 4.1 s / 0.8 s.

### `Basic/example_transforms.py`
**Transforms & Patterns** — `center=` translation, quaternion `orientation=`
rotation, a mirrored pair, `apply_bend`, `apply_shear`, `apply_twist`, and
the linear/grid/circular patterns and `tile()`. Twist, bend and shear pivot
about the object's centre; patterns repeat about the world origin.
Startup: 4.8 s / 0.9 s.

### `Basic/example_materials.py`
**Materials** — the same sphere in every material family: dielectric
roughness sweep, metals (presets and raw kwargs), glass (clear, tinted,
frosted, high-IOR) and emitters. Best in Ray Trace mode.
Startup: 3.4 s / 0.8 s.

### `Basic/example_lattices.py`
**TPMS Lattices** — skeletal and sheet forms of Gyroid, Schwarz P/D,
GridLattice, Fischer–Koch and Split-P, a GyroidShell, a lattice clipped to
a sphere, and a Gyroid wrapped round a cylinder (`set_cylindrical`) and
into spherical shells (`set_polar`). Startup: 9.3 s / 1.0 s.

### `Basic/example_noise.py`
**Surface Noise** — `surface_roughen` on one sphere five ways (gentle,
deep, fine grain, one octave), then on parts: a sand-cast block, a
fine-grained bar, and a twisted-then-roughened pillar (modifiers stack).
Startup: 8.0 s / 1.1 s.

### `Basic/example_pipes.py`
**Pipes and Paths** — four ways to make a tube: `Pipe` (upright, and
tilted with `orientation=`), `Helix`, `Spline` (a variable-radius hollow
coil, and two Splines smooth-unioned into a branch) and
`PipeNetworkBuilder` (nodes and edges in, connected pipes out).
Startup: 16 s / 4.5 s.

### `Basic/example_grid_edits.py`
**Grid Edits** — bake the scene to a voxel grid of distances and edit it:
`fillet` rounds every edge of a three-box bracket, joints included, a grid
boolean (`bool_subtract` with a second scene) drills two holes, and `shell`
hollows it; a slice shows the wall. Explains why fillet erases anything
thinner than twice its radius. Startup: 8.9 s / 1.6 s.

### `Basic/example_printability.py`
**Printability** — the classic overhang test (arms at 60°, 50°, 35° and flat)
on a build volume with a 45° self-supporting limit: the overhang overlay
shows the two arms that need support, `PrintabilityAnalyser` reports it,
searches 60 build directions and counts the support pillars.
Startup: 6.7 s / 6.7 s (the orientation search runs every start).

### `Basic/example_min_feature.py`
**Minimum feature size** — two blocks with a 0.3 mm slot between them, a
0.4 mm fin and a 0.5 mm pin, checked against a 0.8 mm printer minimum:
`scene.check_min_feature` tints thin walls magenta and narrow gaps cyan, and
returns a report.
Startup: about 9 s.

### `Basic/example_export.py`
**Export** — a locating pin written to `exports/` as STL (MarchingCubes),
exact STEP (`export_step`, plain Box/Sphere/Cylinder) and JSON
(`save_scene`), then reopened from the JSON with `load_scene`.
Startup: 3.9 s / 1.3 s.

### `Basic/example_slicing.py`
**Slice Planes** — a ball with a 1.5 mm skin round a gyroid core, cut in
half by slice 0; the docstring covers the four states and the distance-map
visual. Startup: 4.5 s / 0.8 s.

### `Basic/example_evolving_section.py`
**Evolving Section** — one `TransitionSection` as a vent adapter: a round
duct whose channel buds into 16, which then glide to a rectangular grid as
the duct morphs from a circle to a rounded rectangle. Copper wall (with
skin) and blue channels, as two `EvolvingSection` bands of the same
generator, cut lengthwise by slice 0. Prints how far the channels move and
the closest they come. `Advanced/example_coral_vent.py` is the full
version. Startup: 5.3 s / 1.1 s.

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
Advanced bar of 2x (the module docstring has the numbers). Startup: 17 s / 4.8 s (default 3 cores; more with `--sections`).

### `Basic/example_fractal_manifold.py`
**Fractal Manifold** — one equal-path `FractalManifold` tree (`mirror=False`):
an inlet that splits four times, H-tree fashion, into 16 tubes standing on
the plate, every branch descending at 50°. Startup prints the generation
table (count, length and diameter per level) and checks Murray's law,
r_parent³ = 2 r_child³, at every split. Startup: 3.8 s / 0.8 s.

### `Basic/example_pipe_fittings.py`
**Pipe Fittings** — four pieces of pipework sized from abridged ASME B36.10 /
EN 1092-1 tables and sectioned at z = 0 so the bores show: a DN50 / PN16
flanged spool, a copper coil in a DN150 shell, a round-to-rectangular duct
with a 90° bend, and a DN250 vessel with a DN50 nozzle, reinforcement pad and
saddles. Prints pressure-wall and nozzle-area checks at startup. Every part
is a `CustomSDF` (WGSL plus NumPy, no Taichi).

### `Basic/example_threads.py`
**Threads** — the `Thread` primitive: one external thread per standard
(ISO metric, UNC, UNF, tapered NPT, BSP, AN), a tapped M10 hole made by
subtracting a thread from a block with its matching bolt, and a tilted
tapped hole using `orientation=`. Startup: 4.4 s / 0.8 s.

### `Basic/example_mesh_import.py`
**Mesh Import Round-Trip** — the Stanford Bunny STL voxelised into a 128³
SDF, stood upright on the plate, and exported back to STL (press `E`).
Press `H` for the overhang heat-map. Startup: 4.8 s / 1.6 s.

### `Basic/example_references.py`
**Reference Geometry** — Gizmos, datum planes clipped to the build chamber,
construction lines, a reference image fixed in the scene (`RefImage`) and the
same picture as a window overlay (`import_reference_image`, panned and faded
from the controls panel's Reference tab). Startup: 10.6 s / 1.1 s.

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

### `Advanced/example_cpu_cooler.py`
**Optimised CPU Cooler** — a 92 mm top-down cooler for an AM4 socket:
spreader, gyroid fin block, fan frame, one printed aluminium (AlSi10Mg) part
of 401 g. Every 2 mm cell of the fin block has its own solid fraction and
cell size (5–10 mm), and the gyroid type can vary too (planar, cylindrical
round the fan axis, spherical round the die), chosen by adjoint gradient
optimisation run to convergence. The model couples Darcy airflow with
conduction and convection and trades die temperature against fin mass, with
the minimum wall counted so the mass it trades is the mass that prints. The
result is a dense trunk over the die feeding fine fins, 28% lower thermal
resistance than the best uniform gyroid of the same mass. The base has four
screw pads at the AM4 54 x 90 mm pattern, with access wells through the fins
and frame. `--fit` checks the real part against Intel and AMD sockets
(pattern, mass, centre of gravity; the sources are secondary, so check them).
Each build seals closed powder pockets and writes air velocity / temperature /
heat flux plots to `Renders/cpu_cooler_fields.png`; `--video` renders the
evolution to `Renders/cpu_cooler_evolution.mp4` (not tracked). The design is
cached; `--fresh` re-optimises (~30 s). Needs scipy.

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
about 7x shorter mixing (142 mm against 948 mm to a 5% CoV), the flow to
each tip about 100x more even, and about a third of the fuel pressure drop.
Holes that get machined are printed undersize. It prints axis-up with no
support: hexagonal pipe and boss, a teardrop bore, a 45° chamfer under the
frame, walls leaning at most ~34°, and no sealed pockets. `--render path`
writes a headless path-traced image.
Every part is a `CustomSDF` (WGSL plus NumPy, no Taichi).
Startup: 11 s / 2.9 s.

### `Advanced/example_fractal_mixer.py`
**Fractal Lamination Mixer Cartridge** — a clear resin cartridge for a
diagnostic assay. A sample and a reagent each split through a 5-level fractal
tree (every path the same length and volume) into 32 jets, which open
alternately into the crests and troughs of a 45° corrugated band, so the two
fluids lie in 64 stripes about 1 mm wide and mix by diffusion along a 20 mm
run. Against a centre-fed plenum of the same volume, the tree gives 2.1x more
uniform jet flow and about 50x less spread in arrival time, with every channel
diameter scattered by the printer's tolerance (resistance network plus Monte
Carlo). Against a plain 1/4-28 PEEK tee it mixes 2.3x faster in a 17x shorter
run. Three 1/4-28 flat-bottom ports on top, printed undersize for the #3 tap
drill ("check the standard"); M3 clearance holes in the flange. Prints flange
down with no support: every ceiling leans at most 45°, no islands, and every
void drains. One `CustomSDF` per part (NumPy and WGSL, Lipschitz 1). `--report`
prints the comparison; `--render out.png` path-traces it headless; `--stl`
exports the body.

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
### `Advanced/example_organic_mixer.py`
**Multilamination Micromixer Chip** — a resin-printed chip that mixes an
aqueous sample into a thicker reagent at 1 : 3, fed by two syringe pumps
through 1/4-28 flat-bottom ports. Each fluid splits down its own planar tree
(Murray radii, leaf radii solved for equal path pressure) into 8 and 9 leaves.
Each leaf flattens into a slot as wide as its share of the flow, so 17
alternating stripes enter a 28 mm sheet that a taper squeezes into a
0.5 mm channel. Scored with a Fourier stripe-segregation model against a PEEK
tee feeding the same channel: about 110x shorter to 99 % mixed, about 6x
faster. Prints upright with no support (every ceiling within 45°, knife-edge
slot walls, teardrop outlet bore). `--report` prints the numbers, `--render`
a path-traced picture and `--stl` the chip. Four `CustomSDF` parts.
Startup: 4.1 s import, 0.4 s build.

### `Advanced/example_coral_cores.py`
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
the walls lean. Startup: 17 s / 4.8 s (default 3 cores; more with `--sections`).

### `Advanced/example_conformal_cooling.py`
**Conformal-Cooled Mould Core Insert** — the core insert of an injection
mould for a polypropylene tray, printed in maraging steel 1.2709, against the
machined H13 insert it replaces (two baffled wells fed by drillings). One
teardrop channel spirals up the drafted walls, round the top fillet and in
across the top 7 mm under the moulding surface, then drops down the axis to
the outlet; the interior is a graded gyroid under a 50 deg roof with powder
drains. The interfaces are real: G1/8 ports, M8 tapped holes from the back,
Ø8 H7 dowels and Ø3 H7 ejector holes, all printed undersize and finished to
size (`machined=False` gives the part as printed). It prints without support:
no face overhangs more than 45 deg, no islands, no sealed pockets. `--report`
runs the comparison: a 3D finite-difference conduction model at 1 mm, with
Dittus-Boelter water films, Churchill friction and the standard cooling-time
formula. Result: 3.7x less surface temperature spread under the plastic
(9.6 K vs 35.6 K) and a 1.33x shorter cycle (15.4 s vs 20.5 s), at 1.8 bar.
`--render out.png` path-traces it headless and `--stl` exports the print.
Quarter-section cutaway. Every part is a `CustomSDF` (WGSL plus NumPy, no Taichi).
`Tests/test_conformal_cooling.py`. Startup: 5.9 s / 1.0 s.

### `Advanced/example_mechanical_assembly.py`
**Printed Gearbox Housing**: a 14:34, m3 spur-gear reducer (1450 rpm in) whose
housing is printed in AlSi10Mg instead of cast in grey iron. The cast baseline
(`--cast`) is a plain 6 mm-wall box. The printed housing has a 3 mm skin and
30 mm cooling fins on the walls and lid, trimmed back around the bearing bosses.
It has an oil gutter feeding the bearings, a sump that drains flush to an
M16x1.5 plug, and lugs for M8 cap screws (ISO 4762) going into blind tapped
holes. Bearing seats, taps and the plug print undersize with 0.5 mm stock to
machine out. Every bore has a teardrop crown, and every face is within 45 deg
of vertical: it prints without support, without islands or walls under 2 mm,
and with no sealed pockets. Interfaces (62xx bearings, ISO 273 clearance, tap
drills) come from abridged tables: check the standard before cutting metal.
`--report` compares the two housings around the same gears and bearings. The
printed one is 2.7x lighter (1.91 vs 5.16 kg) and has 2.5x the thermal rating
(13.4 vs 5.3 kW). The heat balance follows ISO/TR 14179, using Churchill-Chu and
Bar-Cohen-Rohsenow convection with fin efficiency. Gears are rated to ISO 6336
and seat deflection is held under half the ISO 1328 class 7 helix tolerance.
The report also says plainly that past 5.4 kW the 6204 input bearing, not the
housing, is the limit. `--render out.png` writes a path-traced image. Every
part is a `CustomSDF` (WGSL plus NumPy, no Taichi).

### `Advanced/example_pipe_engineering.py`
**Printed Distribution Header** — a DN50 PN16 cooling-water header, one
inlet to three DN25 outlets, printed in one piece in 316L beside the
fabricated header it replaces (Sch 40 run, welded cap, three set-on
branches with weld-neck flanges: nine welds). Same EN 1092-1 flanges in the
same places; inside, the branches leave the run as 50° swept laterals, the
run narrows after each one and the last outlet is the run turning up, so no
dead end. A Darcy / 3-K model (Churchill friction, Darby fittings, Crane
contractions) puts the pressure lost to every outlet 2.3-3.9x lower, printed
at startup with the masses and wall checks. Printable standing as
installed: teardrop bores, a keel and windowed web down to two feet,
flanges on 45° chins and cones, no supports. Two `CustomSDF`s, sectioned at
z = 0. `--render PATH` path-traces it headlessly, `--stl PATH` exports the
printed part. Tests: `Tests/test_pipe_engineering.py`.

### `Advanced/example_mesh_lattice_mould.py`
**From a Scan to Two Production Parts**: the Stanford Bunny's STL, imported as
an SDF, made into two parts a bureau would make, each against the
conventional way. An SLS PA12 lattice part has a 2 mm skin round a skeletal
gyroid that thickens towards it, two powder-escape holes and two M4 insert
bosses. It is 2.6x lighter than the bunny sintered solid and at least as stiff
per gram in bending and compression (slice sandwich model, Gibson-Ashby core),
with no sealed powder. A binder-jet sand mould casts it in A356: a cavity grown
1.3% for shrinkage with 2 mm machining stock, a Bernoulli-tapered sprue, a
50 mm ceramic foam filter and a bottom-gated runner. Metal enters the cavity at
0.40 m/s, under Campbell's 0.5 m/s, against 1.54 m/s in a conventional
top-poured block mould (3.9x). A Chvorinov riser feeds the thickest section.
The middle object is the casting as poured. Every part is one `CustomSDF`
reading the bunny's distance (WGSL plus NumPy, no Taichi). `--export [--res N]`
writes the lattice, drag and cope as STL, and `--render out.png` path-traces
the scene.

### `Advanced/example_am_showcase.py`
**Printed Bearing Pedestal (Additive-Manufacturing Showcase)** — a pedestal
for a 608 bearing, printed in AlSi10Mg (LPBF) to replace one machined from
6061-T6, with the same interfaces: the axis 70 mm above the face, a 22 H7
seat over a 19 mm shoulder, and four M5 ISO 4762 screws in counterbores on a
100 x 28 pattern. Two truss legs aimed at the axis, a 1.2 mm skin round a
load-graded BCC strut lattice, printed with no support (every face within
45 deg, a teardrop bore printed undersize and bored round, no islands, drain
holes so no pocket is sealed). A 2D Timoshenko frame model with cited
correlations (Gibson-Ashby, Roark, VDI 2230) reports 2.6x lighter and 2.2x
stiffer, 5.7x the stiffness per gram (`--report`). `--printed` shows the
as-built part with the overhang overlay; `--render PATH` path-traces it
headless. Four `CustomSDF` objects (WGSL plus NumPy, no Taichi).

### `Advanced/example_radial_engine.py`
**Nine-Cylinder Radial Engine** — a radial aero engine seen front-on: a
ribbed crankcase and nose case on a prop shaft, nine cylinders with heads,
rocker boxes and spark plugs, and copper pipework snaking from every head
round to a manifold ring, plus looping exhaust stacks, on a bracket and
base plate. Each barrel wears a gyroid cooling jacket graded densest at the
head (`--fins` for cast fins, `--compare` for one of each per half). Each
part is one `direct_sdf` object folded into a 40-degree sector, so nine
cylinders and 18 pipes compile like one and two; pipe routes come from
Catmull-Rom splines through control points generated per sector.
Startup: 7.9 s / 1.3 s.

### `Advanced/advanced_rocket_engine.py`
**Rocket Engine — Chamber and Injector Head** — a quarter-sectioned liquid
rocket engine: an injector head (oxidiser dome over a fuel plenum, a face
plate with 19 coaxial elements by polar domain repetition, `Thread` AN fuel
and oxidiser inlets and an NPT transducer port) bolted with 12 studs and an
O-ring to a copper chamber and bell nozzle whose liner is wrapped in a
gyroid cooling jacket graded densest at the throat, under a closeout with
coolant inlet and outlet manifolds. Each part is one `direct_sdf` object
with the cutaway inside its SDF. `--exploded` lifts the head off; the
camera orbits slowly until you click. `build_engine()` is reused headlessly
by `Renders/generate_rocket_engine_render.py`. Replaces the separate
injector-head example (its thread survey now lives in
`Basic/example_threads.py`). Startup: 14 s / 1.5 s.

---

## Features — single-subsystem demos

### `Features/example_field_infill.py`
**Field-Driven Infill** — a `PointCloudField` bakes a Gaussian RBF density
into a voxel grid that modulates Gyroid thickness: reinforce only where
stress concentrators demand it. Startup: 20 s / 1.2 s.

### `Features/example_fluid_gyroid.py`
**Gyroid Packed-Bed Filter** — a recirculating rig: particle fluid from a
nozzle hits a deflector, runs down a funnel, trickles through a gyroid
packed bed in a glass housing and drains into a sump, from which a "pump"
recycles it. The lattice is both rendered geometry and the collision
obstacle; Darcy-style bed drag is a small per-frame Taichi kernel.
Startup: 44 s / 2.5 s.

### `Features/example_lens_refraction.py`
**Lens Refraction** — a biconvex lens, a plano-concave lens and a ball lens
in front of a test chart (a `RefImage` fixed in the scene: a grid with an
"F" behind each lens), so inversion, magnification and distortion of the
picture read at a glance. Starts in Ray Trace mode, which refraction needs.
Also the pattern for animated scenes: the biconvex lens glides toward the
chart and back (its "F" flips from inverted to upright) by attribute
mutation + `sync_objects_to_gpu()` from a custom loop.
Startup: 80 s / 1.8 s (includes the Ray Trace compile).

### `Features/example_lenses.py`
**Optical Lenses** — 8 lens profiles from CSG (biconvex, plano-concave,
plano-convex, meniscus, ball, vesica, dome, bowl) in front of a red sphere
so refraction is visible. Startup: 5.5 s / 0.9 s.

### `Features/example_pointcloud.py`
**Point Cloud Galaxy** — a procedural spiral galaxy generated in NumPy and
rendered with the `PointCloud` system. Startup: 3.8 s / 0.8 s.

### `Features/example_voxelizer.py`
**Voxelizer Showcase** — a multi-object scene converted to a solid voxel
grid on the GPU, fill statistics, CSV export, and an interactive rotating
point-cloud viewer. Startup: ~9 min / 10 s (voxeliser kernels are slow to compile).

### `Features/example_polyhex_meshing.py`
**PolyHex Volume Meshing** — an implicit SDF converted to a hybrid
hex/polyhedral volume mesh, rendered as a wireframe.
Startup: ~100 s every run (volume meshing runs before the window opens).

### `Features/example_procedural_tree.py`
**Procedural Fractal Tree** — a 10-level recursive tree from tapered
`LineSegments`, with emissive glass leaves; BVH acceleration keeps hundreds
of primitives interactive. Startup: 23 s / 5.2 s.

---

## Benchmarks

`Benchmark/` holds performance-regression and stress scenes. They aren't
maintained as user examples and aren't run by `run_examples_headless.py`.
