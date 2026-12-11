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
| `Models/` | Sample mesh assets (`Stanford_Bunny_sample.stl`: the Stanford Bunny, courtesy of the [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/)). |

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
**Graded Lattice Midsole** — a running-shoe midsole (right foot, about US
men's 9) whose core is one strut gyroid, graded from a plantar pressure map:
each point gets the solid fraction that compresses by the same strain under
its own peak pressure (E/E_s ~ phi^2), so the heel and the ball of the foot
have thick struts and the arch thin ones, never below a printable 1.3 mm.
Heel-to-toe drop, toe spring, a raised rim and arch support; a footbed skin
on top, an outsole skin underneath, the lattice open round the sides. The
whole sole is one `CustomSDF` (WGSL plus NumPy) whose numbers are live, so a
heavier runner or a softer target strain redraws without recompiling.
`--cut` cuts away the lateral half to show the grading in section. The
pressure map is illustrative (Gaussians shaped like published maps); swap in
a real scan.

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
Quarter-section cutaway. Every part is a `CustomSDF` (WGSL plus NumPy).
`Tests/test_conformal_cooling.py`. Startup: about 6 s.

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
printed one is 2.7x lighter (1.91 vs 5.16 kg) at the same rated power (5.3 kW,
where the 6204 input bearing's life limits both). It sheds 2.4x the heat, a
thermal rating of 13.4 kW against 5.3, which bigger bearings would turn into
power; the cast baseline has no fins, so a finned casting would close part of
that gap. The heat balance follows ISO/TR 14179, using Churchill-Chu and
Bar-Cohen-Rohsenow convection with fin efficiency. Gears are rated to ISO 6336
and seat deflection is held under half the ISO 1328 class 7 helix tolerance.
The report also says plainly that past 5.4 kW the 6204 input bearing, not the
housing, is the limit. `--render out.png` writes a path-traced image. Every
part is a `CustomSDF` (WGSL plus NumPy).

### `Advanced/example_scan_to_casting.py`
**From a Scan to a Casting**: a part with no drawings, from a scan, to an A356
casting through a binder-jetted sand mould. The Stanford Bunny's STL, itself a
3D scan, is imported as an SDF. Its base is faced 1 mm in to a flat datum face,
with 2 mm of machining stock under it on the casting. The cavity is grown 1.3%
for shrinkage. Metal goes through a Bernoulli-tapered sprue, a 50 mm ceramic
foam filter and a bottom-gated runner, and enters the cavity at 0.40 m/s. That
is under Campbell's 0.5 m/s; a conventional top-poured block mould gives
1.54 m/s (3.9x). The bunny is poured upside down. A blind, dome-topped riser
(45 mm, Chvorinov-sized) in an insulating sleeve stands on the stock over the
thickest section. It holds 1.3x the feed metal the casting needs, and comes
off when the datum face is machined. The render shows the mould opened: the
cope turned over beside the drag, both cut through the gating, and the casting
lifted out. Every part is one `CustomSDF` reading the bunny's distance (WGSL
plus NumPy). `--export [--res N]` writes the drag and cope as STL, and
`--render out.png [--quick]` path-traces the opened mould.

### `Advanced/example_am_showcase.py`
**Printed SCARA Arm Link (Additive-Manufacturing Showcase)** — the inner
link of a SCARA arm, printed in AlSi10Mg (LPBF) to replace one built from
6061-T6 stock (two hub rings and a 50 x 30 x 3 tube), with the same
interfaces: axes 200 mm apart, 56 mm deep, 42 H7 and 32 H7 pilot bores with
8 and 6 M4 holes, both actuator flanges on one face. It is a hollow bone: a
thin-walled shaft (2.1 to 1.9 mm, split by a web into two cells) that necks
into both hubs, swells and slims between them, and runs into slim hub tubes
through large blends. The cables run inside, through ports into the cells;
nothing goes through the walls, so it keeps a tube's twist stiffness. It
prints standing on end with no support (every face within 45 deg: teardrop
keels under the hubs, bores printed with a pointed roof and bored, holes
drilled after; every layer supported; the ports drain every cell). A
Timoshenko cantilever integrated over sections sampled from the SDF (Bredt
torsion, panel buckling, VDI 2230 head pressure) reports 475 g against
753 g (1.6x lighter), 1.02x the sag, 1.07x the twist and 1.31x the
in-plane stiffness (`--report`). `--printed` shows the as-built part with
the overhang overlay; `--render PATH` path-traces it headless. Three
`CustomSDF` objects (WGSL plus NumPy): the link, and the actuators and
cable bundle as unprinted references.

### `Advanced/example_porous_implant.py`
**Porous Implant Design Studies**: two Ti-6Al-4V lattice parts of the kind
printed for bone ingrowth. A 10 x 12 mm **graded scaffold** of skeletal
gyroid, three radial zones stepping from 50% porosity at the rim to 66% in
the core; and a 26 x 10 x 11 mm (10 mm tall) **interbody cage**, a solid frame with a
tool hole round a lattice core open top and bottom. Each zone's thickness is
solved for its target porosity, then `analyse_lattice` measures it: pores
0.74-0.91 mm and struts 0.34-0.46 mm (median), every pore open, no closed
pockets, against typical published targets (porosity 50-80%, pores
0.3-1.0 mm, struts at least 0.3 mm). `--report` prints the table and the
checks; `--cut` shows the scaffold's grading in section. **Design studies,
not medical devices**: nothing here is tested, cleaned, sterilised or
cleared.

### `Advanced/example_cold_plate.py`
**Lattice Cold Plate**: a 60 x 60 x 8 mm copper liquid cold plate for a
300 W package on a 40 x 40 mm die. Water crosses a 4 mm skeletal-gyroid
cavity from one plenum to the other. The gyroid ties base to lid, but only
the base is heated, so each wall is one fin of the cavity's full height fed
from the base, with an adiabatic tip at the lid. It is graded towards the
hot spot: 58% porosity in a 28 mm disc at the centre of the die, 66%
outside, each zone measured with `analyse_lattice` (porosity, wetted area
per volume, struts 0.31-0.38 mm, pores 0.79-0.84 mm). `--report` models the
lattice as a porous medium (Wakao & Kaguei heat transfer, Ergun pressure
drop, porous-fin efficiency, effectiveness-NTU) against a skived-fin plate
in the same envelope (Shah & London ducts), counting the wetted floor for
both and the unheated lid for neither. At the same 1 L/min the lattice gives
about 9% lower thermal resistance (0.0204 against 0.0224 K/W) at about 2.2
times the pressure drop; at the same pressure drop the skived plate, taking
about 2.2 L/min, wins (0.017 K/W). So the lattice suits a loop whose flow is
fixed and whose pressure is cheap, and the skived plate a pump-limited one.
The water's own heat capacity sets most of the resistance of both.
Reduced-order estimates for comparing designs, not a validation (issue #308
tracks CFD). `--stl PATH` writes an STL with a build record beside it;
`--3mf PATH` writes the plate at print resolution (0.1 mm grid simplified
to 0.01 mm: 1.5 million triangles, 16 MB).

---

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

---

## Benchmarks

`Benchmark/` holds performance-regression and stress scenes. They aren't
maintained as user examples and aren't run by `run_examples_headless.py`.
