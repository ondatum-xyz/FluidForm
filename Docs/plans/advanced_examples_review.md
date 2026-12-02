# Advanced examples: a critical review

30 November 2026. An assessment only: no example was changed.

Each of the ten examples in `Examples/Advanced/` was read (docstring, model
code and write-ups in `Examples/README.md` and `wiki/Examples.md`), its report
was run, and it was rendered headless at the resolution and sample count its
own `--render` uses (`example_manifold.py` and `example_midsole.py` have no
`--render`, so they were rendered through their `build_*_scene(headless=True)`
at 1600 x 1000, 256 samples). The renders are in
`Docs/plans/advanced_examples_review_renders/`.

The bar is the one the owner set: relevant to engineers, novel within the set,
excellent engineering, and beautiful. The project's own rule is also applied:
`Docs/CHANGELOG.md` says an Advanced example "has to beat a conventional part
by at least 2x on a modelled metric" (the coral cores were demoted to Basic for
missing it). The examples' claims were treated as things to check, not facts.

## Verdicts

| Example | Relevance | Novelty | Engineering | Aesthetics | Recommendation |
|---|---|---|---|---|---|
| `example_conformal_cooling.py` | pass | pass | pass | pass | keep (small fix) |
| `example_heat_exchanger.py` | pass | pass | weak | pass | keep, fix the headline metric |
| `example_manifold.py` | pass | pass | weak | weak | keep, fix docstring, add fatigue and `--render` |
| `example_am_showcase.py` | pass | pass | weak | weak | fix the baseline and the staging |
| `example_midsole.py` | pass | pass | **fail** | pass | fix: add a baseline and a report |
| `example_organic_mixer.py` | pass | weak | pass | **fail** | fix the render (it is a blank slab) |
| `example_coral_vent.py` | weak | pass | **fail** | weak | fix the mixing-length claim, address flashback |
| `example_mechanical_assembly.py` | weak | weak | **fail** | weak | fix the baseline and the headline |
| `example_mesh_lattice_mould.py` | weak | pass | weak | **fail** | replace the bunny with a legacy-casting story |
| `example_pipe_engineering.py` | **fail** | **fail** | weak | **fail** | remove from Advanced; replace |

No example fails all four points. `example_pipe_engineering.py` comes closest
(three fails and a weak) and is the one recommended for removal.

## Across the set

- **Six of ten are internal-flow parts** (heat exchanger, conformal cooling,
  manifold, coral vent, micromixer, pipe header), and four of those use the same
  Churchill-friction-plus-Darby-3-K loss model. Only two are structural (AM
  showcase, gearbox housing), one is consumer (midsole) and one is casting
  (mould). The set reads as "printed plumbing".
- **Lattice infill appears in four examples** (heat exchanger, conformal
  cooling, midsole, mesh-lattice mould). It earns its place in the heat
  exchanger (it *is* the exchanger) and the midsole (the grading is the design).
  In the conformal insert it earns nothing in the report (mass 4.92 vs 4.96 kg),
  and in the SLS bunny it barely beats solid per gram. The midsole shows lattice
  grading best.
- **"Printed metal part replaces a conventional one, for mass"** appears twice:
  the AM showcase (1.6x lighter link) and the gearbox (2.7x lighter housing).
  The AM showcase is the more credible of the two and is the only genuinely
  load-bearing structure in the set.
- **"One flow split evenly into many"** appears twice: the coral injector (64
  tips) and the micromixer (17 stripes). The coral vent shows the library
  better (`DiscSplittingSection`, `TransitionSection`); the micromixer has the
  sounder engineering.
- **Printed undersize, machined after** and **teardrop crowns for overhangs**
  appear in almost every example. That is good discipline, not a novelty: it
  should be taken for granted, not sold per example.
- **The renders are the weakest point of the set.** The default staging (light
  grey floor, light grey background, matte white or beige parts, a build-volume
  box) flattens almost everything. Only the midsole, the conformal insert and the
  heat exchanger work as a first image; the micromixer's render is broken.

## Per example

### `example_conformal_cooling.py`: keep

![conformal cooling](advanced_examples_review_renders/conformal_cooling.png)

- **Relevance: pass.** Conformal cooling of mould inserts is the textbook
  industrial case for metal AM; every toolmaker recognises it. Maraging 1.2709
  against H13, G1/8 ports, H7 dowels and ejector holes are the real interfaces.
- **Novelty: pass.** The only tooling part, the only 3D conduction solve on the
  voxelised SDF, and the only cycle-time argument. Its graded gyroid overlaps
  three other examples but is incidental here.
- **Engineering: pass.** The model is sound and honestly stated:
  finite-difference conduction at 1 mm on the real geometry, Dittus-Boelter
  films (Re 23,500 in the 4.1 mm teardrop, so turbulent as assumed), Churchill
  friction, the standard cooling-time formula driven by the hottest point. 3.7x
  less surface spread and a 1.33x shorter cycle (15.4 vs 20.5 s) sit squarely
  in the 20-40 % cycle gains the industry reports. The crown-over-channel plate
  check (35 MPa against ~1900 MPa) is reasonable. One soft spot: the graded
  gyroid inside the core earns nothing in the report (4.92 vs 4.96 kg, and a
  lattice of conductivity k phi / 3 makes the core's centre *more* insulating),
  while it adds a powder-removal risk and two drain holes.
- **Aesthetics: pass.** The best explanatory image in the set: the quarter
  section shows the teardrop channel round the fillet, the axial return, the
  lattice and the tray lifted above. The amber tray and blue water read at a
  glance.
- **Recommendation: keep.** Either justify the lattice in the report (print
  time, residual stress, thermal mass under the plastic) or replace it with
  solid steel and drop the drains. Optionally add a temperature map of the
  moulding surface, printed against the machined insert's: it is the picture
  that sells conformal cooling.

### `example_heat_exchanger.py`: keep, fix the headline metric

![heat exchanger](advanced_examples_review_renders/heat_exchanger.png)

- **Relevance: pass.** Compact liquid-liquid exchangers for laser and chiller
  loops are a real product category and TPMS exchangers are the poster child of
  AM thermal design.
- **Novelty: pass.** The only two-fluid TPMS; the only part where one scalar
  field is thresholded into three domains that tile exactly; the only
  closed-cell (trapped powder) scan with automatic plugs; the only printed
  full-form threads.
- **Engineering: weak.** The care is real (Wakao & Kaguei plus Ergun with a
  stated sensitivity case, Kern for the shell side, ISO 228-1 / ISO 1179-1
  ports). The headline is what flatters it:
  - *"5x the UA per kilogram"* compares printed AlSi10Mg (2.67 g/cm^3) with a
    316L shell-and-tube (8.0 g/cm^3). About 3x of the 5.1x is the material
    density. Material-neutral, the gyroid's advantage is about 1.7x per kg.
  - *"At equal pumping power"* fixes both at 8.3 mW. At 2 L/min the pumping
    power is negligible for both (31 mW at duty). The honest operating
    comparison is the at-duty column: 4.3x the UA (116.6 vs 27.4 W/K) in 1.9x
    the envelope (0.64 vs 0.34 L).
  - The baseline's effectiveness of 0.17 suggests a badly matched shell-and-tube
    (19 tubes, 0.34 L for 2 L/min a side). A fair baseline would be sized for the
    same duty, then compared on mass and volume.
  - Aluminium in "plant water" or mixed-metal loops is a corrosion problem
    (galvanic against copper, pitting in untreated water). The docstring does
    not mention it.
- **Aesthetics: pass.** Warm, readable and well composed. The waisted barrel
  is the strongest form in the set. But the core, the reason the part exists,
  shows only as slivers in the end cuts, and the highlight on the waist is blown.
- **Recommendation: keep.** Lead with the at-duty result ("4.3x the heat
  transfer, same ports and footprint"), report a material-neutral figure beside
  the per-kg one, size the baseline for the duty, and add a sentence on water
  chemistry (glycol or DI with inhibitor; or offer 316L). Re-stage the render as
  an axial half-section so the red and blue labyrinths fill the frame.

### `example_manifold.py`: keep, fix the docstring and add a fatigue check

![manifold](advanced_examples_review_renders/manifold.png)

- **Relevance: pass.** Printed hydraulic manifolds (Aidro, LEAP 71, GE) are
  one of the few AM metal parts in series production. ISO 4401-03 pads and
  ISO 6149 ports are exactly what a hydraulics engineer would check.
- **Novelty: pass.** The only geometry made by a solver (L-BFGS routing with
  clearance, bend-radius and bolt-hole penalties), the only automatic support
  struts, and the only batch generator (`--batch N`). It shows the "SDF as the
  back end of a generative design pipeline" story nothing else does.
- **Engineering: weak.**
  - The module docstring describes the router as *"differential growth: nodes
    push apart ... tension and bending terms"*. The code (line 544) and
    `Examples/README.md` say L-BFGS-B on an energy. The showcase's own
    description of its central algorithm is stale.
  - The wall is sized statically: 42 MPa hoop stress at 210 bar, "over 5x
    margin on yield". Hydraulic manifolds fail in fatigue under pressure cycles,
    and as-built LPBF AlSi10Mg has a poor fatigue strength (rough surface,
    porosity; tens of MPa at 10^7 cycles), with stress raisers at every Y and
    teardrop crown. The example should check fatigue, or derate pressure, or say
    HIP and machined bores.
  - 2.7x lighter (462 vs 1233 g) and 2.4-8.6x less pressure loss (the README
    says 8.8x; the report gives 8.6x) against a block of the same envelope are
    consistent with the model and in line with what Aidro and LEAP 71 publish.
- **Aesthetics: weak.** The gold flow volume, with its shared trunks and
  smooth Ys, is one of the most striking objects in the set. But the example has
  no `--render`, and from its viewer camera the part is cropped off the bottom
  of the frame, two flat valve pads dominate, and the routed tubes, the reason
  it exists, are hidden underneath them in grey.
- **Recommendation: keep.** Rewrite the docstring's routing section to match
  the code; add a fatigue line to the report (pressure range, Goodman or a
  stated as-built endurance limit, a stress concentration at the Y); add a
  `--render` that frames the whole part from below the pads, with the flow
  volume coloured inside a translucent or sectioned part.

### `example_am_showcase.py`: fix the baseline and the staging

![AM showcase](advanced_examples_review_renders/am_showcase.png)

- **Relevance: pass.** A SCARA link with real actuator interfaces (H7 pilots,
  M4 bolt circles, one milling setup) is something a robotics engineer would
  recognise immediately; internal cable routing is a genuine AM benefit.
- **Novelty: pass.** The only load-bearing structure in the set, the only
  stiffness model integrated from SDF sections (Timoshenko with Bredt torsion,
  panel buckling, VDI 2230 head pressure), and the clearest use of the
  overhang overlay (`--printed`). It overlaps the gearbox on "printed Al
  replaces conventional, for mass", and shows it more credibly.
- **Engineering: weak.**
  - The result is 1.6x lighter at equal stiffness (1.02x sag, 1.07x twist,
    1.31x in-plane). That is below the project's own 2x bar for Advanced, which
    demoted the coral cores. Stiffness per gram is also 1.6x.
  - The baseline helps the printed part: its hubs are solid discs of the flange
    radius over the full 56 mm depth (`baseline()`, line 939), with a bonded or
    bolted tube whose joints are taken as rigid. A machinist would pocket the
    hubs, or mill the whole link from plate in two setups. Against such a link
    the mass gain shrinks further.
  - Yield safety of 29 says the link is stiffness-driven, which is right for a
    SCARA arm; the report says so implicitly but could state it.
- **Aesthetics: weak.** The bone form is good and the blends are clean, but the
  image does not sell it: matte white on a light grey ground with no contrast,
  two heavy black actuator cylinders that draw the eye, and a rectangular
  cutaway window that turns the organic shaft into a box. The render is 1280 x
  720 where the others are 1600 x 1000. The docstring says "glossy anodising";
  the image is matte.
- **Recommendation: fix.** Compare against an honest machined-from-plate link
  (pocketed hubs, I-section web) and either reach 2x on a metric that matters
  for a SCARA arm (first natural frequency, or tip deflection per unit inertia
  about the shoulder, which is what limits cycle time) or state plainly why
  1.6x is accepted. Inertia about the shoulder axis is a natural headline: the
  printed link's mass is concentrated nearer the shoulder. For the render: a
  darker or graded backdrop, anodised colour, actuators as quiet translucent
  references, and a cutaway that follows the shaft's curve (or none, with the
  cable shown through a glass shaft).

### `example_midsole.py`: fix (add a baseline and a report)

![midsole](advanced_examples_review_renders/midsole.png)

- **Relevance: pass.** Lattice midsoles (adidas 4D, Carbon) are the most
  widely recognised consumer AM product; graded stiffness is the point.
- **Novelty: pass.** The only example where a data field (a plantar pressure
  map) drives the geometry point by point, and the only fitted threshold
  polynomial that hits the requested solid fraction. It is the best of the four
  lattice examples at showing grading.
- **Engineering: fail.** It is the only Advanced example with no baseline, no
  report and no claim to check, which breaks the Advanced definition in
  `wiki/Examples.md` ("each is a real part, designed against a conventional
  baseline"). The pressure map is invented Gaussians, labelled as such. The
  design rule (each point compresses 30 % under its own peak pressure) is
  internally consistent: 330 kPa at the heel gives phi = 0.30 with E_s 12 MPa,
  so roughly 10 mm of travel in a 34 mm stack. But nothing checks bottoming,
  energy return or mass against a uniform lattice or an EVA midsole. It also
  has no `--render`, and at 361 lines it is a third the size of the others.
- **Aesthetics: pass.** The most product-like image in the set: one warm
  material, a clean silhouette, an even open lattice down the side. The grading,
  the whole idea, is invisible from this angle; the `--cut` view would show it.
- **Recommendation: fix.** Add `compare()`: the graded sole against a uniform
  lattice of the same mass (and against EVA foam of the same stack), reporting
  peak strain under the heel and forefoot, the margin to densification
  (bottoming), mass and stored energy. That gives a defensible 2x (heel
  bottoming margin at equal mass is the likely one). Add `--render` with a
  heel-to-toe cut so the strut thickness change is visible, perhaps coloured by
  solid fraction. Accept a pressure-plate CSV grid as input, so "swap in a real
  scan" is one argument.

### `example_organic_mixer.py`: fix the render

![micromixer](advanced_examples_review_renders/organic_mixer.png)

- **Relevance: pass.** Multilamination micromixers are standard in
  lab-on-chip and flow chemistry; desktop resin printing of chips is now common.
  Niche for mechanical engineers, familiar to anyone in microfluidics.
- **Novelty: weak.** The only microscale, resin-printed and Stokes-flow part,
  and the only equal-pressure tree (Murray radii, leaf radii solved per path).
  But the concept, one flow split into many even streams, is the coral vent's
  too, and the coral vent uses the library's section solids where this tree is
  hand-built.
- **Engineering: pass.** Sound and candid: Hagen-Poiseuille and Bruus's
  rectangular-duct series, Crank's Fourier stripe decay, a stated depth-averaging
  caveat with a margin (stripes could be 11x thicker before the gain falls to
  2x), and an admission that the time gain is only about 6x. The baseline, a
  plain PEEK tee, is the weakest possible competitor (a staggered-herringbone
  or caterpillar mixer would be the fair one), and 56 s to mix is slow, but
  both are disclosed.
- **Aesthetics: fail.** The render is a featureless white slab on a dark
  ground: the chip body (`alpha=0.1, ior=1.5` with a grey `radiance` of 0.55)
  renders opaque, hiding every channel. Either the transparent material no
  longer renders in `save_image`, or the emissive radiance swamps it. Worth
  checking whether this is a renderer regression, since other examples may use
  the same material.
- **Recommendation: fix.** Diagnose and fix the chip material so the coloured
  trees and stripes show through clear resin; frame it at an angle so the
  fan of 17 slots and the taper read. Rename the file to `example_micromixer.py`
  ("organic" describes nothing in it). Consider a herringbone baseline for an
  honest headline.

### `example_coral_vent.py`: fix the mixing claim and address flashback

![coral vent](advanced_examples_review_renders/coral_vent.png)

- **Relevance: weak.** Even fuel distribution matters, but the stated job, a
  *premix* head that delivers a fully fuelled methane-air stream at 3 m/s into
  a duct, is not how duct burners are built, because a premixed stream in a
  duct can flash back. A combustion engineer would ask about that first.
- **Novelty: pass.** The only example built on `DiscSplittingSection`,
  `SplittingSection` and `TransitionSection` (round to rectangular with 64
  channels gliding into a grid). Nothing else shows the section solids.
- **Engineering: fail.**
  - The headline "mixes about 7x faster: 142 mm against 948 mm to a 5 % CoV"
    measures from the tips. The coral head itself is 276 mm long, during which
    fuel and air are in separate channels, while the spider's arms take a few
    millimetres. From the point where fuel enters the duct to mixed, it is about
    418 mm against 948 mm: about 2.3x, not 6.7x.
  - Flashback is not mentioned (`grep` finds no "flashback", "flame speed" or
    "quench"). At lambda 1.3 the laminar flame speed of methane is about
    0.25 m/s, and turbulent flame speeds in a 3 m/s duct can approach the bulk
    velocity near the walls. A premix device needs a flashback argument
    (velocity margin, quench gap at the tips, or a flame arrestor).
  - The rest is careful: Bajura header regain, Darby 3-K, the eddy-diffusion
    model with cited constants. The docstring and README disagree slightly
    ("100x" vs the report's 168x more even).
- **Aesthetics: weak.** A tall blue slab with amber stripes. The lengthwise
  cut through a 3D tree makes branches end abruptly in mid-air, so the coral
  budding, the selling point, reads as broken lines. The half flange at the foot
  is the only sign it is a pipe part.
- **Recommendation: fix.** Count the head's length in the mixing comparison
  (or compare at equal overall length) and restate the gain; it will likely
  still clear 2x. Add a flashback check or reframe the duty as one where
  premixing is safe and wanted (a non-reacting job: an even 64-point gas or
  reagent distributor, for example a CVD-style showerhead or an evenly seeded
  air stream for a catalyst bed). Re-stage the render: the fuel network as
  solid amber inside a glass housing, or a cut-away quarter, so the budding
  tree reads in 3D.

### `example_mechanical_assembly.py`: fix the baseline and the headline

![gearbox](advanced_examples_review_renders/mechanical_assembly.png)

- **Relevance: weak.** Printing a 1.9 kg AlSi10Mg housing for a 5 kW
  industrial spur reducer is not a choice any gearbox maker would make: a
  grey-iron casting costs a small fraction at any volume. It would be relevant
  reframed as a mass-critical gearbox (robotics, eVTOL, motorsport), where
  printed housings do exist.
- **Novelty: weak.** Its unique content is the assembly itself (involute gears
  with profile shift, bearings, keys, threaded fasteners and plugs, split
  housing) and the fins with a thermal model. The "printed Al replaces
  conventional, for mass" story is the AM showcase's, told less credibly.
- **Engineering: fail.**
  - The baseline is a straw man: the cast housing is "a plain 6 mm-wall box"
    with no fins (the report's "of which by the fins: 0 W"). Cast reducer
    housings are routinely finned and ribbed; most of the 2.5x thermal rating is
    fins that a casting can also have.
  - The headline "2.5x the continuous power rating" is not usable, and the
    report shows it: with the same bearings both housings rate 5.30 vs 5.38 kW,
    and at 13.45 kW the 6204 input bearing's life falls to 1,396 h against
    20,000 h. The gears are at S_H = 1.00 there, the minimum. The report
    discloses all this in a note, but the docstring and README lead with 2.5x.
  - With honest framing the result is "2.7x lighter at the same rating" against
    an unfinned box, and less against a finned casting.
- **Aesthetics: weak.** The gears and bearings are lovely, but the image is
  crowded and monochrome: an exploded, cut lid with fins sliced into a
  staircase of shards, floating screws, and the build-volume box. It is hard to
  tell what the part is.
- **Recommendation: fix**, or move to Basic as an assembly demo. To keep it in
  Advanced: give the cast baseline cast fins and ribs (6.6 mm minimum wall,
  draft); lead with mass at equal rating; reframe the duty as mass-critical
  (for example a robot joint or eVTOL actuator reducer, which also justifies the
  bearings and gear grade); or upsize the bearings so the thermal gain is real
  power. Render one clean three-quarter view, lid on, a quarter cut, colour on
  the gears.

### `example_mesh_lattice_mould.py`: replace the bunny with a legacy-casting story

![mesh lattice mould](advanced_examples_review_renders/mesh_lattice_mould.png)

- **Relevance: weak.** The Stanford Bunny is a graphics test object, not a
  part. Two unrelated products (an SLS lattice bunny and a sand-cast bunny) in
  one example dilute both. The sand-mould half alone is highly relevant:
  binder-jet moulds that make gating possible without patterns are a real and
  growing foundry practice.
- **Novelty: pass.** The only mesh import (`MeshObject`, `sdf_inputs`), the
  only casting and mould design, and the only SLS polymer part.
- **Engineering: weak.** The mould is the best-grounded casting content I
  have seen in an example: Campbell's 0.5 m/s, a Bernoulli sprue, a standard
  foam filter, Chvorinov and Wlodawer riser sizing with a sleeve, cope lift.
  The SLS half is weak:
  - "2.6x lighter and at least as stiff per gram" compares with the bunny
    sintered solid. The report shows 1.04-1.11x per gram in bending and 1.59x
    in compression: under 2x, and against the wrong baseline. The conventional
    way to lighten an SLS part is a hollow 2 mm shell with escape holes, which
    would very likely match or beat the lattice per gram in bending (the skin
    carries it).
  - The riser "feeds 60 cm^3 (needs 59)": a 2 % margin, worth stating as tight.
- **Aesthetics: fail.** A scattered line-up across empty space: a small
  bunny, the casting upside down on its sprue, a beige cope floating mid-air
  and the drag on the floor, with a bright artefact on the bunny's chest. It
  reads as a debug layout.
- **Recommendation: replace the subject, keep the method.** Make it "a part
  with no drawings, from a scan, to a casting": a scanned legacy component (a
  worn aluminium pump cover, bracket or impeller with a permissive licence)
  imported as an SDF, with machining stock on its datum faces, cast through a
  printed mould with the same gating and feeding. That is a story every
  maintenance engineer knows (obsolete spares). Drop the SLS lattice half: the
  midsole already shows grading. Render the opened mould with the casting lifted
  out, a section through the gating, in sand and metal colours.

### `example_pipe_engineering.py`: remove from Advanced and replace

![pipe header](advanced_examples_review_renders/pipe_engineering.png)

- **Relevance: fail.** No engineer would print a 12 kg 316L DN50 header (a
  500 x 365 x 280 mm build, thousands in machine time) to replace a fabricated
  one that costs a fraction and weighs about the same (11.6 kg). The saving is
  about 4 kPa at 4.2 L/s, around 17 W of pumping power.
- **Novelty: fail.** "A printed flow path replacing a conventional one, with
  smooth bends instead of sharp junctions, scored by Churchill plus Darby 3-K"
  is exactly the manifold's story, and the manifold tells it better (routed,
  generated, with a 2.7x mass gain as well).
- **Engineering: weak.** The numbers are honest (mass reported, not claimed;
  Barlow checks; careful printability). But the model shows the printed header
  is *worse at its job*: a distribution header exists to feed its outlets
  evenly, and the fabricated header's losses are 6.07 / 6.12 / 6.13 kPa (1 %
  spread) while the printed one's are 1.57 / 2.15 / 2.61 kPa (a 66 % spread).
  The example does not mention it.
- **Aesthetics: fail.** A flat side-on view of two grey half-sections. It
  looks like a drawing, and the printed header reads as an exhaust manifold.
- **Recommendation: remove from Advanced.** The fittings are already in
  `Examples/Basic/example_pipe_fittings.py`; the header could join them as a
  Basic flange and teardrop demo, or be deleted. Its slot is better spent on one
  of the missing capabilities below.

## What the set is missing

1. **A computed field driving the geometry (structural).** Nothing in Advanced
   closes the loop from analysis to shape. The library has the parts:
   `fluidform/physics/loads.py` (load cases on a voxel grid, the start of the
   planned structural optimisation), `poly_hex_grid.py` (hex/poly volume
   meshes from an SDF) and field-driven infill. An example such as *a
   stress-graded bracket*: a real bracket (an aircraft or robot mounting
   bracket with bolt interfaces), solved on the voxel grid, lattice density
   graded from strain energy, re-solved, against the solid machined bracket on
   stiffness per mass. That is the single most recognisable AM workflow, and it
   would rebalance a set that is six-tenths plumbing. It depends on the voxel
   solver (S2) landing.
2. **Multi-material or voxel-level output.** `voxelizer.py` exports RGBA
   voxel grids, which is the input format of voxel-level material jetting
   (PolyJet "voxel print"). An example such as *a soft-robotic gripper finger
   or prosthetic liner with a stiffness gradient*, graded from rigid at the
   mount to soft at the tip, would show a capability no other example touches.
3. **Point-cloud and scan-driven fields** (`PointCloudField`) appear only in
   `Features/`. A real-data example (the midsole's pressure map read from a
   pressure-plate grid, or the mould from a scan) would carry them into
   Advanced without a new example.

## Recommended actions, ranked

1. **Fix the micromixer's render** (a blank white slab). Check whether the
   transparent material is a renderer regression that affects other scenes.
   Rename the file to `example_micromixer.py`. Small, and visibly broken today.
2. **Correct the two misleading headlines.** The gearbox: lead with "2.7x
   lighter at the same rating", give the cast baseline fins, or upsize the
   bearings. The coral vent: count the 276 mm head in the mixing length (about
   2.3x, not 6.7x) and add a flashback argument or a non-reacting duty.
3. **Remove `example_pipe_engineering.py` from Advanced** (to Basic or
   deleted). Its printed header distributes worse than the fabricated one and
   duplicates the manifold.
4. **Give the midsole a baseline and a report** (uniform lattice and EVA at
   equal mass; bottoming margin), plus a `--render` with a cut that shows the
   grading.
5. **Rebuild the mesh example around a scanned legacy casting**; drop the
   SLS bunny; re-stage the render.
6. **Re-stage the renders as a set**: a darker or graded backdrop, no
   build-volume box in hero images, material colour, one clear cutaway each.
   Priority: AM showcase, gearbox, coral vent, pipe (if kept), mould.
7. **Tighten the AM showcase's comparison**: a machined-from-plate baseline,
   and inertia or natural frequency as the headline (or say why 1.6x is
   accepted under the 2x rule).
8. **Heat exchanger**: lead with the at-duty 4.3x UA, show a material-neutral
   figure, size the baseline for the duty, note water chemistry.
9. **Manifold**: fix the stale "differential growth" docstring; add a fatigue
   check and a `--render`.
10. **Conformal cooling**: justify the lattice in the report or remove it.
11. **New example** for the structural loop (missing capability 1), once the
    voxel solver lands; then multi-material (2).
