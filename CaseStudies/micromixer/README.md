# An organic two-tree micromixer, sized for different viscosities and different volumes

Two fluids, A (water-like, 1.2 mPa·s) and B (a thicker reagent, 4.0 mPa·s), are wanted in the ratio 1 : 3 and mixed in a few millimetres. Each is split by its own branching tree of round tubes (a FluidForm `PlanarFractal`: three smooth forks into 8 leaves for A; nine leaves for B, see below). Both inlets are on the left, side by side, and each trunk then eases onto its own layer, A below and B above. Near the end every leaf flattens from a round tube into a rectangular slot as wide as its fluid's share of the flow (a quarter of the channel edge for A, three quarters for B), and the slots meet the flat channel edge to edge as alternating stripes. B's whole slots sit between A's and half a B slot closes each wall, so the stripe pattern is mirror-symmetric at the walls; the reagent tree therefore has 9 leaves, the end two at half flow (`organic/wall_tree.py` sizes it so the delivered ratio stays 1 : 3). The channel narrows after the stripes form, which thins them and mixes the two, then opens smoothly into the outlet port.

Both inlets are held at one pressure, as in a pressurised cartridge, so the volume each fluid delivers is set only by its tree's hydraulic resistance, and resistance scales with viscosity. The tubes' radii are therefore not Murray's: B's tree is much wider than A's, and an optimiser found the diameters that deliver exactly 1 : 3.

![The mixer inside its clear printed body, path-traced in FluidForm; the channel is coloured by the end-to-end CFD's mixture fraction (orange A, blue B, violet fully mixed)](images/organic_hero.png)

The geometry is `organic/organic_geometry.py`, built from FluidForm's smooth-blended planar tree and its path tracer (`organic/render_organic.py`). `Examples/Advanced/example_organic_mixer.py` takes the same stripe pattern to a printable resin chip (0.5 mm channels, 1/4-28 ports, upright and support-free) and scores it against a PEEK tee.

## What is optimised

`organic/organic_optimise.py`: SLSQP on log-diameters.

| | |
|---|---|
| Unknowns | The stripe period, each tree's diameters (the stem and one per level, the last being the leaf), and the narrow channel's width, taper length and straight length. |
| Objective | The driving pressure needed to pass 30 µL/min. |
| Constraints | A:B delivered = 1:3 (an equality); 99 % mixed by the end of an 8 mm section; the chip no wider than 2.5 mm where the leaves meet; at most 5 µL of tube and channel volume; 40 µm of wall between sibling branches; every tube tapering smoothly (each level between 0.6 and 1 times its parent) so the tree looks and flows like a tree. |

## Results

| Quantity | Value |
|---|---|
| A tree diameters (stem → leaf) | 157, 153, 124, 74 µm |
| B tree diameters (stem → leaf) | 538, 323, 194, 116 µm |
| Stripe period | 312 µm, 8 A stripes and 8 B (7 whole, 2 half at the walls) |
| Mixing channel | 2.5 mm wide narrowing to 0.26 mm over 1.9 mm, then 6.1 mm straight, 100 µm deep |
| Driving pressure | 0.66 kPa |
| Volume | 1.6 µL |
| Delivered A : B | 1 : 3.00 |
| Mixed at the end | 99 % in the design model; **99.1 % in CFD** with the layout as built (see below) |

A chip built for two water-like fluids at equal volumes would deliver 3.33 parts of A to 1 of B with these fluids, 10× too much A. One built for the right volumes but ignoring viscosity would deliver 1.11 : 1. Without the narrowing, a plain channel would need about 63 mm for the same mixing.

## Checks

* **Network** (`organic/organic_validate.py`): the closed-form flows against a nodal solve of every tube and channel segment agree to round-off. With random print error on every tube (a common bias up to ±3 µm and 2 µm per tube, 1000 chips), the delivered ratio has a standard deviation of 3.6 % (5th to 95th percentile −6.2 % to +5.7 %); the flow among the 8 leaves of a tree varies by 8 % (A) and 5 % (B).
* **Round-tube resistance** is the exact Hagen–Poiseuille result. The stripe-mixing model is a Fourier series for a periodic pair of stripes; in an earlier flat-channel version of this study (not included here) it matched a finite-volume solve to within 0.4 %.

## What this is not

A depth-averaged mixing model with closed-form tube resistances. The mixing is simulated in 2D (depth-averaged) in OpenFOAM; nothing has been printed, tested or simulated in 3D. The hydraulic model uses straight round tubes and does not include the curved drop of each leaf into the channel, the round-to-rectangular slots, the flow at the junction, or the outlet transition (all of which are in the geometry). The layers are drawn 0.5 mm apart; the flow channel itself is 0.1 mm deep.

## CFD of the mixing

`organic/organic_cfd.py` simulates the channel in OpenFOAM (v2312, in Docker): `potentialFoam` for the depth-averaged flow (in a 0.1 mm deep channel that is a potential flow in the plane), then `scalarTransportFoam` for the fraction of fluid A with the mixed stream's diffusivity, run to steady state. The inlet is the real slot pattern, integrated exactly over each cell. Two meshes (77k and 307k cells) agree on the mixing index at the exit to 0.02 %.

![Fraction of A along the channel (unrolled), cross-sections at four stations, and the mixing index for each layout](images/organic_cfd.png)

Top: the stripes along the channel, unrolled so each column spans the channel wall to wall (the real channel narrows ten-fold at 1.9 mm); the colour runs from pure B (blue) through fully mixed (violet, A = 0.25) to pure A (orange). Middle: the fraction of A across the channel at four stations. Bottom: the flux-weighted mixing index for the built layout and the two alternatives, against the design model.

| Inlet layout | Mixed at 8 mm |
|---|---|
| Design model (periodic stripes) | 99.0 % |
| **As built: half a B slot at each wall** (A 8 whole slots, B 7 whole + 2 half) | **99.1 %** |
| First layout: 8 A + 8 B, A's slot at one wall and B's at the other | 87.6 % |
| 7 A + 8 B on one pitch, a whole B slot at each wall | 87.5 % |

The simulation reproduces the model when the stripe pattern is mirror-symmetric at the walls, so the mixing model itself holds. The first layout ended on a full A slot at one wall and a full B slot at the other, which left a slow, wall-scale imbalance 12 points short of 99 %; a whole B slot at each wall (7 A + 8 B) does not cure it. The fix is half a B slot at each wall, which needs a nine-leaf reagent tree with the end leaves at half flow (`organic/wall_tree.py`: radii follow the optimiser's law, each leaf radius is solved so every path drops the same pressure, and the tree's resistance equals the optimised eight-leaf tree's, so A : B stays 1 : 3). The hydraulic check covers the straight tubes only, like the rest of the design model.

## CFD of the flow through the trees, and the calibration it led to

The mixing CFD above starts from an assumed inlet. `organic/tree_surfaces.py` and `organic/tree_cfd.py` check the trees themselves in 3D: each tree's fluid volume is taken from the example's own SDF (marching cubes at 7.5 µm, cut flat at the inlet and just short of the slots), meshed with snappyHexMesh (about 350k cells for A, 790k for B, skewness under 1) and solved with simpleFoam (laminar, Re about 1) at the same 500 Pa from inlet to slots. The flow through every leaf comes from the face fluxes on its own patch, and each tree's mass balance closes to 1e-7.

**What it found.** At the design radii the real trees did not deliver 1 : 3. The model counts each leaf as a 1.5 mm round tube, but in the built geometry the end of every leaf opens into a slot much wider than the tube (B's whole slot is 234 µm wide against a 116 µm tube), so each tree is less resistive than modelled, B far more than A:

| | A (8 leaves) | B (9 leaves) |
|---|---|---|
| Flow at 500 Pa, design model (straight tubes) | 46.0 µL/min | 138.1 µL/min |
| Flow at 500 Pa, CFD of the first build | 47.4 µL/min (+3 %) | 174.9 µL/min (+27 %) |
| Delivered A : B | 1 : 3.69 | |

The leaf splits were already right: A's eight leaves within 0.4 % of each other, B's whole leaves within 1.2 %, and B's two end leaves at 0.46 of a whole leaf's flow (ideal 0.5).

**The refinement.** The slots are fixed by the stripe layout, so the one free knob is B's tube radii, scaled together (`wall_tree.py [scale]`; the factor is stored in `organic_design.json` as `b_tree.scale`). Each step below is a full re-export, re-mesh and re-solve of B:

| B radius scale | Fork blend | Q_B at 500 Pa | Delivered A : B |
|---|---|---|---|
| 1.0000 | 1.0 | 174.9 µL/min | 1 : 3.69 |
| 0.9200 | 1.0 | 127.8 µL/min | 1 : 2.70 |
| 0.9464 | 1.0 | 142.4 µL/min | 1 : 3.003 |
| 0.9464 | 1.3 | 147.2 µL/min | 1 : 3.085 |
| **0.9396** | **1.3** | **143.2 µL/min** | **1 : 3.0007** |

The flow goes as roughly the fourth power of the radii (measured exponent 3.8, a little under 4 because the slots do not scale), which is what the secant steps used. The fork blend (the fillet at every fork, as a multiple of the branch radius it leaves; the centre leaf now blends into the root like the rest) was raised from 1.0 to 1.3 part-way through, and that added fillet volume lowered the resistance again: with the radii left alone the ratio moved to 1 : 3.085, so B was recalibrated once more. Calibrate after the last geometry change, not before. The final trees deliver A : B = 1 : 3.0007 at one pressure (A 47.7 µL/min, B 143.2 µL/min), with A's leaves within 0.5 % and B's whole leaves within 1.2 % of equal, and B's end leaves at 0.46 of a whole leaf.

**Not covered.** This is the trees alone at a common pressure drop to the slots; it is not coupled to the mixing channel, whose OpenFOAM run above still assumes the ideal slot fluxes. The end leaves carry 7 % less than the ideal half flow, which is a small stripe-width effect not fed back into that run. The model's own numbers (design JSON, `organic_validate.py`) still describe the straight-tube design, and have not been re-run.

## End-to-end 3D CFD

`organic/device_cfd.py` simulates the whole device in one mesh: both trees, the slots, the channel and the outlet, from the example's own SDF (`tree_surfaces.py ALL`, marching cubes at 10 µm), snappyHexMesh at 7.5 µm (1.86M cells, skewness 1.1). simpleFoam gives the flow with the two inlets set to the calibrated flows (A 7.5, B 22.5 µL/min; in Stokes flow with the inflows set, the field does not depend on the viscosity's value, so the mixed stream's is used throughout), converging in 125 iterations. scalarTransportFoam then carries the mixture fraction to steady state; 1200 and 2400 iterations agree to 1e-6.

![The device coloured by the end-to-end CFD's mixture fraction](images/organic_cfd_3d.png)

| Mixing index | 1 mm | 2 mm | 4 mm | 8 mm (exit) |
|---|---|---|---|---|
| 2D CFD (307k cells, resolved stripes) | 25 % | 53 % | 88 % | 99.1 % |
| 3D end-to-end (1.86M cells) | 48 % | 94 % | 97 % | 98.3 % |

Read the 3D numbers with their limits. At 7.5 µm the mesh cannot resolve the stripes once the taper has thinned them (about 8 µm wide at its end), so numerical diffusion mixes them early: the 3D run is far ahead of the resolved 2D run through the taper, and that part of the curve is the mesh, not the device. The exit value is lower than 2D's, which numerical diffusion cannot explain (it only mixes more): most likely a wall-scale imbalance the 3D run carries in from the real leaves (B's end leaves deliver 7 % less than half a slot's flow, and the slots meet the channel through the real junction), so 98.3 % is the conservative figure for the device as built. The scalar is not perfectly conserved (outlet mean 0.248 against 0.25) and overshoots locally (-0.04 to 1.15) at the snapped junction cells. A mesh fine enough to resolve the stripes in 3D (about 2 µm) would need tens of millions of cells in the channel alone.

## Reproduce

```bash
cd CaseStudies/micromixer/organic
python organic_design.py      # optimise; writes organic_design.json  (a few minutes)
python wall_tree.py           # size the nine-leaf reagent tree; adds it to organic_design.json
python organic_validate.py    # the nodal check and the print-error study
python organic_cfd.py         # OpenFOAM mixing runs (needs Docker); then --plot for the figure
python tree_surfaces.py A 800 && python tree_surfaces.py B 800 && python tree_cfd.py   # 3D flow through the trees (Docker)
python tree_surfaces.py ALL 1600 && python device_cfd.py                              # end-to-end 3D (Docker, about an hour)
cd ../../..
python CaseStudies/micromixer/organic/organic_geometry.py        # interactive
python CaseStudies/micromixer/organic/render_organic.py out.png hero   # also: branches, cfd (needs device_cfd.py)
```
