# An organic two-tree micromixer, sized for different viscosities and different volumes

Two fluids, A (water-like, 1.2 mPa·s) and B (a thicker reagent, 4.0 mPa·s), are wanted in the ratio 1 : 3 and mixed in a few millimetres. Each is split by its own branching tree of round tubes (a FluidForm `PlanarFractal`: three smooth forks into 8 leaves for A; nine leaves for B, see below). Both inlets are on the left, side by side, and each trunk then eases onto its own layer, A below and B above. Near the end every leaf flattens from a round tube into a rectangular slot as wide as its fluid's share of the flow (a quarter of the channel edge for A, three quarters for B), and the slots meet the flat channel edge to edge as alternating stripes. B's whole slots sit between A's and half a B slot closes each wall, so the stripe pattern is mirror-symmetric at the walls; the reagent tree therefore has 9 leaves, the end two at half flow (`organic/wall_tree.py` sizes it so the delivered ratio stays 1 : 3). The channel narrows after the stripes form, which thins them and mixes the two, then opens smoothly into the outlet port.

Both inlets are held at one pressure, as in a pressurised cartridge, so the volume each fluid delivers is set only by its tree's hydraulic resistance, and resistance scales with viscosity. The tubes' radii are therefore not Murray's: B's tree is much wider than A's, and an optimiser found the diameters that deliver exactly 1 : 3.

![The mixer, path-traced in FluidForm](images/organic_hero.png)

The geometry is `Examples/Advanced/example_organic_mixer.py`, built from FluidForm's smooth-blended planar tree and its path tracer (`organic/render_organic.py`).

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

![Fraction of A through the channel, and the mixing index along it](images/organic_cfd.png)

| Inlet layout | Mixed at 8 mm |
|---|---|
| Design model (periodic stripes) | 99.0 % |
| **As built: half a B slot at each wall** (A 8 whole slots, B 7 whole + 2 half) | **99.1 %** |
| First layout: 8 A + 8 B, A's slot at one wall and B's at the other | 87.6 % |
| 7 A + 8 B on one pitch, a whole B slot at each wall | 87.5 % |

The simulation reproduces the model when the stripe pattern is mirror-symmetric at the walls, so the mixing model itself holds. The first layout ended on a full A slot at one wall and a full B slot at the other, which left a slow, wall-scale imbalance 12 points short of 99 %; a whole B slot at each wall (7 A + 8 B) does not cure it. The fix is half a B slot at each wall, which needs a nine-leaf reagent tree with the end leaves at half flow (`organic/wall_tree.py`: radii follow the optimiser's law, each leaf radius is solved so every path drops the same pressure, and the tree's resistance equals the optimised eight-leaf tree's, so A : B stays 1 : 3). The hydraulic check covers the straight tubes only, like the rest of the design model.

## Reproduce

```bash
cd CaseStudies/micromixer/organic
python organic_design.py      # optimise; writes organic_design.json  (a few minutes)
python wall_tree.py           # size the nine-leaf reagent tree; adds it to organic_design.json
python organic_validate.py    # the nodal check and the print-error study
python organic_cfd.py         # OpenFOAM mixing runs (needs Docker); then --plot for the figure
cd ../../..
python Examples/Advanced/example_organic_mixer.py                 # interactive
python CaseStudies/micromixer/organic/render_organic.py out.png hero
```
