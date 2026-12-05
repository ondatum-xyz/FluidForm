# Flow and Thermal Validation

FluidForm's flow parts report their performance from correlations: Ergun and Wakao-Kaguei for lattices, Gnielinski and Hausen for channels. `fluidform.openfoam` writes OpenFOAM cases that check those numbers against a flow solution, runs them, and reads the answer back. This page covers the module and shows the check done for the gyroid heat exchanger.

## What it writes

`export_flow_case(case_dir, solid, box, velocity, ...)` writes a laminar, incompressible `simpleFoam` case: the fluid in `box` around `solid`.

- The box is the `blockMesh` background mesh. Its face at the low end of the flow axis is the `inlet` (uniform velocity), the high end is the `outlet` (fixed pressure), and the other four are `sides` (`slip` by default: a cut through a larger lattice, not a duct).
- The solid can be any FluidForm object or `f(points) -> sdf` in millimetres. It is meshed with marching cubes, simplified, and written to `constant/triSurface/walls.stl` in metres. `snappyHexMesh` cuts it out of the box as the no-slip `walls` patch.
- A temperature is carried as a passive scalar (the `scalarTransport` function object, diffusivity k / (ρ c_p)): 0 at the inlet and 1 on the walls. With constant properties this is exact for heat transfer from an isothermal wall, so the bulk temperature along the flow gives the heat-transfer coefficient.
- `surfaceFieldValue` function objects write the area-averaged pressure and the flow-weighted temperature on the inlet, the outlet and planes across the flow (`planes=`), plus the wetted wall area.

`export_cht_case(case_dir, hot, cold, box, velocity, ...)` writes a counterflow conjugate heat-transfer case for `chtMultiRegionSimpleFoam`. It has two fluids and the wall between them, solved together, so the wall temperature comes out of the solution rather than being fixed.

- `hot` and `cold` are each fluid's region (negative inside). Everything else in the box is the wall, of `wall=` material (`Solid`, default `ALSI10MG`).
- `snappyHexMesh` zones the three regions from a point inside each, and `splitMeshRegions` makes the coupled interfaces (`hot_to_wall`, `wall_to_cold` and so on), where temperature and heat flux are continuous.
- The hot fluid enters at the low end of the axis and the cold fluid at the high end, each at `velocity` times the box cross-section.
- Function objects write each fluid's pressure and bulk temperature on the ends and the planes, its mean wall temperature, and the heat through its wall (`wallHeatFlux`).

Both writers also produce `Allrun` and `Allclean` scripts, a `decomposeParDict` (`processors=`), and `fluidform_case.json`, which records the settings, the domain and the points used to pick each region. Writing a case needs only NumPy; OpenFOAM is needed only to run it.

| Function | Returns |
|---|---|
| `export_flow_case(...)`, `export_cht_case(...)` | The case directory. |
| `run_case(case_dir, image=IMAGE, docker="docker")` | Runs `./Allrun` in the `opencfd/openfoam-default:2312` Docker image. Raises if a step fails. |
| `read_flow_results(case_dir, average=0.3)` | Pressure drop, flow rate, wall area, per-plane pressure and bulk temperature, and per stretch between planes the drop and NTU. |
| `read_cht_results(case_dir, average=0.3)` | Per fluid: mass flow, inlet and outlet temperature, pressure drop, mean wall temperature, wall heat and mean h. Between planes: the heat each side gives and takes, LMTD and UA = q / LMTD. |

The cases run unmodified in OpenFOAM v2312 (openfoam.com), with `./Allrun` in an OpenFOAM shell or through Docker:

```bash
docker run --rm -v "$PWD/case:/case" --entrypoint bash opencfd/openfoam-default:2312 -lc /case/Allrun
```

A steady solver on a flow that is slightly unsteady (as lattices are, at a pore Reynolds number of a few hundred) leaves the monitored values wandering by 1–2% around their mean. So the readers average the last `average` fraction of the iterations and give the standard deviation alongside.

## The heat exchanger, checked

`Examples/Advanced/example_heat_exchanger.py` sizes a gyroid counterflow core from the porous-medium correlations. `--openfoam DIR --run` exports and solves two cases on a section of that core: 2 × 2 gyroid cells across (14 × 14 mm, cell 7 mm, wall level 0.32), at the duty's superficial velocity.

- **Flow case**: the hot labyrinth alone, 3 cells long between 5 mm plenums, walls held at one temperature. About 518,000 cells (0.125 mm at the walls, `refine=2`), 30 minutes on 8 cores. Pressure and NTU are measured between planes half a cell in from each end of the lattice.
- **Conjugate case**: both labyrinths and the AlSi10Mg wall between them, 4 cells long, water at 60 °C and 20 °C. About 1.7 million cells across the three regions, 70 minutes on 8 cores. UA is measured between planes one cell in from each end.

The correlations are evaluated on the section's own geometry, so the comparison tests the correlations rather than the geometry. The section has porosity 0.397, wetted area 438 m²/m³, and a 0.47 mm wall; Re_p is 344.

| | CFD | Model | Difference |
|---|---|---|---|
| Hot side alone: pressure drop (Pa) | 35.6 | 24.4 | +46% |
| Hot side alone: h, isothermal wall (W/m²K) | 6330 | 4700 | +35% |
| Both sides: UA over two cells (W/K) | 3.609 | 2.799 | +29% |
| Both sides: hot h, conjugate wall (W/m²K) | 5908 | 4700 | +26% |
| Both sides: cold h, conjugate wall (W/m²K) | 5909 | 4700 | +26% |
| Both sides: hot pressure drop (Pa) | 33.3 | 24.4 | +36% |
| Both sides: cold pressure drop (Pa) | 33.1 | 24.4 | +36% |

The heat balance closes to 0.2% (the hot side gives 107.2 W, the cold side takes 107.0 W). In the model the wall is 1% of the resistance.

### Why they differ

**The correlations under-predict a gyroid.** Wakao-Kaguei and Ergun were fitted to random beds of particles. In a gyroid labyrinth the channel turns continuously and the flow never settles, so its wall gradients stay steep. At Re_p ≈ 340 the CFD gives 35% more heat transfer and 46% more pressure drop than a bed with the same porosity and area. The extra drag is the price of the extra transfer: the ratio of h to pressure drop is about the same as the model's (6330 / 35.6 against 4700 / 24.4, within 8%).

**Coupling the wall costs little.** With the wall carrying heat from one flow to the other rather than held at one temperature, each side's h is 7% below its isothermal value (5908 against 6330). UA follows the conjugate h (29% above the model against 26%). The wall's conduction is 1% of the resistance, and the mesh's wetted area matches the SDF's to within 2%, so neither the wall nor the geometry explains the difference. The conjugate case's pressure drop reads lower than the flow case's, probably because its planes are a full cell from the ends rather than half a cell, which leaves out more of the entry.

### Mesh

The numbers above are not mesh-independent. The flow case was also run with wall cells twice as large (`refine=1`) and half as large (`refine=3`, 2.2 million cells, under two hours on 8 cores). The conjugate case was run on the first two meshes only: at `refine=3` it would be about 7 million cells.

| | 0.25 mm | 0.125 mm | 0.0625 mm | Model |
|---|---|---|---|---|
| Flow case: pressure drop (Pa) | 29.9 | 35.6 | 37.6 | 24.4 |
| Flow case: h, isothermal wall (W/m²K) | 4996 | 6330 | 5940 | 4700 |
| Conjugate case: UA (W/K) | 2.117 | 3.609 | | 2.799 |
| Conjugate case: h per side (W/m²K) | 3750 | 5908 | | 4700 |

The conjugate case moves the most, because on the coarse mesh the 0.47 mm wall is only about two cells thick, and the interface cells on both sides blur the wall's temperature. On that mesh the conjugate h was 25% below the isothermal one, which looked like a large penalty for coupling the wall. It was mostly mesh error. The flow case's h is sensitive too, because a Prandtl number of 4.3 makes the thermal boundary layer thinner than the velocity one.

The pressure drop is converging from below: it rose 19% from the first mesh to the second and 6% from the second to the third, so the mesh-independent value is probably about 39 Pa, some 60% above the model. h rose 27% and then fell 6%, so it has settled to within a few per cent of about 6000 W/m²K, some 25–30% above the model. On the finest mesh the isothermal h (5940) is within 1% of the conjugate h on the middle mesh (5908), so the 7% coupling penalty above is about the size of the mesh error and should not be relied on. The direction of every difference from the model holds on every mesh past the first: CFD is above the model on h, UA and pressure drop.

### What it means for the part

At this design point the porous-medium model is conservative on heat transfer (UA 29% low) and optimistic on pressure drop (the model is 35–46% below CFD on the middle mesh and about 60% below the mesh-independent estimate). For the exchanger, that means more duty than reported at more pumping power. Both lie inside the sensitivity bracket that `thermal_report(h_scale=0.5, dp_scale=2)` prints. Use the bracket for design, not a single scale factor from one section on one mesh.

## Reproducing it

```bash
python Examples/Advanced/example_heat_exchanger.py --openfoam cases --run
```

```bash
python Examples/Advanced/example_heat_exchanger.py --cfd-report cases
```

The first command writes `cases/flow` and `cases/cht`, solves both in Docker (about two hours on 8 cores) and prints the table. The second reprints the table from cases already solved. The function objects' output from the reference run, trimmed to the averaged iterations, is kept in `Examples/Advanced/cfd_reference`:

```bash
python Examples/Advanced/example_heat_exchanger.py --cfd-report Examples/Advanced/cfd_reference
```

## Limits

- Laminar and steady, with constant properties. This suits the lattices at the Reynolds numbers they run at, but not turbulent channels.
- `slip` sides represent a section cut from a larger core, not a whole part: headers, ports and the shell's walls are not in it. Run a whole part only if it is small. Mesh size grows with the wetted area.
- The STL is the marching-cubes surface of the SDF, so features thinner than about two voxels are lost. The default voxel is half the finest cell (`cell` / 2^`refine` / 2).
- Mesh matters more than anything else here. Give a conjugate wall at least four cells across, and compare at least two meshes before relying on a number. Each halving of the wall cells costs about 4× the cells and time.
