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

- **Flow case**: the hot labyrinth alone, 3 cells long between 5 mm plenums, walls held at one temperature. About 120,000 cells (0.25 mm at the walls), 11 minutes on 8 cores. Pressure and NTU are measured between planes half a cell in from each end of the lattice.
- **Conjugate case**: both labyrinths and the AlSi10Mg wall between them, 4 cells long, water at 60 °C and 20 °C. About 306,000 cells, 50 minutes on 8 cores. UA is measured between planes one cell in from each end.

The correlations are evaluated on the section's own geometry, so the comparison tests the correlations rather than the geometry. The section has porosity 0.397, wetted area 438 m²/m³, and a 0.47 mm wall; Re_p is 344.

| | CFD | Model | Difference |
|---|---|---|---|
| Hot side alone: pressure drop (Pa) | 29.9 | 24.4 | +22% |
| Hot side alone: h, isothermal wall (W/m²K) | 4996 | 4700 | +6% |
| Both sides: UA over two cells (W/K) | 2.117 | 2.799 | −24% |
| Both sides: hot h, conjugate wall (W/m²K) | 3742 | 4700 | −20% |
| Both sides: cold h, conjugate wall (W/m²K) | 3754 | 4700 | −20% |
| Both sides: hot pressure drop (Pa) | 28.2 | 24.4 | +16% |
| Both sides: cold pressure drop (Pa) | 27.9 | 24.4 | +14% |

The heat balance closes to 3.4% (the hot side gives 68.2 W, the cold side takes 70.6 W). In the model the wall is 1% of the resistance.

### Why they differ

**Heat transfer.** With the wall held at one temperature, Wakao-Kaguei is within 6% of the CFD. That is close to the condition the correlation was built from: beds of particles, each near one temperature. In the exchanger, the wall carries heat from one flow to the other, and its temperature varies over the surface with the two flows on either side. The two flows meet each patch of wall at different speeds: where one side scrubs the wall hard, the other side may be slow, and a series path is only as good as its weaker side at each point. Measured against its own wetted wall at its mean temperature, each side's h falls to about 3750 W/m²K, which is 25% below the isothermal value. That one effect accounts for the UA gap: 3750 / 4996 = 0.75 and 2.117 / 2.799 = 0.76. The wall's conduction does not: it is 1% of the resistance, and the mesh's wetted area matches the SDF's to within 2%.

**Pressure drop.** Ergun under-predicts by 14–22%. Ergun is a fit to random packed beds. A gyroid channel turns continuously, and at Re_p ≈ 340 its inertial term is larger than in a bed of spheres with the same porosity and area. The conjugate case reads a little lower than the flow case, probably because its planes are a full cell from the ends rather than half a cell, which leaves out more of the entry.

### Mesh

The table above is from the reference mesh (0.25 mm at the walls, `refine=1`). Halving the wall cells (`refine=2`, 518,000 cells in the flow case) moves the flow case a long way:

| Flow case | 0.25 mm | 0.125 mm | Model |
|---|---|---|---|
| Pressure drop (Pa) | 29.9 | 35.6 | 24.4 |
| h, isothermal wall (W/m²K) | 4996 | 6330 | 4700 |

So the reference mesh is not mesh-independent. Its absolute h and pressure drop are low: the gradients at the wall are under-resolved, and a Prandtl number of 4.3 makes the thermal boundary layer thinner still. Treat the absolute differences in the first table as lower bounds. The finding that holds on one mesh is the ratio: with the wall coupled to a second flow, each side's h is 25% below its isothermal value, because the two cases share a mesh and its error.


### What it means for the part

On the finer mesh, CFD runs above the porous-medium model: it gives higher h and higher pressure drop. Wakao-Kaguei and Ergun, fitted to beds of spheres, under-predict a gyroid's transfer and drag alike at Re_p ≈ 340. The conjugate penalty then takes back most of the heat-transfer gain. Both effects lie inside the sensitivity bracket that `thermal_report(h_scale=0.5, dp_scale=2)` prints. Use the bracket for design, not a single scale factor from one section on one mesh.

## Reproducing it

```bash
python Examples/Advanced/example_heat_exchanger.py --openfoam cases --run
```

```bash
python Examples/Advanced/example_heat_exchanger.py --cfd-report cases
```

The first command writes `cases/flow` and `cases/cht`, solves both in Docker (about an hour on 8 cores) and prints the table. The second reprints the table from cases already solved. The function objects' output from the reference run, trimmed to the averaged iterations, is kept in `Examples/Advanced/cfd_reference`:

```bash
python Examples/Advanced/example_heat_exchanger.py --cfd-report Examples/Advanced/cfd_reference
```

## Limits

- Laminar and steady, with constant properties. This suits the lattices at the Reynolds numbers they run at, but not turbulent channels.
- `slip` sides represent a section cut from a larger core, not a whole part: headers, ports and the shell's walls are not in it. Run a whole part only if it is small. Mesh size grows with the wetted area.
- The STL is the marching-cubes surface of the SDF, so features thinner than about two voxels are lost. The default voxel is half the finest cell (`cell` / 2^`refine` / 2).
- Check results at `refine=2` before relying on a number: on lattices the wall cells must be fine enough for the thermal boundary layer. Each halving costs about 4× the cells and time.
