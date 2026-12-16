# Structural Optimisation

`fluidform.physics` analyses parts under load and puts material only where the loads need it. It has three tools:

| Tool | Question it answers |
|---|---|
| `analyse` | Under these loads, what are the stresses, the deflection and the safety factor? |
| `grade_lattice` | How thick should a lattice infill be from place to place to stay a safety factor below yield? |
| `optimise_topology` | Inside this design space, what is the stiffest part that uses a given amount of material? |

All three work on a voxel grid of the part. They run on the CPU with NumPy and SciPy, so they need no GPU. Units are mm, N and MPa throughout.

!!! warning "Experimental"
    `fluidform.physics` is experimental: its API may change between minor releases, and it may move to a
    separate package. If it moves, the old import keeps working, with a deprecation warning, for at
    least one release. Changes are listed in the changelog.

## Materials and load cases

A part's mechanical material sits beside its visual one:

```python
from fluidform import Box
from fluidform.physics import PLA, SS316L, list_materials

part = Box(center=(0, 0, 0), bounds=(40, 10, 8))   # a bar 80 x 20 x 16 mm, faces at x = -40 and +40
part.mechanical = PLA          # E 3500 MPa, nu 0.36, yield 50 MPa, 1.24 g/cm3
print(list_materials())
```

The library has PLA, PETG, PA12, AlSi10Mg, Ti-6Al-4V and 316L, plus EOS's AlSi10Mg data sheets by build direction and heat treatment. `MechanicalMaterial(name, youngs_modulus, poisson_ratio, yield_strength, density)` defines another.

A `LoadCase` lists supports and loads. Each acts on a *region*: any FluidForm object (its inside picks the region) or a function from points `(M, 3)` to distances, negative inside.

```python
import numpy as np
from fluidform.physics import LoadCase, FixedSupport, Force, Pressure, Gravity

case = LoadCase("bracket").add(
    FixedSupport(lambda p: p[:, 0] + 39.9),                 # the faces at x = -40
    Force(lambda p: 39.9 - p[:, 0], (0.0, -200.0, 0.0)),    # 200 N down, spread over the x = +40 faces
)
```

| Item | Meaning |
|---|---|
| `FixedSupport(region, dofs="xyz")` | Holds the part's surface inside the region. `dofs="y"` makes it a roller. |
| `Force(region, vector)` | A total force in N, spread evenly over the part's surface inside the region. |
| `Pressure(region, magnitude)` | A pressure in MPa on the surface inside the region, positive pushing in. |
| `Gravity(g=(0, -9810, 0))` | Self-weight, in mm/s², from each part's density. In `grade_lattice` each voxel weighs the material's density times its relative density (the skin and kept regions weigh it in full). In `optimise_topology` it weighs the material's density times its design density (below a density of 0.1 the weight falls off as the stiffness does, so near-empty voxels don't carry weight they can't hold up). |

A support or load selects the surface faces whose centres lie in its region, within a quarter of a voxel. A region that touches no surface raises `ValueError`.

## Analysis

```python
from fluidform.physics import analyse

result = analyse(part, case, resolution=96)      # or cell=0.5 (mm)
result.print_summary()
result.max_von_mises, result.safety_factor, result.max_displacement
```

`analyse` voxelises the parts (an object, a list or a `Scene`) and solves for the displacement under the loads. It returns an `FEAResult`:

| Field | Meaning |
|---|---|
| `displacement` | Displacement at every voxel corner, mm. `displacement_at(points)` interpolates it. |
| `stress`, `von_mises` | Stress at each voxel, MPa. `von_mises` is NaN outside the part. |
| `max_von_mises`, `percentile_von_mises(99)` | The peak stress, and a percentile that ignores the few voxels at sharp steps and point loads, where a voxel model's stress is singular. |
| `safety_factor` | The lowest safety factor of any voxel: each voxel's own material's yield strength over its von Mises stress. With one material, yield over the peak stress. |
| `safety()`, `percentile_safety(1)` | The safety factor per voxel, and its 1st percentile (which, like `percentile_von_mises(99)`, ignores the few singular voxels). |
| `compliance` | The work the loads do, N mm. Lower is stiffer. |
| `owner` | Which part owns each voxel, when several parts with different materials are analysed together. |

Every solid voxel is an 8-node brick element. The solver is conjugate gradients preconditioned by a geometric multigrid, so its iteration count hardly grows with resolution. Half a million elements solve in about 15 seconds.

!!! note "Accuracy"
    Brick elements are too stiff in bending when a wall is only one or two voxels thick. Give thin walls four or more voxels across, or check that the answer holds at a finer `cell`. The suite `Tests/test_issue114_s2_fea.py` checks the solver against a cantilever (within 3% of beam theory at eight voxels through the depth), a plate with a hole and a thick cylinder under pressure.

## Stress-graded lattices

```python
from fluidform import Box, Gyroid
from fluidform.physics import grade_lattice

beam = Box(center=(0, 0, 0), bounds=(40, 10, 8))
graded = grade_lattice(beam, Gyroid(period=5.0, thickness=0.5), case, PLA,
                       safety=2.0, density_range=(0.12, 0.6), skin=1.0)
graded.print_summary()
part = graded.to_object(color=(0.25, 0.55, 0.85))
```

A lattice is too fine to resolve wall by wall, so `grade_lattice` treats it as a continuum. Each voxel gets the lattice's *effective* stiffness at its local relative density ρ, the fraction of it that is solid. The stress a voxel carries becomes the peak stress inside the lattice's walls. Both come from finite-element runs on one unit cell of the lattice, fitted to Gibson–Ashby power laws:

| Law | Gyroid | Schwarz P | Schwarz D |
|---|---|---|---|
| E\*/E = C ρⁿ | 0.60 ρ^1.35 | 0.79 ρ^1.79 | 0.59 ρ^1.21 |
| peak wall stress / carried stress = A ρ⁻ᵇ | 2.35 ρ^-1.16 | 2.17 ρ^-1.32 | 2.62 ρ^-1.03 |

The table is for PLA's Poisson's ratio (0.36). The cell runs are periodic: the cell's opposite faces share nodes, so it behaves as one cell of an endless lattice. Other lattice types, and materials with another Poisson's ratio, are fitted the first time they are graded, which takes about 20 seconds; `fit_lattice(lattice)` runs the fit directly. `lattice_fit(lattice, material, densities=..., cells=...)` caches each fit by lattice type, Poisson's ratio and fitting settings. Only skeletal lattices can be graded. A sheet lattice reaches its thinnest walls at a negative thickness, which the field-driven thickness cannot represent.

Grading is a fully stressed design. Each step analyses the part, sets each voxel's density so that its walls sit at yield / `safety`, then analyses again. It stops when the density stops changing. The density is smoothed over one lattice period, and is never reduced below what a region needs.

| Argument | Meaning |
|---|---|
| `safety` | The target ratio of yield to peak wall stress. |
| `density_range` | The lightest and the densest lattice allowed. |
| `skin` | mm of solid wall at the part's surface. The skin carries much of a bending load, so the core grades lighter. |
| `keep` | Regions kept solid, such as bolt bosses or load pads. They are solid in the analysis and in `to_object()`: an object as its own shape, a callable as the voxels it selects. |
| `smooth` | mm over which the density is averaged. Default: one lattice period. |

The result is a `GradedLattice`:

| Field | Meaning |
|---|---|
| `density`, `thickness()` | Per voxel: the relative density, and the lattice thickness that gives it. |
| `safety`, `safety_percentile(1)` | Yield over peak wall stress per voxel, and its 1st percentile. |
| `feasible` | False when the part misses the target safety, for example because the lattice tops out at the density range or a skin is overstressed. |
| `mass_fraction` | The graded mass over the solid part's mass. |
| `to_object()` | The lattice clipped to the part, its thickness following the density, plus the skin and the kept regions. It renders and exports like any other object. |

## Topology optimisation

```python
from fluidform import Box
from fluidform.physics import optimise_topology

space = Box(center=(0, 0, 0), bounds=(60, 15, 10))
result = optimise_topology(space, case, PLA, volume_fraction=0.3, cell=2.0)
result.print_summary()
part = result.to_object(color=(0.85, 0.42, 0.18))
```

`optimise_topology` finds the stiffest part inside a design space that uses `volume_fraction` of it. It uses SIMP:

1. Every voxel of the space has a density between 0 and 1.
2. A density filter of radius `filter_radius` smooths the field. This sets the smallest member, at about twice the radius, and prevents checkerboard patterns.
3. A Heaviside projection pushes the filtered density towards 0 and 1. The projection sharpens step by step, so the result is solid and void rather than grey.
4. Stiffness goes as density cubed, which makes grey material poor value.
5. Optimality criteria minimise the compliance under the volume limit, with sensitivities from each solve's strain energies.

| Argument | Meaning |
|---|---|
| `volume_fraction` | The share of the space to fill. |
| `resolution`, `cell` | Voxels along the longest side, or the voxel size in mm. |
| `filter_radius` | mm. Default: 1.5 voxels. |
| `keep`, `avoid` | Regions forced solid (mounting pads) or empty (clearances, bores). The faces where supports and loads act are kept solid unless `keep_loaded=False`. |
| `build_direction` | `"+z"`, `"-y"`, `(0, 0, 1)` and so on. When given, every voxel rests on one below it within 45°, so the part prints without supports (Langelaar's overhang filter). The space should reach the build plate. |
| `iterations`, `tol` | At most this many updates. It stops early when the design stops changing. |
| `callback` | `callback(iteration, density, info)`, called after each update. |
| `weights` | With a list of load cases in place of `case`: the weight of each case's compliance in the objective (default: all 1). |

### Several load cases

Pass a list of `LoadCase`s and the objective becomes the weighted sum of their compliances, so a part is designed for every case at once. Compliances in different cases can differ by orders of magnitude, so weight them. `case_weights(space, cases, material)` gives 1 / each case's compliance on the filled space, which balances the cases against each other. To match an existing part's stiffness case by case, use 1 / that part's compliance in each case instead (`analyse(part, c).compliance`). `history` then also records each case's compliance, and the result carries `cases` and `weights`.

```python
from fluidform.physics import FixedSupport, Force, LoadCase, case_weights, optimise_topology

wall = FixedSupport(lambda p: p[:, 0] + 59.9)          # the face at x = -60
tip = lambda p: 59.9 - p[:, 0]                         # the face at x = +60
down = LoadCase("down").add(wall, Force(tip, (0.0, -200.0, 0.0)))
sideways = LoadCase("sideways").add(wall, Force(tip, (0.0, 0.0, 60.0)))

cases = [down, sideways]
w = case_weights(space, cases, PLA, cell=2.0)
result = optimise_topology(space, cases, PLA, volume_fraction=0.2, cell=2.0, weights=w)
```

The result is a `TopologyResult`:

| Field | Meaning |
|---|---|
| `density` | The physical densities, per voxel. |
| `history` | Per iteration: compliance, volume and change. |
| `fea` | The last analysis. |
| `to_object(iso=0.5, smooth=0.25)` | The design as a shape: a distance field of the density's 0.5 level, on a grid up to four times finer than the voxels. It renders, combines with CSG and exports. `smooth=0.75` takes out the voxel-scale ripples on the surface for a cleaner render, but it rounds corners and thins walls under about four voxels thick. |
| `to_object(one_piece=True, printable=True)` | Clean-ups for a part to be made. `one_piece` keeps only the largest piece, since a grey density's level set can leave specks that carry nothing. `printable` needs a `build_direction`: it hangs a 45° cone under each overhang that the surface between voxel centres still has, and it only adds material. `distance()` takes the same arguments. |

`Examples/Advanced/example_generative_bracket.py` uses all of this. It designs a printed engine bracket for four load cases on a half model, then compares it with a machined one.

On the test cantilever (40% of a 2:1 plate), the design is about 17% less compliant than the same material spread evenly through the space. A design printable without supports is usually somewhat less stiff than an unconstrained one: on the same cantilever it is about 24% more compliant.

!!! tip "Run time"
    A 60 × 15 × 10 voxel design takes about half a minute. Each step solves the whole space, so time grows with the voxel count. Start coarse, then refine the `cell` once the loads and regions are right.

## Seeing the stresses

```python
from fluidform.physics import show_stress, clear_stress

result = analyse(part, case)
show_stress(part, result)                 # red at the 99th percentile of von Mises stress
show_stress(part, result, vmax="yield")   # red at the material's yield stress
show_stress(part, result, "displacement") # coloured by how far each point moves
clear_stress(part)                        # the part's own material again
```

`show_stress` colours the part blue at no stress, through cyan, green and yellow, to red at `vmax`. Call `scene.sync_materials()` if the window is already open. `field_at(result, points)` gives the same values at any points, in MPa (or mm for `"displacement"`).

In the viewer, the **Build** tab's **Structure** section lists every part that has a `load_case` and a `mechanical` material:

```python
part.mechanical = PLA
part.load_case = case
```

**Analyse** runs the analysis at the chosen resolution. The solve runs in the background, with its progress shown, so the viewer stays responsive. It then shows the peak stress (the 99th percentile), the safety factor (the 1st percentile, with the worst voxel beside it) and the largest deflection. **Show Stress** colours the parts, red at the yield stress. Editing a part, its material or its load case clears its results; press **Analyse** again. Load cases are still written in the script.

## Example

![A topology-optimised bridge in front of a stress-graded gyroid beam](https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Renders/structural_optimisation.jpg)

`Examples/Features/example_structural_optimisation.py` builds a topology-optimised bridge, resting on a pin and a roller, beside a stress-graded gyroid beam. `--report` prints the numbers, `--render out.png` saves a picture, and `--printable` constrains the bridge to print upright without supports.
