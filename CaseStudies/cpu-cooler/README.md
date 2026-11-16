# A graded gyroid CPU cooler, optimised and checked against a socket

![The cooler](images/cooler_iso.png)

A 92 mm top-down CPU cooler for an AM4 socket, printed in one piece in AlSi10Mg. The lattice in the fin block is not drawn: every 2 mm cell of it (a solid fraction, a cell size, and which kind of gyroid) was chosen by an optimiser that solves for airflow and heat. FluidForm drew the result, measured it as a printable part, and checked it against the socket.

| | |
|---|---|
| Part | 92 × 92 × 43 mm, **401 g** without the fan (base 92 g, fin block 298 g, frame 11 g) |
| Mounting | AM4's 54 × 90 mm screw pattern: four round pads, access wells through the fins and frame |
| Thermal (reduced model) | 95 W: die at **54.0 °C**, R<sub>th</sub> 0.305 K/W |
| Against a uniform gyroid of the same mass | 65.1 °C, 0.422 K/W: the graded lattice is **28% lower** in R<sub>th</sub> |
| Design | 38 088 cells, ~100 optimiser iterations, about 20 s |

## What FluidForm did

**One implicit model.** The whole part is a single signed distance field: lattice, base plate, screw pads and holes, fan frame, ribs, access wells. No mesh and no boolean operations. The lattice reads its design (solid fraction, cell size, type) from a field of 38 088 values on the GPU, so the optimiser can reshape the lattice between frames without recompiling anything.

**A family of gyroids.** Planar, cylindrical (cells wrapping the fan axis) and spherical (cells radiating from the die) gyroids, built as the same surface on curved coordinates so each stays one connected network. They can be blended cell by cell (`fluidform/infills.py`).

**A design loop through the physics.** The reduced-order model (Darcy airflow through the lattice, a fan curve, conduction and convection) is differentiable. Adjoint gradients give the effect of every one of the 38 088 cells on die temperature for four solves per iteration, and drive the geometry directly. The optimiser trades temperature against mass, or holds a mass cap.

![Air speed, temperature and heat flux](images/fields.png)

*Air speed, metal temperature and conducted heat flux for the optimum. Air misses the closed fan hub, so the optimiser puts a dense trunk of metal over the die and fine, light lattice where the air is.*

**Built for printing.** A minimum wall (0.5 mm) sets a floor on the solid fraction, so the mass the optimiser trades is the mass that prints. Every build voxelises the real part on the GPU, finds closed pockets that would trap powder and seals them (1157 here, mostly a single 27 µm³ voxel), and measures mass and centre of gravity from the geometry, not the model.

**A fit check against sockets.** `--fit` checks the real part against Intel LGA1700/1851, LGA1200/115x and AM4: screw pattern, mass, centre of gravity (17.1 mm), and clearance between the access wells and the fan's screw holes (14.7 mm). The Intel patterns can't take this layout: their holes land 3.2 to 5.3 mm from the fan's, and the report says so.

![Screw pads at the base](images/cooler_mounting.png)

## How the design evolved

The optimiser starts from a uniform gyroid block (half solid, 408 g, die at 60.9 °C) and changes all 38 088 cells at once.

![The design evolving](images/evolution.png)

*A section through the die at six iterations, showing the metal (top) and its temperature (middle), with the whole run underneath.*

- **Iterations 0-13:** the die falls from 60.9 to 55.1 °C. A dense dome of metal starts to grow over the die, where the heat has to travel, while the lattice elsewhere barely changes.
- **Iterations 13-36:** the dome fills in and the die reaches 54.0 °C, with the fin block down to 316 g.
- **Iterations 36-108:** the temperature no longer moves. The optimiser spends the rest of the run trimming metal from the lattice at constant temperature, 316 g down to 283 g, until a further step no longer pays.

So there are two phases: first the heat path is built, then the metal that does no work is removed. The same run is available as a video: `--video` writes `Renders/cpu_cooler_evolution.mp4` (1920 × 1080, 20 s, not tracked in git), with the geometry, temperature and air speed panels beside the temperature, mass and trade-off charts.

## What the gyroid type does

At equal solid fraction and cell size, a cylindrical gyroid has the same wetted area as a planar one (3% less) and permeability within about 10%. A spherical gyroid is more open: 14% less area and about 25% more permeability. That is because curved coordinates stretch one cell dimension with radius, so a type acts like a position-dependent cell size. The cell geometry alone predicts the area to within 1%.

At the cooler level, with each configuration optimised to convergence and the same fin mass, the types are slightly better than planar:

![Effect of gyroid type](images/gyroid_types.png)

At a 250 g fin block, cylindrical is 1.1 K cooler than planar and spherical 1.4 K. That is a modest effect (about 2% of the die temperature), and letting the optimiser choose the type freely ends within 0.1 K of the best single type.

## Checked against ground truth

The first renders looked plausible and were wrong. Comparing against a brute-force ray march of the same geometry showed that only 17-38% of pixels found the true first wall, and 45-68% of rays tunnelled through the outer layers of lattice. The distance field only included the lattice inside the fin block's bounding box, so a ray outside it was told the nearest surface was the base plate, 10+ mm away. After the fix, the renderer finds the true first wall on 98-99.5% of pixels in Direct mode and 99.6-99.8% in Ray Trace mode (which also hits about 2% of pixels slightly early).

![Before and after](images/rendering_fix.jpg)

*Same view and renderer settings, before (left) and after (right).*

The same habit found that the fine/coarse blend did not follow the cell size the model assumed (wetted area stayed flat until a blend of 0.3, then fell fast), and that the optimiser's convergence test compared mass with an objective. Each is now a regression test: 150 checks in `Tests/test_cpu_cooler.py`, including gradients against finite differences and sphere tracing against a brute-force march.

![The g blend](images/g_blend.jpg)

*The same lattice at three values of the cell-size variable, before (top) and after (bottom) the blend was corrected.*

## What this is not

- **The thermal numbers come from a reduced-order model, not CFD**, and nothing here has been printed or measured. The permeability estimates behind the type comparison are relative and about 13% low in a similarity test.
- **The socket data are from public secondary sources**, not AMD's or Intel's documents. AM5 is left out because sources disagree on its pattern. The fit check does not cover the AM4 backplate, spring load, clearance to RAM and VRMs, or the case.
- **Mid-blend lattices are irregular two-scale hybrids**, and the handover from the planar core to a curved type is about 20% too solid in an 8 mm-wide ring. These and other known inaccuracies are tracked in [#210](https://github.com/GibbinsJosh/FluidForm/issues/210).

## Reproduce

```bash
python3.10 Examples/Advanced/example_cpu_cooler.py            # the interactive scene (design is cached)
python3.10 Examples/Advanced/example_cpu_cooler.py --fresh    # re-optimise
python3.10 Examples/Advanced/example_cpu_cooler.py --fit      # fit report against sockets
python3.10 Examples/Advanced/example_cpu_cooler.py --video    # evolution video (not tracked in git)
python3.10 Tests/run_tests.py cpu_cooler                      # the checks
python3.10 CaseStudies/cpu-cooler/tools/study_gyroid_types.py <out_dir>              # the type study
python3.10 CaseStudies/cpu-cooler/tools/measure_gyroid_type_geometry.py 0.35 0.0     # area and permeability by type
```

Run from the repository root with `PYTHONPATH=.`. The example is `Examples/Advanced/example_cpu_cooler.py`; its docstring explains the model in full.
