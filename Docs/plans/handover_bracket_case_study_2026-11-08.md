# Handover: a lattice-optimised bracket case study (2026-11-08)

**Goal.** Replace the CPU cooler as FluidForm's lattice-optimisation case study on ondatum.xyz with a structural one: a **load-bearing titanium bracket**, optimised and **checked by FEA**. The cooler read as heavy (401 g) and thermally unconvincing. A bracket shows the thing lattices are actually good at, and its result can be judged against hard numbers: mass, stiffness, stress and safety factor.

This is also the showcase for FluidForm's structural roadmap, `Docs/ROADMAP.md` → "Structural Optimisation" (issue #114).
- S1 (materials and load cases) is done.
- This case study builds:
  - **S2:** GPU voxel FEA
  - **S3:** validation
  - **S4:** stress-graded lattices
  - optionally **S5:** topology optimisation

Build each one as library code with tests. The bracket is the example that uses them, not a one-off script.

Work in a git worktree. The main checkout has uncommitted SDF IR work from another session (`fluidform/ir/*`, `scene_renderer.py`, `Docs/SDF_IR.md`, `Tests/test_sdf_ir_*`). Don't touch those files.

---

## 1. The load case

Use the **GE jet engine bracket challenge (2013)** load cases. They are public and well known, so the numbers mean something to an engineering reader. From memory they are:

| Load case | Load |
| --- | --- |
| Vertical (pull-up) | 35.6 kN (8,000 lbf) |
| Horizontal | 37.8 kN (8,500 lbf) |
| 42° from vertical | 42.3 kN (9,500 lbf) |
| Torsion about the pin axis | 565 N·m (5,000 lbf·in) |

All loads go through the pin of a clevis, and the bracket is held by four bolts. Material Ti-6Al-4V, laser powder-bed fused (`fluidform/physics/materials.py` has it).

- **Confirm these against a public source first, and cite it** in `data.json`. Correct the table if memory is wrong.
- The official design envelope is a CAD file we don't have. Build a **parametric bracket envelope of the same kind**: four-bolt base, two clevis lugs with a pin bore, at a similar overall size. State in the write-up that the envelope is our own and only the load cases are GE's.
- **Don't claim a comparison with the challenge winners.** Their envelope and constraints differ. Compare against our own baselines (§2).

## 2. What to compare (this is the story)

Optimise the same envelope three ways, under the same four load cases and the same mass budget, and report all three side by side:

1. **Solid baseline:** the full envelope, unoptimised. This sets the reference mass and stiffness.
2. **Solid topology optimisation (S5):** SIMP density optimisation, minimising worst-case or weighted compliance over the four load cases at the mass budget, then level-set to a solid part. This is the standard approach, and the bar the lattice has to be compared against honestly.
3. **Graded lattice (S4):** a thin solid skin around the load paths, filled with a TPMS lattice whose relative density varies cell by cell. Lattice stiffness comes from homogenised properties: Gibson–Ashby, with C and n fitted per TPMS type from S2 unit-cell runs. Optimise the density field with adjoint gradients:
   - **Objective:** compliance.
   - **Constraint:** a p-norm stress constraint holds a target safety factor in every load case.
   - **Update:** filter, minimum printable wall, move limits, as in the cooler's optimiser.

**Report the result whichever way it falls.** For one load case, a solid topology is usually stiffer per gram than a lattice. Where lattices can win is across several load cases, on buckling, on damage tolerance, and on printability: self-supporting, with little or no support material. Measure it, and make the case study say which design wins on which measure. A clear "solid wins on stiffness, lattice wins on X" is a stronger story than an inflated headline.

## 3. Verification (what makes it credible)

- **S3 validation on the CPU backend, in CI:**
  - a cantilever against Euler–Bernoulli tip deflection
  - a plate with a hole against Kt ≈ 3
  - a thick cylinder against Lamé
  - grid-convergence on each

  Report the error at the resolution the bracket uses.
- **Check the final drawn parts, not the models.** Voxelise each final part from its real SDF (the drawn lattice walls, not the homogenised continuum) and re-solve all four load cases at full resolution. Do it at two resolutions to show convergence. Lattice walls need at least two voxels across, so pick wall thickness and voxel size together and say what they are.
- **Report the homogenisation error:** peak stress and compliance from the homogenised model against the full-resolution check, for the lattice design.
- Run the printability overhang check on each design and report the support area or volume needed.
- Record the GPU it ran on and the solve times.

## 4. Artefacts for the site

Put everything in `CaseStudies/bracket/site/` with a `manifest.json` (files, alt text, provenance: commit and command). The site session copies from there; don't write into the site repo.

| # | File | What it shows | Spec |
| --- | --- | --- | --- |
| A1 | `hero.jpg` | **Hero render** of the graded-lattice bracket, half-sectioned so the graded lattice inside the skin shows. Three-quarter view. | FluidForm path tracer, 2560 × 1440, JPEG q≈88, ≤ 700 KB, **pure black background**, polished titanium (cool grey metal). Closed section face. No text in the image. |
| A2 | `stress.jpg` | **Von Mises stress** on the lattice design under its worst load case, drawn on the part (or on a section), with the clevis and bolt loads visible from the colouring. | 1600 × 1200, black background, a perceptual colour map (for example inferno). **No colour bar in the image**: put the map's min and max in `data.json`, and the site draws the legend. |
| A3 | `designs.jpg` | **The three designs side by side** (solid, topology, lattice), same camera and scale. | 2560 × 1000, black background. |
| A4 | `evolution.csv` + `evolution.jpg` | The lattice optimisation run. | CSV columns: `iteration, mass_g, compliance_<case>…, min_safety_factor`. The site plots this itself. `evolution.jpg` is a strip of ~6 section snapshots through the part as the density field forms, 2046 × 650, white background (the site shows it like the cooler's evolution figure). |
| A5 | `validation.png` | S3 benchmarks: computed vs analytic for the three cases, plus convergence. | 1600 × 900, white background, clean matplotlib. |
| A6 | `data.json` | Numbers for the stat tiles and comparison table. | See below. |
| A7 | `loads.json` | Bolt positions and the four load vectors at the pin, so the site can draw a load-case diagram. | mm, N, N·m, in the hero render's coordinate frame. |

`data.json` needs:
- Per design (`solid`, `topology`, `lattice`): `mass_g`, `compliance_per_case`, `max_von_mises_mpa_per_case`, `min_safety_factor`, `max_displacement_mm_per_case`, `support_volume_mm3`
- `mass_reduction_pct` against the solid baseline
- `voxels`, `voxel_mm`, `solve_time_s`, `gpu`
- `validation_error_pct`
- `homogenisation_error_pct`
- `load_case_source` (URL)
- `assumptions` (plain-English list)
- `highlights`: three or four computed facts for the stat tiles, each citing a field above

### Shared visual style
Match the site: dark, minimal, path traced. Use the same camera for A1 and A3. Keep the render scripts in-repo (`CaseStudies/bracket/` or `Renders/`), so every image rebuilds from a commit.

## 5. Done when

- S2 and S3 are in `fluidform/physics/` with tests, and the S3 benchmarks pass in CI on CPU.
- S4 is in the library: homogenised lattice properties and the graded-lattice optimiser. If time allows, so is S5 (SIMP).
- `CaseStudies/bracket/README.md` tells the case in the cooler case study's style: what was done, how the design evolved, what was checked, and **what this is not** (not printed or tested, linear elastic only, no fatigue or buckling unless they were checked).
- `CaseStudies/bracket/site/` holds A1–A7 within their size budgets.
- `Docs/ROADMAP.md` S2–S5 are marked done or partly done, honestly.
- Nothing is pushed without the user's approval.
