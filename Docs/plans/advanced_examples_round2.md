# Advanced examples, round two: the plan

The critical review ([advanced_examples_review.md](advanced_examples_review.md), 30 Nov 2026) ranked eleven
actions. The first round (#303, in 0.4.2) did the top three: the micromixer's render and rename, the gearbox and
coral vent headlines, and removing the pipe header. On top of that the micromixer gained printed threads, a
snaking outlet channel with half-round bends, and wider fork blends. This plan covers what's left, one example at
a time.

The review's points about the set's balance (six of ten examples are internal flow, four use lattices) are left
out on purpose: internal-flow parts and lattice infills are what FluidForm is for. Each example is judged on its
own merit.

## How the work runs

- **One epic, one PR.** A single branch, `feature/advanced-examples-round2`, and one draft PR opened at the start
  (drafts skip the CI suites, which queue for hours on the one self-hosted runner). It's marked ready when the
  last item lands.
- **One example at a time, one commit each** (more if an item is big). Each item ends with its suite passing
  locally, a `--render` image sent for review, and a changelog line under Unreleased. The next item starts only
  after the user has seen the render.
- **The standard each item is held to** (from `wiki/Examples.md`): a real part, designed against a conventional
  baseline, with a `report()` or `compare()` whose headline the tests check; at least 2x on a metric that
  matters, or a stated reason why less is accepted; a `--render` that sets `render_mode = "full"`; WGSL and NumPy
  agreeing where the example has a `CustomSDF`.
- **Decisions marked ▶ need the user** before that item starts. Everything else follows the review's
  recommendation.

## The order

| # | Example | Why this place | Size |
|---|---|---|---|
| 1 | Midsole | the only real fail left: no baseline, no report, no render | large |
| 2 | Heat exchanger | the headline is in the wrong place; numbers mostly exist | small |
| 3 | Manifold | stale docstring, no fatigue check, no `--render` | medium |
| 4 | Conformal cooling | justify or remove the lattice | small |
| 5 | Gearbox | the cast baseline still has no fins | medium |
| 6 | AM showcase | a fairer baseline and a headline that reaches 2x | medium |
| 7 | Mesh-lattice mould | rebuild around a scanned legacy casting | large |
| 8 | Renders as a set | last, once the geometry above has settled | medium |
| — | Stress-graded bracket | new example; waits for the voxel solver | later |

## 1. Midsole: a baseline, a report and a render

`example_midsole.py` (361 lines, `Tests/test_midsole.py`) grades a gyroid from a plantar pressure map so each
point compresses by the same strain under its own peak pressure. Nothing checks that this beats anything.

- **`compare()`.** The graded sole against two baselines of the same stack height:
  - a uniform gyroid of the same mass (the same printer, no grading);
  - an EVA foam midsole (a standard density and modulus, stated in the docstring).
  For each it reports peak strain under the heel and the forefoot, the margin to densification (bottoming out,
  at about 1 − 1.4 φ for a bending-dominated lattice), the mass and the energy stored at peak load. The likely
  2x headline is the heel's bottoming margin at equal mass; the item reports whatever the numbers give and says
  so plainly if it's under 2x.
- **Real data in one argument.** `--pressure grid.csv` reads a pressure-plate grid (kPa on a regular x, z mesh)
  in place of the built-in Gaussians. The built-in map stays the default and stays labelled illustrative.
- **`--render`.** A heel-to-toe section, so the strut thickness change is visible, coloured by solid fraction.
- **Tests.** The comparison's headline, the bottoming margin, the CSV path (a small fixture grid), and that the
  drawn solid fraction still matches the target.

## 2. Heat exchanger: lead with the result at the design duty

- **The headline becomes "4.3x the heat transfer at the same duty, ports and footprint".** The per-kg figure
  stays, beside a material-neutral one (UA per unit of part volume), since AlSi10Mg against 316L flatters the
  per-kg ratio.
- **Size the baseline for the duty**, so the comparison is like for like rather than against whatever
  shell-and-tube fits the same box.
- **Water chemistry:** a sentence on aluminium in water (glycol, or DI water with an inhibitor), with 316L
  offered as the printed alternative and its numbers.
- **`--render`:** an axial half-section so the red and blue labyrinths fill the frame; tame the blown highlight
  on the waist.
- **Tests:** the at-duty ratio and the volume-neutral figure.

## 3. Manifold: docstring, fatigue and a render

- **Docstring.** The "Routing: differential growth" section describes an approach the code no longer uses.
  Rewrite it to match what `example_manifold.py` does.
- **Fatigue.** A line in the report: the pressure range per cycle, the stress at the worst Y junction with a
  stated stress concentration, against an as-built endurance limit (Goodman, with the source given).
- **`--render`.** Frame the whole part from below the valve pads, with the flow volume coloured inside a
  translucent or sectioned body. The routed tubes are the point and are hidden today.
- **Tests:** the fatigue margin, and that `--render` sets the full look.

## 4. Conformal cooling: justify the lattice or remove it

The insert's core is a graded lattice under the cooling skin. The review found nothing in the report that says
what the lattice buys.

- ▶ **Decision:** keep the lattice and justify it (print time and powder use, residual stress, thermal mass under
  the plastic), or replace it with solid steel and drop the drain holes. The default, if there's no preference, is
  to keep it and add the numbers, since a lattice under the skin is a real conformal-cooling practice.
- **Optional:** a temperature map of the moulding surface, printed against the machined insert's. It's the
  picture that sells conformal cooling.

## 5. Gearbox: a fair cast baseline

The headline is now honest (2.7x lighter at the same 5.3 kW rating), but the cast housing it beats has no fins.

- ▶ **Decision:** give the cast baseline cast fins and ribs (6.6 mm minimum wall, draft), or upsize the bearings
  so the printed housing's 2.4x heat shedding becomes real power. The default is fins: it's the fairer comparison
  and keeps the example's story about mass.
- Reframe the duty as mass-critical (a robot joint or an eVTOL actuator reducer), which also justifies the
  bearings and the gear grade.
- **`--render`:** one clean three-quarter view, lid on, a quarter cut, colour on the gears.

## 6. AM showcase: a fairer baseline and a 2x headline

The SCARA link is 1.6x lighter than a link built from stock hub rings and a tube, under the project's own 2x bar,
and the stock baseline has solid hubs.

- **Baseline:** a link milled from plate, with pocketed hubs and an I-section web, at the same interfaces.
- **Headline:** inertia about the shoulder axis, or the first natural frequency, which is what limits a SCARA
  arm's cycle time. The printed link's mass sits nearer the shoulder, so this is likely where 2x is.
- ▶ **Decision, only if neither reaches 2x:** state plainly in the docstring why 1.6x is accepted, or rework the
  link further.
- **Render:** a darker backdrop, anodised colour, the actuators as quiet translucent references, and a cutaway
  that follows the shaft's curve (or none, with the cable seen through a glass shaft). 1600 x 1000 like the rest.

## 7. Mesh-lattice mould: from a scan to a casting

Today it pours the Stanford bunny through a printed mould, beside an SLS lattice bunny. The review's verdict:
keep the method, replace the subject.

- **The story:** "a part with no drawings, from a scan, to a casting". A scanned legacy component (a worn
  aluminium pump cover, bracket or impeller) is imported as an SDF, given machining stock on its datum faces,
  and cast through the printed mould with the gating and feeding the example already has.
- ▶ **Decision:** which scan. It needs a permissive licence (CC0 or CC BY) and a download the user approves.
  Alternatively the example builds a plausible "scanned" part itself (an analytic cover with scan-like noise),
  which needs no download but is less convincing.
- **Drop the SLS lattice half;** the midsole already shows grading.
- **Render:** the opened mould with the casting lifted out and a section through the gating, in sand and metal
  colours.

## 8. Renders as a set

Once items 1–7 have settled the geometry, one pass over all nine advanced renders so they read as a set: a darker
or graded backdrop, no build-volume box in the main image, material colours, one clear cutaway each, and the same
1600 x 1000 size. The coral vent hasn't been touched elsewhere in this plan and gets its restage here. The output
is a contact sheet of all nine for the README and the wiki.

## Later: a stress-graded bracket

The one capability no example shows is analysis driving shape: a real bracket solved on the voxel grid
(`fluidform/physics/loads.py`), its lattice graded from strain energy, re-solved, and compared against the solid
machined bracket on stiffness per mass. It waits for the voxel solver. After it, a multi-material example (a
gripper finger graded rigid to soft) would use the voxelizer's RGBA export.

## Decisions to make before starting

| Item | Question | Default if no preference |
|---|---|---|
| 4 | Keep the conformal-cooling lattice (and justify it), or make the core solid? | keep and justify |
| 5 | Gearbox: fins on the cast baseline, or bigger bearings? | fins |
| 6 | AM showcase, if 2x isn't reached: accept 1.6x with a reason, or rework the link? | decide when the numbers are in |
| 7 | Mould: download a licensed scan (which one), or build a scan-like part in code? | needs an answer |
