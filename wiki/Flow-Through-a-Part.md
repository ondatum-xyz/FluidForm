# Flow through a part

`fluidform.physics.flow` pushes a liquid through a part and draws the answer on the part's walls, as streamlines, on slices or as a cloud. The model's own distance field goes to the solver, so there is nothing to mesh or export.

!!! warning "Experimental"
    This is a first version, and its API may change between minor releases.

The solver, [Streamwise](https://github.com/ondatum-xyz/Streamwise), is a separate package: clone it and run `pip install -e .` in its folder (it needs a Rust toolchain). Without it `flow.analyse` raises an `ImportError`; the functions that draw a flow still work on results of your own.

```python
from fluidform.physics import flow

result = flow.analyse(part, 3.0, along="y")   # water at 3 m/s, in at the low end of y
print(result)                                 # pressure drop, film coefficient, whether it settled
print(flow.show_flow(part, result))           # colours the walls; prints the range and its unit
```

`analyse` passes its arguments straight to `streamwise.flow` and returns that function's result. The ones you'll use most:

| Argument | Meaning |
|---|---|
| `speed` or `mdot` | How much goes in: m/s or kg/s. |
| `along` | The axis the fluid runs along, from its low end to its high end. The passage must open at both. |
| `fluid` | Water unless given. `fluidform.openfoam.Fluid(name, rho, mu, k, cp)` sets another, in SI units. |
| `box` | The region to solve, `((x, y, z), (x, y, z))` in mm. The whole part unless given. |
| `void` | `True` when `part` is the fluid's own shape instead of the metal. |
| `across` | Cells to a passage's width, 16 unless given. That does for straight passages along an axis; bends and slants need 36 to 48 (see [Accuracy](#accuracy)). |

## Colours on the walls

`show_flow(part, result, "pressure")` shows the pressure on the walls in Pa, above the outlet's. `show_flow(part, result, "heat")` shows the heat into the fluid in W/m²K: watts per square metre, for each degree between the walls and the fluid coming in. The heat drawn is averaged over about a quarter of the passage's width, because the solver's value for one wall face scatters by up to 30 % where the wall runs at a slant. Read it as where the heat goes, not as a value at a point; the film coefficient that `print(result)` gives is the mean and isn't affected.

- Blue to red spans the 1st to the 99th percentile over the walls; `vmin` and `vmax` set it instead. `show_flow` returns the range with its unit, so print it.
- Only walls the fluid touched are coloured. The outside of the part, and any passage beyond the solved box, keep the part's own material. By default the box stops 1% short of each end.
- A warning says when the part's walls are too thin for the paint, so that one face's colours could show on the other, and gives a `cells` value that would do.
- After changing the part, solve it again.

To see inside, cut the part with a [slice plane](Controls-Panel.md). If the window is already open, call `scene.sync_materials()` after `show_flow`. `clear_flow(part)` puts the part's own material back.

## Inside the passage

Three functions draw the fluid itself. Each takes the scene and the result, and returns the range of its colours:

```python
flow.show_lines(scene, result)                          # streamlines, with pulses moving along them
flow.show_slice(scene, result, across="z")              # a flat slice; at=[-4, 0, 4] for several
flow.show_volume(scene, result)                         # the whole field, thickest where the value is highest
flow.show_volume(scene, result, between=(0, 0.25))      # only the fluid below 0.25 m/s
flow.clear_view(scene)                                  # takes all three off
```

All three colour by `"speed"` (m/s) unless you ask for `"pressure"` (Pa, above the outlet's) or `"warm"` (0 at the inlet's temperature, 1 at the walls').

- **Every line carries the same share of the flow**, so lines crowd together where the fluid runs fast. A pulse crosses the part in about 5 seconds and keeps the fluid's pace along the way; the range says how many times slower than the real flow that is. `start=` draws the lines through your own points instead.
- **Metal hides them.** Cut the part with a slice plane, or make it of glass (`part.material.alpha = 0.15`). Lines behind metal show faintly; `behind=0` hides them completely.
- **They are drawn over the picture, not in it.** They cast no shadows and show in no reflections, and changing them doesn't restart the render. They also appear in `scene.save_image`.
- **A slice is no sharper than the solver's cells**, however many `pixels` you give it.

### The Flow tab

`flow.show_panel(scene, result)` puts a Flow tab in the controls panel of a scene made with `show_controls=True`. It turns the three views on and off, picks what they are coloured by and between which values, and moves the slice, cutting the part along with it if you like. It first reads the result onto a fine grid, which can take half a minute. While you drag a slider only the slice follows, coarsely; the rest is redrawn when you let go.

The views are made of `LineSet`, `FieldSlice` and `FieldVolume` objects in `scene.overlays`, which work for any data of your own as well ([Scene](api/scene.md)).

`Examples/Features/example_flow.py` shows each of these for an S-shaped cooling passage (`--lines`, `--slice`, `--volume`, `--heat`).

### Supersonic flow

`Examples/Features/example_nozzle_flow.py` solves air through a converging-diverging nozzle with Streamwise's own nozzle solver and draws it here: the choked throat, Mach 2 at the exit and the shock pattern in the jet. The solver takes the bore's outline, so this works for round nozzles, not for any part. A result names what it can be coloured by, here `"mach"`, `"pressure"` (bar) and `"temperature"` (K).

## Accuracy

Checked against published values, mostly for the channels in a combustion chamber's wall (`Tests/bench/validate_cooling_channels.py`):

| Case | Mesh | Friction | Heat |
|---|---|---|---|
| Straight round pipe, laminar | default | within 3% | |
| Straight rectangular channels, 1:1 to 8:1, laminar | default | 2–3% low | within 1.1% |
| Helix, laminar, Reynolds number 400 | `across=16` | 22–24% high | |
| | `across=24` | 10–11% high | |
| | `across=36` | 3–4% high | |
| Straight round pipe, turbulent, Reynolds number 20,000 | default | 3% high | 1% low |
| Straight rectangular channels, 1:1 to 8:1, turbulent, Reynolds number 20,000 | default | 4% low to 1% high | 6% low to 4% high |
| Helix, turbulent, Reynolds number 20,000, past the first 14 diameters | `across=16` | 1–5% high | 8% low |
| | `across=24` | 3–7% high | 9% low |

- **Refine wherever a passage bends or slants.** In the example's S-shaped passage the default mesh gives half the film coefficient that `across=48` does (4,000 against 7,600 W/m²K). From 48 to 96 it stays within about 5%.
- **Check that a finer mesh is finer.** `across` is rounded so that whole cells fit the box, so two values can give the same mesh. Compare `result.cells` as well as the answer.
- **Heat in turbulent bends reads about 10% low, and a finer mesh doesn't help.** It is up to 14% low where the bend is only five times the pipe's radius. The likely cause is the turbulence model, which doesn't account for the curve. Friction stays within 7%. The checks use water in steady bends: tight elbows and the first stretch after an inlet aren't checked.
- **Heat in thick oils** (Prandtl number about 100) is likely to read 10–17% low.
- **A channel through a throat isn't validated.** The pressure drop into the throat came within 3% of a station-by-station estimate, but over the whole section it was still falling at the finest mesh tried.

## Limits

- One liquid, in a steady state, with constant properties. `flow.analyse` solves no gas flow (see [Supersonic flow](#supersonic-flow)), no boiling, no free surfaces.
- Every wall is held at one temperature, so heat through the metal, or between two fluids, isn't solved. For two fluids with a wall between them use `export_cht_case` ([Flow and Thermal Validation](Flow-and-Thermal-Validation.md)).
- It needs a GPU, and has only been tried on an Apple M4.
- A run that stops before the flow settles raises a warning, and both `print(result)` and the colour range then say `NOT settled`. Don't use its numbers. Some flows never settle, because they aren't steady: water at 2 m/s through the example's 5 mm bends (Reynolds number 13,000) is one. Slower or thicker fluids settle more readily.
