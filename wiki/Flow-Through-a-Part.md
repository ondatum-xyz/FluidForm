# Flow through a part

`fluidform.physics.flow` pushes a liquid through a part and draws the answer on the part's walls. The model's own distance field goes to the solver, so there is nothing to mesh or export.

!!! warning "Experimental"
    This is a first version, and its API may change between minor releases.

The solver, Streamwise, is a separate package that FluidForm doesn't install by default:

```bash
pip install "fluidform[flow]"
```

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
| `across` | Cells to a passage's width, 16 unless given. Double it and see whether the answer moves. |

## Reading the colours

`show_flow(part, result, "pressure")` shows the pressure on the walls in Pa, above the outlet's. `show_flow(part, result, "heat")` shows the heat into the fluid in W/m²K: watts per square metre, for each degree between the walls and the fluid coming in. The heat drawn is averaged over about a quarter of the passage's width, because the solver's value for one wall face scatters by up to 30 % where the wall runs at a slant. Read it as where the heat goes, not as a value at a point; the film coefficient that `print(result)` gives is the mean and isn't affected.

- Blue to red spans the 1st to the 99th percentile over the walls; `vmin` and `vmax` set it instead. `show_flow` returns the range with its unit, so print it.
- Only walls the fluid touched are coloured. The outside of the part, and any passage beyond the solved box, keep the part's own material. By default the box stops 1% short of each end.
- A warning says when the part's walls are too thin for the paint, so that one face's colours could show on the other, and gives a `cells` value that would do.
- After changing the part, solve it again.

To see inside, cut the part with a [slice plane](Controls-Panel.md). If the window is already open, call `scene.sync_materials()` after `show_flow`. `clear_flow(part)` puts the part's own material back.

`Examples/Features/example_flow.py` does all of this for an S-shaped cooling passage.

## Limits

- One liquid, in a steady state, with constant properties. No gas flow or nozzles, no boiling, no free surfaces.
- Every wall is held at one temperature, so heat through the metal, or between two fluids, isn't solved. For two fluids with a wall between them use `export_cht_case` ([Flow and Thermal Validation](Flow-and-Thermal-Validation.md)).
- It needs a GPU, and has only been tried on an Apple M4.
- A run that stops before the flow settles raises a warning, and both `print(result)` and the colour range then say `NOT settled`. Don't use its numbers. Some flows never settle, because they aren't steady: water at 2 m/s through the example's 5 mm bends (Reynolds number 13,000) is one. Slower or thicker fluids settle more readily.
- In a straight round pipe, laminar friction comes out within 3% of the exact value (f·Re = 64). Check a turbulent result against a correlation or a second solver before relying on it.
