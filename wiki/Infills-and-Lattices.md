# Infills & Lattices

`fluidform/Infills.py` implements Triply Periodic Minimal Surfaces (TPMS) and other lattice infills as `GeometryObject`s — the same real surfaces used for AM lattice design, not approximations. Every lattice can be intersected/subtracted with a container shape (see [Boolean CSG & Transforms](Boolean-CSG-and-Transforms)) to confine it, e.g. `box.intersection(gyroid)`.

## Shared base: `Lattice`

```python
Lattice(lattice_type='skeletal', **kwargs)
```
(`Infills` is a back-compat alias for `Lattice`.) Every TPMS class below subclasses this and shares its `lattice_type` and coordinate/driving-mode methods.

- **`lattice_type='skeletal'`** — thickened surface / strut network: `d = |val| - thickness`. This is a lattice of struts along the zero-level-set.
- **`lattice_type='sheet'`** — a solid labyrinth volume: `d = val - thickness`. This fills one side of the surface, giving a solid region rather than a thin strut network — used for infill-as-volume rather than infill-as-struts (see the sheet rows of `Examples/Basic/example_lattices.py`).

`BAKEABLE_MIN_PERIOD = 4.0` — periods finer than this fall back to analytic (per-ray) evaluation rather than the GPU SDF bake grid, since a coarse bake grid can't resolve very fine periods accurately.

### Coordinate warping & driving modes (chainable, return `self`)

```python
set_cartesian()      # coord_type = 0 (default)
set_cylindrical()     # coord_type = 1 — warps the lattice around a cylindrical axis
set_polar()           # coord_type = 2 — warps around a polar axis
set_field_driven()    # lattice_type += 10 — thickness is modulated by a PointCloudField
set_field_type_driven()  # lattice_type += 20
```

`set_cylindrical()`/`set_polar()` are what let you wrap a Gyroid around a `Cylinder`, rather than only ever getting straight Cartesian infill — see the cylindrical Gyroid example in `Examples/Basic/example_lattices.py`. `set_field_driven()` is the entry point for variable-density infill — see [Fields & Point Clouds](Fields-and-Point-Clouds).

## TPMS surfaces

All take `(period, thickness, center=(0,0,0), orientation=identity, lattice_type='skeletal', invert=False, **kwargs)` unless noted:

| Class | Surface |
|---|---|
| `Gyroid` | `sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x)` — the best-known TPMS, good stiffness-to-weight, self-supporting; balanced (see `invert` below), used as a two-fluid heat-exchanger partition in `Examples/Advanced/example_heat_exchanger.py` |
| `SchwarzP` | `cos(x) + cos(y) + cos(z)` — cubic symmetry, larger flat regions than Gyroid |
| `SchwarzD` | Diamond surface — four-term sin/cos product sum |
| `Lidinoid` | Lidinoid level-set — high surface area, good for heat exchangers |
| `Neovius` | `3(cos x + cos y + cos z) + 4·cos x·cos y·cos z` — steeper gradient than the 3-term surfaces (overrides an internal normalisation constant to compensate) |
| `FischerKoch` | Fischer–Koch S surface |
| `SplitP` | Split-P surface (two connected channels) |

`GyroidShell(period, thickness, center=(0,0,0), orientation=identity, **kwargs)` is a distinct subclass of `Gyroid` — it has **no `lattice_type` parameter**; it's always a symmetric two-sided shell (`|val| - thickness/2`), for when you want a constant-thickness membrane following the Gyroid surface rather than either the skeletal or sheet mode.

All of the above inherit `set_cylindrical()`/`set_polar()`/`set_field_driven()` from `Lattice`.

## Strut-based lattice

```python
GridLattice(period, thickness, center=(0,0,0), orientation=identity,
            grid_type='orthogonal', **kwargs)
```
Not a TPMS level-set — an explicit strut lattice. `grid_type`:
- `'orthogonal'` (default) — struts along X/Y/Z
- `'diagonal'` — diagonal bracing
- `'reinforced'` — orthogonal + diagonal combined

## Choosing skeletal vs. sheet

- **Skeletal** gives you a strut network — lower relative density, good for lightweighting, but each strut needs to be printable (self-supporting angle, minimum wall thickness for your process).
- **Sheet** gives you a solid labyrinthine volume — higher relative density, but a continuous connected solid with no isolated struts, often easier to print reliably and better for containment (e.g. filtering, heat exchange channels where you need a sealed wall).

## Splitting a volume in two: `invert`

A *balanced* TPMS (`Gyroid`, `SchwarzP`, `SchwarzD`) divides space into two
congruent, mutually non-mixing labyrinths on either side of its zero level
set. `Lattice(..., invert=True)` negates the level-set value before
thresholding, carving the *other* labyrinth of the same surface instead of
the one `invert=False` carves.

Pairing a `'sheet'` lattice with its `invert=True` twin — both using the
same negative `thickness` (a half-wall margin) — and a `'skeletal'` lattice
of the same field at a positive `thickness` gives you a clean three-way
partition: two non-overlapping fluid channel networks and the thin
skeletal wall separating them everywhere they meet. This is how a real
TPMS heat-exchanger core works. `Examples/Advanced/example_heat_exchanger.py`
applies the same idea with thresholds of one graded gyroid field (hot
`field < -t`, cold `field > +t`, wall `|field| <= t`) in custom SDF parts.

## See also

- [Boolean CSG & Transforms](Boolean-CSG-and-Transforms) — confining a lattice to a container shape, smoothing seams
- [Fields & Point Clouds](Fields-and-Point-Clouds) — variable-density infill via `set_field_driven()`
- [Examples](Examples) — `example_lattices.py` (every TPMS type, skeletal/sheet, cylindrical/polar) and `example_heat_exchanger.py` (graded-gyroid counterflow heat exchanger)
