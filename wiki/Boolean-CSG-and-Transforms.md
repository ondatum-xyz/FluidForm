# Boolean CSG & Transforms

All of the following are methods on `GeometryObject` (`fluidform/geometry_object.py`), so they work on any primitive, lattice, or mesh.

## Boolean CSG

```python
union(other, k=0.1)
subtraction(other, k=0.1)
intersection(other, k=0.1)
```

- `k` is the smoothing radius — `0` gives a sharp boolean, larger values blend the seam (a "smooth union" fillet). Internally these call the `@ti.func` primitives `smooth_union`/`smooth_subtraction`/`smooth_intersection`.
- Each mutates `self.SDF` in place and **returns `self`**, so calls read naturally: `part = box.intersection(gyroid)`.

### The one-op-per-object limit

The GPU scene buffer stores exactly one base primitive, one auxiliary operand, and one CSG mode per object slot — there is no operation tree. This means:

```python
part = box.intersection(gyroid)
part = part.union(sphere)          # ValueError: box.intersection(gyroid) is already composed
```

**Cannot chain**, whether the *receiver* or the *operand* is already the result of a previous CSG call. In practice this means:

- **Multi-material scenes**: give each material region its own object rather than trying to boolean everything into one. `Examples/Advanced/example_heat_exchanger.py` demonstrates this — hot fluid, cold fluid, wall and housing are separate objects, each with one material, rather than one solid run through several ops.
- **Three-way combinations**: if you truly need `(A ∩ B) ∪ C`, you need either a different construction (e.g. build the union/intersection analytically inside a custom `SDF()` override) or accept the two-object-scene layout above.
- **`Sweep`/`Spline` branching**: `Sweep` and `Spline` objects are baked (voxel-grid) primitives in their own right, so a `trunk.union(branch, k=1.2)` between two of them is one CSG op on otherwise-uncomposed objects — that's fine. See the branching Splines in `Examples/Basic/example_pipes.py`.

## Surface roughening

```python
surface_roughen(scale=1.0, magnitude=0.1, octaves=4)
```

Displaces the surface with fractal Brownian motion (fBm) noise, entirely procedural — no texture maps. `scale` controls noise frequency, `magnitude` the displacement amount, `octaves` the number of noise layers (more = finer detail, more expensive). Great on glass for a frosted/etched look in Ray Trace mode — see `Examples/Basic/example_noise.py` for the settings side by side.

## Domain warps

```python
apply_twist(k, axis=1)
apply_bend(k)
apply_shear(k_xy=0.0, k_xz=0.0, k_yx=0.0, k_yz=0.0, k_zx=0.0, k_zy=0.0)
```

Python wrappers around `@ti.func` domain warps applied to the point *before* the SDF is evaluated — so they distort the whole shape, not just its surface. `axis` on `apply_twist` selects the twist axis (1 = Y by default).

## Repetition

```python
tile(period_x=None, period_y=None, period_z=None,
     count_x=None, count_y=None, count_z=None)
```
Infinite (or, with `count_*` set, finite) O(1) domain-repetition instancing — one SDF evaluation regardless of how many copies are visible, since it's a coordinate-space `mod` operation, not literal duplication.

```python
apply_pattern_linear(direction, spacing, count)
apply_pattern_grid(spacing, count)
apply_pattern_circular(count)
```
Finite repetition patterns for cases where `tile()`'s implicit infinite grid isn't the right shape (a linear row, a rectangular grid, or a circular array of a fixed count).

## Shell operations

```python
as_surface()   # zero-thickness, double-sided: d' = |d(p)|
thicken(thickness)   # d' = |d(p)| - thickness/2
```

`as_surface()` turns a solid into an infinitesimally thin double-sided surface — useful as an intermediate step, or directly for shell-like visualisation. It forces `material.alpha = 1.0` if it was previously below 1 (glass doesn't make sense on a zero-thickness surface) and prints a warning if it overrides your alpha. `thicken(thickness)` is the printable version — it converts a (solid or already-surfaced) object into a shell of the given wall thickness, the standard move for turning a mathematical surface into something a printer can actually produce.

## Further reading

- [Infills & Lattices](Infills-and-Lattices) — the `Lattice` subclass adds its own coordinate-warping methods (`set_cylindrical()`, `set_polar()`, `set_field_driven()`) on top of everything here.
- [Core Concepts](Core-Concepts) — the underlying `GeometryObject`/`obj_buffer` model that explains *why* the one-op limit exists.
