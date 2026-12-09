# Production finishes

A rendered SDF part looks like smooth moulded plastic. A production finish
draws it as it would come out of a machine: layer lines and stair steps from a
printer, grain from a powder bed, scallops from a ball-end mill.

![One part as designed, then with the FDM, powder bed, resin and machined finishes](https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Renders/production_finishes.jpg)

```python
from fluidform import Sphere, FDMFinish

part = Sphere(center=(0, 10, 0), radius=10)
part.set_finish(FDMFinish(layer_height=0.2, line_width=0.45))
```

**A finish is render only.** `obj.to_ir()`, `obj.evaluate()`, the voxel bakes
and every export (STL, 3MF, STEP) keep the designed surface, so the file you
print or machine is the same with or without one. `set_finish(None)` removes
it. Scene files save it.

A finish also carries its method's limits, and `part.check_production()`
checks the part against them ([Production limits](#production-limits)).

`Examples/Features/example_production_finishes.py` draws the picture above.

## The finishes

Units are the scene's (millimetres in the examples) and angles are degrees.
Every finish takes `build_direction` (default +Y, as
`BuildVolume.build_direction`) and `origin`, the height of the build plate
along it, where the first layer starts.

| Finish | Parameters (defaults) | What it draws |
|---|---|---|
| `FDMFinish` | `layer_height` 0.2, `line_width` 0.45, `seam_depth` (12% of a layer), `ridge_height` (7% of a line), `perimeters` 2, `infill_angle` 45 | Each layer extruded from the part's section at mid-layer, so slopes step; a groove at each layer line; on exposed top and bottom skins, perimeter loops inside the outline and a raster that turns 90 degrees each layer. |
| `PowderBedFinish` | `layer_height` 0.1, `grain_size` 0.08, `roughness` 0.01, `downskin` 1.5, `seam_depth` 0 | Fine layers and a granular surface, `1 + downskin` times rougher on faces turned down (partly sintered powder). For SLS, MJF and L-PBF / DMLS. |
| `ResinFinish` | `layer_height` 0.05, `seam_depth` (10% of a layer) | Very fine layer lines and steps. For SLA, DLP and MSLA. |
| `MachinedFinish` | `tool_radius` 3, `stepover` 0.5, `path_angle` 0 | Scallops between passes of a ball-end mill on faces turned toward the tool (`build_direction` is the tool axis). The cusps stand `cusp_height` proud. |

The finish changes the surface only. Set the material to match: for example
a matte `roughness` for powder bed nylon, a metal for a machined part
([Materials](Materials.md)).

## How it works

A finish wraps the object's IR tree in an `ir.nodes.Finish` node when the
renderer builds its scene (`ir.from_scene.trees`). The node is an analytic
change to the distance field, written for NumPy and WGSL alike, so it renders
at any zoom without meshing:

- **Layers.** Near the surface the field is the distance to the stack of
  layers, each the part's section at its mid-height plane extruded through the
  layer: the layer a point is in and the one either side. Inside, it is the
  distance to the own layer's outline and to the parts of its top and bottom
  faces that the next layer leaves uncovered. Further from the surface than
  one and a half layers, it is the part's distance less half a layer. The
  finished surface is never more than half a layer outside the designed one.
- **Grooves, ridges, grain.** These only add to the field, so they cut into
  the part and never grow it.
- **Scallops.** The cusps stand at most `cusp_height` outside the designed
  surface.

The tracer steps by the field divided by its Lipschitz bound
(`ir.analysis.lipschitz`), so the field must have no jumps: a jump would let a
step pass through a ridge or a layer step at a grazing angle. Each piece is
built to be continuous: the layer stack is capped at one layer, so the layer
it drops and the one it adds at a layer line agree; the ridges fade out
halfway between layer lines, at the band's edge, at the edge of a skin and
between loops and raster; grain and scallops fade out at the edge of their
band, and the normals that weight them (downskin, faces toward the tool) are
taken over a wide tetrahedron, so they turn smoothly at edges. The part's own
field is first divided by its Lipschitz bound, for a twisted or sheared part.
`Tests/test_wgsl_finishes.py` checks the bound by brute force on boxes, a
sphere and a twisted box, and traces grazing rays over ridged skins and stepped
crowns against a march to 5 um.

The tracer shortens its steps near a finished part by the bound, so renders of
a finished part are slower, by up to about the bound: 1.4 times for resin, 1.5
for machined, 2.9 for the FDM defaults and 4.3 for the powder bed defaults.

## Production limits

![One part checked against FDM, powder bed and CNC limits; on the right, the part as a 3 mm ball-end mill leaves it](https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Renders/production_limits.jpg)

```python
part.set_finish(FDMFinish(layer_height=0.2, line_width=0.45))
report = part.check_production()
report.print_summary()
# fdm: 3 kinds of violation (grid cell 0.15)
#   overhang: 3 regions, area 109, largest at (0.0, 8.1, 0.0): faces turned further down than ...
#   thin_wall: 1 region, volume 6.58, largest at (6.5, 6.3, -0.0): solid thinner than the minimum wall
#   narrow_gap: 1 region, volume 3.36, largest at (0.0, 2.6, 6.0): gaps narrower than the minimum gap
```

`check_production()` samples the part on a grid in the finish's frame (along
the build direction) and checks it against the finish's limits. Turn a size
limit off with 0, the overhang with `max_overhang=None`.

| Finish | Limits (defaults) |
|---|---|
| `FDMFinish` | `max_overhang` 45 degrees from the build direction, `min_wall` two line widths, `min_gap` one line width |
| `PowderBedFinish` | `min_wall` 0.7, `min_gap` 0.5, `check_trapped` on, `max_overhang` off (set about 45 for metal) |
| `ResinFinish` | `min_wall` 0.4, `min_gap` 0.3, `check_trapped` on, `max_overhang` off |
| `MachinedFinish` | `tool_radius`, `max_depth` four tool diameters below the part's top, `min_wall` 0.5 |

What gets flagged, and its tint in the render:

| Kind | Tint | Meaning |
|---|---|---|
| `overhang` | orange | A face turned further down than `max_overhang`, more than a layer above the plate (`origin`). |
| `thin_wall` | magenta | Solid thinner than `min_wall`. |
| `narrow_gap` | cyan | A gap narrower than `min_gap`. |
| `trapped` | yellow | A closed void: its powder or resin can't get out. |
| `undercut` | violet | Material under an overhang, out of the mill's reach from above. |
| `tool_radius` | blue | Internal corners sharper than the ball, slots and holes narrower than it. |
| `too_deep` | dark blue | Deeper below the part's top than `max_depth`. |

**The render follows the check.** After `check_production()` the renderer
tints the violations on the part and, for a mill, draws the part as the tool
leaves it: a block the size of the part's box, cut from above by the ball, so
internal corners keep the tool radius and undercuts, narrow slots and deep
pockets stay solid. A printer's layers are already drawn by its finish. The
check is dropped when the part or its finish changes;
`check_production(show=False)` checks without changing the render and
`clear_production_check()` puts the plain render back. Faces turned down are
easiest to see from below: orbit the camera.

**The design never changes.** `part.to_ir()` and the exports keep the design.
`part.as_made()` returns a new object, the part as made, to render beside the
design, measure or export on purpose (`surface=False` leaves out the finish's
layers and texture).

The report (`production.ProductionReport`) has `ok`, `violations` (kind,
number of regions, total volume or area, where the largest is), `summary()`,
and a boolean grid per kind in `masks` on the grid of `points()`.

`Examples/Features/example_production_limits.py` draws the picture above.

**Accuracy.** About one grid cell (`report.cell`). The grid has about three
cells across the smallest limit, up to `max_cells` (160) along each side, so a
check takes a second or a few. A wall within a cell of the limit can land
either side. The mill works from one side only (the build direction), from
a block the size of the part's box, with a ball-end tool: flat-end tools,
side milling and more setups aren't modelled.

## Optimising a design for a method

```python
result = part.optimise_for_production(FDMFinish())   # or part.finish, by default
result.print_summary()
# fdm: build direction (0.0, 0.0, 1.0), 3 kind(s) of violation before, 0 after
#   thin wall: added 28.3 (thickened to 0.9)
#   narrow gap: removed 15.8 (widened to 0.45)
#   overhang: added 196 (self-supporting at 45 degrees, down to the plate)
made = result.part          # a new object, its finish set; `part` is unchanged
```

`optimise_for_production` returns a version of the part its method can make:

1. **Orientation.** With `orient=True` (the default) it checks the part along
   each axis direction (`candidates`) on a coarse grid and keeps the one that
   needs the least material added: the least support fill for a printer,
   the least material a mill leaves. The build plate goes under the part.
2. **Repairs**, on the check's grid:
   - a mill: corners rounded to the tool radius, undercuts and slots it can't
     reach filled (the [as-made](#production-limits) shape);
   - thin walls thickened to `min_wall` (`walls=False` to skip);
   - narrow gaps widened to `min_gap`, or closed (`gaps="widen"`, `"fill"`
     or None);
   - overhangs filled with self-supporting material down to the plate, and
     closed voids roofed to the angle, a teardrop (`overhangs="fill"` or None);
   - drain holes from each trapped void to the outside, one per axis, up to
     `drains` (default 2), `drain_diameter` across (default twice `min_gap`,
     at least 2).
3. **Re-check**, and repair again, up to `passes` (3) times.

Each repair goes a cell past its limit, so the grid's rounding lands on the
safe side. The repairs are grids patched onto the analytic design, which is
kept exactly everywhere else.

The result (`production.ProductionOptimisation`) has `part`, `finish` (with
the chosen direction), `changes` (what was added or removed, and how much),
`before` and `after` reports, `ok` (the new part passes) and `orientations`
(each direction tried and its score).

The repairs are generic: a thicker wall, a wider gap, a support fillet, a
drill hole. They make a part makeable, not better. Look at the result before
you send it to the machine, and fold the changes you like back into the
design.

## Limits

- **The SDF cache.** With the cache on (`Scene(sdf_cache=True)`), the renderer
  draws the baked grid, and finishes are not shown.
- **Approximations.** The FDM skin finds the part's outline from a section a
  few lines deeper than the skin. On thin plates and steep overhangs the
  perimeter loops are approximate.
- **Not drawn yet.** Supports and their witness marks, seams at the layer
  start, and pixel stepping on resin slopes.
- **Fine detail aliases in wide shots.** Use more samples, or a coarser layer
  for the picture.
