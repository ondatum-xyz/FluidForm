# Printability

Two checks run on a scene before it is exported for printing:

| Class | Question it answers |
|---|---|
| `PrintabilityAnalyser` | How much of the surface overhangs beyond the self-supporting angle, for a given build direction? |
| `FeatureSizeChecker` | Where are the walls thinner, or the gaps narrower, than the printer can make? |

Both sample the scene's distance field on a voxel grid, so both are estimates whose accuracy is set by the cell size. Both are exported at the top level, with their report classes `PrintabilityReport` and `FeatureSizeReport`.

## Print settings

The overhang check reads its settings from the scene's `BuildVolume`:

| `BuildVolume` parameter | Default | Meaning |
|---|---|---|
| `build_direction` | `(0, 1, 0)` | The direction layers stack in. |
| `self_supporting_angle_deg` | `45.0` | The steepest overhang, measured from the build direction, that prints without support. |
| `layer_height` | `0.2` | Layer height in mm. Downward faces within one layer of the build plate are not counted as overhangs. |

## Overhang analysis

```text
PrintabilityAnalyser(scene, build_volume=None, resolution=64)
```

The scene must have a `BuildVolume`, or one must be passed; otherwise the constructor raises `ValueError`. The analyser samples the scene on a grid of `resolution` cells along each axis of the build volume (64 by default, at least 4). Time and memory grow with the cube of `resolution`. The scene is sampled as it is rendered, so pending [Grid Edits](Grid-Edits.md) are analysed too.

Because the grid spans the whole build volume, make the build volume fit the part. A small part in a large build volume is covered by few cells.

| Method | Meaning |
|---|---|
| `analyse(build_direction=None, printed_only=False, drop_to_bed=False)` | Returns a `PrintabilityReport`. `build_direction` overrides the build volume's. `printed_only=True` leaves out objects with `printed = False`. `drop_to_bed=True` treats the part's lowest point along the build direction as resting on the plate. |
| `optimize_orientation(n_candidates=200, seed=0)` | Tries `n_candidates` build directions spread evenly over the sphere and returns `(direction, report)` for the one with the least overhang. Each candidate is analysed with `drop_to_bed=True`. Prints progress. |
| `support_pillars(pillar_radius=None)` | A list of semi-transparent orange `Cylinder` objects that run from the build plate up to overhanging cells, spaced at least two pillar radii apart. They are a visual guide to add to the scene. Call `analyse()` first. |

| `PrintabilityReport` member | Meaning |
|---|---|
| `n_surface_voxels` | Cells within two cell widths of the surface. |
| `n_overhang_voxels` | Surface cells that overhang beyond the self-supporting angle. |
| `overhang_fraction` | The ratio of the two. |
| `max_overhang_angle_deg` | How far past the self-supporting angle the worst cell is, in degrees. |
| `build_height` | Extent of the part along the build direction, in mm. |
| `build_footprint_area` | Area of the part's bounding box across the build direction, in mm². |
| `self_supporting_angle_deg`, `build_direction` | The settings used. |
| `is_printable` | `True` when nothing overhangs. |
| `printability_score` | `1 - overhang_fraction`. |
| `print_summary()` | Print the report. |

```python
from fluidform import Scene, BuildVolume, Box, PrintabilityAnalyser

# A column with a horizontal arm: the underside of the arm overhangs.
column = Box(center=(0.0, 10.0, 0.0), bounds=(3.0, 10.0, 3.0))
arm = Box(center=(8.0, 18.0, 0.0), bounds=(8.0, 1.5, 3.0))

scene = Scene(
    build_volume=BuildVolume(center=[0.0, 15.0, 0.0], size=[40.0, 30.0, 40.0],
                             self_supporting_angle_deg=45.0, layer_height=0.2),
    objects=[column, arm],
    headless=True,
)

analyser = PrintabilityAnalyser(scene)
report = analyser.analyse()
report.print_summary()
print("printable:", report.is_printable, "score:", round(report.printability_score, 3))

# Compare a few other build directions.
direction, best = analyser.optimize_orientation(n_candidates=12)
print("best direction:", direction, "overhang:", round(best.overhang_fraction, 3))

# Visual support guide for the original direction.
analyser.analyse()
pillars = analyser.support_pillars()
print(len(pillars), "support pillars")
for pillar in pillars:
    scene.add_object(pillar)
```

`optimize_orientation` reports a direction; it does not rotate the part. To print in that direction, rotate the objects or set `build_direction` on the build volume.

`analyse()` can print NumPy `RuntimeWarning` messages (divide by zero, overflow in `matmul`) on some platforms.

### Overhang overlay

In the viewer, `scene.show_overhang = True` tints surfaces that overhang beyond the self-supporting angle. `scene.overhang_overlay_alpha` (default `0.75`) sets the strength of the tint. The scene needs a build volume for it; it does not need an analyser.

## Minimum feature size

```text
FeatureSizeChecker(scene, min_feature_size, resolution=None, max_resolution=256,
                   padding=0.05, corner_tolerance=0.75, min_region_voxels=1)
```

| Parameter | Meaning |
|---|---|
| `min_feature_size` | The smallest wall thickness and gap width the printer can make, in mm. |
| `resolution` | Cells per axis. `None` chooses it: three cells per `min_feature_size` across the longest side, at least 64 and at most `max_resolution`. |
| `max_resolution` | Upper limit on the automatic choice. |
| `padding` | Margin round the checked box, as a fraction of its size. |
| `corner_tolerance` | Slack that stops the convex edges and corners of thick parts being flagged as thin. |
| `min_region_voxels` | Flagged regions smaller than this many cells are dropped. |

`check()` voxelises the scene and returns a `FeatureSizeReport`. Material thinner than `min_feature_size` is flagged as a thin wall. Empty space narrower than `min_feature_size` between two surfaces is flagged as a narrow gap. Accuracy is about one cell.

The checked box is the whole build volume when the scene has one. As with the overhang check, fit the build volume to the part.

| `FeatureSizeReport` member | Meaning |
|---|---|
| `is_ok` | `True` when nothing is flagged. |
| `n_solid_voxels`, `n_thin_solid_voxels`, `n_thin_gap_voxels` | Cell counts. |
| `thin_solid_fraction` | Thin wall cells as a fraction of solid cells. |
| `regions` | A list of connected flagged regions, largest first. Each has `kind` (`"thin_solid"` or `"thin_gap"`), `n_voxels`, `center`, `bbox_min`, `bbox_max` and `approx_size` (estimated thickness in mm). |
| `regions_of(kind)` | The regions of one kind. |
| `thin_solid`, `thin_gap` | Boolean arrays marking the flagged cells. |
| `resolution`, `cell`, `gmin` | The grid that was used. |
| `resolution_ok` | `False` when `min_feature_size` is less than two cells, so the grid is too coarse to trust. |
| `recommended_resolution` | The resolution that would resolve `min_feature_size`. |
| `to_csv(path)` | One row per flagged cell: `x, y, z, kind` (0 for a thin wall, 1 for a narrow gap). |
| `print_summary()` | Print the report. |

```python
from fluidform import Scene, BuildVolume, Box, FeatureSizeChecker

# A solid block and a 0.4 mm fin beside it.
block = Box(center=(0.0, 10.0, 0.0), bounds=(3.0, 10.0, 3.0))
fin = Box(center=(-8.0, 10.0, 0.0), bounds=(0.2, 10.0, 3.0))

scene = Scene(
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[30.0, 20.0, 12.0]),
    objects=[block, fin],
    headless=True,
)

report = FeatureSizeChecker(scene, min_feature_size=0.8).check()
report.print_summary()
print("ok:", report.is_ok, "grid:", report.resolution, "trustworthy:", report.resolution_ok)
for region in report.regions[:3]:
    print(region.kind, region.n_voxels, "cells, about", round(region.approx_size, 2), "mm")
report.to_csv("thin_features.csv")
```

### Always check `resolution_ok`

A grid that is too coarse does not flag thin features; it misses them. In a test of the scene above with `resolution=64` forced, the 0.4 mm fin was not reported at all. The only sign was `resolution_ok == False` and a `recommended_resolution` of 124. Leave `resolution` at `None` unless you have a reason, and treat a report with `resolution_ok == False` as no result.

If the part is large and the minimum feature small, the automatic resolution reaches `max_resolution` and `resolution_ok` is `False`. Raise `max_resolution` (memory and time grow with its cube), or check the part in sections.

### Viewport overlay

```text
scene.check_min_feature(min_feature_size, resolution=None, **kwargs)
```

Runs the check on printed objects only, returns the report and turns on an overlay in the viewer: thin walls in magenta, narrow gaps in cyan. Extra keywords go to `FeatureSizeChecker`.

| Scene member | Meaning |
|---|---|
| `scene.set_feature_report(report)` | Show an existing report. Pass `None` to clear the overlay. |
| `scene.show_feature_overlay` | Overlay on or off. |
| `scene.feature_overlay_alpha` | Strength of the overlay. Default `0.85`. |

```python
from fluidform import Scene, BuildVolume, Camera, Box

block = Box(center=(0.0, 10.0, 0.0), bounds=(3.0, 10.0, 3.0))
fin = Box(center=(-8.0, 10.0, 0.0), bounds=(0.2, 10.0, 3.0))

scene = Scene(
    name="Thin fin",
    build_volume=BuildVolume(center=[0.0, 10.0, 0.0], size=[30.0, 20.0, 12.0]),
    camera=Camera(pos=(-20.0, 25.0, 35.0), target=(-3.0, 10.0, 0.0)),
    objects=[block, fin],
)
report = scene.check_min_feature(0.8)
print("thin wall cells:", report.n_thin_solid_voxels)
scene.start()
```

## See also

- `Examples/Features/example_printability.py`
- [Mesh Import and Export](Mesh-Import-and-Export.md)
