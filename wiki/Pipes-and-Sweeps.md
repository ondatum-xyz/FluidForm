# Pipes and Sweeps

This page covers geometry that follows a path or carries a channel:

| Class | What it makes |
|---|---|
| `Pipe` | A straight hollow tube. |
| `Spline` | A round tube along a smooth curve through points. |
| `Sweep` | Any primitive's cross-section swept along a curve. |
| `LineSegments` | Thin round tubes along a list of straight segments. |
| `PipeNetworkBuilder` | Straight pipes and joints from a node and edge graph. |
| `FractalManifold` | A branching tree of channels that splits one inlet into `2**levels` tubes. |
| `EvolvingSection` and its section generators | A solid whose cross-section changes along its axis. |

Everything here is exported at the top level.

## Pipe

```text
Pipe(height, radius, thickness, center=(0, 0, 0), orientation=(0, 0, 0, 1), **kwargs)
```

A hollow tube along the local Y axis with open ends.

| Parameter | Meaning |
|---|---|
| `height` | Length along the axis. |
| `radius` | Radius of the middle of the wall, not of the bore. |
| `thickness` | Full wall thickness. The bore radius is `radius - thickness / 2` and the outer radius is `radius + thickness / 2`. |

## Spline

```text
Spline(points, radius=0.1, radii=None, closed=None, subdivisions=40, grid_res=64,
       adaptive=False, tolerance=0.01, **kwargs)
```

A round tube along a Catmull-Rom curve that passes through every point.

| Parameter | Meaning |
|---|---|
| `points` | Control points, in world coordinates. The curve passes through each. |
| `radius` | Tube radius. |
| `radii` | Optional radius per control point; the tube tapers between them. |
| `closed` | `True` joins the last point back to the first. `None` closes the curve automatically when the first and last points coincide. |
| `subdivisions` | Straight pieces the curve is divided into between control points. |
| `grid_res` | Cells per axis of the distance grid the tube is baked into. |
| `adaptive`, `tolerance` | `adaptive=True` subdivides by curvature until the pieces are within `tolerance` of the curve. |

The ends of an open spline are rounded. The tube is baked once, at construction, into a `grid_res`³ distance grid that covers the curve; detail finer than a grid cell is lost. A spline has no `center`: it lies where its points are.

## Sweep

```text
Sweep(path_points, primitive, radii=None, closed=None, subdivisions=40, grid_res=64,
      adaptive=True, tolerance=0.05, **kwargs)
```

Sweeps a cross-section along the same kind of curve as `Spline`. The cross-section is the slice of `primitive` through its local XY plane at `z = 0`, so build the primitive at the origin. `radii` scales the section at each control point. The ends are flat.

## LineSegments

```text
LineSegments(vertices, indices, thickness=0.02, grid_res=128, **kwargs)
```

Round tubes of radius `thickness` from `vertices[i]` to `vertices[j]` for each `(i, j)` in `indices`. The default material is unlit and flat-shaded, which suits guide lines and wireframes. Pass material keywords to make it a lit solid.

## Example: four path primitives

```python
from fluidform import Scene, BuildVolume, Camera, Box, Pipe, Spline, Sweep, LineSegments

pipe = Pipe(height=12.0, radius=3.0, thickness=1.0, center=(-12.0, 6.0, 0.0),
            color=(0.8, 0.5, 0.2))

spline = Spline(points=[(-6.0, 2.0, 0.0), (-3.0, 9.0, 3.0), (1.0, 4.0, -3.0), (4.0, 10.0, 0.0)],
                radii=[1.0, 1.4, 1.0, 0.5], grid_res=48, color=(0.2, 0.6, 0.9))

# A 3 x 1 mm rectangle swept along an arch.
section = Box(center=(0.0, 0.0, 0.0), bounds=(1.5, 0.5, 0.5))
sweep = Sweep([(7.0, 1.0, 0.0), (11.0, 9.0, 0.0), (15.0, 1.0, 0.0)], section,
              grid_res=48, color=(0.7, 0.7, 0.75))

frame = LineSegments(vertices=[(-16.0, 0.2, -6.0), (17.0, 0.2, -6.0), (17.0, 0.2, 6.0), (-16.0, 0.2, 6.0)],
                     indices=[(0, 1), (1, 2), (2, 3), (3, 0)], thickness=0.15, grid_res=64)

scene = Scene(
    name="Path primitives",
    build_volume=BuildVolume(center=[0.0, 7.0, 0.0], size=[40.0, 14.0, 20.0]),
    camera=Camera(pos=(10.0, 25.0, 40.0), target=(0.0, 6.0, 0.0)),
    objects=[pipe, spline, sweep, frame],
)
scene.start()
```

## PipeNetworkBuilder

Builds a set of straight pipes from a graph: nodes are points, edges are pipes between them.

```text
PipeNetworkBuilder(outer_radius=0.05, wall_thickness=0.01, **material_kwargs)
```

| Method or property | Meaning |
|---|---|
| `add_node(position)` | Add a node. Returns its index. |
| `add_edge(a, b)` | Join two nodes by index. |
| `build()` | Returns `(segments, joints)`: a list of `Pipe` objects, one per edge, and a list of `Sphere` objects, one at every node that has two or more edges. |
| `node_count`, `edge_count` | Sizes of the graph. |
| `clear()` | Empty the builder. |

`wall_thickness` must be less than `outer_radius`. `add_edge` raises `ValueError` for a self-loop or two nodes at the same position, and `IndexError` for an unknown node.

```python
from fluidform import Scene, BuildVolume, Camera, PipeNetworkBuilder

builder = PipeNetworkBuilder(outer_radius=1.0, wall_thickness=0.2, color=(0.8, 0.5, 0.2))
a = builder.add_node((-8.0, 2.0, 0.0))
b = builder.add_node((0.0, 2.0, 0.0))
c = builder.add_node((0.0, 10.0, 0.0))
d = builder.add_node((8.0, 2.0, 4.0))
builder.add_edge(a, b)
builder.add_edge(b, c)
builder.add_edge(b, d)

segments, joints = builder.build()
print(len(segments), "pipes,", len(joints), "joint")

scene = Scene(
    name="Pipe network",
    build_volume=BuildVolume(center=[0.0, 6.0, 0.0], size=[24.0, 12.0, 16.0]),
    camera=Camera(pos=(10.0, 18.0, 28.0), target=(0.0, 5.0, 0.0)),
    objects=[*segments, *joints],
)
scene.start()
```

The joints are solid spheres of the outer radius. They cover the gap between pipe ends at a bend, but they also fill the bore there, so the result is a visual model of a pipe run, not a connected flow path. For a connected channel, model the bore as its own solid (for example a `Spline`, or pipes and spheres at the bore radius) and subtract it from the outer shape.

## FractalManifold

A channel tree that splits one inlet into `2**levels` parallel tubes by repeated two-way branching. Each generation is narrower than the last by Murray's law, and every path from the inlet to a tube has the same length. The object is the channel volume itself, so subtract it from a block to get a manifold body.

The dimensions live in a `FractalTreeSpec`:

```text
FractalTreeSpec(levels=6, inlet_diameter=12.0, width=64.0, branch_angle_deg=45.0,
                tube_length=40.0, inlet_length=20.0, murray_exponent=3.0, blend=0.6, mirror=True)
```

| Parameter | Meaning |
|---|---|
| `levels` | Number of two-way splits. The tree ends in `2**levels` tubes. |
| `inlet_diameter` | Diameter of the inlet stem. |
| `width` | Centre-to-centre span of the tube grid along local X. The span along Z follows from the tree and is about `width / sqrt(2)`. |
| `branch_angle_deg` | Descent of every branch from horizontal, in degrees. |
| `tube_length` | Length of the straight tube bank between the two trees. With `mirror=False` only the upper half is built, so the tubes are `tube_length / 2` long. |
| `inlet_length` | Length of the inlet stem above the first split, and of the outlet stem when mirrored. |
| `murray_exponent` | Exponent `n` in Murray's law, `r_parent**n = sum(r_child**n)`. |
| `blend` | Rounding at the junctions, as a fraction of the local channel radius. `0` gives sharp junctions. |
| `mirror` | `True` adds a mirror-image collector tree below local `y = 0`, ending in one outlet. `False` leaves the tubes ending flat at `y = 0`. |

Useful members of the spec: `tube_count`, `stem_radius`, `tube_radius`, `bounds()`, `tube_positions()`, `min_clearance()`, `channel_length()`, `channel_area()`, `channel_volume()` and `summary()`, which returns a dimension table as text.

```text
FractalManifold(center=None, orientation=None, spec=None, **kwargs)
```

Pass either a prepared `spec`, or the spec's parameters as keywords, not both. Other keywords are material keywords. The local origin is the middle of the tube bank and the inlet points up local +Y.

```python
from fluidform import Scene, BuildVolume, Camera, Box, FractalManifold, FractalTreeSpec

spec = FractalTreeSpec(levels=3, inlet_diameter=6.0, width=24.0, tube_length=10.0,
                       inlet_length=5.0, mirror=False)
print(spec.summary())
lo, hi = spec.bounds()
print("channel bounds:", lo, hi)

channels = FractalManifold(center=(0.0, 0.0, 0.0), spec=spec)

# A block with the channel tree cut out of it.
body = Box(center=(0.0, 14.0, 0.0), bounds=(18.0, 14.0, 10.0), color=(0.7, 0.7, 0.75))
body.subtraction(channels, k=0.0)

scene = Scene(
    name="Fractal manifold",
    build_volume=BuildVolume(center=[0.0, 15.0, 0.0], size=[40.0, 36.0, 24.0]),
    camera=Camera(pos=(25.0, 40.0, 55.0), target=(0.0, 14.0, 0.0)),
    objects=[body],
)
# Cut the block in half to see the channels: keep z <= 0.
scene.slices[0].data = (0.0, 0.0, 1.0, 0.0)
scene.slices[0].state = 1
scene.start()
```

`PlanarFractal` is the flat version of the same idea: a tree that forks in one plane into `2**levels` parallel channels. It is a helper that other parts are built from, not a `GeometryObject`, and is not covered here.

## Evolving sections

An `EvolvingSection` is a solid defined by a 2D cross-section that changes along its length. A *section generator* supplies the cross-section as a function `F(x, z; s)`, where `s` runs from 0 at the start of the part to 1 at the end, and `F` is negative inside the channels. The `EvolvingSection` then keeps one band of `F`.

```text
EvolvingSection(section, length, band=(None, 0.0), envelope=True, skin=0.0, twist=0.0,
                center=None, orientation=None, **kwargs)
```

| Parameter | Meaning |
|---|---|
| `section` | A section generator from the table below. |
| `length` | Length of the part along local +Y, from `y = 0` to `y = length`. |
| `band` | `(lo, hi)`: the solid is where `lo <= F <= hi`. `None` means unbounded on that side. `(None, 0.0)` is the channels. `(0.0, t)` is a wall of thickness `t` round them. `(t, None)` is everything outside the wall. |
| `envelope` | `True` clips the result to the generator's outer boundary. A number clips to a plain cylinder of that radius. `False` does not clip. |
| `skin` | Adds a shell this thick just outside the envelope: the housing wall. |
| `twist` | Rotates the section by this many radians over the length. |

Build the wall and the channels as two objects from the same generator. Set `printed = False` on the channel object if it only shows where the fluid goes.

### Section generators

| Generator | What the cross-section does along the part |
|---|---|
| `SplittingSection` | One channel buds into `arity**levels` channels arranged on a rectangular grid of width `width`. |
| `DiscSplittingSection` | One channel buds into `2**levels` channels that fill a disc of radius `radius`. |
| `TransitionSection(disc, target)` | Takes a `DiscSplittingSection` and a `SplittingSection`: the channels bud in the round layout, then glide to the rectangular one while the outline morphs from a circle to a rounded rectangle. Needs SciPy. |
| `MazeSection` | A central hub grows, tip first, into a random maze of corridors with no loops. `seed` picks the maze. With `symmetric=True` (the default) it retracts again so both ends are the hub. |
| `ChainSection(split)` | Takes a `SplittingSection`: the channel buds as usual, then every bud grows its own maze in its own cell. The `SplittingSection` must use round channels and `symmetric=False`. |
| `FingeringSection` | Two fluids separated by an interface that is twisted into nested spirals, as in a mixer. Only the band faces listed in `bake_levels` are available, and it bakes a lookup table at construction. Needs SciPy. |

`SectionStrip(section, count=6, s_first=0.0, s_last=1.0, ...)` is a companion object for inspection: it lays `count` thin slices of a section side by side along X, like a filmstrip, so you can see how the section changes.

Only the generators above are supported. For a cross-section of your own, write the whole solid as a [Custom SDF](Custom-SDFs.md).

### Example

One 6 mm channel splits into four over 30 mm. Copper is the wall, blue the channels.

```python
from fluidform import Scene, BuildVolume, Camera, EvolvingSection, SplittingSection

section = SplittingSection(levels=2, start_diameter=6.0, width=14.0)

wall = EvolvingSection(section, 30.0, band=(0.0, 0.8), skin=1.0,
                       color=(0.85, 0.5, 0.25), metallic=1.0, roughness=0.3, name="Wall")
channels = EvolvingSection(section, 30.0, band=(None, 0.0),
                           color=(0.25, 0.5, 0.9), name="Channels")
channels.printed = False   # the fluid, not part of the print

scene = Scene(
    name="Evolving section",
    build_volume=BuildVolume(center=[0.0, 15.0, 0.0], size=[30.0, 34.0, 30.0]),
    camera=Camera(pos=(40.0, 45.0, 50.0), target=(0.0, 15.0, 0.0)),
    objects=[wall, channels],
)
# Cut lengthwise to see inside: keep z <= 0.
scene.slices[0].data = (0.0, 0.0, 1.0, 0.0)
scene.slices[0].state = 1
scene.start()
```

## See also

- `Examples/Basic/example_pipes.py`
- `Examples/Basic/example_fractal_manifold.py`
- `Examples/Basic/example_evolving_section.py`
- [Primitives](Primitives.md) for the other solid shapes.
- [Printability](Printability.md) for checking wall thickness and overhangs of channel parts.
