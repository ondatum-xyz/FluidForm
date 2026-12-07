# Surface Textures

`displace()` textures a part's surface with a height map: grips, knurls, tiles, embossed or engraved lettering, a logo. The surface moves along its normal by `depth` times the map's height at each point. The texture is part of the shape, not shading. It casts shadows, combines with CSG, and exports to STL like the rest of the part.

![A knurled knob, a block of hexagonal tiles, raised lettering and a ball with engraved cells](https://raw.githubusercontent.com/ondatum-xyz/FluidForm/main/Renders/surface_textures.jpg)

```python
from fluidform import Cylinder, RoundedBox
from fluidform.textures import knurl, text

knob = Cylinder(center=(0, 0, 0), radius=9, height=16)
knob.displace(knurl(), depth=0.7, size=3.0, mapping="cylindrical", axis="y")

lid = RoundedBox(center=(0, 0, 30), bounds=(20, 2, 8), radius=1)
lid.displace(text("FluidForm"), depth=1.0, size=34.0, mapping="planar", axis="y")
```

## Height maps

`fluidform.textures` makes `HeightMap`s, grey images with values from 0 to 1. The patterns tile without seams. Text and pictures are placed once and are zero outside.

| Function | Height map |
|---|---|
| `knurl()` | A diamond knurl: square pyramids between two crossing sets of V grooves. |
| `ribs(profile="triangle")` | Parallel ridges: `"triangle"` (a straight knurl), `"round"` or `"square"` (`duty` sets its width). |
| `hexagons(gap=0.12)` | Raised hexagonal tiles with grooves `gap` of the tile wide. The tile is √3 times as tall as it is wide. |
| `dimples(radius=0.4)` | A round bump in each tile. A negative depth makes them dimples. |
| `voronoi(cells=12, gap=0.06, seed=0)` | Raised irregular cells with grooves between them. |
| `text("ABC")` | A line of text in IBM Plex Sans SemiBold (or `font=` a TrueType file). |
| `image(path)` | A picture: a file, a PIL image or an array. Light is high; `invert=True` makes dark high. |
| `HeightMap(array, repeat=True)` | Your own heights, indexed `[u, v]`. |

`map.blurred(texels)` softens a map and `map.inverted()` swaps high and low; they chain, and the map records each step in order. Every function takes `invert=` and `blur=` as well.

## displace()

`obj.displace(pattern, depth=0.4, size=4.0, mapping="triplanar", axis="z", angle=0.0, offset=(0, 0), radius=None, sharpness=4.0)`

| Argument | Meaning |
|---|---|
| `pattern` | A `HeightMap`, or a pattern's name such as `"knurl"`. |
| `depth` | mm at height 1. Positive raises the pattern; negative engraves it. |
| `size` | A tile's width in mm, or `(width, height)`. A number keeps the map's aspect. For text and pictures, their width. |
| `mapping` | How the map wraps onto the part (below). |
| `axis` | `"x"`, `"y"`, `"z"`, `"-z"` and so on, or a vector, in the object's own frame. The pattern turns and moves with the object. |
| `angle` | Degrees the pattern turns about `axis`. |
| `offset` | `(u, v)` mm the pattern moves across the face, or along the axis for `"cylindrical"`. |
| `radius` | The cylinder's radius for `"cylindrical"`. By default it is read from the object's box. |
| `sharpness` | How quickly `"triplanar"` hands over from one face to the next. |

Each call adds one texture, so a part can carry several. For example, a knurl round its side and lettering on its top.

### Mappings

| Mapping | Use |
|---|---|
| `"triplanar"` | Every face. Each of the three axis projections is weighted by how squarely the surface faces it, so the pattern blends round edges. Best for repeating patterns on blocks and organic shapes. |
| `"planar"` | Only faces turned toward `axis`, fading as they turn away: a label on a lid, a logo on a face. For text facing `+y`, the text reads along `+x`. |
| `"cylindrical"` | Wrapped round `axis`. For a repeating pattern the tile width is adjusted so a whole number of tiles fits round the circumference, so the pattern closes up without a seam. Text and pictures keep the width `size` gives them, centred where the pattern's u axis points out (+x for `axis="y"`); one wider than the circumference is cut off at the seam behind, where it fades out over four times `depth`. The flat ends are left plain. |

!!! note "Edges"
    The surface normal that steers the texture is averaged over about four times `depth`. So within that distance of a sharp edge the texture blends round the edge rather than stopping at it, and a raised texture can lift an edge slightly.

## How it traces

A displaced surface can be much steeper than the part underneath. FluidForm keeps the field a true lower bound on the distance, so the renderer never steps through the texture:

- Within four times `depth` of the surface, the field is divided by a bound on its own slope. The bound counts the map's steepest step, its size, and how fast the mapping's weights turn.
- Farther out, the field is the part's own distance less `depth`.

The suite `Tests/test_displacement_maps.py` checks this against the true distance on four shapes.

A steep map, such as sharp text or a binary picture, makes the bound large, so rays near the surface take more steps. `blur=` (on by default for text and pictures) keeps that in check.

## Scene files

Patterns, text and image files are saved with the scene and rebuilt on load, with their `blurred()` and `inverted()` steps replayed in the order they were made, so a reloaded map is the same to the bit. Text in the default font saves no font path, so the scene loads on any machine; a font of your own (`font=`) and a picture are saved by their path. A `HeightMap` made from an array has nothing to rebuild from, so an object textured with one is skipped with a warning.

## Example

`Examples/Features/example_surface_textures.py` textures four parts. `--render out.png` saves a picture and `--stl knob.stl` exports the knurled knob.
