# Custom SDFs

When no combination of library shapes gives the geometry you need, write the distance function yourself by subclassing `CustomSDF`. The result is an ordinary `GeometryObject`: it goes into a scene, takes a material, and accepts every operator in [Boolean CSG and Transforms](Boolean-CSG-and-Transforms.md).

Try composition first. A shape built from library primitives and operators needs no formula, and its bounds are worked out for you. A washer, for example, is `Cylinder(...).subtraction(Cylinder(...))`. Write a `CustomSDF` when the shape has a formula of its own.

## Two places a formula runs

FluidForm evaluates geometry in two places (see [Core Concepts](Core-Concepts.md)):

| Where | Language | Used by |
|---|---|---|
| GPU | WGSL | The renderer, `Scene.ray_cast`, `evaluate(points, backend="wgsl")` |
| CPU | NumPy | `evaluate(points)`, `Scene.closest_point`, voxelisation, mesh export |

A `CustomSDF` needs its formula in both. There are two ways to give it:

- **Once, as a Python function** (`sdf_formula`). FluidForm runs the function on NumPy arrays for the CPU and turns the same function into WGSL for the GPU, so the two cannot disagree. Start here.
- **Twice, as a WGSL string and a NumPy method** (`WGSL` and `sdf_numpy`). You keep the two in step yourself. Use this for a formula the Python form can't express, such as a loop whose count depends on the point.

## The formula as one Python function

Define `sdf_formula(self, p, k)` and write it with the functions in `fluidform.formula`. This is the capped torus of the [complete example](#a-complete-example) below:

```python
import math

from fluidform import Camera, CustomSDF, Scene
from fluidform.formula import cos, dot, length, max, select, sin, sqrt, vec2, vec3


class CappedTorus(CustomSDF):
    """An arc of a torus in the local XY plane, symmetric about +Y."""

    LIPSCHITZ = 1.0      # this formula is a true distance
    EXACT = True

    def __init__(self, half_angle, ring_radius, tube_radius, **kwargs):
        super().__init__(**kwargs)
        self.half_angle = half_angle
        self.ring_radius = ring_radius
        self.tube_radius = tube_radius

    def sdf_params(self):
        return (self.half_angle, self.ring_radius, self.tube_radius)

    def sdf_formula(self, p, k):
        sc = vec2(sin(k[0]), cos(k[0]))
        q = vec3(abs(p.x), p.y, p.z)
        m = select(length(q.xy), dot(q.xy, sc), sc.y * q.x > sc.x * q.y)
        return sqrt(max(dot(q, q) + k[1] * k[1] - 2.0 * k[1] * m, 0.0)) - k[2]

    def sdf_bounds(self):
        r = self.ring_radius + self.tube_radius
        return (-r, -r, -self.tube_radius), (r, r, self.tube_radius)


clip = CappedTorus(half_angle=math.radians(130), ring_radius=5.0, tube_radius=1.0,
                   center=(0, 6, 0), color=(0.9, 0.5, 0.1), roughness=0.3)

scene = Scene(name="Capped torus", camera=Camera(pos=(0, 8, 22), target=(0, 6, 0)), objects=[clip])
scene.start()
```

How to write the function:

- **`p` is the point, a vector.** Its components are `p.x`, `p.y` and `p.z`. `p.xz` and `p.zyx` are vectors made from them. Build a vector with `vec2`, `vec3` or `vec4`. `+ - * /` and `abs()` work between vectors and numbers.
- **`k` is the tuple from `sdf_params()`.** Read `k[0]`, `k[1]`, ..., or unpack it: `outer, inner, height = k`.
- **Use the functions of `fluidform.formula`, not NumPy's or `math`'s.** They are named as in WGSL: `length`, `dot`, `cross`, `normalize`, `min`, `max`, `clamp`, `mix`, `step`, `smoothstep`, `sqrt`, `pow`, `exp`, `log`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `floor`, `fract`, `sign`. Each works on numbers and, component by component, on vectors.
- **A choice that depends on the point or on `k` is `select(if_false, if_true, condition)`.** Both sides are computed and the condition picks one per point. A Python `if` on such a value raises a `TraceError` that tells you to use `select`. Combine conditions with `&`, `|` and `~`.
- **Anything else is ordinary Python.** A value that comes from neither `p` nor `k`, such as `self.lobes` or a loop counter, is a plain number. A Python `if` on it is fine, and a `for` loop over it is unrolled. Helper functions are ordinary Python functions.

Values that are not parameters are written into the WGSL as constants. Changing one (`shape.lobes = 4`) therefore recompiles the shader, where changing a parameter does not (see [Parameters are live](#parameters-are-live)). Put a number in `sdf_params()` if you will animate it.

To read another shape's distance, return the shape from `sdf_inputs()`. It arrives as an extra argument, a function from a point to a distance:

```python
class Skinned(CustomSDF):
    def __init__(self, shape, skin, **kwargs):
        super().__init__(**kwargs)
        self.shape, self.skin = shape, skin

    def sdf_inputs(self):
        return (self.shape,)

    def sdf_params(self):
        return (self.skin,)

    def sdf_formula(self, p, k, shape):
        d = shape(p)
        return max(d, -(d + k[0]))       # a shell of thickness k[0] inside the shape
```

The Python form can't express a loop that stops early or runs a number of times that depends on the point, and it can't read your own data buffers. For those, write the WGSL and NumPy forms.

## The formula as WGSL and NumPy

Here you supply the formula twice: as a string of WGSL and as a NumPy method. The two must compute the same function. FluidForm does not check this for you; the section [Checking your shape](#checking-your-shape) shows how to check it yourself.

## What a subclass provides

| Member | Required | Purpose |
|---|---|---|
| `sdf_formula(self, p, k)` | this, or the next two | The formula as one Python function. See [The formula as one Python function](#the-formula-as-one-python-function). |
| `WGSL` | with `sdf_numpy`, in place of `sdf_formula` | A string: the body of a WGSL function `fn(p: vec3<f32>) -> f32`. It must `return` the signed distance at `p`. |
| `sdf_numpy(self, p, k)` | with `WGSL` | The same formula in NumPy. `p` is an `(N, 3)` `float64` array. Return an `(N,)` array of distances. |
| `sdf_params(self)` | if the formula has parameters | A tuple of numbers. They are available as `k` in both the WGSL and `sdf_numpy`. Default: `()`. |
| `sdf_bounds(self)` | for any finite shape | `((min_x, min_y, min_z), (max_x, max_y, max_z))`, a box that contains the solid, in the object's own frame. Default: `None`, meaning unbounded. |
| `HELPERS` | no | A string of WGSL declared before the body: helper functions and constants. Default: `""`. |
| `LIPSCHITZ` | no | An upper bound on the gradient magnitude of your field, or `None` if unknown. A true distance has `1.0`. Default: `None`. |
| `EXACT` | no | `True` if the field is the true distance to the solid everywhere outside it. Default: `False`. |
| `sdf_inputs(self)` | no | Other shapes whose distances the formula reads. See [Reading another shape's distance](#reading-another-shapes-distance). Default: `()`. |

The constructor is `CustomSDF(center=(0, 0, 0), **kwargs)`. The keyword arguments are the material and label arguments of every `GeometryObject` (`color`, `roughness`, `name` and so on). Call `super().__init__(**kwargs)` from your own `__init__`.

Rules for the formula, in either form:

- **`p` is in the object's own frame.** `center` and `orientation` are applied before your formula runs. Write the shape centred on the origin and unrotated.
- **`k` holds the parameters.** In WGSL, read them as `k[0]`, `k[1]`, ... In Python, `k` is a tuple in the same order.
- **Negative inside, positive outside, zero on the surface.**

And for the WGSL form:

- **Do not use `k` as a name for anything else** in the WGSL body.
- **Prefix helper names with `PFX_`.** In `WGSL` and `HELPERS`, the text `PFX_` is replaced by a prefix unique to the object, so the helpers of two shapes never clash.

## A complete example

The same capped torus in the WGSL and NumPy form: an arc of a torus, like a C-clip. It lies in the local XY plane, centred on the +Y direction. Its parameters are the half-angle of the arc, the ring radius and the tube radius.

```python
import math

import numpy as np

from fluidform import Camera, CustomSDF, Scene


class CappedTorus(CustomSDF):
    """An arc of a torus in the local XY plane, symmetric about +Y."""

    WGSL = """
    let sc = vec2<f32>(sin(k[0]), cos(k[0]));
    let q = vec3<f32>(abs(p.x), p.y, p.z);
    var m = length(q.xy);
    if (sc.y * q.x > sc.x * q.y) { m = dot(q.xy, sc); }
    return sqrt(max(dot(q, q) + k[1] * k[1] - 2.0 * k[1] * m, 0.0)) - k[2];
    """
    LIPSCHITZ = 1.0      # this formula is a true distance
    EXACT = True

    def __init__(self, half_angle, ring_radius, tube_radius, **kwargs):
        super().__init__(**kwargs)
        self.half_angle = half_angle
        self.ring_radius = ring_radius
        self.tube_radius = tube_radius

    def sdf_params(self):
        return (self.half_angle, self.ring_radius, self.tube_radius)

    def sdf_numpy(self, p, k):
        half_angle, ra, rb = k
        s, c = math.sin(half_angle), math.cos(half_angle)
        x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
        m = np.where(c * x > s * y, x * s + y * c, np.hypot(x, y))
        return np.sqrt(np.maximum(x * x + y * y + z * z + ra * ra - 2.0 * ra * m, 0.0)) - rb

    def sdf_bounds(self):
        r = self.ring_radius + self.tube_radius
        return (-r, -r, -self.tube_radius), (r, r, self.tube_radius)


clip = CappedTorus(half_angle=math.radians(130), ring_radius=5.0, tube_radius=1.0,
                   center=(0, 6, 0), color=(0.9, 0.5, 0.1), roughness=0.3)

scene = Scene(name="Capped torus", camera=Camera(pos=(0, 8, 22), target=(0, 6, 0)), objects=[clip])
scene.start()
```

## Checking your shape

Run both forms of the formula on the same points and compare them. Do this before putting the shape in a scene. A shape written with `sdf_formula` has one form, so check 1 below can only fail by float32 rounding; checks 2 and 3 still apply.

```python
import math

import numpy as np

from fluidform import CustomSDF


class CappedTorus(CustomSDF):
    WGSL = """
    let sc = vec2<f32>(sin(k[0]), cos(k[0]));
    let q = vec3<f32>(abs(p.x), p.y, p.z);
    var m = length(q.xy);
    if (sc.y * q.x > sc.x * q.y) { m = dot(q.xy, sc); }
    return sqrt(max(dot(q, q) + k[1] * k[1] - 2.0 * k[1] * m, 0.0)) - k[2];
    """
    LIPSCHITZ = 1.0
    EXACT = True

    def __init__(self, half_angle, ring_radius, tube_radius, **kwargs):
        super().__init__(**kwargs)
        self.half_angle, self.ring_radius, self.tube_radius = half_angle, ring_radius, tube_radius

    def sdf_params(self):
        return (self.half_angle, self.ring_radius, self.tube_radius)

    def sdf_numpy(self, p, k):
        half_angle, ra, rb = k
        s, c = math.sin(half_angle), math.cos(half_angle)
        x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
        m = np.where(c * x > s * y, x * s + y * c, np.hypot(x, y))
        return np.sqrt(np.maximum(x * x + y * y + z * z + ra * ra - 2.0 * ra * m, 0.0)) - rb

    def sdf_bounds(self):
        r = self.ring_radius + self.tube_radius
        return (-r, -r, -self.tube_radius), (r, r, self.tube_radius)


clip = CappedTorus(half_angle=math.radians(130), ring_radius=5.0, tube_radius=1.0, center=(0, 6, 0))

rng = np.random.default_rng(0)
points = rng.uniform(-10, 16, size=(20000, 3))

d_numpy = clip.evaluate(points)                      # sdf_numpy, on the CPU
d_wgsl = clip.evaluate(points, backend="wgsl")       # WGSL, on the GPU (single precision)
print("largest difference:", np.abs(d_numpy - d_wgsl).max())      # about 1e-5 or smaller

# 1. The two forms agree.
assert np.abs(d_numpy - d_wgsl).max() < 1e-3

# 2. The solid lies inside the declared bounds (here moved to the object's centre).
lo, hi = clip.sdf_bounds()
inside = points[d_numpy <= 0] - np.array([0, 6, 0])
assert (inside >= lo).all() and (inside <= hi).all()

# 3. The gradient is no steeper than LIPSCHITZ.
h = 1e-4
grad = np.stack([(clip.evaluate(points + h * e) - clip.evaluate(points - h * e)) / (2 * h)
                 for e in np.eye(3)], axis=1)
print("steepest gradient:", np.linalg.norm(grad, axis=1).max())   # about 1.0
```

`evaluate(points, backend="wgsl")` needs a GPU. The NumPy checks do not.

## What the renderer relies on

The renderer steps along each ray by the value your formula returns. Two properties keep that correct.

**The value must never be larger than the true distance to the surface.** If it is, a ray can step through a thin part of the solid and holes appear in the image. A true distance satisfies this. So does the `max` of true distances (an intersection or subtraction) and the `min` (a union). A formula that stretches space, or one built from a function that is not a distance (a lattice expression such as `sin(x) * cos(y) + ...`), usually does not. For those:

- divide the result by an upper bound on its gradient magnitude, so that the field you return is no steeper than 1, or
- set `LIPSCHITZ` to that upper bound.

Leave `LIPSCHITZ = None` if you do not know a bound. Never set a value smaller than the real one.

**The bounds must contain the whole solid.** `sdf_bounds()` lets the scene skip the object for rays that miss its box. A box that is too small makes the renderer miss parts of the shape. If the shape is infinite, return `None`. To make a part from an infinite shape, intersect it with a bounded one.

Set `EXACT = True` only when the field is the true distance everywhere outside the solid. With it, FluidForm can also work out bounds for results that grow the shape, such as a smooth union with another object. Without it, only the solid's own box is known.

## Parameters are live

The numbers returned by `sdf_params()` are read every time the scene is synchronised. Changing an attribute and calling `scene.sync_objects_to_gpu()` updates the picture without recompiling the shaders. The WGSL text is the structure of the shape: it is fixed when the scene is compiled.

Use parameters for anything you want to animate or tune. Constants that never change can be written into the WGSL text.

```python
import numpy as np

from fluidform import Camera, CustomSDF, Scene


class Lozenge(CustomSDF):
    """A sphere flattened along Y. Not an exact distance: the field is a lower bound."""

    WGSL = """
    let q = vec3<f32>(p.x, p.y / k[1], p.z);
    return (length(q) - k[0]) * min(k[1], 1.0);
    """
    LIPSCHITZ = 1.0

    def __init__(self, radius, squash, **kwargs):
        super().__init__(**kwargs)
        self.radius, self.squash = radius, squash

    def sdf_params(self):
        return (self.radius, self.squash)

    def sdf_numpy(self, p, k):
        radius, squash = k
        q = p * np.array([1.0, 1.0 / squash, 1.0])
        return (np.linalg.norm(q, axis=1) - radius) * min(squash, 1.0)

    def sdf_bounds(self):
        r, h = self.radius, self.radius * self.squash
        return (-r, -h, -r), (r, h, r)


pill = Lozenge(radius=4.0, squash=0.5, center=(0, 3, 0), color=(0.2, 0.6, 0.8))
scene = Scene(name="Live parameters", headless=True, res=(320, 180),
              camera=Camera(pos=(0, 6, 16), target=(0, 3, 0)), objects=[pill])

scene.render()
first = scene.frame_image()

pill.squash = 0.25                 # change a parameter ...
scene.sync_objects_to_gpu()        # ... and tell the scene
scene.render()
second = scene.frame_image()

print(np.abs(first - second).max() > 0.01)      # True: the picture changed
```

The `Lozenge` formula scales the Y axis, which stretches space. Multiplying by `min(squash, 1.0)` keeps the returned value below the true distance, as the previous section requires.

## Helper functions

Put WGSL functions and constants in `HELPERS`. Give each one a name starting with `PFX_`.

```python
import numpy as np

from fluidform import CustomSDF


class Washer(CustomSDF):
    """A flat ring: an outer cylinder with a bore through it, along Y."""

    HELPERS = """
    fn PFX_cyl(q: vec3<f32>, r: f32, hh: f32) -> f32 {
        let d = abs(vec2<f32>(length(q.xz), q.y)) - vec2<f32>(r, hh);
        return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
    }
    """
    WGSL = "return max(PFX_cyl(p, k[0], k[2] * 0.5), -PFX_cyl(p, k[1], k[2]));"
    LIPSCHITZ = 1.0

    def __init__(self, outer, inner, height, **kwargs):
        super().__init__(**kwargs)
        self.outer, self.inner, self.height = outer, inner, height

    def sdf_params(self):
        return (self.outer, self.inner, self.height)

    @staticmethod
    def _cyl(p, r, hh):
        dx = np.hypot(p[:, 0], p[:, 2]) - r
        dy = np.abs(p[:, 1]) - hh
        return np.minimum(np.maximum(dx, dy), 0.0) + np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))

    def sdf_numpy(self, p, k):
        outer, inner, height = k
        return np.maximum(self._cyl(p, outer, height * 0.5), -self._cyl(p, inner, height))

    def sdf_bounds(self):
        return (-self.outer, -self.height / 2, -self.outer), (self.outer, self.height / 2, self.outer)


washer = Washer(outer=6.0, inner=3.0, height=1.0, center=(0, 0.5, 0))
print(washer.evaluate(np.array([[4.5, 0.5, 0.0], [0.0, 0.5, 0.0]])))     # [-0.5  1. ]: inside the ring, outside it in the bore
```

## Reading another shape's distance

A formula can use the distance of another shape: a library object, an imported mesh or another `CustomSDF`. Return those shapes from `sdf_inputs()`.

- In WGSL, `PFX_in0(q)` is the distance of the first input at the point `q`, `PFX_in1(q)` the second, and so on. Helpers can call them too.
- `sdf_numpy` receives one extra argument per input: a function that maps an `(M, 3)` array of points to `M` distances.
- The inputs are read in this object's frame. Their own `center` and `orientation` still apply, so for a custom object at the origin with no rotation, the frame is the world's.
- `sdf_bounds()` and `LIPSCHITZ` describe your whole formula. FluidForm does not derive them from the inputs.

This example keeps a skin of constant depth just inside the surface of any shape and fills that skin with a gyroid pattern.

```python
import numpy as np

from fluidform import Camera, CustomSDF, Scene, Sphere


class GyroidSkin(CustomSDF):
    """A gyroid sheet, kept only within `depth` of the inside surface of `shape`."""

    HELPERS = """
    fn PFX_gyroid(q: vec3<f32>) -> f32 {
        return sin(q.x) * cos(q.y) + sin(q.y) * cos(q.z) + sin(q.z) * cos(q.x);
    }
    """
    # The gyroid expression is not a distance. Its gradient is at most 3 times the
    # frequency k[1], so dividing by that keeps the field no steeper than 1.
    WGSL = """
    let d = PFX_in0(p);
    let sheet = (abs(PFX_gyroid(p * k[1])) - 0.3) / (3.0 * k[1]);
    return max(max(d, -(d + k[0])), sheet);
    """
    LIPSCHITZ = 1.0

    def __init__(self, shape, depth, period, **kwargs):
        super().__init__(**kwargs)
        self.shape, self.depth, self.period = shape, depth, period

    def sdf_inputs(self):
        return (self.shape,)

    def sdf_params(self):
        return (self.depth, 2.0 * np.pi / self.period)

    def sdf_numpy(self, p, k, shape):
        depth, w = k
        d = shape(p)
        x, y, z = (p * w).T
        g = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
        sheet = (np.abs(g) - 0.3) / (3.0 * w)
        return np.maximum(np.maximum(d, -(d + depth)), sheet)

    def sdf_bounds(self):
        r = self.shape.radius                       # this example assumes a Sphere at the origin
        return (-r, -r, -r), (r, r, r)


ball = Sphere(center=(0, 0, 0), radius=10)
skin = GyroidSkin(ball, depth=3.0, period=6.0, color=(0.8, 0.5, 0.3), metallic=1.0, roughness=0.4)

points = np.random.default_rng(1).uniform(-12, 12, size=(5000, 3))
print(np.abs(skin.evaluate(points) - skin.evaluate(points, backend="wgsl")).max())    # small

scene = Scene(name="Gyroid skin", camera=Camera(pos=(0, 12, 30), target=(0, 0, 0)), objects=[skin])
scene.start()
```

Only `skin` is in the scene. The sphere is an input and is not drawn separately.

## Using a custom shape with operators

A `CustomSDF` behaves like any other object: it can be the receiver or the operand of a boolean, and it can be warped, shelled and patterned.

```python
import numpy as np

from fluidform import Box, CustomSDF


class Lozenge(CustomSDF):
    WGSL = """
    let q = vec3<f32>(p.x, p.y / k[1], p.z);
    return (length(q) - k[0]) * min(k[1], 1.0);
    """
    LIPSCHITZ = 1.0

    def __init__(self, radius, squash, **kwargs):
        super().__init__(**kwargs)
        self.radius, self.squash = radius, squash

    def sdf_params(self):
        return (self.radius, self.squash)

    def sdf_numpy(self, p, k):
        radius, squash = k
        q = p * np.array([1.0, 1.0 / squash, 1.0])
        return (np.linalg.norm(q, axis=1) - radius) * min(squash, 1.0)

    def sdf_bounds(self):
        r, h = self.radius, self.radius * self.squash
        return (-r, -h, -r), (r, h, r)


# As the receiver: a lozenge with a square hole, repeated three times along X
row = (Lozenge(radius=4.0, squash=0.5, center=(0, 2, 0))
       .subtraction(Box(center=(0, 2, 0), bounds=(1, 3, 1)), k=0)
       .apply_pattern_linear((1, 0, 0), spacing=10, count=3))

# As the operand: a block with a lozenge-shaped dimple in its top face
block = Box(center=(0, -3, 20), bounds=(6, 3, 6)).subtraction(Lozenge(radius=4.0, squash=0.5, center=(0, 0, 20)))

print(row.evaluate(np.array([[10.0, 2.0, 3.0], [10.0, 2.0, 0.0]])) <= 0)     # [ True False]
print(type(row.to_ir()).__name__, type(block.to_ir()).__name__)              # PatternLinear Subtract
```

## Limits

- A `CustomSDF` has WGSL and NumPy forms only. It has no form for the optional Slang backend.
- `sdf_formula` covers formulas that are one expression of the point, the parameters and the inputs. It has no loop with a count that depends on the point, no early exit and no access to your own data buffers; write those as WGSL and NumPy.
- Classes written for versions before 0.4 that define a Taichi `SDF(self, p)` method, or that set an `.SDF` function on an object, can no longer be evaluated. They raise `DirectSDFError` (a `TypeError`) when they enter a scene, when they are used as a boolean operand, or when `to_ir()` is called. Rewrite them as a `CustomSDF`.
- A subclass of a library shape that only adds methods or defaults (and does not replace the formula) needs none of this: it keeps the library shape's own formula.

## Where to look next

- `Examples/Basic/example_pipe_fittings.py` builds a set of flanges and fittings as `CustomSDF` classes that share WGSL helpers.
- `Examples/Advanced/example_conformal_cooling.py` is a full part built from custom SDFs.
- `Docs/DIRECT_SDF_TO_IR.md` in the repository covers migration from the old Taichi classes and how to add a node to the IR itself.
