# Writing your own shape: from `direct_sdf` classes to the IR

FluidForm describes every library shape as a tree of IR nodes (see
[SDF_IR.md](SDF_IR.md)), which runs on NumPy, WGSL and Slang. Before 0.4 you
could write a class with its own Taichi `SDF(self, p)` method (a `direct_sdf`
class), or set an `.SDF` function on an object. FluidForm no longer uses Taichi,
so such a shape has no form it can evaluate. It raises
`fluidform.ir.from_objects.DirectSDFError` (a `TypeError`) that points here when
it enters a `Scene` (`Scene(objects=...)`, `replace_objects`), when it is a CSG
operand, or when anything calls its `to_ir()`:

```python
my_object.to_ir()   # DirectSDFError: Washer defines its own Taichi SDF. ... CustomSDF ...
```

This guide gives the ways to write the shape instead, in order of preference.

Every snippet below is run by `Tests/test_direct_sdf_guide.py`.

## 1. Compose library objects (best: nothing to maintain)

If your shape is a combination of things the library has, build it from them.
Primitives, `union` / `subtraction` / `intersection` (with a smoothing `k`),
`apply_twist` / `apply_bend` / `apply_shear`, `as_surface` / `thicken`, `tile`,
the pattern operators, `surface_roughen` and the lattices are all IR nodes, so
the result runs everywhere and gets certified bounds for free.

A washer as a pre-0.4 `direct_sdf` class (shown for recognition; it raises now,
and needs Taichi to even define):

```python
@ti.data_oriented
class Washer(GeometryObject):
    direct_sdf = True

    def __init__(self, outer, inner, height, center=ti.Vector([0.0, 0.0, 0.0])):
        super().__init__()
        self.outer, self.inner, self.height, self.center = outer, inner, height, center
        self.grid_min = (-outer, -height / 2, -outer)
        self.grid_max = (outer, height / 2, outer)

    @ti.func
    def _cyl(self, q, r, hh):
        d = ti.abs(ti.Vector([ti.Vector([q.x, q.z]).norm(), q.y])) - ti.Vector([r, hh])
        return ti.min(ti.max(d.x, d.y), 0.0) + ti.Vector([ti.max(d.x, 0.0), ti.max(d.y, 0.0)]).norm()

    @ti.func
    def SDF(self, p):
        q = p - self.center
        return ti.max(self._cyl(q, self.outer, self.height * 0.5),
                      -self._cyl(q, self.inner, self.height))
```

and the same shape composed:

```python
def washer(outer, inner, height, center=(0.0, 0.0, 0.0)):
    return Cylinder(outer, height, center=center).subtraction(Cylinder(inner, 2 * height, center=center), k=0)
```

`washer(...)` is a `Subtract` of two `Cylinder` nodes (hard edge with `k=0`) with
the same field as the class had (the test compares it with the `CustomSDF` washer
below to 1e-6); it evaluates on NumPy, WGSL and Slang and has bounds. A factory function like this
is also how to hand a composed shape around: it returns an ordinary library
object, so everything that takes one (scenes, voxelisation, export) takes it.

## 2. Subclass, but don't override `SDF`

The IR finds a class's form by its nearest library class in the MRO, never by
its name.

```python
class MyBox(Box): ...            # to_ir() -> a Transform over a Box node
class OddBox(Box):
    def SDF(self, p): ...        # to_ir() raises DirectSDFError
```

So a subclass that only adds defaults, methods or metadata stays fully IR, and
one that replaces the formula raises: it is never given a formula that is not
its own. A subclass of `GeometryObject`, `Primitives` or `Lattice` that adds no
formula raises too. For a per-point material, override `get_material(p)` instead:
it is NumPy ((N, 3) points in, a `Material` with per-point fields out) and the
renderer bakes it to a grid.

## 3. Write it as a `CustomSDF` (exact, no IR plumbing)

When composing isn't enough, give the shape's formula. No file in the package changes.

The short way is one Python function, written with the functions of
`fluidform.formula`. It runs on NumPy for the CPU and is traced into the WGSL
the renderer runs:

```python
from fluidform import CustomSDF
from fluidform.formula import length, max, min, vec2

def cyl(p, r, hh):                        # an ordinary Python helper
    d = abs(vec2(length(p.xz), p.y)) - vec2(r, hh)
    return min(max(d.x, d.y), 0.0) + length(max(d, 0.0))

class Washer(CustomSDF):
    LIPSCHITZ, EXACT = 1.0, True

    def __init__(self, outer, inner, height, **kw):
        super().__init__(**kw)
        self.outer, self.inner, self.height = outer, inner, height

    def sdf_params(self):                 # live: change an attribute, nothing recompiles
        return (self.outer, self.inner, self.height)

    def sdf_formula(self, p, k):          # p is the point in the local frame, k the params
        return max(cyl(p, k[0], k[2] * 0.5), -cyl(p, k[1], k[2]))

    def sdf_bounds(self):                 # the solid's local box
        return (-self.outer, -self.height / 2, -self.outer), (self.outer, self.height / 2, self.outer)
```

A choice on the point or a parameter is `select(if_false, if_true, condition)`;
a Python `if` there raises a `TraceError`. Values that are neither (an
attribute, a loop count) are baked into the WGSL.

The long way gives the shape twice, as WGSL for the renderer and as NumPy for
everything else. It is for what one expression can't say (a loop whose count
depends on the point, your own WGSL helpers):

```python
import numpy as np
from fluidform import CustomSDF

class Washer(CustomSDF):
    HELPERS = """
fn PFX_cyl(q: vec3<f32>, r: f32, hh: f32) -> f32 {
    let d = abs(vec2<f32>(length(q.xz), q.y)) - vec2<f32>(r, hh);
    return min(max(d.x, d.y), 0.0) + length(max(d, vec2<f32>(0.0)));
}"""
    WGSL = "return max(PFX_cyl(p, k[0], k[2] * 0.5), -PFX_cyl(p, k[1], k[2]));"
    LIPSCHITZ, EXACT = 1.0, True

    # __init__, sdf_params and sdf_bounds as above

    def sdf_numpy(self, p, k):            # p is (N, 3) float64 in the local frame
        ...                               # return N distances
```

`p` is already in the object's local frame (`center` and `orientation` are applied for you).
`PFX_` in `WGSL` and `HELPERS` becomes a prefix unique to the object, so two shapes' helpers
never clash. Set `EXACT = True` only when the field is the true distance outside the solid:
then a smooth union or offset still gets a bounding box. Keep `LIPSCHITZ` honest or leave it
`None`. A `CustomSDF` has no Slang form yet (WGSL and NumPy only).

Two things the renderer relies on, as for any shape:

- **A field that is a lower bound on the distance.** Sphere tracing steps by
  your value. If the formula overestimates (a `max` of distances, a stretched
  space, a clamped field), scale it down or set `LIPSCHITZ`, or rays will
  tunnel. Check it with a brute-force march before trusting it.
- **Bounds**, so the scene box and the renderer's tiles can skip it:
  `sdf_bounds()` above, or `set_sdf_bounds(lo, hi)` for a world box you certify
  yourself. A box that is too small makes the tracer step through your solid.

A formula that needs another shape's distance (a skin inside an imported mesh, a lattice
graded by depth below a surface) lists that shape in `sdf_inputs()`: a tuple of
GeometryObjects or IR nodes, in this object's frame. In WGSL, `PFX_in0(q)` is input 0's
distance at `q` (`PFX_in1` the next, and so on; helpers can call them too), and
`sdf_numpy(p, k, in0, ...)` gets one function per input that maps (M, 3) points to M
distances. `sdf_formula(self, p, k, in0, ...)` gets the same: `in0(q)` is input 0's
distance at the point `q`. Sample the input wherever you like (a gradient by differences, say). The
inputs' parameters stay live like the object's own. `sdf_bounds` and `LIPSCHITZ` are
still the formula's: the analyses don't look through to the inputs.

Large CPU evaluations (grid bakes and meshing without a GPU, `evaluate` on many points) run
the library's shapes in 256k-point chunks on up to four threads (`fluidform.cpu_parallel`),
with the same result bit for bit. `sdf_numpy` is your code and may keep state between calls
(a cache, a counter, a table built on first use), so a scene holding a `CustomSDF` is
evaluated on one thread unless the class sets `THREAD_SAFE = True`. Set it when `sdf_numpy`
only reads its arguments and attributes, as plain NumPy on `p` and `k` does; the evaluation
then gets the same 1.5-1.8x.

## 4. Write the IR node (when you want it everywhere)

The IR has no plugin registry yet: a node lives in the package, with one
formula that every backend uses. This is the checklist (each step is a few
lines for a closed-form shape; `Slab` and `Torus` are good ones to copy):

1. **`ir/nodes.py`**: a frozen dataclass. Fields are `PARAMS` (numbers that live
   in the parameter buffer, so changing them never recompiles), `STATIC`
   (structure: counts, flags, identity-hashed data holders) or `CHILDREN`. Put a
   value in `PARAMS` if a user will animate it.
2. **`ir/formulas.py`**: the formula, written once with the vocabulary of
   `ir/formula.py`. Pick the kind by what the node does: `@leaf(n.MyNode,
   "ir_sd_my_node")` for a primitive (`fn(p, *params) -> distance`),
   `@point_map` for a domain operator (`-> the point its child is evaluated
   at`), `@map_scale` when it also rescales the child's distance, `@unary` for
   a function of the child's distance, `@blend` for a boolean. The arguments
   are the node's `PARAMS` in order, then its `STATIC` fields by name. A
   `STATIC` field is a plain Python value, so a Python `if` or loop on one is
   fine; a branch on the point or a parameter is `select(f, t, cond)`. On
   NumPy arrays the function is the float64 oracle; traced, it is the WGSL
   the GPU runs. Add the node to `CASES` in `Tests/test_formula.py`, which
   compares the two.
3. **`ir/numpy_eval.py` and `ir/wgsl_emit.py`**, only for a node a formula
   can't express: one that reads a buffer (a grid, a point list, a height
   map) or loops a number of times set by a parameter. Then
   `_EVAL[n.MyNode] = lambda node, p: ...` and a branch in `_emit` that
   appends the node's `fn name(p: vec3<f32>, b: u32) -> f32` text, reading
   parameters with `_p(o + i)`, and returns `(name, o + n_params)`. Shared
   arithmetic can still be a `@helper` formula called from both. The Slang
   backend is a translation of the WGSL text, so it needs nothing of its own;
   if the WGSL uses something new, add the rewrite to `slang_emit.translate`
   and run `Tests/test_sdf_ir_slang_targets.py`.
4. **`ir/analysis.py`**: `bounds` (a box containing `{d <= level}`, or `None`)
   and `lipschitz` (an upper bound on the gradient, or the `native` value when
   unproven). An unproven rule is allowed; a wrong one is not. Say in a comment
   why each holds.
5. **`ir/from_objects.py`**: route your class to the node (an entry in the
   class tables `_known` reads, keyed by the class).
6. **Tests**: copy `Tests/test_sdf_ir_nodes.py`'s pattern (the node against the
   reference formula on NumPy and WGSL; sampled sublevel sets inside `bounds`;
   sampled gradients under `lipschitz`), and `Tests/test_sdf_ir_slang.py` for
   Slang.

Data that changes (points, particles, a baked grid) goes in an identity-hashed
holder like `grids.Cloud` or `grids.Particles` listed under `STATIC`, packed after
the parameters by `wgsl_emit.pack_grids`, so an edit is a `refresh()` and not a
recompile. See the point-cloud and fluid sections of `Docs/SDF_IR.md`.

## Checking what you got

```python
tree = obj.to_ir()                               # raises DirectSDFError for a Taichi SDF
print(type(tree).__name__)                       # the node(s) you wanted
print(analysis.bounds(tree))                     # None = unbounded
print(analysis.lipschitz(tree, analysis.bounds(tree)))
```
