# Writing your own shape: `direct_sdf` classes and the IR

FluidForm describes every library shape as a tree of IR nodes (see
[SDF_IR.md](SDF_IR.md)), and the IR runs on Taichi, WGSL and Slang. A class you
write yourself, with its own `@ti.func SDF(self, p)`, is the one thing the IR
cannot see inside: it becomes a single opaque `Native` node. This guide says
what that costs, how to avoid it, and what to do when you can't.

Every snippet below is run by `Tests/test_direct_sdf_guide.py`.

## What you get with a `Native` object

```python
tree = my_object.to_ir()          # type(tree).__name__ == "Native"
```

- Its formula runs on **Taichi only**. `wgsl_run.WgslScene([tree])`,
  `slang_run.SlangScene([tree])` and `wgsl_run.compile(tree)` raise
  `NotImplementedError: ... Native part: no WGSL form`.
- The Scene's window and `Scene.render_image` draw it anyway, from a grid:
  `ir.bake.wgsl_tree(obj)` samples the Native part once with Taichi over its box
  (the bounds below) and swaps it for a `GridSDF`. That is accurate to about a
  cell (8M samples per part by default, about 200 per side), so fine detail on a
  large part softens; without a box it can't be baked and the scene opens the
  Taichi window instead.
- A `get_material(p)` override (a colour that varies over the part) is baked the
  same way: `ir.bake.paint(obj)` samples it with Taichi at about 64 points per
  side over the part's box, and the WGSL renderer interpolates between them. It
  is re-sampled when the box or the base `material` changes; other attributes
  it reads are read when it is sampled, as Taichi reads them when it traces.
- IR operators still work on top of it (`apply_twist`, `union`, `tile`, ...), but
  the analyses know nothing about your formula: no Lipschitz constant (the step
  guard treats it as 1, correcting only the stretch the IR's own operators add)
  and no bounds unless you provide them (below).
- It is evaluated from the closure, so its values are read when the kernel is
  traced, not from the scene's live parameter buffer.

Everything below is about getting out of that, in order of preference.

## 1. Compose library objects (best: nothing to maintain)

If your shape is a combination of things the library has, build it from them.
Primitives, `union` / `subtraction` / `intersection` (with a smoothing `k`),
`apply_twist` / `apply_bend` / `apply_shear`, `as_surface` / `thicken`, `tile`,
the pattern operators, `surface_roughen` and the lattices are all IR nodes, so
the result runs everywhere and gets certified bounds for free.

A washer as a direct SDF:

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
    c = ti.Vector(center)
    return Cylinder(outer, height, center=c).subtraction(Cylinder(inner, 2 * height, center=c), k=0)
```

`washer(...)` is a `Subtract` of two `Cylinder` nodes (hard edge with `k=0`), has
the same field as the class (the test compares them to 1e-6) and, unlike the
class, evaluates on WGSL and Slang and has bounds. A factory function like this
is also how to hand a composed shape around: it returns an ordinary library
object, so everything that takes one (scenes, voxelisation, export) takes it.

## 2. Subclass, but don't override `SDF`

The IR recognises a class by its SDF function (`cls.SDF is Box.SDF`), never by
its name.

```python
class MyBox(Box): ...            # to_ir() -> a Transform over a Box node
class OddBox(Box):
    @ti.func
    def SDF(self, p): ...        # to_ir() -> Native
```

So a subclass that only adds defaults, methods or metadata stays fully IR, and
one that replaces the formula is `Native`: it is never given a formula that is
not its own. The same holds if you override `to_local`, `rotate_vector` or
`quat_inv` (a changed transform means the IR cannot assume the stock one).

## 3. Keep it `Native`, and make it behave

When the formula really is new Taichi code (loops over baked station data, a
custom field), keep the class and tell the renderer what it needs.

- **`direct_sdf = True`** on the class, and a class-level `@ti.func SDF`. This
  routes the object through the scene's `type_id` 33 dispatch (the one the
  library's own grid-backed classes use). Do not boolean-compose a
  `direct_sdf` object on the GPU: a single CSG op against it applies the blend
  twice (the renderer's docstring in `_is_grid_backed` has the reason).
- **Bounds**, so rays and tiles can skip it. Either of:
  - `aabb_hint()` returning the local-frame box `((x0, y0, z0), (x1, y1, z1))`,
    **and** a `center` attribute (the IR places the box with `center` and
    `orientation`; without `center` it gives up and the object is unbounded);
  - `set_sdf_bounds(lo, hi)` for a world-space box you certify yourself. It must
    contain the whole non-positive region, including any blend growth, and it is
    dropped if the SDF or placement changes afterwards. It is also the box the
    WGSL window bakes the part over when the class has no `grid_min` / `grid_max`
    (those win if both are set).

  A box that is too small makes the tracer step through your solid; there is no
  default because a wrong one is worse than none.
- **A field that is a lower bound on the distance.** Sphere tracing steps by
  your value. If the formula overestimates (a `max` of distances, a stretched
  space, a clamped field), scale it down, or rays will tunnel. The library's own
  fix for warped fields is the step guard in `Docs/SDF_IR.md`; for your own
  field, check it with a brute-force march before trusting it.
- `grid_min` / `grid_max` (or `bounds_min` / `bounds_max`) for objects without
  `center`, as in the washer above.

## 3b. Write it as a `CustomSDF` (exact, no Taichi, no IR plumbing)

When composing isn't enough, give the shape twice: once as WGSL for the renderer and
once as NumPy for everything else. No file in the package changes.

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

    def __init__(self, outer, inner, height, **kw):
        super().__init__(**kw)
        self.outer, self.inner, self.height = outer, inner, height

    def sdf_params(self):                 # live: change an attribute, nothing recompiles
        return (self.outer, self.inner, self.height)

    def sdf_numpy(self, p, k):            # p is (N, 3) float64 in the local frame
        ...                               # return N distances

    def sdf_bounds(self):                 # the solid's local box
        return (-self.outer, -self.height / 2, -self.outer), (self.outer, self.height / 2, self.outer)
```

`p` is already in the object's local frame (`center` and `orientation` are applied for you).
`PFX_` in `WGSL` and `HELPERS` becomes a prefix unique to the object, so two shapes' helpers
never clash. Set `EXACT = True` only when the field is the true distance outside the solid:
then a smooth union or offset still gets a bounding box. Keep `LIPSCHITZ` honest or leave it
`None`. A `CustomSDF` has no Taichi or Slang form: in a scene with an unported `Native`
object the Taichi-only paths fail, so port a scene's classes together.

A formula that needs another shape's distance (a skin inside an imported mesh, a lattice
graded by depth below a surface) lists that shape in `sdf_inputs()`: a tuple of
GeometryObjects or IR nodes, in this object's frame. In WGSL, `PFX_in0(q)` is input 0's
distance at `q` (`PFX_in1` the next, and so on; helpers can call them too), and
`sdf_numpy(p, k, in0, ...)` gets one function per input that maps (M, 3) points to M
distances. Sample the input wherever you like (a gradient by differences, say). The
inputs' parameters stay live like the object's own. `sdf_bounds` and `LIPSCHITZ` are
still the formula's: the analyses don't look through to the inputs.

## 4. Write the IR node (when you want it everywhere)

The IR has no plugin registry yet: a node lives in the package, with one rule
per backend. This is the checklist (each step is a few lines for a closed-form
shape; `Slab` and `Torus` are good ones to copy):

1. **`ir/nodes.py`**: a frozen dataclass. Fields are `PARAMS` (numbers that live
   in the parameter buffer, so changing them never recompiles), `STATIC`
   (structure: counts, flags, identity-hashed data holders) or `CHILDREN`. Put a
   value in `PARAMS` if a user will animate it.
2. **`ir/numpy_eval.py`**: `_EVAL[n.MyNode] = lambda node, p: ...` in float64.
   This is the oracle every other backend is tested against; write it first.
3. **`ir/taichi_lower.py`**: `_RULES[n.MyNode] = rule`, where
   `rule(node, P, o)` returns `(f, o + n_params)` and `f(p, b)` is a `@ti.func`
   reading its parameters from `P[b + o + i]`.
4. **`ir/wgsl_emit.py`**: a branch in `_emit` that appends the node's
   `fn name(p: vec3<f32>, b: u32) -> f32` text, reading parameters with
   `_p(o + i)`, and returns `(name, o + n_params)`. The Slang backend is a
   translation of this text, so it needs nothing of its own; if the WGSL uses
   something new, add the rewrite to `slang_emit.translate` and run
   `Tests/test_sdf_ir_slang_targets.py`.
5. **`ir/analysis.py`**: `bounds` (a box containing `{d <= level}`, or `None`)
   and `lipschitz` (an upper bound on the gradient, or the `native` value when
   unproven). An unproven rule is allowed; a wrong one is not. Say in a comment
   why each holds.
6. **`ir/from_objects.py`**: route your class to the node
   (`if cls.SDF is MyClass.SDF: return placed(n.MyNode(...))`).
7. **Tests**: copy `Tests/test_sdf_ir_nodes.py`'s pattern (the node against the
   class SDF on NumPy, Taichi and WGSL; sampled sublevel sets inside `bounds`;
   sampled gradients under `lipschitz`), and `Tests/test_sdf_ir_slang.py` for
   Slang.

Data that changes (points, particles, a baked grid) goes in an identity-hashed
holder like `grids.Cloud` or `grids.Particles` listed under `STATIC`, packed after
the parameters by `wgsl_emit.pack_grids`, so an edit is a `refresh()` and not a
recompile. See the point-cloud and fluid sections of `Docs/SDF_IR.md`.

## Checking what you got

```python
tree = obj.to_ir()
print(type(tree).__name__)                       # Native, or the node(s) you wanted
print(wgsl_emit.supported(tree))                 # False if any part is Native
print(analysis.bounds(tree))                     # None = unbounded
print(analysis.lipschitz(tree, analysis.bounds(tree), native=1.0))
```

`supported` is the test for "will this run on WGSL and Slang". If it is `False`,
`[n for n in ir.walk(tree) if isinstance(n, ir.Native)]` lists the opaque parts.
