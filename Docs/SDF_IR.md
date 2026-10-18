# SDF IR (prototype, phase 1)

`fluidform/ir/` describes a shape as a tree of immutable nodes instead of
a chain of traced `@ti.func` closures. Backends turn the same tree into
code; analyses read the tree directly. Nothing in the existing renderer uses
it yet: this phase only proves the representation against the code it would
replace.

## Why

Today a shape reaches the GPU two ways, and both are opaque to Python:

- analytic primitives as a `type_id` plus four packed floats, decoded by
  the 33-way switch in `evaluate_primitive` (modes ride in `params.z` as
  +10 / +20 / +100 offsets);
- everything else (`apply_twist`, `tile`, `direct_sdf`, ...) as closures
  that Taichi traces (`_is_grid_backed`).

Once wrapped, a shape exists only as Taichi code: Python can't compute
its bounds (`direct_sdf` objects set `grid_min` by hand), CSG on a closure
object double-applies, every value change re-traces and recompiles, and
porting off Taichi means rewriting all of it.

## The representation

```python
from fluidform import ir

part = (ir.Box((2.0, 3.0, 1.5)).at(C)
        .intersect(ir.Gyroid(1.7, 0.25).at(C), k=0.15)
        .twist(0.4, axis=1, pivot=C))
```

```
Twist(k, pivot; axis=Y)
└─ Intersect(k)
   ├─ Transform(center, quat) ─ Box(half)
   └─ Transform(center, quat) ─ Gyroid(period, thickness; sheet, invert)
```

Each node type declares three kinds of field (`fluidform/ir/nodes.py`):

| Kind | Example | Changing it |
|---|---|---|
| `CHILDREN` | `Intersect.a`, `.b` | new structure |
| `STATIC` | `Twist.axis`, `Gyroid.sheet` | new structure: different code |
| `PARAMS` | radius, `k`, transform | new values: same code |

`structural_key(tree)` hashes types and STATIC fields only; `param_values`
flattens PARAMS in pre-order, which is the slot layout every backend uses.

Nodes in this phase: `Sphere`, `Box`, `Gyroid` (Cartesian, skeletal/sheet,
invert), `Transform`, `Twist`, `Union`, `Subtract`, `Intersect` (hard for
`k <= 0`, polynomial smooth blend for `k > 0`).

## Backends and analyses

| Module | Does |
|---|---|
| `numpy_eval.py` | float64 reference evaluator, no Taichi. Formulas mirror the existing ones exactly, so it doubles as a spec. |
| `taichi_lower.py` | `compile(tree)` → a cached `Program` (a `@ti.func` + batch kernel). Values come from a parameter field; `specialize=True` bakes them in as constants instead. |
| `analysis.py` | `bounds(tree, level=0)`: a conservative AABB of `{SDF <= level}`, or `None` if unbounded. `lipschitz(tree)`: an upper bound on \|∇SDF\| within those bounds. |

Bounds work on sublevel sets so each rule follows from its operator alone,
e.g. a smooth union is at most k/4 below `min(d1, d2)`, so its solid lies
inside its children's `{d <= k/4}` boxes. A twist keeps the axis coordinate
and the distance from the axis, so it sweeps its child's box into a
cylinder. A twist's Lipschitz factor is the norm of its shear Jacobian,
`(a + sqrt(a² + 4)) / 2` with `a = |k| r`.

## Results

`Tests/test_sdf_ir.py` (suite `sdf_ir`, CPU, ~6 s), 61 checks:

- The existing `GeometryObject` SDFs, the NumPy reference and the IR's
  Taichi output agree to under 1e-6 on 20k random points per case: a
  sphere, a rotated box, skeletal and inverted-sheet gyroids, hard and smooth
  CSG, an X-axis twist and a twisted Box ∩ Gyroid.
- Changing radius, blend and twist values reuses one compiled kernel
  (`compile_count == 1`); a new axis is a new program.
- No sampled solid point falls outside `bounds()`, including
  coincident and flush smooth unions where the blend bulges past the hard
  union's box. Dropping the k/4 term makes those two checks fail, and
  dropping the twist's Lipschitz factor fails the gradient checks, so the
  tests catch the rules they guard.
- The finite-difference gradient never exceeds `lipschitz()`.

`Tests/bench_sdf_ir.py`, twisted Box ∩ Gyroid, 2M points, Taichi CPU
backend (4 cores), three runs each:

| | existing closures | IR | IR, `specialize=True` |
|---|---:|---:|---:|
| cold compile + eval | 190–210 ms | 240–255 ms | 140–165 ms |
| change twist rate + eval | 165–220 ms | 50–60 ms | 130–140 ms |
| warm eval | 32–38 ms | 41–48 ms | 32–36 ms |

Reading values from a field costs ~20% per evaluation; specializing
recovers it and compiles faster than the closure chain. So the IR covers
both modes: buffer-driven for editing (no recompile on a slider), specialized
for final renders. These are CPU numbers on a small shape; the GPU and
renderer-sized kernels are still to measure (`--arch gpu`).

## Finding: twists overestimate distance

A twist stretches space, so a twisted SDF's gradient exceeds 1: measured
1.11 for `Box(2, 0.4, 0.6)` twisted at 0.8 rad/unit and 1.28 for the
benchmark part (bounds 1.33 and 1.62). The renderer steps the full value for
closure objects, and auto-relaxed tracing multiplies it by up to 1.6, so
thin features of twisted parts can be stepped over. Not reproduced in a
render yet; dividing by `lipschitz()` per object is the fix the IR makes
available.

## Not yet covered

- The existing API doesn't build IR: `apply_twist`, `union`, ... still
  make closures. Phase 2 makes them record nodes (then CSG chains, whose
  `csg_other` keeps only the last operand, become exact too).
- Only 8 node types. The other primitives and lattices port mechanically;
  loop-heavy generators (`EvolvingSection`, `FractalManifold`, mazes) need
  loop/fold/table nodes or stay as native nodes with per-backend code.
- User `@ti.func` SDFs (13 example files) need a raw-Taichi node to keep
  working during migration.
- `compile()` shares one parameter field per structure, so two live shapes
  of the same structure must `set_params` before each evaluation. A
  renderer would give each object its own slot range in one buffer.

## Next phases

2. Make the existing API build IR, lower it through `taichi_lower`, and
   keep a raw-Taichi node for user code.
3. Use the metadata on Taichi: IR bounds into the BVH, Lipschitz-scaled
   steps, compile cache by structure.
4. Prototype a second backend (WGSL/Slang emitters for the same nodes),
   checked against `numpy_eval`.
