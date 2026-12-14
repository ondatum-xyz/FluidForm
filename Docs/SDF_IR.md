# SDF IR (prototype, phases 1–4)

> **Status (0.4.0).** The IR is now the only way FluidForm evaluates a shape:
> NumPy (`numpy_eval`) on the CPU and WGSL on the GPU, with Slang as an
> optional backend. Taichi, the `taichi_lower` backend and the `Native` node
> were removed in 0.4.0, and a user `direct_sdf` class raises `DirectSDFError`
> (write it as a `CustomSDF`). The phase sections below are the design record
> and keep their original measurements; where they compare against "Taichi" or
> "the Taichi renderer", that is the pre-0.4 renderer.

`fluidform/ir/` describes a shape as a tree of immutable nodes instead of
a chain of traced `@ti.func` closures. Backends turn the same tree into
code; analyses read the tree directly. Phase 1 proved the representation
against the code it would replace; phase 2 makes `GeometryObject`'s
operators build it (see [Phase 2](#phase-2-the-existing-api-builds-ir));
phase 3 makes the renderer use it (see
[Phase 3](#phase-3-the-renderer-uses-the-ir)); phase 4 emits WGSL and runs
it without Taichi (see [Phase 4](#phase-4-a-second-backend-wgsl)). The
sections after Phase 4 add nodes until every library operator and object has
one (a user `direct_sdf` class stays `Native`), and a Slang backend.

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

(These are the IR node builders in `fluidform.ir`. On a library object the
same operations are `GeometryObject.intersection(...)` and `.apply_twist(k, axis)`.)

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

Nodes:

- **Primitives** (local frame, centred on the origin; `.at(center, quat)`
  places them): `Sphere`, `Box`, `Torus`, `Cylinder`, `Pipe`, `RoundedBox`,
  `Ellipsoid`, `RoundedCylinder`, `Link`, `RoundCone` (a `Capsule` is one),
  `Cone`, `Pyramid`, `HexPrism`, `Octahedron`, `TriangularPrism`,
  `CutSphere`, `CutHollowSphere`, `SolidAngle`, `DeathStar`, `Vesica`, `Helix`,
  `Thread` (external or internal).
- **Lattices**: the level-set family `Gyroid`, `SchwarzP`, `SchwarzD`,
  `Lidinoid`, `Neovius`, `FischerKoch`, `SplitP` (skeletal or sheet, invert;
  each has the scale `NORM` and level-set gradient bound `GRAD` that
  `infills.py` uses), and `GridLattice` (orthogonal, diagonal or reinforced
  struts), each in Cartesian, cylindrical or polar coordinates (`coords`);
  `GyroidShell`; `CurvilinearGyroid` (the circular, spherical and blended
  gyroids); and `GridSDF`, a baked distance grid, for the grid-backed
  primitives `Polyhedron`, `Spline`, `Sweep`, `LineSegments`,
  `RevolutionSolid` and `MeshObject`.
- **Domain operations**: `Transform`, `Twist`, `Shear`, `Bend`, `Tile` and the
  three patterns (`PatternLinear`, `PatternGrid`, `PatternCircular`).
  **Distance operations**: `Shell` (`|d| - half`) and `Roughen` (fractal noise
  added to the distance). **Combiners**: `Union`, `Subtract`, `Intersect`
  (hard for `k <= 0`, polynomial smooth blend for `k > 0`). Every library
  operator on `GeometryObject` is one of these.
- **Generators and whole objects**: `SectionSolid` (the six `EvolvingSection`
  generators and `SectionStrip`), `FractalTree` (`FractalManifold`),
  `PointSet` (`PointCloud`, over a live buffer), `FluidSet` (`FluidSystem`, over its live particles), `Slab` and `GizmoAxes` (the
  reference objects; the rest of them are existing nodes under a
  `Transform`).
- `Custom(wgsl, fn, params, helpers, bounds, lipschitz, exact)`: a user shape as WGSL text plus a NumPy
  function, with live `params` (`k[i]` in the WGSL), written through `CustomSDF`
  (`Docs/DIRECT_SDF_TO_IR.md`). NumPy and WGSL only; the Slang backend refuses it.
- (Removed in 0.4.0: `Native`, an opaque Taichi function for a user
  `direct_sdf` class, which ran on the Taichi backend only.)

## Backends and analyses

| Module | Does |
|---|---|
| `formula.py`, `formulas.py` | The formulas, each written once in a WGSL-named vocabulary (`formula.py`): run on NumPy arrays it is the reference evaluator, traced it is the WGSL function. `formulas.py` holds the primitives, booleans, lattices and domain operators. |
| `numpy_eval.py` | float64 reference evaluator: `evaluate(tree, points)`. It calls the formulas, and holds the rules of the nodes that read buffers or loop at run time (`GridSDF`, `PointSet`, `FluidSet`, `Displace`, `SectionSolid`, the field nodes, `Finish`, `Roughen`, `Custom`). |
| `taichi_lower.py` | (Removed in 0.4.0.) Lowered a tree to a Taichi function and batch kernel. |
| `wgsl_emit.py` | `emit_sdf(tree)` → WGSL text, one slot layout shared with every backend; no wgpu import. A node with a formula gets a call of its generated function (or its own traced function, when it has `STATIC` fields); the buffer readers above have hand-written rules. |
| `sections.py`, `grids.py` | The data some nodes carry: a section generator's tables (`SectionSpec`), baked grids (`Grid`) and changing point lists (`Cloud`), each compared by identity and packed after the parameter slots. |
| `slang_emit.py`, `slang_run.py` | Slang from the WGSL text (one set of rules), a runner for single trees and `SlangScene`, the scene tracer on slangpy (Metal). See [A Slang backend](#a-slang-backend). |
| `wgsl_run.py` | Optional (`pip install fluidform[wgpu]`, or `pip install wgpu`): `WgslProgram.evaluate(points)` for one tree, and `WgslScene` (many trees: `evaluate`, `trace`, `render` with shadows and glass). |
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
thin features of twisted parts can be stepped over. Phase 3 reproduced
this in the visibility pass (17% of hits tunnelled on thin ribbons) and
fixed it; see below.

## Phase 2: the existing API builds IR

`union`, `subtraction`, `intersection`, `apply_twist`, `apply_shear`,
`as_surface` and `thicken` now record an IR op instead of wrapping
`self.SDF` in a closure, and `self.SDF` becomes a function lowered from
`obj.to_ir()` with `taichi_lower.lower_constant` (values baked in, as the
closures bake them). Nothing else changes: CSG still sets
`csg_type`/`csg_other`/`csg_k` and the sync hazard, and the SDF is still an
instance attribute, so the renderer dispatches every object exactly as
before.

```python
part = Box(...).intersection(Gyroid(...), k=0.15).apply_twist(0.4)
part.to_ir()   # Twist(Intersect(Transform(Box), Transform(Gyroid)))
```

- **Base shapes** (`ir/from_objects.py`): a class listed under *Nodes*
  above becomes its IR node, but only when its class's `SDF` *is* the
  stock one and so are the helpers it calls (`to_local`, `_level_set`,
  ...). Every other class (a user `direct_sdf` class) becomes `Native(cls.SDF bound to obj)`, with
  bounds from `aabb_hint` when it has one: the same function the closures
  called.
- **Closure operators** (every library operator is an IR node now; this is a
  user wrapping `obj.SDF` in their own `@ti.func`) are unchanged. When one wraps an IR-built SDF it
  captures the lowered function; when an IR operator follows one, the
  closure becomes a `Native` base. Mixed chains in either order work.
- **Semantics kept**: an operand is captured at composition time (twisting
  `b` after `a.union(b)` doesn't change `a`, as before), and attributes are
  read at trace time (moving a twisted box moves its pivot, as before).
- **User code** keeps working: user `@ti.func`s are `Native` nodes, and
  `ir.Native(my_func)` composes one into a tree directly.
- **Opt-out**: `FLUIDFORM_IR=0`, or `fluidform.ir.set_routing(False)`
  before composing, restores the closures.
  (Removed in plan step 5, 2026-11-22, with the `Native` node, the closures and
  the renderer's type-id dispatch: every operator records IR, and a user Taichi
  `SDF` raises a TypeError pointing to `CustomSDF`. See Docs/DIRECT_SDF_TO_IR.md.)

`Tests/test_sdf_ir_routing.py` (suite `sdf_ir_routing`, 54 checks; removed in step 5) built 20
compositions both ways, covering IR-only, Native bases and closure/IR mixes
in both orders, and requires the two `.SDF`s to agree on 8k points. They
agree **bit for bit** in every case. For the fully IR cases, NumPy evaluating
`to_ir()` agrees with the Taichi `.SDF` too. A first version dropped
the ops recorded after a closure operator (closure → IR op → IR op)
and the test caught it.

The CI-equivalent suite (`run_tests.py`, excluding `slow`, `needs_gpu`,
`macos`, `timing`) gives the same results on phase 2 as on phase 1:
every suite passes in both, plus the new one. Rendering, export,
printability and the examples' geometry suites all go through the routed
operators. The Metal-only goldens and timing suites weren't run here.

## Phase 3: the renderer uses the IR

*(Historical: the IR entries, `ir_params` and type_id 33 described here were removed in plan step 5.)*

Four changes, all limited to objects whose `.SDF` the IR built; with
`FLUIDFORM_IR=0` the renderer behaves exactly as before. `obj.SDF` itself
doesn't change: everything below happens in the scene's dispatch.

**1. Live IR entries.** Every IR-built grid object (type_id 33) is a scene
`_IREntry`. When its tree has no `Native` part, the scene evaluates the
tree's *structure* with its values read from one scene field,
`Scene.ir_params` (`taichi_lower.lower_into`). `sync_objects_to_gpu`
rewrites the values from `obj.to_ir()`. That fixes a pre-existing bug: a
moved, resized or rotated warped object kept rendering where it was, because
its closure had baked the values at the first trace. Edits now render after a
sync, with no recompile. A tree with a `Native` part keeps its baked `.SDF`,
as before. A structure change after collection (a new operator) logs a
warning and keeps the compiled structure.

**2. Certified bounds.** A live entry's BVH leaf gets the IR bounds of
exactly what was last uploaded, acting as a `set_sdf_bounds` certificate.
The leaf is bounded, so rays can be culled against it; before, every
closure-wrapped object was unbounded. Bounds from the live attributes alone
would be wrong whenever the kernel can't see an edit, so non-live entries
certify nothing. An explicit `set_sdf_bounds` still wins.

**3. Step guard.** Inside the solid's bounds grown by a margin (5% of the
diagonal), a twisted or sheared field is scaled by 1/L. L is the Lipschitz
bound over that region (`analysis.lipschitz(tree, region, native=1.0)`).
Outside the region the distance to the bounds is used: the solid is inside
them, so that distance is a lower bound. The guard's constants sit in the
entry's slots, so they follow edits too. When the root is a twist with no
warp below it, or a stack of twists (about any axes) over a child with no warp,
the guard is per point instead (see [Phase 3 on Metal](#phase-3-on-metal)).

The guard is for marching. It is a worst-case bound, so it also shrinks
the field near the surface, where a twisted field is already
close to a distance. Asking for an offset of 0.1 on twisted bars and
measuring the true distance of the resulting surface gives:

| twist k | unguarded field | guarded field |
|---|---:|---:|
| 0.4 | 0.99× | 1.28× |
| 0.8 | 0.98× | 1.60× |
| 1.2 | 0.97× | 1.95× |

So `bake_sdf_grid` traces its kernel unguarded: grid edits (`offset`,
`shell`, `smoothen`) read the grid as distances. Marching through the
cached grid is therefore unguarded for warped objects, as before phase 3.
Ambient occlusion and soft-shadow penumbrae read the guarded field and
come out somewhat darker on strongly warped parts.

| thin twisted ribbons, k = 1.2 (`Tests/test_sdf_ir_render.py` P3) | tunnelled | missed |
|---|---:|---:|
| before (routing off), of 1956 true hits at 80×50 | 335 | 195 |
| after | 1 | 0 |
| after, per-point guard (below) | 0 | 2 |

A brute-force NumPy march of `to_ir()` is the ground truth. With no twist
the same scene has 1 tunnelled and 5 missed hits in 4988, which is the
grazing-angle noise floor.

**4. Rerouting.** The obj_buffer CSG slot holds one base primitive, one
operand and one op, so CSG followed by a warp rendered without the warp.
Measured: a union-then-twist was off by 0.53 units from its `.SDF`.
Chained CSG and composed operands were rejected at sync. An IR-built object
the slot can't express (`GeometryObject._ir_renders_whole`) now renders its
whole `.SDF` through type_id 33. Its `csg_mode` is written as 10 + op, so
`_eval_obj_sdf` doesn't blend a second time, but relaxed tracing still
treats subtraction/intersection as risky. A single CSG op on a bare
operand keeps the slot. An object composed into that state after the scene
collected it keeps the old encoding, with a warning.

Visibility pass, 640×400, Taichi CPU, median of 7, closures vs IR:

| scene | closures | IR (phase 3) |
|---|---:|---:|
| 4 thin ribbons, twist k = 1.2 (L ≈ 3) | 146 ms | 219 ms |
| `example_transforms`-like: mild twist, shear, 2 plain parts | 108 ms | 106 ms |

Strong warps pay for their correction in steps; the closures' number is
what tunnelling through 17% of the hits cost. Mild warps among plain
parts cost nothing measurable, perhaps because ray culling against the new
bounds offsets the guard. On Metal, and with a per-point guard that
recovers a third of the ribbons' cost, see below.

The CI-equivalent suite (excluding `slow`, `needs_gpu`, `macos`, `timing`)
passes in full: 71 suites. The grid-edit, SDF-cache and export suites were
rerun after the unguarded-bake change. Golden images and timing suites
need the Metal runner and weren't run here.

Two existing tests changed. `test_csg_sync_hazard` expected chained CSG and
composed operands to raise at sync: they now render, and the raise is
still checked with routing off. `test_scene_undo` is unchanged; it
caught a crash in a first version of rerouting, an object composed after
the scene collected it, which is why such objects keep the old encoding. A
phase 2 bug surfaced too: undo resets with
`del obj.SDF` but left the recorded IR ops behind, so a re-applied CSG op
stacked onto them. A missing instance `SDF` now always means the bare class
SDF.

## Phase 3 on Metal

Run on the maintainer's Apple Silicon Mac (Taichi Metal), October 2026,
against `main` at cdeb905.

**Suites.** The `gpu`, `needs_gpu` and `timing` suites and all goldens pass
on main and on the branch. Timing suites on the branch are within 8% of
main (`shading_compile_perf` 30.0 → 31.5 s, each tree from an empty kernel
cache), as expected: the IR generates the same code.

**A shear bug, fixed.** `bounds()` mapped a shear's child box back through
S⁻¹ without subtracting the pivot. `apply_shear` pivots about the object's
centre, so every sheared object away from the origin got a box beside its
solid, and the guard and the BVH leaf trusted it: the block rendered as a
clipped fragment. The tests and benchmarks only sheared at the origin. Now
`test_sdf_ir` I5 covers an off-origin shear, and the `warp_twist_shear`
golden (thin twisted ribbons, a twisted column, an off-origin sheared
block) fails without the fix (MAE 0.020, tolerance 0.005) and without the
guard (MAE 0.013).

**Where the GPU cost goes.** Visibility pass, 640×400, median of 15 (ms),
mean of two runs, with the renderer's hooks switched per variant:

| variant | ribbons | transforms |
|---|---:|---:|
| closures | 5.7 | 4.7 |
| IR, values baked in, no guard | 5.5 | 5.2 |
| IR, parameter field, no guard | 5.9 | 5.2 |
| IR, values baked in, constant guard | 8.3 | 5.3 |
| IR as shipped (field + constant guard) | 8.4 | 5.4 |

Without the guard the IR's code costs nothing on the ribbons; on
transforms it measured +9% here but +2% (4.86 vs 4.97) in a later run, so
it is small and within this machine's noise. Removing the IR's BVH bounds
made no difference either way. Reading values from the parameter
field costs up to ~7%, so a specialised program for final renders isn't
worth building for speed. The ribbons' cost is all the guard.

**Per-point guard.** The constant L is the twist's stretch at the
largest radius of the padded bounds: 2.96 on the ribbons, whose own radius
never exceeds 1.2. A step of at most |d| from p stays within radius
r(p) + |d| of the axis, so when the root is a twist with no warp below it,
the guard divides by the stretch there, (a + √(a² + 4)) / 2 with
a = |k|(r + |d|), times the child's bound (a 9th guard slot, refreshed on
sync), capped at L. Other guarded objects keep the constant.

*Stacked twists.* Twists about one axis line compose into a single twist of
rate Σ kᵢ (signed): the axis coordinate and the radius are preserved, and
the pivots' offsets along the axis add only a constant rotation, an isometry.
So the same formula applies with |Σ kᵢ|, read from each twist's slot (4 per
twist), and opposing rates give a much shorter stretch than the constant
(median step 1.9× longer for rates 1.2 and 0.5, 11.8× for 1.2 and −1.1, in
`test_sdf_ir_render` P7b and `test_sdf_ir_wgsl_scene` M15). The pivots'
positions are values, so they can leave the axis line after a compile; the
child bound is then 1e30 and the cap falls back to the constant L.

*Twists about different axes* do not preserve each other's radius, so the
stack is walked: the point and the step's radius ρ (starting at |d|) go
through each twist, outermost first. A twist about q, with q at distance r
from its axis, stretches a ball of radius ρ by at most (a + √(a² + 4)) / 2,
a = |k|(r + ρ); the ball stays a ball about the twisted q with ρ scaled by
that factor, and the product of the factors times the child's bound (over the
region swept round each axis in turn, `analysis.warp_chain_child_lipschitz`)
is the local bound, capped at L. Near the surface it is far below the
constant: for a ribbon with a twist about x (k = 0.8) over one about y
(k = 0.5), L is 16.1 and the effective divisor is 2.0 to 3.1 within 0.5 of
the surface. On `Tests/bench_sdf_ir_guard.py`'s eight ribbons (the y twist
outermost, L = 10.7) the mean march steps fall from 123.4 (constant) to 53.1;
the unguarded floor, which tunnels, is 14.6. Where every point is
far from every axis (a ribbon long in the axis of the second twist, as in
`test_sdf_ir_render` P7c's other cases) it ties the constant: it is never
shorter, but gains nothing.
`test_sdf_ir_render` P7 checks that no sampled ball of the guarded radius
holds solid, before and after an edit. It catches a missing guard, but not
a dropped `+ |d|`: that term rests on the argument above.

| total march steps, 640×400 | closures | constant guard | per-point guard |
|---|---:|---:|---:|
| ribbons | 3.09 M | 4.87 M | 4.22 M |
| `warp_twist_shear` | 2.87 M | 3.55 M | 3.35 M |
| transforms | 3.13 M | 3.25 M | 3.26 M |

**Frame time on Metal.** `Tests/bench_sdf_ir_render.py --arch gpu`, five
alternating runs on an idle machine, median (range), ms:

| scene | closures | constant guard | per-point guard |
|---|---:|---:|---:|
| ribbons | 5.7 (5.6–6.1) | 8.4 (8.4–8.4) | 7.4 (7.3–7.4) |
| transforms | 5.05 (5.0–5.1) | 5.9 (5.4–6.2) | 5.4 (5.3–5.6) |

So strong twists cost +30% on Metal (from +47%); mild warps a few
percent. The transforms gap between the guards is partly noise: its
step counts don't change.

**CPU on the same Mac.** The ribbons cost +110% with the constant guard
(36.3 → 76.8 ms and 30.0 → 62.8 ms in two runs), not the +50% measured in
the cloud session above. Not investigated.

`Tests/bench_sdf_ir.py` (2M points, twisted Box ∩ Gyroid), Metal: changing
the twist rate and re-evaluating takes 4.6–4.9 ms with the IR against
41–50 ms for the closures, which recompile; warm evaluation is the same
(~4 ms).

**Shared dispatch.** The renderer unrolled one code block per grid object,
so each warped object added ~0.9 s of cold compile. Live IR entries with the
same structure, guard kind and twist kind now share one block
(`Scene._ir_groups`, keyed on `(structural key, guarded, twist_point)`): the
lowering rules read `P[base + o]` with `base` a run-time value, and a type-33
object's `obj_buffer` params are (grid index, slot base, group + 1, 0).
Non-live objects (a `Native` part) still compile per object.

Cold first frame (compile), 640×400 visibility pass, median of 3,
alternating trees, s:

| scene | main | before sharing | shared |
|---|---:|---:|---:|
| 1 ribbon | 3.32 | 3.74 | 3.81 |
| 4 identical ribbons | 4.51 | 6.24 | 3.57 |
| 8 identical ribbons | 6.65 | 9.93 | 3.77 |
| transforms (4 distinct structures) | 3.67 | 4.32 | 4.44 |

Warm frames, median (ms): 8 ribbons 10.4 main, 14.9 before, 13.1 shared;
transforms 6.54, 6.92, 6.41; the others are within noise. The machine was
not idle (another project's job held a core), so differences under ~10% are
noise. Hit counts are identical to the unshared branch. `test_sdf_ir_render`
P8 checks that same-structure objects share a group, keep their own
parameters, and that editing one changes only that one with no recompile.

**Goldens aren't byte-reproducible here.** Every full regen on this Mac
rewrote `capsule`, `cylinder`, `fluid_cube`, `mesh_bunny` and
`mod_surface_roughen`, yet the committed images still pass. Regenerating
everything rewrites them for no reason; keep only the images you meant to
change.

## Phase 4: a second backend (WGSL)

`fluidform/ir/wgsl_emit.py` turns a tree into WGSL: one function per node
in pre-order, each reading its PARAMs from a storage buffer `P[b + slot]`
(the `param_values` order every backend shares), so one structure is one
text whatever the values, as with `taichi_lower`. `Native` has no WGSL form
and raises. `fluidform/ir/wgsl_run.py` (needs `wgpu`; nothing else imports
it) wraps that in an eval kernel (`WgslProgram`); tracing is `WgslScene`,
with the Taichi renderer's step guard (`analysis.guard_values`, moved out of
`scene_renderer`, which now delegates). Programs are cached by structural
key: changing a value rewrites the parameter buffer only.

`Tests/test_sdf_ir_wgsl.py` (suite `sdf_ir_wgsl`, Metal through
wgpu-native, ~10 s), 32 checks:

- **Emitter:** identical text across values; different text for a different
  structure or STATIC field; `Native` rejected.
- **Against NumPy, 20 000 points per tree:** every node type, a twist about
  each axis, a rotated placement, a shear, a shell, hard and smooth
  union/subtract/intersect, and a twisted CSG tree all agree within float32
  rounding (max error 1.0e-6; the test allows 2e-4 + 2e-5·|d|).
- **Sharing:** a second tree of one structure reuses the pipelines.
- **Tracing, 80×50, thin twisted ribbons (k = 1.2, each twisted about its
  own centre, as `apply_twist` does), against the same brute-force march as
  `test_sdf_ir_render` P3:** 0 tunnelled and 0 missed of 1956 hits. The 17
  hits the exact field lacks all lie within `eps / inv_l` of the surface
  (the guard scales the field by 1/L, so the hit radius is eps·L, as in the
  Taichi renderer). Without the guard the same tracer tunnels 321 and misses
  179 (the Taichi renderer's figures in phase 3: 335 and 195), so the check
  has teeth.
- **Against the Taichi renderer itself:** its visibility pass and the WGSL
  tracer, same scene and camera, hit the same pixels to within 1%
  (1957 vs 1973 hits at 80×50 in the test). At 640×400 the hit counts are
  53.8 k vs 53.5 k for one ribbon and 129.2 k vs 128.6 k for eight. At
  320×200 with eight ribbons, 32 146 vs 32 304: 3 pixels are Taichi-only
  and 161 WGSL-only, of which 9 are real hits Taichi misses and the rest
  lie within eps·L of the surface (Taichi's hit radius is
  `min(last_d / 2, 1e-3)` on the guarded field).

Warm trace time at 640×400, with upload and readback: roughly 4–6 ms for
one ribbon and 9–12 ms for eight (as one union tree), measured with the
machine under load (load average ~13), so only the order is meaningful. It
is not comparable with the Taichi visibility pass above, which also does
BVH culling and relaxed tracing; the point is that it runs.

A note on method: an earlier version of this section compared the Taichi
bench against a hand-built tree whose twists pivoted about the origin
instead of each ribbon's centre, and reported a 16% hit-count gap. That was
a different scene, not a backend difference; `to_ir()` shows the pivot.
The test now checks the hand-built tree equals the objects' `to_ir()`.

### A multi-object scene

`fluidform/ir/wgsl_scene.py` lays out a list of trees the way `Scene` does
for IR-built objects, and `wgsl_run.WgslScene` runs it:

- **Share groups** keyed on `(structural key, guarded, twist_point)`: one set
  of WGSL functions per group, each object reading its own slot range
  `P[base ...]` (PARAMs, then 9 guard slots: the same layout as `Scene`).
  Eight ribbons and two ribbons emit the same shader text.
- **Guard.** The constant guard, and the per-point guard for a root twist
  or stack of twists (the stretch at each point's radius, capped at L), as in the Taichi
  scene. `analysis.guard_values` serves both backends.
- **BVH.** Median-split binary tree over the objects' IR bounds, traversed
  nearest-first with a 32-deep stack; objects with no finite bounds sit in a
  flat list that is always evaluated. A pruned object's guarded value can be
  below its box distance only inside its guard margin, so the BVH field is
  never below a linear scan's and equal to it outside those zones.
- **Ray-aware culling** (`ray_aware`, traces only): boxes the ray misses
  are dropped and boxes ahead bound the step by their entry distance (never
  a hit candidate), as in the Taichi renderer's ray-aware BVH. It hits the
  same pixels in fewer steps. Edits (`set_tree`) rewrite buffers and rebuild
  the BVH on the CPU; pipelines are reused.
- **Leaf lists** (`leaf_lists`, on by default for traces): a small kernel
  keeps, for each 8×8 screen tile, the BVH leaves whose boxes meet the
  tile's view frustum (the conservative p-vertex test of the Taichi
  `_build_tile_lists`, cap 64). A pixel's ray then slab-tests only those
  leaves once, keeps up to 16 with their entry and exit distances, and marches
  that short list: no BVH walk, no slab test per step. A tile over its cap, or
  a ray crossing more than 16 leaves, stores -1 and walks the BVH instead, so
  the result is the same either way. Lists are rebuilt for every trace, so a
  new camera or an edit needs nothing else.

`Tests/test_sdf_ir_wgsl_scene.py` (suite `sdf_ir_wgsl_scene`, ~95 s), 80
checks (shading, shadows and glass are under "Shading" below; leaf lists: the same hits, ids and
steps as the ray-aware walk for eight ribbons, a second camera and after an
edit, with both fall-backs shown to run and to agree with the walk, and a
scene holding an unbounded object): layout and BVH invariants; the BVH field against a linear scan and
the NumPy minimum (max error 1.2e-6, right object ids); eight ribbons
against the brute-force march in both modes (0 tunnelled, 0 missed of 2004;
ray-aware hits the same pixels, 2 differ, in 11.4 steps against 17.5); an
edit moves only its object and compiles nothing; and a mixed scene (a
twisted column, an off-origin shear, a sphere, a floor) against the
Taichi renderer's `render_visibility`: 4–7 of ~8000 hit pixels differ and
99.99% of shared hits name the same object.

`Tests/bench_sdf_ir_wgsl.py`, 640×400, Metal, interleaved runs, median ms,
**with the machine under load (load average ~11), so only the ratios carry**.
The WGSL rows time 20 dispatches in one submission and divide: one
`trace()` call carries 7–13 ms of buffer set-up and readback by itself.

| scene | Taichi `render_visibility` | WGSL, BVH | WGSL, ray-aware | WGSL, leaf lists |
|---|---:|---:|---:|---:|
| 8 twisted ribbons (1 group) | 16.6–25 (13–36 range) | 16.6–17.4 | 14.8–15.8 | 3.9–4.3 |
| 64 mixed objects (3 groups) | 79–84 | 12.5–12.8 | 4.9–5.2 | 1.0 |

The leaf-list column includes building the tile lists each frame.

Hit counts agree (103.0 k vs 102.8 k on the 64-object grid). The Taichi
figure is the point-query visibility pass (see "Shading" below for the
faster Taichi path), not its ray-aware motion/RT
kernels, and it also relaxes its steps; the WGSL tracer is simpler (fixed
eps, no relaxation, no shading), so this shows the IR scene runs
competitively on a second backend, not that the backends differ by that
factor. The ribbons number for Taichi swings with the load; on an idle
machine it measured 13 ms.

`trace()`'s default `t_max` of 16 clips a scene farther than that from
the camera. The first 64-object benchmark did exactly that and showed half
the hits, so the benchmark passes 64.

### Shading

`WgslScene.render(cam, target, materials, lights, env, res)` traces, then
shades the hit pixels in a second kernel, and returns a float image
(`wgsl_scene.Material`, `Light` and `Environment` carry what the Taichi
scene reads from its object buffer, light fields and uniforms). It mirrors
the opaque path of `render_raytrace_motion`, the preview tier: per-light
Lambert, or Cook-Torrance for `metallic > 0.5`, unshadowed; emission;
the skylight and horizon/zenith ambient (scaled by `Environment.light_env_scale`) at weight 0.15;
the background (backdrop and sun disk; the camera's view, no skylight); ACES of the radiance times
`Environment.exposure`, and gamma 2.2. The normal is a central
difference of the hit object's raw field (the step guard only rescales it,
and is irrelevant on the surface). The HDRI (`Environment.hdri`, see "The
HDRI" below) and the editor's cuts and overlays (see "The editor") are
mirrored; glass (`alpha < 1`) is shaded as opaque unless `glass=True` (see
"Glass").

`Tests/test_sdf_ir_wgsl_scene.py` M6 checks it without Taichi against the
formulas in NumPy (a diffuse sphere's centre pixel, the background,
emission, the inverse-square falloff of a point light, a metal differing from
a diffuse surface), and M7 against Taichi on the mixed scene with two
lights and a metal sphere: mean absolute error 1.1e-4, p99 2.4e-4, and 9 of
16 000 pixels differ by more than 0.02, all along silhouettes.

Shaded frame, 640×400, Metal, interleaved, median ms, machine under load
(~11) so only the ratios carry; the WGSL rows divide 20 frames per
submission:

| scene | Taichi `render_raytrace_motion` + tonemap | WGSL, ray-aware | WGSL, leaf lists |
|---|---:|---:|---:|
| 8 ribbons | 8.8–9.7 | 14.8–15.1 | 3.9–4.0 |
| 64 mixed objects | 2.4–4.3 | 4.8–5.1 | 1.1–1.2 |

Before the leaf lists Taichi's preview tier was ahead of the WGSL scene, 1.2
to 2 times, because it has per-tile and per-ray leaf lists. With them the WGSL
frame (trace, tile lists and shading) is about 2.3 times faster on the
ribbons and 3 times on the 64 objects. Read that with care: the machine was
under load; the WGSL tracer is the simpler of the two (fixed hit tolerance,
no relaxation, no secant refinement of the hit); and the Taichi preview
kernel also builds its own tile lists each frame and carries the full
`Scene`'s feature gates. What it does show is that the design that made the
Taichi renderer fast carries over, and that the shade pass is a small
fraction of the frame (about 0.1–0.2 ms on the 64 objects).

### Shadow rays

`render(..., shadows=True)` casts one hard shadow ray from each hit to each
light (the sun's ray runs to `t_max`, a point light's to the light). The ray
starts 0.01 along the normal and sphere-traces the guarded scene field for at
most `SHADOW_STEPS` = 48 steps with a 0.004 minimum step, binary like
`calc_hard_shadow_q0` (which takes 12 steps with a 0.05 minimum, so it can
step over thin occluders; this one keeps more steps instead). Per-ray leaf
lists carry over: the segment's BVH leaves are collected once (cap
`SHADOW_CAP` = 8, entry and exit distances) and marched without further BVH
walks; a ray crossing more leaves walks the BVH, as the primary rays do.
Metal allows 8 storage buffers per stage and the shadowing shade kernel also
needs the BVH, so the materials and the environment now share one buffer
(the environment rows start at `C[27]`).

Test M8: the floor shadow of a sphere, for a sun and for a point light,
against the analytic ray-sphere test (0 of ~9000 floor pixels differ); three
twisted ribbons over a floor against a brute-force march of the exact field
(0 of 1642 firm points differ); a ray crossing 12 leaves, past the cap (1
pixel differs, 8 in shadow); and pixels outside the shadow equal the
unshadowed render.

Cost, 640×400, interleaved, median ms, **machine busy (a browser tab at
100%+ CPU and load 4), so only the ratios carry**. WGSL rows divide 20 frames
per submission:

| scene | WGSL shaded | + shadows (2 lights) | ratio |
|---|---:|---:|---:|
| 8 ribbons | 24.1 | 41.2 | 1.7 |
| 64 mixed objects | 14.8 | 20.1 | 1.4 |

Without the leaf lists the first version of the shadow ray (a BVH walk at
every step) was 3.0 and 2.4 times the shaded frame.

### Glass

`render(..., glass=True, max_bounces=3)` follows rays through objects with
`Material.alpha < 0.99` (and `ior`, default 1.45) instead of shading them as
opaque. It mirrors the glass branch of `render_raytrace_sample`, the quality
tier, without its randomness: at a glass hit the Fresnel split is followed
both ways. The reflected ray goes on a small stack (`GLASS_STACK` = 8), the
refracted ray carries on, and each is weighted by the (Schlick) reflectance
instead of chosen by a coin, so the image is the expectation of the Taichi
estimator and needs one pass, not an accumulation. Total internal reflection
reflects with full weight; the tint (`color`) applies on exit only; a metallic
coat blends the reflectance towards `fresnel_schlick(cos, color)`; the origin
is pushed 0.005 off the interface; a ray that has used its `max_bounces`
interactions adds the background along its direction, and an escaped
secondary ray adds it only when the skylight is on (both as in Taichi). A ray that has reflected or
scattered reads `light_background` there (the backdrop's colours times `light_env_scale`, plus the skylight)
rather than the backdrop; one that has only refracted still sees the backdrop.
Secondary rays are traced by a 256-step march on `|d|`. Each ray first
collects the BVH leaves it crosses (one stack walk, entry and exit distances,
cap `GLASS_CAP` = 16, `glass_lists=True`) and marches only those, as the
shadow rays and the primary rays do; a ray crossing more leaves walks the BVH
at each step instead. An opaque hit is shaded by the same function as a primary
hit (shadowed with `shadows=True`) and ends the path.

What it does not do, and Taichi does: diffuse global illumination (an
opaque surface seen through glass gets its direct light and 0.15 ambient, but
none of the light a neighbour bounces onto it), mirror bounces off opaque
metals, pixel jitter (so the kernel's edges are aliased where Taichi's
average). A
ray inside glass steps by `|d|` of the scene's minimum, so a second object
inside a glass one can be overstepped, as in Taichi.

Test M9: the Fresnel series through a sphere's centre against a NumPy walk
(2, 3 and 5 bounces: identical to 4 digits); ior 1 with no tint is
invisible; a scene without glass renders the same image with `glass=True`;
lists and the BVH walk give the same image, with a column of 22 leaves along
the central ray past the cap, with and without shadows (max difference 0);
and a glass sphere over an emissive floor and wall (albedo 0, so Taichi has
no diffuse GI to differ by) against `render_raytrace_sample`, 192 samples,
away from edges: mean error 8.8e-4, max 0.022, whereas drawing the sphere
as opaque is off by more than 20 times as much. The 8.8e-4 does not shrink
with more Taichi samples (9.7e-4 at 192, 8.9e-4 at 1024), so it is not sampling
noise; I have not pinned down its cause (Taichi's jittered samples across the
steep Fresnel gradients near the rim are my guess, untested). The Taichi half
of the test runs on the CPU and takes about 40 s.

Cost, 640×400, median of 9, 20 frames per submission, load average ~2 (the
numbers repeated to 3 digits across two rounds), sun shadows off, so the two
columns differ only in how the glass rays find their leaves:

| scene | opaque | glass, BVH walk | glass, leaf lists |
|---|---:|---:|---:|
| floor, wall, 1 glass sphere (3 objects) | 0.85 | 4.29 | 1.75 (2.5×) |
| floor + 25 glass spheres | n/m | 23.95 | 3.72 (6.4×) |

(The opaque figure is from an earlier, busier run and is only indicative.)

### Path tracing

`WgslScene.path_trace(cam, target, materials, lights, env, res, samples, max_bounces)` is
`Scene.render_raytrace_sample` on the IR scene: one dispatch adds one jittered path per pixel
to an accumulation buffer (rgb sum and sample count; one buffer, `samples` dispatches, one
read-back), then the mean is ACES-mapped and gamma 2.2 encoded. Per path, as the Taichi kernel:
sub-pixel jitter; the `|d|` march that works inside glass; direct light at every opaque hit
(`shade_surface`: shadowed Lambert or Cook-Torrance per light, emission, the 0.15-weighted
skylight and horizon/zenith ambient); Russian roulette from the second bounce; cosine-weighted
diffuse scatter (this is the global illumination), metal scatter by linear roughness blended
with the mirror direction, and Fresnel-split glass chosen by a coin (tint on exit only, metal
coat blended in); a scattered ray that escapes adds the background only when the skylight is
on; a path out of bounces adds the background along its last ray. Each pixel has its own PCG
stream from `(pixel, sample index, seed)`, so a seed and a sample range fix the image. A
sample whose radiance is NaN is dropped.

Against the committed goldens (Taichi, 8 samples, 256x256) the WGSL image at 128 samples has
no bias (signed mean under 5e-4) on every plain-solid scene tried (sphere, box, cylinder, torus,
capsule, cone, CSG, tiling, the composite) and its error is the golden's own noise (MAE
0.001-0.005, tolerance 0.005). Against live Taichi at 64 samples on the composite and the hard
union the signed mean is 1e-5. 256 samples at 256x256 take 0.1-1.2 s on Metal (the Taichi CPU
kernel takes 2.5 s for 32 samples of the same scenes).

Differences, all known:

- **Thin occluders.** The WGSL shadow ray takes up to 48 steps with a 0.004 minimum step, the
  Taichi `calc_hard_shadow_q0` 12 steps with 0.05, so it steps over a 0.06 thick ribbon. In
  `warp_twist_shear` and `infill_gyroid` the WGSL image shows the true shadows (the ribbons'
  on the box and the column beneath them), the golden does not: MAE 0.014 and 0.009 against a
  tolerance of 0.005. The goldens of such scenes will need regenerating, or the Taichi march
  matching, when the renderer is switched; they are not in the test.
- **Not mirrored:** MIS (off by default),
  adaptive sampling, fluid and point-cloud objects, and the Taichi `max_bounces` budget on glass
  chains (the opaque path has no stack).
- **The scene's baked grid** (`sdf_cache`, grid edits): `WgslScene(trees, grid=scene_grid(scene),
  grid_store=scene.grid_store)` (`grid_store.scene_grid`). The grid is one more object, index
  `len(trees)`, sampled as `sample_sdf_grid` (`wgsl_scene.SCENE_GRID_FN`) from a GRID buffer
  (binding 10) that is uploaded again only when the store changes. Without Taichi's analytic layer
  only the grid is marched; with it, the grid and every object, as on Taichi (so the objects as they
  are override the grid's edits there too). A grid hit takes the material of the nearest object by
  its own field (a point query over the objects' own tree, appended to NODES at `C[37]`) and a
  normal by central differences a voxel wide. Outside its box the grid object is the box distance
  plus a voxel, not Taichi's + 0.1: a ray stepped to the box's entry can round to just outside it,
  and 0.1 jumps the grid's 2-voxel margin into a surface near the face. A cached, unedited scene
  path-traces as the analytic one (MAE 0.0002); against Taichi's grid render the error is about
  0.008 (shelled box), mostly a diagonal grain on Taichi's grid-shaded faces that the analytic
  render doesn't have. Differences kept: when the grid wins a step with the analytic layer on,
  Taichi keeps the owner of the last step an object won; WGSL asks the point query.
  An edited grid can overestimate distance a little (its samples were smoothstep-trilinear until the
  lookup became plain trilinear, the interpolant `GridSDF` and the exporter use), so the
  path tracer's `|d|` march (which must work inside glass) also takes a sign change between steps as a
  hit; without it a step past the surface carried the ray through the solid. The golden scenes
  `grid_*` and `sdf_cache_composite` goldens are WGSL renders (as every golden is since 0.2.0):
  Taichi's own grid render was MAE 0.030 off its analytic render of the same scene, the WGSL one 0.005
  (`test_wgsl_path`).
- **The editor** (`wgsl_scene.Editor`, `WgslScene.set_editor`, `PathSession.set_editor`;
  `from_scene.editor(scene)` reads a `Scene`'s): the build volume, the slice planes, the
  build-volume clip (`oob_mode` 0) and the picked object, in `C[40 ...]`. Every object's field is cut
  by the active slices and the clip (`cut`; cutting each object is cutting their union, and a cut only
  raises a field, so the BVH bounds stay lower bounds), so marching, shadows and normals all see the
  cut. The overlay (`render_overlays`: the volume's frame and floor, the slice planes, contours of the
  uncut field on a slice with visuals bit 1) is marched on the camera ray up to its hit and blended
  in before tone mapping; it matches Taichi's `composite_overlays` to MAE 1e-4 (`test_wgsl_editor`).
  The picked object's tint (`_apply_highlight_overlay`) is applied on the display from the first
  sample's camera-ray object (kept in `M2.w`), so a change of pick re-tints without a restart. The cuts
  and the overlay are compiled in only when the editor uses them (`editor_flags`; a path sample costs
  the same as before without them). Differences kept, all Taichi bugs: Taichi's shadow rays ignore
  the slices (a cut face lies in the shadow of what was cut away); it draws a slice plane only
  over pixels whose camera ray hits an object, and only with a visible frame or floor; its path
  tracer never applies the clip. Not mirrored: the overlay in reflections (Taichi's background on an
  escaped bounce draws the frame and floor) and the field heatmap on a slice (visuals bit 2, stage 5).
- **Hit refinement and clearcoat.** A sign change between two samples of `march` closes in on
  the surface by secant steps (`REFINE_TRIPS`, the last taken as the hit), and a camera ray that
  runs out of steps within half a pixel of a surface hits it, as `render_raytrace_sample` (#127/#132).
  `Material.coat` / `coat_roughness` (MAT row 2 `.z`, `.w`): the direct light of `_coat_direct` and
  the coat's sampled reflection (probability coat x Fresnel) on diffuse surfaces; a coated sphere
  is within MAE 0.0054 of Taichi's (`test_wgsl_path` P5).
- **Visibility and paints.** `WgslScene.set_hidden` (OBJ.w; `from_scene.hidden`: `enabled` off, or a
  reference with `show_references` off) drops an object from every field without a rebuild or a
  recompile. A material may carry a paint, a colour that varies over the surface, as the classes
  that override `get_material` do: `AxesPaint` (the Gizmo: the nearest of its X, Y, Z parts and the
  origin, red, green, blue, white) and `ImagePaint` (a RefImage: its texture, bilinear, alpha times
  the opacity, bound at 12). MAT is now 4 rows per object, the fourth naming the paint and its rows
  (after the environment's); `material(obj, p)` reads them, and the paint code is compiled in only
  when a material has one (`paint_flags`). Both match Taichi's path tracer (MAE 0.001 and 0.007,
  `test_wgsl_refs`).
- **The HDRI** (`Environment.hdri`, (H, W, 3) linear, `hdri_exposure`; `from_scene` reads
  `hdri_pixels` when `hdri_enabled`): bound at 11 and looked up as `sample_hdri` (equirectangular,
  bilinear) for the sky, for escaped rays and for the ambient term's diffuse and specular directions,
  in place of the horizon/zenith colours, as Taichi does. Compiled in only with an HDRI. A scene with
  a mirror sphere and a diffuse box path-traces within MAE 0.0015 of Taichi's (`test_wgsl_hdri`).
- The primary ray uses the per-ray BVH walk of `march`, not the per-tile lists of the trace
  kernel; that is the next speed-up.

#### The interactive loop

`WgslScene.session(res, materials, lights, env)` returns a `PathSession`: the accumulation (rgb
sum and count), the Welford variance, the display buffer and the per-tile convergence flags stay
on the GPU, and `frame(cam, target)` is one displayed frame. The schedule is `Scene.render`'s in
Ray Trace mode, kept in `ir/progressive.py` without any GPU so the tests can drive it:

- a scene edit (`mark_scene_dirty`, `update`) or a camera that differs from the last frame's
  restarts; a moving camera clears and takes two full-resolution samples a frame (no ghosting
  across poses, 2 spp), and two edits in a row (a live fluid) hold the coarse stride;
- once still, 4 frames of every 4th pixel, 4 of every 2nd, then every pixel, accumulating, the
  coarse passes shown by repeating each sample over its block (`_rt_fill_blocks`);
- at full resolution every 8th sample a tile kernel marks an 8x8 tile converged when each of its
  pixels has more than 8 samples and the worst per-channel variance is under `threshold`
  (default 1e-3, as `rt_adaptive_threshold`); the sample kernel then skips it. When all tiles
  have converged `frame` does nothing and returns False, unless the pointer is over the panel;
- any change of the camera restarts, however the caller drives it (drag, wheel, a program); `moving=True`
  only forces it;
- `budget_ms` (e.g. 14 for 60 fps) turns on the frame governor: a moving frame is one 1-bounce sample
  (direct light and ambient, no GI) every `stride`-th pixel, the stride (1 to 4, blocks repeated by the
  display) chosen from the measured time of the last moving frames; the preview samples are dropped when
  the camera stops so the converged image is unbiased. Still frames are unchanged;
- the camera stopping does not drop the resolution: a pixel shows its own samples (a coarse pass
  only fills pixels it has not reached, from the nearest sampled one), and in governed mode the last
  moving frame is kept and faded out as each pixel's samples build up (full weight at 8), instead of
  the stride-4 blocks of a cleared accumulation;
- the camera ray reads a per-8x8-tile leaf list built once per camera (the trace kernel's lists; the
  window spike at 1920x1080 over 64 objects: 93-97 fps moving with a 14 ms budget, 40 fps for the
  3-bounce refinement frames), later rays walk the BVH. The lists changed a sample's cost by under 5%
  (10.7 vs 11.1 ms at 1080p, 1 bounce): the march and shading are the cost, not the traversal. The
  window's frame time was dominated by the panel (a 33 MB read-back for the sample readout, full-layer
  uploads, uncached Pillow text widths), fixed in the spike and `controls/text.py`;
- `resize(res)` (a window resize) reallocates the buffers for the new size and restarts; `display` is a
  new buffer, so a presenter re-binds it. `window_path.py` (a spike, deleted in 0.4.0; `fluidform/viewer.py` is its successor) follows the window: it renders at the logical
  size, maps surface pixels to render pixels in the shader (HiDPI, and the stretched old render while a
  drag settles), and applies a new size once it has been stable for 0.15 s. The panel's Taichi layer is
  allocated once at a capacity (704 x 2560), since Taichi cannot free fields and a resize per frame would
  reach its 512-tree cap;
- `image()` reads the display back, or a presenter reads `display` (vec4 per pixel, `i * h + j`)
  in place.

On Metal (3 objects incl. a metal torus, 3 bounces): 4.3 ms per moving frame at 640x400 and 14 ms
at 1280x800 (2 spp); 2.0 and 6.5 ms for a still frame (1 spp). In `window_path.py` (vsync off, orbiting, then still): 960x600 over 64 objects 62 fps moving / 98 still, 1920x1080 over 64 objects 14 fps moving without the governor (Taichi's 2 full samples) and 41 fps with a 14 ms budget (stride 2). rendercanvas caps a window at `max_fps=30` unless told otherwise, which was the original 26 fps limit. Not mirrored: the temporal EMA
denoiser of the first 20 still frames, and the lower-bounce motion kernel (not used by Taichi's
loop since the full-quality kernel replaced it).

### Relaxed tracing

`trace(..., relaxed=True, omega_max=1.6)` (and `render(..., relaxed=True)`)
is the auto-relaxed sphere tracing of the Taichi visibility pass (issue #67,
Ban & Valasek 2023): each step advances by `omega * d`, `omega` adapted along
the ray as `0.65 * omega + 0.35 * (1 + d / prev_d)` and clamped to
`[1, omega_max]`, and a step whose unbounding sphere no longer overlaps the
next sample's (`step > prev_d + d`) is rewound to the unrelaxed advance
without a hit test. Objects whose tree intersects or subtracts
(`obj_table[:, 2]`, as Taichi's `csg_risky`) step unrelaxed and stay out of the
`omega` average.

It cannot use the ray-aware bounds: a box's entry distance along the ray is not
the radius of an empty ball. So a relaxed ray evaluates every object it can
meet instead of bounding some by their boxes, and the BVH-walk fall-back
runs as a point query. Two rules matter for correctness:

- The list may only drop an object whose box the ray left before the **previous**
  sample, not before this one: the overlap test's two balls cover the step in
  between, and an object that ended inside that step must still count. My first
  version dropped objects the ray had just left, and on the 64-object grid it
  lost 1.3% of the hits (126 of 10 052 in the test): rays entered solids by up
  to 0.27 units (checked by marching the hit object's exact field along the
  missed rays: 148 of 150 sampled rays went inside). The test would catch it.
- The hit test is fixed `eps`, not Taichi's `min(last_d / 2, 1e-3)`.

Test M10: ribbons against the brute-force march (0 tunnelled, 0 missed of
4514); the same pixels as the identical kernel with `omega_max = 1`; 19% fewer
steps (12.97 to 10.48, Taichi measured 21 to 24% on its scenes); the BVH walk
relaxes too (17.5 to 13.5); 64 mixed objects lose and gain nothing; and
intersect/subtract objects take exactly the unrelaxed steps. I tried to find a
scene where *clearing* the CSG flag tunnels (a Box intersected with a gyroid,
four periods and cameras, checked against a brute-force march) and did not:
the flag cost about 20% of those steps and I found no failure it prevents, so
it stays because Taichi found one on its own gyroid scene, not because I
reproduced one here.

640×400, interleaved, median ms, load average ~5 so only the ratios carry:

| scene | point query (BVH walk) | relaxed, walk | leaf lists | relaxed + lists |
|---|---:|---:|---:|---:|
| 8 ribbons | 16.7 | 13.7 | 3.6 | 3.3 |
| 64 mixed objects | 24.9 | 19.9 | 4.0 | 4.4 |

Mean steps (ribbons / 64 objects): 19.1 / 14.9 point query, 14.7 / 12.0
relaxed walk, 11.5 / 4.4 ray-aware lists, 10.5 / 5.7 relaxed lists. Relaxation
saves 16 to 23% of the steps wherever it can run and 18 to 20% of the time on
the walk, but the ray-aware leaf lists already do fewer steps and, on the 64
objects, cheaper ones (they bound far objects without evaluating them), so
relaxation does not beat them there. It is off by default; it is a win for the
point-query walk and on dense overlapping ribbons, and a loss on a sparse
scene already served by the lists.

**What this leaves out:** the SDF cache and grid objects,
fluids and meshes (anything with a `Native` part is rejected), soft shadows, diffuse and metal bounces
(only shadow and glass rays are secondary rays), and `show_refs` and slicing. (Meshes
and baked grids, the sections, point clouds and the reference objects came
later and are covered below; `Native` parts are still rejected.)
`WgslProgram` is now evaluate-only (unguarded distances); its former
one-tree tracer was a duplicate shader and is gone: a single tree traces as
`WgslScene([tree])`.

## More nodes: the closed-form primitives and lattices

Twenty-seven node types join `Sphere`, `Box` and `Gyroid` (see *Nodes*);
*Coordinates, curvilinear gyroids and baked grids*, below, adds `GyroidShell`,
`CurvilinearGyroid` and `GridSDF`. The first twenty-seven are:
twenty primitives, six more level-set lattices and `GridLattice`. A class
becomes its node under the same rule as before (its `SDF` and the helpers it
calls are the stock ones), so a subclass that changes the formula, or a
lattice in cylindrical or polar coordinates, stays `Native`.

Each node has a NumPy rule, a Taichi rule and a WGSL rule, written as the
class's own expressions. `Tests/test_sdf_ir_nodes.py` (suite
`sdf_ir_nodes`, 359 checks) requires, for every class placed and rotated:

- the NumPy reference to match the class's own Taichi `SDF` (all within
  1e-6 in float32), and Taichi's lowering (field and specialised) and the
  WGSL code to match the reference;
- sampled points of `{d <= level}` to lie inside `bounds(node, level)` at
  levels 0 and 0.3, and sampled finite-difference gradients to stay below
  `lipschitz(node)`; breaking either rule (the hexagon's width, the Vesica
  offset) makes it fail;
- an operator on the class (twist, shear, thicken, CSG with a bounded or
  lattice operand) to give the same `.SDF` as the closure path, with no
  `Native` part and proven bounds.

What that changes at run time: a bare primitive still takes its type-id
path, but one with an operator applied (`Cylinder(...).apply_twist(...)`,
`SchwarzP(...).intersection(...)`) is now a live scene entry (values edit
without a recompile, certified bounds, step guard) and can render in the
WGSL scene, instead of being baked, unbounded and Taichi-only.

**Bounds and Lipschitz constants.** Most of these SDFs are exact distances,
so `{d <= level}` is the solid grown by `level` and `L = 1`. The exceptions:

- `Ellipsoid` (IQ's approximation) has a proven bound (`f <= level` puts the
  point inside the radii scaled by `1 + level / rmin`) but no usable
  Lipschitz constant: its interior is steep (sampled gradients of 3 for
  2:1 radii, 300 for 10:1), so it counts like `Native` (unknown by default,
  1.0 for the step guard).
- `TriangularPrism` is a max of unit-gradient planes (`L = 1`) with its own
  derived box; `Vesica` has no `abs(y)`, so below its lower tip it is only
  a lower bound, and its box at `level` comes from `sqrt(d^2 + y^2) - r`.
- `Helix` and `Thread` measure along the helix (a vertical offset, or a
  radial offset from a phase-dependent surface), so the angular term has a
  gradient of order `pitch / (2 pi rho)`, unbounded toward the axis: no
  Lipschitz constant, counted like `Native`. Their bounds are proven: the
  Helix is a disc of radius `radius + thickness` grown by `level`; an
  external Thread is a cylinder of radius `major_r + |taper| (half_len +
  level) + level` (the library's hint ignores the taper). An *internal*
  Thread is `r_surf - r`, negative everywhere outside the pocket, so its
  solid is an unbounded slab and it has no bounds. `external` is the only
  STATIC field; the Whitworth/ISO choice is just the `depth` value.
- The level-set lattices have `L = NORM * GRAD` with `GRAD` the largest
  gradient of the unit-frequency level set, found by sampling a fine grid
  and rounded up (Gyroid, P and D: sqrt 3; Lidinoid 2.42; Neovius 7;
  Fischer-Koch 2.45; Split-P 3.62). Lidinoid (1.21) and Neovius (1.75)
  therefore overestimate distance, as the renderer already assumed.
  Lattices have no bounds; `GridLattice` is a min of distances (`L = 1`).

**Two library hints are wrong.** Found by the bounds test, left alone
(outside this work): `HexPrism.aabb_hint` is `radius` wide in x, but its SDF
treats `radius` as the apothem (flat sides at `|z| = radius`), so the vertices
sit at `2 radius / sqrt 3`; and `Vesica.aabb_hint` reaches `r - d` in y, but
the lens tips are at `sqrt(r^2 - d^2)` (and it reaches `r - d`, not `r`, in
x and z). The IR bounds use the right numbers. A bare `HexPrism` or
`Vesica` still uses its hint.

## More nodes: coordinates, curvilinear gyroids and baked grids

**Cylindrical and polar lattices.** `coords` (STATIC, 0/1/2) on the TPMS
family and `GridLattice` maps the point to `(r, theta, y)` or `(r, theta,
phi)` before the level set, and the TPMS rules divide by the library's
`max(1, 1 / r)` safety factor. `GyroidShell` is the Gyroid with
`|val| - thickness / 2`. A `set_cylindrical()` lattice now routes like any
other. None of these has a Lipschitz constant (the angular gradient grows
like `1 / r` and `atan2` has a seam), so they count like `Native` for the
step guard, and they have no bounds (they are infinite).

**`CurvilinearGyroid`** covers `CircularGyroid`, `SphericalGyroid` and
`BlendedGyroid`: eight values (period, thickness, `n_theta`, `m_phi`,
`axis_floor`, three weights) and a STATIC `mask` that says which of the
planar, cylindrical and spherical fields are evaluated. Its distance is the
library's first-order `0.6 d / max(|grad|, freq / 2)`, so likewise no
Lipschitz constant.

**`GridSDF`** is one node for the six classes that bake their shape into a
3-D grid and sample it trilinearly. The grid is a `grids.Grid` in the
node's STATIC fields (so one grid is one structure, hashed by identity,
and the generated code reads that grid); its corner, scale, extent and
outside margin are ordinary values. `mode` picks the sampling rule: 0 for
cell-centred samples with a box-distance-plus-margin outside (Spline,
Sweep, LineSegments), 1 for the same with a convex polyhedron's exact
planes outside (Polyhedron), 2 for vertex samples (RevolutionSolid,
MeshObject).

- *Taichi*: the rule reads the object's own field (no copy).
- *NumPy*: the field's array.
- *WGSL*: no new binding. The samples (and a polyhedron's planes) are
  appended to the parameter buffer after the slots, and the emitted code
  holds their index as a literal (`wgsl_emit.pack_grids`). A grid shared by
  two nodes is stored once.
- *Bounds*: the grid's box grown by the level (outside it the field is the
  box distance plus a margin, which only moves farther). A polyhedron's
  exact planes reach farther at sharp corners, and a trilinear sample of a
  convex function never falls below it, so its bound is the box of the
  shifted planes (vertices by plane triples, or six LPs with scipy for
  more than 96 planes).
- *Lipschitz*: none. The field jumps at the grid border, and the margin
  overestimates distance.
- A kernel builds its IR tree while it traces, where Taichi fields can't be
  read; `from_objects.prepare` reads a grid object's data when an operator
  is first applied, in Python scope.

Two library bugs turned up while porting these and were fixed in
`primitives.py`. `Polyhedron`'s hand-written quickhull gave interior planes
for more than four points (a cube's `SDF(origin)` was +0.06), so it now takes
its face planes from `scipy.spatial.ConvexHull` and merges coplanar facets.
`RevolutionSolid`'s grid was only 5% past the shape and the field outside was
`box + 1`, an overestimate that tunnelled; the grid now has 10% padding and
the outside field is box distance plus that padding, a true lower bound
(`grid_margin`, passed to `GridSDF` as its margin). Regression tests:
`Tests/test_polyhedron_revolution.py`.

## Bend, tile, the patterns and surface roughening

`apply_bend`, `tile`, `apply_pattern_linear`, `apply_pattern_grid`,
`apply_pattern_circular` and `surface_roughen` are IR nodes (`Bend`, `Tile`,
`PatternLinear`, `PatternGrid`, `PatternCircular`, `Roughen`), so a bent, tiled or patterned object
routes like a twisted one: no `Native` part, bounds the renderer can cull
with, and the same field in every backend (`Tests/test_sdf_ir_domain.py`,
test M13 in the WGSL scene tests).

- **Parameters.** Everything is a value: `Bend(k, pivot)`; `Tile(period,
  half)` per axis (period 0 means no repetition there, half = `count // 2`
  and -1 means infinite); `PatternLinear(direction, spacing, count)`;
  `PatternGrid(spacing, count)`; `PatternCircular(count)`. A tile with one
  axis finite and another infinite is still one structure. The patterns and
  the tile fold space in world coordinates (no pivot), as the closures did;
  the bend is about the object's `center`.
- **Rounding.** The folds use `round()` (halves away from zero); WGSL's own
  `round` goes to even, so the emitter defines `ir_round`. A point within f32
  rounding of a cell or sector edge can still land in either copy.
- **Bounds.** A pattern's box is the child's box swept over its copies; a
  circular pattern's is a cylinder about Y; a finite tile's grows by
  `half * period` per side. An infinite tile has none (the object is
  unbounded in the BVH, as an infinite lattice is). A bend's box is the
  annular sector the child's box bends into, at four times the level, since
  the library's rescale `clamp(r k, 0.25, 1)` can shrink a distance fourfold.
- **Lipschitz.** The folds are piecewise isometries, so a tile or pattern
  has its child's constant, evaluated over the folded region (within half a
  period for an infinite tile). **A bend has none**, and counts like
  `Native` for the step guard: the library multiplies the child's distance
  by a factor whose slope times the distance grows with the distance, so no
  constant covers it (the plan's "proper Lipschitz rule" was not possible
  with that rescale; the rescale itself is unchanged).
- **`Roughen(scale, magnitude, octaves)`** adds `magnitude` times the library's
  fractal value noise of the *world* point to the child's distance (the noise
  is in [0, 1), so the surface also moves outward for a positive magnitude,
  as before). `octaves` is a value, rounded to an integer, and the sum is a
  loop in Taichi and WGSL. Bounds: a positive magnitude only raises the field,
  so the child's box stands; a negative one widens the level by
  `|magnitude| (2 - 2^(1-octaves))`. Lipschitz: the child's constant plus
  `|magnitude| scale 1.5 sqrt(3) octaves` (a value-noise cell's partials are
  at most 1.5; each octave's amplitude times frequency is 1). That is a real
  bound, so a rough surface now gets the sphere-tracing guard: the default
  `surface_roughen()` has L about 2, which costs steps but cannot tunnel.
  The hash `fract`s a number near 100, so f32 results move by more than
  rounding between backends or code shapes at about one point in a hundred
  (the tests allow 1.5% of points to differ by 1e-3).
- **A library fix.** `apply_pattern_linear` clamped its copy index to
  `-(count - 1) // 2 .. (count - 1) // 2`, but Taichi's integer `//`
  truncates, so an even count gave `count - 1` copies (4 gave 3, 2 gave 1).
  The range is now `floor(-(count - 1) / 2) .. floor((count - 1) / 2)`:
  `count` copies, centred for odd counts and one extra on the negative side
  for even ones. The IR uses the same range.

## Evolving sections

`EvolvingSection` (`fluidform/evolving_section.py`) thresholds a 2-D field
`F(x, z; s)` along an axis, for six generators. Each is a
`SectionSolid(spec)` leaf in the object's local frame, placed by the usual
`Transform`.

- **One node, not six.** The solid's band, envelope, skin, twist and ends are
  the same for every generator, and the generators compose (`ChainSection` is
  a `SplittingSection` fold feeding a `MazeSection`; `TransitionSection`
  wraps a `DiscSplittingSection`), so a node per generator would repeat all of
  it. `ir/sections.py` holds one entry per generator (its table, a NumPy
  `eval`/`envelope`, and the WGSL for them) around the shared wrapper.
- **The spec.** A `SectionSpec` holds the library solid and a flat float32
  table: the per-level rows of `SplittingSection`, the leaf offsets and
  envelope of `DiscSplittingSection`, a maze's cell records, a transition's
  start and end sites, a chain's two parts, and for `FingeringSection` its
  vortices and the baked distance and speed tables. It compares by identity
  (one solid is one structure, like a `Grid`); its numbers are literals in
  the generated code and its table is appended to the WGSL parameter buffer
  after the grid data. So a section has no live PARAMS: editing one is a new
  solid. Fingering's default bake (256 x 256 x 81 per face level) is 42 MB of
  table, which every scene holding it uploads once.
- **Taichi needs no port.** The lowering calls the solid's own `local_sdf`
  (the old `SDF` after `to_local`, split out), so the Taichi side is the
  library's code as before, and the NumPy and WGSL forms are checked against
  it, not the other way round.
- **Bounds.** The solid's `aabb_hint` box. A level grows the axis range by
  exactly the level (the ends are an exact slab) and the radius by the level
  times the envelope's slope factor `sqrt(1 + (dR/ds / length)^2)`, sampled
  at 401 stations (with 2% slack); `envelope=False` solids keep the hint box,
  as the `Native` did. Plain section objects used to be unbounded `Native`
  leaves in the BVH.
- **Lipschitz.** None proven: the library builds the bands to be safe to
  sphere-trace (a documented contract, divided by `sqrt(1 + lean^2)` and
  checked against EDT ground truth in `test_evolving_section`), not proofs.
- **Inexact bands.** `FingeringSection`'s band is the baked lower bound on
  the distance to a face, less the grid's error; a point just past that
  error reads as nearly on the surface. So its sphere trace can stop a bake
  error short of a wall (about 10% extra hit pixels at `bake_res=64`, fewer
  at 256) but never passes one: the scene test counts hits against a
  brute-force march. The band switches between its cases (cap, bounds,
  near-face estimate) on f32-sized margins, so about one point in a thousand
  differs between NumPy and the shaders by up to the cap.
- `EvolvingSection`'s own twist angle is stored as `section_twist` (the
  `twist=` argument is unchanged): the old `twist` attribute shadowed the
  `GeometryObject.twist` method, so `apply_twist` failed on the closure path
  (issue #224). `test_sdf_ir_sections` E8 applies each warp with routing on and off.
- **`SectionStrip`** (the filmstrip) is the same node: its spec marks it a
  strip, which swaps the wrapper for the nearest-two-slices min (each slice a
  flat section of the generator at its station, scaled, with the band taken
  with no axial lean and no twist) and shares the generators' code and
  tables. Sublevel sets are inside the hint box grown by the level.

## The fractal manifold

`FractalManifold` is a `FractalTree` node: a stem, `levels` forks (each a
capsule, folded across its node's mirror plane with a soft absolute value)
and a tube bank, blended by cubic smooth mins. Every constant is STATIC, as
the library bakes them all, so two manifolds of one spec share a structure
and a compile. The Taichi rule is the library's body over those constants;
the NumPy and WGSL rules mirror it. Capsules, the slab and the folds are
1-Lipschitz, and a smooth min's gradient is a convex combination, so
`lipschitz` is 1 (sampled gradients reach 1.000). The cubic smooth min lies
at most `k/6` under the min, so a level grows the hint box by
`level + blend * r_max / 6`. `PlanarFractal` is a building block (not a
`GeometryObject`), so it has no node of its own.

## Point clouds

`PointCloud` is a `PointSet(radius, cloud)` node: spheres at a changing list
of points, joined by the exponential smooth minimum (`k = radius / 2`).

- **Live data.** The `Cloud` (in `ir/grids.py`) wraps the object's `points`
  and `current_count` fields and compares by identity, like a `Grid`, but its
  contents are never baked: NumPy and Taichi read the fields at each call, so
  `add_points`, `clear` and `load_from_numpy` need no recompile (the tests
  count compiles). The radius is a PARAM.
- **WGSL.** The cloud has a fixed block in the parameter buffer,
  `[count, x, y, z, ...]` padded to `max_points`, so its layout is stable.
  `WgslProgram.refresh(node)` and `WgslScene.refresh()` repack the blocks,
  reload the bounds of the objects that hold a cloud and rebuild the BVH;
  pipelines are untouched. Until a refresh the shader sees the old points.
- **Bounds.** The log-sum-exp lies within `k ln N` below the nearest sphere
  (and never above it), so a level grows the points' box by
  `radius + level + k ln N`. An empty cloud is +inf with an empty box (which
  `finite_bounds` refuses). Inside a kernel trace, where a field can't be
  read, the last extent seen is used.
- **Lipschitz 1**: the gradient is a convex combination of unit vectors.
- **Cost, and the spatial hash.** NumPy and Taichi loop over every point per
  sample, as the library does. The WGSL backend bins clouds of 4096 or more
  slots (`PointSet.cells`/`cutoff`, set by the routing): `32^3` cells of at
  least `cutoff` on a side, in a fixed-size block (`[count, lo, cell size,
  cell starts, sorted points]`, rebuilt on `refresh`), and each sample sums
  the 27 cells round it. That drops the terms from points over `cutoff` away,
  which makes the field larger by at most `k ln(1 + N exp(-(cutoff - d_min) /
  k))` (`d_min` the nearest point's distance), and the routing's `cutoff = r + k
  ln(N / 1e-3)` makes that `k 1e-3` for a point within `r` of one. Where no
  point is in the 27 cells the field is the constant `max(c - r - k ln n, k)`
  (a lower bound on the exact field, which can only be larger there), so a ray
  crawls toward a cloud in steps of about `c - r`, and the sublevel sets from
  that value up are unbounded (`bounds` says None). 200,000 samples against
  50,000 sparse points: 5 ms hashed, 170 ms unhashed (one run, a loaded
  machine). A dense cloud (many points per `cutoff`^3) gains much less.

## Fluids

`FluidSystem` is a `FluidSet` node over a `grids.Particles` holder (its `pos`,
`num_particles` and cell grid, read when needed: a physics step is an edit, not
a recompile, and WGSL/Slang `refresh` repack them). The node is the library's
field, because the point is that every backend agrees with `FluidSystem.SDF`:

- It starts at `min(2.0, margin - radius)`, `margin` being the distance from
  `p` to the boundary of the block of 27 cells it searches, and folds in
  `|p - p_i| - radius` with the polynomial smooth union (`k = 0.35`) over the
  particles binned in the in-range cells round `floor((p - origin) / spacing)`,
  cells in x, y, z order, and within a cell by particle index.
- The fold is order dependent, so the order is part of the definition, and the
  library now makes it repeatable: `SpatialHash.build` sorts each cell by
  particle index after its atomic scatter. (Issue #225 also found the
  prefix sum there ran in parallel and produced wrong cell offsets on a
  multi-threaded CPU in 28 of 30 builds; it is serial now.)
- The grid has an origin, and a particle's cell is `(pos - origin) / spacing`
  floored and clamped into the grid, as a query's cells are. It used to be 0,
  with truncation, so a particle at negative coordinates sat in cell 0 and was
  unreachable from a query there (the physics box is -20..20 in x and z). The
  default origin is `(-20, 0, -20)` on a grid at least 40 cells wide in x and
  z (the default 64 is), and 0 on a smaller custom one; `FluidSystem(origin=)`
  sets it. A particle outside the grid is still clamped into an edge cell.
- The field is still not a distance bound, but a sphere trace can no longer
  step past a surface by more than `k`. Without the margin the far value was a
  flat 2.0 and a particle just past the block (up to 2.6 away) was missed
  entirely; now `min(B, a) - k <= d <= a` with `a` the nearest particle's
  `|p - q| - radius` and `B = min(2, spacing - radius)`: a particle outside
  the block is at least `margin` away, so the start value is at most `a`, and
  the fold only goes down from it. The surface `{d <= 0}` lies within `a <= k`
  (given `radius + k < spacing`), and `a` is 1-Lipschitz, so `d <= a <= (the
  distance to the surface) + k`. `Tests/test_sdf_ir_fluid.py` F3b traces
  300 rays: the old field passed the first surface in 3 of 50 hits, the new
  one never. `lipschitz` is unproven. `bounds` is proven: each fold step is
  `y - k h^2` (or exactly `x` or `y` when the two differ by `k` or more), so it
  never undercuts the smaller of its inputs by more than `k / 4`, and by
  induction the running value stays at or above `min(start value, every
  searched particle's |p - q| - radius) - k` whatever the order or count (a
  clump of identical particles gets to within a few percent of it). So
  `{d <= level}` lies in the particles' box grown by `radius + level + k`, for
  `level` below `B - k` (0.35 at radius 0.3 and spacing 1); from there up the
  start value itself can satisfy it and `bounds` says None. The renderer's own
  `radius + 0.35` inflation is the level-0 case (it called it a heuristic).
  The fluid is therefore a BVH leaf in the WGSL scene, culled when the ray
  misses its box or another object is nearer, and `refresh` reloads the box
  with the particles. Outside the box the scene sees the box distance rather
  than the far value, which is the better bound.
- Taichi reads the system's own cell lists, so `grid.build` (what `update`
  calls) must have run; NumPy, WGSL and Slang bin the positions themselves
  (`Particles.packed`: counts, resolution, spacing, origin, cell starts, sorted
  positions, fixed size).
  The default 64^3 grid is 262,145 cell starts, about 1 MB in the parameter
  buffer.
- `Tests/test_sdf_ir_fluid.py` checks the node against the class SDF, the
  Taichi lowering and edits, the bound lemma, sampled sublevel sets, a sphere
  trace against the tunnelling bound, the cell grid on parallel threads, and
  WGSL and Slang (field, refresh, a scene with the fluid as a culled leaf).

## The reference objects

`RefPlane`, `RefLine`, `Gizmo` and `RefImage` are visual guides in the world
frame (the renderer hides them unless references are shown, and a gizmo and
an image also carry materials, which are not the IR's concern). They need
almost no new nodes:

- `RefPlane`: a `Slab` (`|y| - half`, unbounded) placed with the shortest
  rotation from +Y to the normal; clipped, an `Intersect` (k = 0, a plain
  max) with a `Box` at the clip centre. A rigid `Transform` stretches
  nothing, so an unbounded placed slab has Lipschitz 1 (`lipschitz` used to
  answer inf for a Transform of an unbounded child).
- `RefLine`: a `RoundCone` with equal radii from the segment's midpoint, turned
  to its direction; a zero-length line is a `Sphere` (the library's segment
  degenerates to a point there).
- `RefImage`: a `Box` oriented by the quaternion of the image's right, up and
  normal axes (converted from the rotation matrix).
- `Gizmo`: the one new shape, `GizmoAxes(size, thickness)`: the origin sphere,
  three tube lines and three arrow heads. A head's field is the distance to its
  surface only (never negative) and jumps at its base plane, as in the
  library, so no Lipschitz constant is claimed; its sublevel sets are inside
  the hint box grown by the level.

## A Slang backend

`slang_emit.py` emits a tree as Slang, which compiles to Metal, CUDA, HLSL,
SPIR-V and more; `slang_run.py` compiles and runs it through the optional
`slangpy` package: `SlangProgram` evaluates one tree (like `WgslProgram`) and
`SlangScene` is the scene tracer (like `WgslScene`).

- **One set of rules.** Rather than a third copy of every node's formula, the
  Slang is a translation of the WGSL `wgsl_emit` already produces. Everything
  the emitter writes comes from a small vocabulary (`fn`, `let`/`var`,
  `select`, `vecN<T>`, scalar casts, a few builtins that Slang names
  differently, one `array<f32, N>` and one struct), and `translate` rewrites it
  with a few regexes and a paren-matching pass for `select`. A new node needs
  its WGSL rule and nothing else. `var x: array<T, N>` becomes
  `T x[N] = {}` because WGSL zeroes it and Slang does not (Slang warned about
  the read-before-write it could not prove).
- **Reserved words.** `half`, `line`, `point`, `sample` and friends are types
  or keywords in HLSL-family languages, so the translator renames a list of
  them (`half` -> `half_`) before it rewrites anything.
- **The kernel.** The data layout is the WGSL one (PARAMs, then grid, table and
  point data in one `StructuredBuffer<float>`), so `pack_grids` and
  `refresh` are shared. Metal cannot call `GetDimensions` in a compute
  kernel, so the point count comes from a one-element buffer, and the entry
  point is not called `main` (Slang renames it, and the CPU target then
  fails).
- **Verified on Metal**, which needs Apple's Metal Toolchain
  (`xcodebuild -downloadComponent MetalToolchain`): `Tests/test_sdf_ir_slang.py`
  evaluates 116 trees (every primitive and lattice, the grid-backed ones, the
  domain operators, all six section generators and strips, fractals, point
  clouds, the reference objects) and each matches NumPy to the tolerance the
  WGSL suites use (the hash-noise roughen cases at their 98.5% fraction). The
  slangpy CPU device crashes and its wgpu device does not start here.
- **Every other target, compile only.** Only Metal (and a CPU device) come up
  as slangpy devices on this Mac, but the Slang compiler library bundled with
  slangpy emits every target, and `Tests/_slang_targets.py` drives it through
  `ctypes` (its legacy C API) with no device. `Tests/test_sdf_ir_slang_targets.py`
  compiles all 117 trees and all 9 scene kernel variants (field, trace with
  leaf lists and relaxed stepping, tile builder, shading with shadows and
  glass) to HLSL, GLSL, SPIR-V, CUDA, C++, Metal and WGSL: all accepted. That
  shows Slang's front and back ends take the code, and its bundled glslang
  builds the SPIR-V. It does not show dxc, nvcc or a Vulkan/CUDA driver builds
  it, nor that it computes the right values there: Metal is the only target
  run.
- **The scene tracer** is the same translation applied to `wgsl_scene.emit_scene`.
  `translate_scene` adds what the scene kernels use beyond a tree's
  vocabulary: the `var<storage>` bindings become global `StructuredBuffer`s
  (the host sets them by name), the entry point a `[numthreads]` kernel
  (`traceMain`, `shadeMain`, `tilesMain`, `evalMain`), `loop {}` a
  `while (true)`, `ptr<function, array<T, N>>` an `inout T a[N]`, and `select`
  becomes Slang's `select(c, t, f)`. There are no atomics or workgroup memory
  in the WGSL, so nothing else was needed. `slang_run.SlangScene` subclasses
  `WgslScene` and replaces only the buffer, pipeline and dispatch methods, so
  the layout, BVH, tile lists, materials, `trace`, `render` and `refresh` are
  the same code. Because there is one source, `Tests/test_sdf_ir_slang_scene.py`
  checks the Slang against the WGSL scene: scene field, primary rays (leaf
  lists, BVH walk, not ray-aware, relaxed), shaded images, hard shadows, glass,
  and edits without a recompile. On Metal they agree (same hits and depths;
  images within a few 1e-3, glass to float rounding). The Slang `Node` struct
  has the WGSL byte layout (two `float3` and two `int`, 32 bytes).

## Not yet covered

- Still `Native`: user `direct_sdf` classes. [DIRECT_SDF_TO_IR.md](DIRECT_SDF_TO_IR.md) is the guide to avoiding that (compose library objects, subclass without overriding `SDF`, declare bounds, or write the node).
- Scenes keep the contract they had for `grid_objects`: kernels traced
  before `replace_objects`/`add_object` don't see new grid objects or new
  structures; values (live entries) are the part that now updates.
- Objects with a `Native` part (a user `direct_sdf` class) are
  still baked and unbounded in the BVH: porting more primitives to IR
  nodes makes them live.
- The guard is per point only for a root twist, or a stack of twists about
  any axes, with no other warp below. Shears (a constant Jacobian) need nothing
  more, but twists under CSG keep the constant L (about 2× the unguarded
  march steps on the bench's ribbons with a hole; see `bench_sdf_ir_guard.py`).
- The cached-grid marching path is unguarded for warped objects (see the
  bake note above).

## Next phases

- Re-measure WGSL against Taichi on an idle machine (issue #222): every
  cross-backend timing above was taken loaded, so only within-backend ratios
  are trustworthy.
