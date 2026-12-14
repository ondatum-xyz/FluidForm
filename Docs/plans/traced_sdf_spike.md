# Traced SDF formulas: the E1 trial run (10 December 2026)

Step E1 of `Docs/plans/0.5.1.md` (section E, "One definition per SDF formula"). Branch `spike/traced-sdf`.

**Recommendation: go.** The details are under [Recommendation](#recommendation).

## What was built

| File | What it is |
|---|---|
| `fluidform/ir/formula.py` | The vocabulary, the NumPy vector type, the tracer, the WGSL printer and the registration decorators (about 700 lines with docstrings) |
| `fluidform/ir/formulas.py` | The formulas written once: 13 primitives, 3 booleans (each hard and smooth), `Transform`, and 2 shared helpers |
| `fluidform/ir/numpy_eval.py` | 19 hand-written evaluators deleted. `_EVAL` takes the converted nodes from the registry |
| `fluidform/ir/wgsl_emit.py` | 18 hand-written WGSL functions deleted. The prelude appends the generated library, `_PRIMITIVE` and `_BLEND` come from the registry, and one generic branch replaces the `Transform` rule |
| `Tests/test_formula.py` | The new `formula` suite (46 checks) |
| `Tests/bench_traced_sdf_numpy.py`, `Tests/bench_traced_sdf_pipelines.py` | The before/after measurements below |

Converted:

- **Primitives (13):** `Torus`, `Cylinder`, `Pipe`, `RoundedBox`, `Ellipsoid`, `RoundedCylinder`, `Link`, `TriangularPrism`, `Helix`, `SolidAngle`, `CutHollowSphere`, `DeathStar`, `Vesica`.
- **Operators:** `Union`, `Subtract` and `Intersect` (one node each, covering hard and smooth through the `k` parameter), and `Transform`.
- **Helpers:** `ir_box2` (the 2D box distance the cylinder-like solids share; the hand-written `HexPrism` now calls the same function) and `ir_rotate` (the quaternion rotation; `numpy_eval._rotate`, used by `FieldThickness`, `analysis` and `bake`, now calls it too).

## Design

### A formula

```python
@leaf(n.Torus, "ir_sd_torus")
def torus(p, major, minor):
    return length(vec2(length(p.xz) - major, p.y)) - minor


@blend(n.Union, "ir_union")
def union(d1, d2, k):
    def smooth():
        h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0)
        return mix(d2, d1, h) - k * h * (1.0 - h)
    return select(lambda: min(d1, d2), smooth, k > 0.0)


@point_map(n.Transform, "ir_transform")
def transform(p, center, quat):
    return rotate(p - center, vec4(-quat.xyz, quat.w))
```

Three registration kinds cover the nodes converted so far:

- `leaf(node_cls, wgsl_name)`: `fn(p, *params) -> f32`, with the parameters in the node's `PARAMS` order. The argument names become the WGSL argument names.
- `blend(node_cls, wgsl_name)`: `fn(d1, d2, k) -> f32`, on the children's distances.
- `point_map(node_cls, wgsl_name)`: `fn(p, *params) -> vec3`, the point at which the child is evaluated.

A `helper(wgsl_name)` is a shared piece. In NumPy it is a plain call. When traced, it becomes a call to a WGSL function of its own, typed from its first traced call, so the shared functions stay shared in the shader text.

### Two kinds of value

- **NumPy.** A scalar is an `(N,)` float64 array or a Python float. A vector is an `NVec`, a tuple of components (struct of arrays), so `p.xz` is free and every operation is one NumPy call per component. `length` of a vec2 is `np.hypot`, as in the hand-written code. Parameters arrive as Python floats, so tests on parameters are plain Python bools.
- **Symbolic.** A `Sym` is a node of an expression graph, typed `f32`, `vec2`, `vec3`, `vec4` or `bool`. Every vocabulary function and operator records itself. Nodes are hash-consed, so a repeated subexpression (`ra * ra`, say) is one node.

The vocabulary dispatches on its arguments: any `Sym` records, any `NVec` maps over the components, and anything else calls NumPy.

### Printing WGSL

`emit_wgsl` walks the graph from the result:

- A local variable of the formula that holds a non-trivial node becomes `let <its name>`. The names are read from the formula's frame when it returns, through `sys.setprofile`, during tracing only.
- Any other node used twice becomes `let t0`, `let t1`, and so on.
- `let`s come out in source order.
- Parentheses appear only where the order of operations needs them. A right operand of equal precedence is always parenthesised, so the f32 code rounds in the same order as the float64 reference.
- Scalars are splatted in `min`, `max`, `clamp` and `select` on vectors.

The generated `ir_sd_solid_angle` (this is the snapshot in `Tests/test_formula.py`):

```wgsl
fn ir_sd_solid_angle(p: vec3<f32>, ra: f32, ang: f32) -> f32 {
    let cx = sin(ang);
    let cy = cos(ang);
    let qx = length(p.xz);
    let l = length(vec2<f32>(qx, p.y)) - ra;
    let dot_qc = clamp(qx * cx + p.y * cy, 0.0, ra);
    let m = length(vec2<f32>(qx - cx * dot_qc, p.y - cy * dot_qc));
    let sgn = select(-1.0, 1.0, cy * qx - cx * p.y > 0.0);
    return max(l, m * sgn);
}
```

`formula.wgsl_library()` returns every function, helpers first. `wgsl_emit.PRELUDE` appends it where the hand-written text was. Names and signatures are unchanged, so the emitter's calls (`ir_sd_torus(p, P[b + 0u], P[b + 1u])`, `ir_union(...)`) are untouched. Slang still comes from the WGSL text (`slang_emit.translate`), because the generated text uses only the vocabulary the translator already knows.

### Branches and loops

- `select(f, t, cond)` is `np.where` on arrays and WGSL `select` when traced.
- A side may be a zero-argument callable. When the condition is a plain bool (a test on parameter values, in NumPy), only the side taken runs. So a hard union in NumPy costs a `minimum` and nothing more, as before.
- When traced, both sides are recorded and the result is a `select`. For the booleans, the GPU now computes the smooth term and discards it when `k = 0`; the hand-written WGSL used an `if`. The cost was measured: it's within run-to-run noise (see result 3).
- A Python `if`, `and`, `or`, `not` or ternary on a traced value raises `TraceError`, which names `select` and `&`/`|`/`~`. So do `float()` of a traced value (for example, `math.sqrt` on one), unpacking a traced vector, and mixing vector sizes.
- A Python loop unrolls.

## Results

### 1. Existing suites

**Full suite:**

- Baseline (`origin/main` at 3624f23): `Tests/run_tests.py`, 134 passed, 0 failed, 0 timed out, 0 skipped.
- Spike branch: 135 passed (the 134 plus the new `formula` suite), 0 failed, 0 timed out, 0 skipped. No existing test was changed.
- After the last two formula edits (lazy hard side, `TriangularPrism`), these suites were run again, and all passed: `formula`, every `sdf_ir*`, `scene_sdf`, `sdf_primitives`, `issue171`, `issue172`, `geometry_evaluate`, `wgsl_march`, `direct_sdf*` (22 suites).

**Golden images:** `pytest Tests/test_goldens.py` (not in the runner's registry) passes 42 of 42.

**Slang suites:** `sdf_ir_slang`, `sdf_ir_slang_targets` and `sdf_ir_slang_scene` pass by **skipping**, because slangpy isn't installed in this venv. The generated functions do go through `slang_emit.translate` without error; for example, `half` is renamed to `half_` and `select`'s arguments are reordered. But Slang compilation of the generated text is **not verified** here. It needs a run on a machine with slangpy.

### 2. NumPy evaluation time (2M points, Apple Silicon Mac)

Measured in one process, with the baseline package (`origin/main`, imported as `fluidform_base`) and the spike alternating call by call: 40 calls each, 2,000,000 random points (`Tests/bench_traced_sdf_numpy.py`).

The machine was shared: a VM and a CI runner kept the load average around 5. Run-to-run noise on one row is about ±10%, so both the best and the median are shown. The operators' rows include their `Sphere` children; the last row shows the child alone.

| Node | before, best (ms) | after, best (ms) | change (best) | change (median) | bitwise equal |
|---|---:|---:|---:|---:|:-:|
| Torus | 7.2 | 6.9 | -4.1% | +0.7% | yes |
| Cylinder | 20.3 | 19.3 | -4.8% | -1.3% | yes |
| Pipe | 20.6 | 19.6 | -4.7% | -0.3% | yes |
| RoundedBox | 50.1 | 14.1 | -71.9% | -57.3% | yes |
| Ellipsoid | 49.1 | 20.0 | -59.2% | -44.6% | yes |
| RoundedCylinder | 20.7 | 20.9 | +1.2% | +3.0% | yes |
| Link | 13.5 | 13.4 | -0.6% | -6.0% | yes |
| TriangularPrism | 8.3 | 7.4 | -10.5% | -6.1% | yes |
| Helix | 58.2 | 59.1 | +1.5% | -4.1% | yes |
| SolidAngle | 20.8 | 20.8 | -0.3% | -13.0% | yes |
| CutHollowSphere | 16.0 | 15.9 | -0.7% | +5.0% | yes |
| DeathStar | 24.3 | 23.5 | -3.1% | +5.4% | yes |
| Vesica | 16.4 | 16.7 | +2.0% | -1.8% | yes |
| Union (hard) | 27.5 | 25.9 | -5.8% | +1.2% | yes |
| Union (smooth) | 34.8 | 33.8 | -2.8% | -1.6% | yes |
| Subtract (hard) | 28.3 | 27.2 | -3.8% | -2.6% | yes |
| Subtract (smooth) | 36.0 | 36.0 | +0.1% | +3.0% | yes |
| Intersect (hard) | 30.0 | 30.8 | +2.6% | +0.1% | yes |
| Intersect (smooth) | 38.8 | 35.4 | -8.8% | -0.4% | yes |
| Transform (of a Sphere) | 64.7 | 47.4 | -26.8% | -34.6% | yes |
| Sphere (the operators' child, unchanged) | 13.7 | 13.3 | -3.0% | -0.6% | yes |
| **Total** | 599 | 508 | -15.3% | | |

**Every converted node is within 10%, by best and by median.** Several are faster:

- `RoundedBox` and `Ellipsoid`: per-component arrays instead of NumPy's `axis=1` reductions over `(N, 3)` temporaries.
- `Transform`: the rotation per component instead of `np.cross`.

Two problems the benchmark caught, both fixed:

- **An eager hard branch.** `select(min(d1, d2), smooth, k > 0.0)` computes `min` before `select` runs, so a smooth union paid for the hard one too (+13%). The hard side is now a `lambda` as well. It's a pitfall to document for formula authors: *both sides of a parameter test should be callables*.
- **An unused component.** `TriangularPrism` took `abs(p)` and used only `.x` and `.z`. On struct-of-arrays that's a wasted pass (+13%). It now takes `abs(p.x)` and `abs(p.z)`. The WGSL value is the same.

The values are **bitwise identical** to the hand-written evaluators for every row (`np.array_equal`, NaN-aware). The formulas keep the reference's order of operations, `length(vec2)` is `np.hypot`, and `length(vec3)` sums the squares in the order `np.linalg.norm` does.

### 3. WGSL, pipelines and shaders

One test scene, built on the baseline and on the spike and rendered with `render` and `path_trace`. It has 11 objects:

- every converted primitive, under `Transform`s;
- hard and smooth `Union`, `Subtract` and `Intersect`;
- a `Box` floor.

The script is `Tests/bench_traced_sdf_pipelines.py`; it counts `create_shader_module` calls.

| | before | after |
|---|---:|---:|
| share groups | 10 | 10 |
| scene compute pipelines | 3 | 3 |
| shader modules created | 6 | 6 |
| distinct shader sources | 5 | 5 |
| preview render, max pixel difference | | 6.2e-6 |
| path-traced (4 spp), max pixel difference | | 2.5e-6 |

- **The generated WGSL compiles.** Every converted node also compiles alone in `Tests/test_formula.py` F3, and the full `wgsl*` and `sdf_ir_wgsl*` suites pass.
- **The path pipeline builds,** with the same pipeline and shader counts. The images differ only in f32 rounding, from `select` and from the inlined `q_inv` in `ir_transform`.

**GPU cost of `select` in place of `if` in the booleans.** Measured on a chain of 48 transformed tori joined by `Union`, 2M points, best of 7, three alternating runs:

| | before (ms) | after (ms) |
|---|---|---|
| `k = 0` | 21.3 to 24.5 | 22.5 to 22.8 |
| `k = 0.1` | 26.0 to 26.6 | 21.4 to 24.9 |

The difference is within run-to-run noise. Upload and read-back dominate this measurement.

### 4. `Tests/test_formula.py`

`Tests/test_formula.py` (suite `formula`, tag `gpu`): 46 of 46 checks pass.

- **F1, tracer basics (14):**
  - NVec swizzles; `np.hypot` and `np.linalg.norm` equivalence;
  - lazy `select`;
  - named and `tN` `let`s, splats, parentheses;
  - hash-consing;
  - the library sits in the prelude.
- **F2, control flow (8):**
  - `if`, `and`, a ternary and unpacking on a traced value each raise `TraceError` with a message naming the fix;
  - `float()` and mixed vector sizes raise;
  - `&` prints `&&`;
  - a Python `if` on a parameter is fine in NumPy.
- **F3, NumPy vs WGSL on wgpu (23):** 40,000 random points in [-2.5, 2.5]³, tolerance 2e-4 + 2e-5 |d|.
  - Covers every converted leaf, each boolean at `k = 0` and `k = 0.3`, `Transform`, and `SolidAngle` on both sides of 90°.
  - Max error 3.9e-7 to 8.7e-7.
  - Also checks that every registered formula has a case.
- **F4 (1):** the `ir_sd_solid_angle` text snapshot shown above.

## Every node family: convert, helper, or stay hand-written

The list comes from reading all of `numpy_eval.py` and the `_emit` rules in `wgsl_emit.py`.

"Static mode" is the one missing piece of infrastructure. Several nodes change their code shape with `STATIC` fields (an axis, a mode, `sheet`/`invert`, unrolled levels). Python `if`s on static values are fine: they are plain Python values in both modes. What's needed is a registration kind whose WGSL is traced *per node* (cached by `structural_key`), with the static values baked in and the parameters read from `P[b + o]`. `Thread.external`, which today picks one of two hand-written functions, is the simplest case.

| Family | Nodes | Verdict | Why |
|---|---|---|---|
| Converted in E1 | the 13 primitives, `Union`/`Subtract`/`Intersect`, `Transform` | done | |
| Remaining closed-form primitives | `RoundCone`, `Cone`, `Pyramid`, `HexPrism`, `CutSphere`, `Octahedron` | **clean** | Pure expressions with `np.where` chains, so `select`s. `Octahedron` reuses a helper (`ir_oct_edge`). `Pyramid`'s swap is two `select`s. |
| `Thread` | `Thread` | **needs static mode** | `external` is static (two WGSL functions today) |
| `Sphere`, `Box`, `Slab` | | **clean** | Inline one-liners in `_emit`; convert to `leaf` |
| TPMS lattices | `Gyroid`, `GyroidShell`, `SchwarzP`, `SchwarzD`, `Lidinoid`, `Neovius`, `FischerKoch`, `SplitP` | **needs static mode** | The level sets are clean helpers. The body depends on `sheet`/`invert`/`coords`. `_map_coords` needs `acos` added to the vocabulary. |
| `CurvilinearGyroid` | | **needs static mode** | `mask` picks the fields; the `ir_gyroid_*` pieces are clean helpers |
| `GridLattice` | | **needs static mode** | `kind`/`coords`. Needs `fract` (NumPy: `q - floor(q)`, as now) |
| `FractalTree` | | **needs static mode** | Every field is static and the level loop is a Python loop, so it unrolls exactly as the emitter does now. It has no early exit. |
| `GizmoAxes` | | **needs static mode (light)** | A three-axis Python loop (unrolls) and an `ir_gizmo_arrow` helper. `references.py` imports the NumPy `_gizmo_arrow` (axis-indexed); its call site changes. |
| Domain maps | `Twist`, `Shear`, `Tile`, `PatternLinear`, `PatternGrid`, `PatternCircular` | **clean (`Twist` needs static mode)** | `point_map`s. They need an `ir_round` helper (C rounding), `normalize`, and `Twist`'s static axis. `Tile`'s parameter tests become `select`s. |
| `Bend` | | **needs a helper kind** | A map that also rescales the child's distance (`child(q) * fac`). Add a `map_scale` kind returning `(q, fac)`. |
| `Shell` | | **needs a helper kind** | A function of the child's distance (`abs(d) - half`). A one-child `blend`-like kind. |
| `Roughen` | | **needs a runtime loop** | The octave count is a *parameter*, so it's a runtime loop count on the GPU. Needs `loop(n, body)` emitting a WGSL `for`, or a cap with a mask. The noise and hash are clean helpers. |
| `Union`/`Subtract`/`Intersect` | | done | |
| `Finish` | | **stay hand-written** | Many child evaluations at shifted points, static `method` branches, and on the CPU it evaluates only the points near the surface (`near.any()` subsets), a speed-up a traced `select` would lose. Possible later as a static-mode formula with the CPU subsetting kept outside, but not worth it in E2. |
| `GridSDF` | | **stay hand-written** | Reads the grid from the parameter buffer with integer indexing and trilinear lookups |
| `PointSet`, `FluidSet` | | **stay hand-written** | Loops over buffer data (spatial hash cells), an order-dependent fold, early `continue`s |
| `FieldThickness`, `FieldBlend` | | **stay hand-written (the lookup)** | `ir_volume` samples a buffer. The arithmetic around it could use formulas (it already calls the generated `ir_rotate`). |
| `Displace` | | **stay hand-written** | Height-map buffer lookups, three mappings; its own module (`displace.py`) |
| `SectionSolid` | | **stay hand-written** | Its own 1300-line emitter and NumPy twin in `sections.py`, table-driven |
| `Custom` | | E3 | See below |

In all, 57 node classes:

- 17 converted in E1.
- 31 more convert in E2: 9 cleanly as they stand (the six primitives, `Sphere`, `Box`, `Slab`), the rest with static mode or one small extra kind.
- 8 stay hand-written: the seven buffer readers and `Finish`, as the plan predicted.
- `Custom` is E3.

## Progress (14 December 2026)

E2.1 to E2.5 are done. `numpy_eval.py` and `wgsl_emit.py` now hold only the nodes the table marks "stay hand-written", `Roughen`'s loop and `Custom`.

| Step | Nodes | NumPy against the hand-written code | NumPy time (2M points) |
|---|---|---|---|
| E2.3 | the eight TPMS lattices, `CurvilinearGyroid`, `GridLattice` | bitwise equal: 362 configurations at 202,005 points | total -2.2%; worst row +9.5% (`SchwarzP`, 43.0 to 47.1 ms best, +4.1% median) |
| E2.4 | `Twist`, `Shear`, `Bend`, `Tile`, the three patterns, `Shell` | bitwise equal, except `Shear` | total -16.3%; one row over the 10% budget (below) |
| E2.5 | `GizmoAxes`, `FractalTree`, the noise `Roughen` and `Finish` call | bitwise equal | total -47.8%: `GizmoAxes` -28%, `FractalTree` -53%, `Roughen` (4 octaves) -49% |

Differences from the table above:

- **`Shear` is not bitwise equal.** The old NumPy was a BLAS `matmul`, whose rounding depends on the BLAS build. The formula writes the three sums out. Values differ by up to 1.3e-13 relative.
- **`Tile` on one infinite axis is 17% slower** (11.4 to 13.4 ms). The old code copied the points and rewrote one column; a `point_map` builds the point from three components. `Transform` has paid the same fixed cost since E1.
- **`Shear`'s six coefficients are wider than a `vec4`.** A formula with such a parameter takes it as a tuple of scalars and is traced per node, like a static-mode formula.
- **`Roughen` keeps its hand-written loop.** The octave count is a parameter, so the GPU loop count is set at run time. A capped, unrolled loop with a mask would evaluate every octave up to the cap on the GPU. The noise and hash are helpers (`ir_noise`, `ir_hash13`) that both loops call, so the arithmetic is still written once.
- **`ir_soft_abs` stays in the hand-written prelude** because `sections.py` calls it with a run-time width. `FractalTree`'s fold is traced inline.
- A vector of plain numbers (a static field such as a branch step) now traces as a constant.

E3 is done too: `CustomSDF.sdf_formula(self, p, k, *inputs)`, written with `fluidform.formula`, traced on every `custom_ir()` call (0.1 ms for a washer) so a changed attribute gives new text, with one NumPy function per instance so unchanged text is an unchanged node. `tan`, `asin`, `atan`, `log`, `sign`, `pow`, `step` and `smoothstep` joined the vocabulary for it.

The pipeline benchmark with lattices and operators added gives the same share groups, pipelines and shader modules as main, and images equal to the last bit.

## Estimates

**E2, convert the rest: about 5 to 6 days.**

| Piece | Days |
|---|---|
| Static mode: per-node tracing cached by `structural_key`, parameters from `P[b + o]`, statics as Python values; plus the `map_scale` and one-child kinds; `acos`, `fract`, `ir_round` | 1 |
| The remaining closed-form primitives, `Sphere`, `Box`, `Slab`, `Thread` | 0.5 |
| TPMS family, `CurvilinearGyroid`, `GridLattice` (with `_map_coords`) | 1 |
| Domain operators (`Twist`, `Shear`, `Bend`, `Tile`, the three patterns, `Shell`) | 1 to 1.5 |
| `FractalTree`, `GizmoAxes`, `Roughen` (the runtime loop) | 1 |
| The per-family timing and bitwise checks, the docs (`Docs/SDF_IR.md`, `DIRECT_SDF_TO_IR.md`), and deleting the dead hand-written text | 0.5 to 1 |

The risk is low per family: each conversion is checked bitwise against the hand-written NumPy and by the existing differential suites.

**E3, `CustomSDF` from one Python function: about 2 days.**

- A `Custom` formula is `fn(p, k, *inputs)`:
  - `k` is the parameter list: traced as `P[b + o + i]` for a Python-int index; in NumPy, the floats.
  - the inputs are child SDFs, traced as calls of the input functions the emitter already writes (`PFX_in0(q)`); in NumPy, `evaluate`.
- Traced per instance (with its own prefix), so a user's statics (a level count, say) work as in static mode.
- WGSL plus NumPy stay accepted.
- Most of the time goes to the error messages a user sees (a Python `if` on a point, an unsupported NumPy call), and to the Custom SDFs page.

## Recommendation

**Go**: convert the rest in 0.6 (E2), then E3.

- **One definition holds on both sides without giving anything up.** The NumPy results are bitwise identical to the hand-written reference. NumPy timing is within the 10% budget on every node, and 15% faster in total. The scene builds the same pipelines and shader count, and renders the same image to 6e-6.
- **The generated WGSL reads like the hand-written WGSL.** Named `let`s and helper calls keep it readable. A diff of the shader text still shows what changed.
- **The formulas are shorter than either hand-written version and need no NumPy idioms.** No `p[:, 0]`, `axis=1` or `np.where`, and nothing to keep in step: 19 NumPy functions and 18 WGSL functions became 19 formulas (16 node rules, `Transform`'s map, and 2 helpers).
- **The cost is small and contained:**
  - About 700 lines of tracer.
  - A `sys.setprofile` hook used only while tracing at import, to name the `let`s. If that's unwanted, an explicit `let("name", value)` would do the same.
  - Smooth booleans as `select` rather than `if` on the GPU, which the timing shows to be free.
- **What to watch in E2.**
  - Static mode is the one real piece of infrastructure left.
  - The runtime-count loop (`Roughen`) is the one construct that isn't a pure expression. Keep `Finish` and the buffer readers hand-written under the differential tests, as the plan says.
