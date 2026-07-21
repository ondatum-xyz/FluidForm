# FluidForm — Performance Session Brief

**Purpose:** briefing document for a new session whose goal is identifying and tackling
performance optimizations in the renderer. Written 2026-07-20 after auditing the docs,
changelog, benchmark suite, and `fluidform/SceneRenderer.py` against each other. Everything
below is grounded in what the code actually does today, verified by running it — not by
trusting `Docs/ROADMAP.md` / `Docs/ARCHITECTURE.md`, which have drifted from the code (see
§1). Start here rather than re-deriving this from scratch.

---

## 0. TL;DR — priority queue

1. **Fix the broken benchmark before touching anything else** (§2). `Tests/bench_risc_voxel_path.py`
   currently throws `AssertionError` on the second test. Until it's green, there's no reliable way
   to measure whether any change you make helps or hurts.
2. **Reconcile the docs with the code** (§1). ROADMAP.md and CHANGELOG.md describe a sparse SDF
   grid (Phase 9) that was ripped out five commits later. A session that plans work off those docs
   will target work that's already been tried and reverted.
3. **Wire up real profiling** (§5) before guessing at hot spots. Taichi ships `ti.profiler`
   (kernel-level GPU timing) and it is not used anywhere in this repo — every existing perf
   comment is based on reasoning about the code, not measurement.
4. Then work the ranked candidate list in §4.

---

## 1. Docs vs. code: what's actually true right now

Three docs (`Docs/ROADMAP.md`, `Docs/ARCHITECTURE.md`, `Docs/CHANGELOG.md`) describe a "RISC
Optimisation Overhaul" in 16 phases, goal: *"collapse the live 30-way analytic SDF dispatch into
a single voxel field... compile time drops ~50–70%"* (ROADMAP.md:14-18). Phases 1–8, 10–16 are
implemented as described. **Phase 9 is not** — it was reverted:

- `ROADMAP.md` Phase 9 (line 146) and `CHANGELOG.md`'s Phase 9 entry (line 337) both describe a
  narrow-band sparse grid via `ti.root.pointer(ti.ijk,(32,32,32)).dense(ti.ijk,(8,8,8))`, a
  two-pass bake, and fields `sdf_coarse` / `_sdf_block` / `_narrow_band_world` / `_BLOCK_SIZE`.
- Commit `a1a52f8` ("fix(renderer): restore PBR shading as default, drop sparse grid",
  2026-04-18) removed all of it. Message: *"pointer SNodes are unsupported on Metal/CPU
  backends... replaced with a plain dense 256³ field."* None of those field names exist in
  `fluidform/SceneRenderer.py` today (verified: zero grep hits).
- `ARCHITECTURE.md`'s Storage section (line ~455) actually **does** reflect the current dense-grid
  reality correctly — it just directly contradicts the Phase 9 section 70 lines earlier in the
  same repo. Nobody reconciled the two.
- `ARCHITECTURE.md`'s `lod_min` step-multiplier constant is also stale: it says `0.0015`, current
  tuned value (same commit, `a1a52f8`) is `0.0008`.
- `Docs/BUGS.md` says "no bugs outstanding" / "all resolved" in all three sections — it predates
  the revert and the items below, so don't take its all-clear at face value.

**Also undocumented entirely:** four perf-tagged code comments say **"Apr 2026 perf package"**
(`SceneRenderer.py:603, 4489, 4597, 5227`) — RT max bounces cut 8→3, Russian-roulette threshold
lowered 3→1, a new cheap `render_raytrace_motion` preview kernel, stride-aware motion mode. None
of this appears in `CHANGELOG.md`. It's real, it's in `main`, it's just not written down anywhere
except inline comments.

**Action for the new session:** don't plan work by reading ROADMAP.md's phase checklist at face
value. Cross-check any claim against the actual field/method it names before relying on it (this
matches the general "verify before recommending" discipline — a memory or doc that names a
function is a claim it existed *when written*, not proof it exists now). Consider updating
ROADMAP/CHANGELOG/ARCHITECTURE to mark Phase 9 reverted and fold in the "Apr 2026 perf package"
as its own documented entry — cheap, and stops the next session from repeating this audit.

---

## 2. Fix the benchmark first

`Tests/bench_risc_voxel_path.py` is meant to be the perf/correctness gate for the voxel-grid
path. Run today, it fails immediately:

```
[test_auto_enable_all_bakeable]
  PASS
[test_auto_disable_with_non_bakeable]
AssertionError: Expected use_sdf_cache=0 with RefPlane, got 1
```

That's a *different* assertion than the ones referencing deleted Phase 9 fields
(`scene.sdf_coarse`, `scene._narrow_band_world`, `scene._BLOCK_SIZE` — also present further down
in the same file and also broken, per source inspection) — the file fails before it even reaches
those. Either the auto-disable-on-non-bakeable-object logic in `sync_objects_to_gpu` regressed, or
this specific test's fixture is stale. Diagnose which, fix or delete the Phase 9-only tests
(`test_phase9_coarse_populated`, `test_phase9_sparse_activation_ratio`,
`bench_phase9_memory_estimate`), and get `bench_bake_time()` (the actual timed benchmark —
asserts `scene.bake_sdf_grid()` completes in < 30s, prints ms) running clean. This is your
baseline instrument; every other item in this brief should be measured against it (or an
equivalent headless render-timing harness) before/after.

---

## 3. Current architecture snapshot (verified against live code)

- **BVH** — `scene_sdf_with_id_bvh` (`SceneRenderer.py:3194`), stack-based, fixed depth 16,
  median-split-along-longest-axis build (`_build_bvh` at line 2044, split heuristic at 2122).
  Falls back to O(N) linear scan when `num_bvh_nodes == 0`. Rebuild is gated by `_bvh_dirty`
  (no-op on unchanged scenes).
- **SDF cache grid** — plain dense `ti.field(f32, shape=(256,256,256))`, ~64 MB
  (`SceneRenderer.py:827-834`). `use_sdf_cache` (default 0, line 819) is flipped per render mode
  by `_default_cache_for_mode()` (line 2295): **ON by default in Standard mode** (cache is "a big
  perf win for dense lattices" per the docstring), **OFF by default in Ray Trace mode** (cache
  causes visibly fuzzy reflections/refractions on trilinear-rounded edges). `bake_sdf_grid`
  (line 880) is a single dense pass — no coarse/narrow-band tiering.
- **Grid-vs-analytic branch** — reintroduced, not "unconditional" as ROADMAP's Phase 6 claims.
  Verified 3 call sites (`SceneRenderer.py:3298, 3445, 4365`) of the pattern:
  ```python
  use_grid = self.use_sdf_cache[None]   # hoisted once per kernel
  ...
  if use_grid == 1:
      d = self.sample_sdf_grid(p)
  if has_analytic == 1 or use_grid == 0:
      d_a, obj_a = self.scene_sdf_with_id_bvh(p, show_refs, d_total)
      ...
  ```
  This is a deliberate, reasonable optimization (skip 8 texture reads/step on analytic-only
  scenes — commit `9168564`) but it structurally reintroduces the dual-path branch Phase 6 was
  built to remove, just spelled with a local var instead of `self.use_sdf_cache`.
  **The regression gate meant to catch this doesn't**: `test_phase6_primary_path_is_grid`
  (`Tests/test_shading_compile_perf.py:281`) does a literal string search for
  `"if self.use_sdf_cache"` and passes because the new code says `if use_grid == 1` instead. The
  test still runs and still reports green; it just isn't checking the invariant it claims to
  anymore. Worth fixing (change the check to look for `use_sdf_cache[None]` reads generally, or
  just retire the test and document the intentional trade-off) so nobody trusts a false-green
  signal.
- **LOD** — `lod_enabled`/`lod_factor`/`lod_near`/`lod_far` fields (`SceneRenderer.py:663-670`,
  defaults off/0.5/5.0/50.0), applied inside `evaluate_primitive` (line ~2927) to scale TPMS
  lattice period with camera distance. Opt-in (user-facing checkbox), off by default.
- **RT mode tuning ("Apr 2026 perf package")** — `rt_max_bounces` default cut 8→3
  (line ~607, "beyond bounce 3 most paths are RR-killed anyway"), Russian-roulette kill threshold
  lowered 3→1 (line ~4489), a dedicated cheap `render_raytrace_motion` kernel for camera-drag
  frames (1 bounce, no NEE/shadows, 128 vs 256 steps, no accumulation — line ~4597), and a
  stride-aware half-res motion-preview mode (line ~5227) with an inline tuning note ("bump to 2
  if the user reports it dipping below ~20 FPS on heavy scenes" — i.e. this was tuned by feel,
  not measurement; a good first target for §5's profiler).

None of this needs to be re-explained to yourself from scratch next session — it's accurate as of
this writing (2026-07-20, commit `c7efa6c`). Re-verify anything before relying on it if a lot of
renderer work has landed since.

---

## 4. Candidate optimizations, ranked

Ranked by (expected impact) vs. (risk of regressing correctness / re-treading a known dead end).
None of these are validated by measurement yet — that's the point of doing §5 first.

### High confidence, low risk
- **Fix `bench_risc_voxel_path.py`** (§2) — not itself a perf win, but blocks measuring everything
  else.
- **Retire or fix `test_phase6_primary_path_is_grid`'s false-green check** (§3) — not a perf win
  either, but a correctness-of-your-tooling issue: right now a regression here would go undetected.
- **Reconcile ROADMAP/ARCHITECTURE/CHANGELOG** (§1) — prevents wasted investigation cycles.

### Worth measuring
- **256³ dense grid is a fixed 64 MB world-space box regardless of scene size.** A scene with one
  small sphere bakes and samples the same 256³ volume as a scene that fills the whole build
  volume. Consider baking only the BVH-computed scene AABB (already computed for ray-marching
  bounds in `get_scene_bounds`, line ~3318) at the fixed 256³ resolution, rather than a
  fixed/larger world box — tighter fit, same memory, better effective resolution where geometry
  actually is. Check `grid_res`/grid origin logic before assuming this is free — may already be
  scene-fitted; verify rather than assume.
- **Compile time** — called out in `ARCHITECTURE.md` (accurately, per the code's own comments at
  `SceneRenderer.py:25-27, 42-49, 101-104`) as "the largest Taichi compile unit in the repo." The
  `SceneUniforms` struct consolidation already cut compile time once (comment at line 101-104
  claims this fixed "17 extra kernel parameters... causing long compile times"). Worth checking
  with Taichi's own compile-time reporting (or simple wall-clock around first-call) whether
  further specialization-count reduction (e.g. in `evaluate_primitive`'s 32-way
  `ti.static`-unrolled dispatch) is still a bottleneck, now that other Phase 6/9 work has changed
  the shape of the kernels.
- **RT motion-preview tuning** (§3, last bullet) — the stride/bounce/step choices were tuned "by
  feel" per the inline comment. A profiler-backed pass to confirm the 20 FPS floor is actually met
  on a representative heavy scene (dense lattice + glass + multiple lights) would either validate
  the existing numbers or find real headroom.
- **Grid-vs-analytic double evaluation** — when `has_analytic == 1` (scene has non-bakeable
  objects) *and* `use_grid == 1`, both the grid sample and the full BVH analytic march run every
  step (§3 code excerpt: both `if` blocks fire). For mixed bakeable+non-bakeable scenes this pays
  the full cost of both paths every step rather than the cheaper of the two. Worth checking how
  common this scene composition is in practice (a `MeshObject`/`FluidSystem`/`References` mixed
  with bakeable primitives) and whether an early-exit (skip the grid sample if the analytic hit is
  already closer, or vice versa, based on the previous step's winner) is worth the added branch.

### Known dead end — don't re-attempt without a new backend strategy
- **`ti.root.pointer` sparse/narrow-band grid.** Already tried (Phase 9), already reverted
  (`a1a52f8`) specifically because pointer SNodes aren't supported on Metal or CPU backends — the
  two backends this project actually ships on. If sparse storage is revisited, it needs a
  different mechanism that works on Metal/CPU (e.g. a coarse dense occupancy mask alongside the
  dense field, or CPU-side bounds-only baking) — not a retry of the same SNode approach.

---

## 5. Tooling: use Taichi's built-in profiler

`taichi.profiler` (kernel_profiler, scoped_profiler, memory_profiler) ships with the installed
Taichi version and is **not invoked anywhere in this repo** — every "expensive"/"optimization"
comment in `SceneRenderer.py` is reasoning-based, not measured. Before ranking further work,
wire up `ti.profiler.print_kernel_profiler_info()` (or the scoped profiler API) around a
representative render loop (reuse the headless `Scene(..., headless=True)` pattern already used
throughout `Tests/`) to get real per-kernel GPU time. This will either confirm the candidates in
§4 or redirect you to something not on this list — trust the measurement over this document.

A minimal headless timing harness pattern (matches what the test suite already does, e.g.
`Tests/goldens/harness.py`):

```python
import taichi as ti
ti.init(arch=ti.gpu, kernel_profiler=True)
from fluidform.SceneRenderer import Scene
# ... build scene, run N frames of render_visibility/render_standard_opaque/etc ...
ti.profiler.print_kernel_profiler_info()   # per-kernel min/max/avg ms, call count
```

Note the existing test suite always uses `ti.init(arch=ti.cpu, ...)` for portability/determinism
— for real perf numbers you want `arch=ti.gpu` (Metal on this machine) since that's what the
actual app runs.

---

## 6. Guardrails

- **Don't touch the uncommitted stash.** `git stash list` currently has an entry
  `"On risc/phase-1-foundation: risc-refactor-sketch: gutted SceneRenderer + IR-style
  GeometryObject init"` (removes 5,240 of ~5,965 lines from `SceneRenderer.py` — an abandoned
  experimental IR rewrite, never merged). It's not part of this brief and shouldn't be popped,
  applied, or treated as a starting point without the user explicitly asking for it — it's
  someone's in-progress work sitting in stash, not a decision that's been made.
- **Any perf change must keep the test suite green**, in particular:
  `pytest Tests/Renderer/test_standard_mode.py`, `Tests/test_wireframe_mode.py`,
  `Tests/test_rt_quality.py`, `Tests/test_goldens.py`, and `Tests/Renderer/test_mode_switching.py`
  (segfaults at the very end during PNG export in some of these are a pre-existing, unrelated
  Taichi field-allocation-exhaustion issue across many `Scene()` instances in one process — not
  something a perf change should be judged against, but don't let it mask a *new* failure earlier
  in the same run).
- **Golden-image regression suite** (`Tests/test_goldens.py`, `Tests/goldens/`) exists
  specifically to catch a perf change that quietly alters pixel output — run it after any change
  to the SDF grid, BVH, or shading kernels.
- Standard mode's cache-on-by-default and RT mode's cache-off-by-default (§3) are each tuned for
  a specific correctness/perf trade-off already explained in the code's own docstring
  (`_default_cache_for_mode`, line 2295) — don't flip either default without re-confirming the
  visual-quality reasoning still holds.
