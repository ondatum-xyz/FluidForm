> **Archived.** Kept as a historical record; module names and line numbers refer to the code as of its date.

# Brief: Phase 20 — Incremental BVH Refit for Per-Frame Fluid Scenes

**Repo:** `GibbinsJosh/FluidForm`
**Roadmap entry:** `Docs/ROADMAP.md`, Phase 20 (marked "Highest measured impact in this plan")

## Why this exists

Phase 17 profiling (`Tests/bench/profile_phase17.py`, results recorded in `Docs/ROADMAP.md` Phase 17) measured `_build_bvh`'s cost scaling ~linearly with total scene object count:

| Objects | Rebuild time |
|---|---|
| 2 | 1.2 ms |
| 10 | 6.4 ms |
| 50 | 31.3 ms |
| 200 | 122 ms |

`_build_bvh` reruns **unconditionally every frame** whenever a `FluidSystem` is present and unpaused — regardless of how many *other* objects actually moved. At 50 static objects (a plausible print-bed-plus-fixtures scene), that's 31 ms of pure rebuild overhead against a 33 ms budget for 30 fps, before any rendering happens. This is the single highest-ROI item identified in the SDF-tree optimization pass — higher than the AO/shadow analytic-fallback fix (Phase 19, +9% measured) or the bake-time work (Phase 21, only affects editing responsiveness, not steady frame rate).

## The problem, precisely

`_build_bvh` (`fluidform/scene_renderer.py:2044-2105`) is a full Python-side recursive sort-and-split over **every** scene object:

```python
def _build_bvh(self):
    if not self._bvh_dirty:
        return
    ...
    obj_aabbs = []
    for i, obj in enumerate(self.objects):
        if isinstance(obj, FluidSystem):
            # AABB from live particle positions (numpy min/max over obj.pos)
            ...
        else:
            # static AABB from obj.center +/- obj.bounds (or radius)
            ...
    self.temp_nodes = []
    root_idx = self._build_bvh_recursive(obj_aabbs)   # <-- full re-sort of ALL objects
    ...
```

`_build_bvh_recursive` (`SceneRenderer.py:2107-2140`) recursively picks the longest axis, `items.sort()`s by that axis, and splits at the median — for every internal node, every call, regardless of whether the static objects' bounds changed at all.

The trigger: `render()` (`SceneRenderer.py:5110-5137`) does

```python
def render(self, t=0.0, camera=None):
    ...
    self._build_bvh()          # line 5114 — rebuilds using LAST frame's dirty flag
    self._ensure_grid_clean()  # line 5116
    ...
    if self.fluid_systems and not self.fluid_paused:
        physics_dt = min(dt, 1.0/30.0) * self.fluid_speed
        for fs in self.fluid_systems:
            fs.update(physics_dt)
        self._bvh_dirty = True   # line 5137 — dirties for the NEXT frame's rebuild
```

Note the one-frame lag: `_build_bvh()` at line 5114 rebuilds based on `_bvh_dirty` set at the *end of the previous* frame (line 5137). Preserve this sequencing (or if you change it, call it out explicitly) — it's existing, working behavior, not obviously a bug.

## What "refit in place" means here

For the common case — only the `FluidSystem` leaf's AABB changed since the last frame, no object was added/removed/resized — we want to:
1. Recompute just that one leaf's AABB (already done, `SceneRenderer.py:2060-2079`, via `obj.pos.to_numpy()` min/max + inflate).
2. Walk from that leaf up to the root, recomputing each ancestor's `min`/`max` as the union of its two children's current bounds.
3. Skip the sort/split/rebuild entirely.

**Important gotcha found during investigation:** the current BVH node representation (`self.bvh_nodes` GPU struct field, populated from `self.temp_nodes` Python dicts with keys `min`/`max`/`left`/`right`/`id`) has **no parent pointers**. `_build_bvh_recursive` builds top-down and only stores child indices. To refit bottom-up from a leaf, you need one of:
- Add a `parent` index to the node struct/dict, populated during `_build_bvh_recursive`'s construction (cheap, do it once per real rebuild).
- Or, since there's realistically only ever one (or a small, fixed number of) `FluidSystem` per scene, walk the tree once after a real rebuild to cache the ancestor-chain (list of node indices from fluid leaf to root) as a Python list on `self`, and reuse that list for refits until the next real rebuild invalidates it.

Either is fine — pick whichever is less invasive to the existing `temp_nodes`/`bvh_nodes` flattening code.

## Correctness invariant to preserve

Fall back to the existing full `_build_bvh_recursive` rebuild whenever **anything other than a `FluidSystem`'s particle positions** changes — i.e. any non-fluid object added, removed, or with mutated `center`/`bounds`/`radius`, or a fluid object added/removed. The existing `_bvh_dirty` flag doesn't currently distinguish "fluid moved" from "topology changed" — you'll likely need a second, more specific flag (e.g. `_bvh_topology_dirty`) set wherever `sync_objects_to_gpu()` currently sets `_bvh_dirty` (multiple call sites — grep `self._bvh_dirty` across `SceneRenderer.py`), while the fluid-physics-step path (line 5137) sets only the lighter "AABBs of existing fluid leaves changed" signal that permits a refit.

## Tests that already exist and must keep passing

- `Tests/test_fluid_sdf.py` — H3 (`BVH AABB encompasses particle cloud`) and H4 (`_bvh_dirty set after fluid physics step`) directly exercise this path. H4 in particular checks `_bvh_dirty` semantics — you may need to adjust or extend it once a second flag exists, but don't break its intent (verifying the BVH tracks live particle positions).
- `Tests/test_scene_sdf.py::test_bvh_agrees_with_linear_scan` — BVH-vs-linear-scan agreement; a refit must produce numerically identical AABBs to a full rebuild for the same particle positions, or this will catch drift.
- `Tests/bench/bench_risc_voxel_path.py` — general grid/BVH sanity; not fluid-specific but exercises `_build_bvh` timing (`bench_bake_time` warms it up).

Run via `Tests/run_tests.py fluid_sdf scene_sdf` (note: `bench_risc_voxel_path.py` isn't registered in `run_tests.py`'s `SUITES` list — run it directly with `python Tests/bench/bench_risc_voxel_path.py`).

## Suggested new test

Add a benchmark (in `Tests/bench/bench_risc_voxel_path.py` or a new `Tests/bench/profile_phase20.py` following the pattern of `Tests/bench/profile_phase17.py`) that:
1. Builds a scene with N static objects (vary N: 2, 10, 50, 200 — matching Phase 17's measurements) + one `FluidSystem`.
2. Times `_build_bvh()` cost per simulated frame (dirty-and-call in a loop, particle positions changing each iteration) before and after the refit change.
3. Asserts the refit path is meaningfully faster at N≥10 (e.g. `<20%` of the full-rebuild time) — this is the actual deliverable metric for Phase 20.
4. Asserts numerical agreement: refit-computed root AABB matches a from-scratch `_build_bvh_recursive` rebuild's root AABB for the same object/particle state (bounds equal within float tolerance).

## Environment notes

Development/testing may run without a GPU present — Taichi falls back to its CPU (`x64`) backend automatically (`ti.init(arch=ti.gpu, ...)` in `main.py` and most test files degrades gracefully). If dependencies aren't preinstalled: `pip install taichi==1.7.4 trimesh scikit-image scipy imageio pillow networkx colorama` (matching `requirements.txt`; newer transitive versions have been used without issue). `python Tests/run_tests.py --list` shows all registered suites; `Docs/TESTING.md` documents the `ti.init(arch=ti.cpu)`-once-per-process rule for test files.

## Out of scope for this pickup

Don't touch Phase 19 (AO/shadow analytic fallback) or Phase 21 (coarse bake) — separate, lower-priority items in the same ROADMAP section. Don't reintroduce the sparse SDF grid (Phase 18 notes it was deliberately reverted; out of scope here).
