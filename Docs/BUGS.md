# FluidForm — Open Bugs and Known Issues

Bugs extracted from TODO.md / code review. Close each item by fixing the code,
adding a regression test, and moving the entry to CHANGELOG.md.

---

## Critical

**[BUG-01] Undo snapshots omit CSG state**
`SceneRenderer._snapshot_state()` does not capture `csg_type`, `csg_k`, or `csg_other`.
Compare with `SceneIO._serialise_obj()` which stores all three.
An undo on any scene with boolean operations restores geometry params but leaves
CSG relationships frozen at their post-mutation values — silent data corruption.

*Fix:* add `csg_type`/`csg_k`/`csg_other` sub-snapshot to `_snapshot_state`;
restore in `_restore_state` (mirror the `_serialise_obj` / `_apply_material` pattern in SceneIO.py).
*Regression test:* `Tests/test_scene_undo.py` — CSG state round-trip case.

---

## Minor / Code Quality

**[BUG-02] Dead isinstance branch in `_restore_state`**
`isinstance(current, ti.lang.matrix.VectorType)` is always `False` at runtime.
`ti.lang.matrix.VectorType` is a type-declaration object, not the runtime type of
a `ti.Vector(...)` instance. The check passes through to the `__len__` branch
which handles it correctly — so behaviour is right, but the dead branch is
confusing. Remove it or replace with `isinstance(current, ti.lang.matrix.Matrix)`.

**[BUG-03] Misleading SSAO hemisphere sampling comment**
In `render_ssao`, `r1 = ti.random()` is labelled `# cosine elevation in [0,1]`.
This is **uniform** hemisphere sampling (r1 = cosine of polar angle, drawn uniformly).
Cosine-weighted sampling would require `r1 = ti.sqrt(ti.random())`.
Fix the comment; sampling is still valid SSAO.

**[BUG-04] Unreachable `ao_factor` clamp in `render_ssao`**
`if ao_factor < 0.0: ao_factor = 0.0` cannot trigger because `strength` is
clamped to `[0, 1]` in `_update_uniforms` and `occluded / 16 ∈ [0, 1]`.
Remove the dead branch.

**[BUG-05] `last_d` comment inaccurate in `render_visibility`**
Comment says "true SDF value (before lod_min clamping)" but `d` at that point
has already been modified by `apply_slicing()` and the build-volume BV clamp.
Near an active slice plane `last_d` can be artificially small, tightening
`hit_eps` unnecessarily. Update comment to reflect all modifiers applied to `d`.

---

## Technical Debt (not runtime bugs)

**[TD-01] `UndoStack.push` uses `list.pop(0)` for eviction**
O(N) head removal; negligible at max_depth=32 but `collections.deque(maxlen=32)`
would eliminate the manual cap/evict logic.

**[TD-02] Private `_index` accessed externally in `undo()`/`redo()` print**
`self._undo_stack._index` bypasses encapsulation. Add a `current_index` property
to `UndoStack` or simplify the log message.

**[TD-03] In-method import in `_snapshot_state`**
`from fluidform.SceneIO import ...` inside the method body is called on every
`push_undo_state()`. Python caches it (no runtime cost) but reads as
conditional/lazy. Move to module-level import.
