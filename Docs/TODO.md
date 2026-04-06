⚠ This file is superseded. Use the new docs:
  • Pending features  → Docs/ROADMAP.md
  • Open bugs / debt  → Docs/BUGS.md
  • Completed work    → Docs/CHANGELOG.md
  • Test plan         → Docs/TESTING.md

@Claude When items are completed: move them to CHANGELOG.md, remove from ROADMAP.md / BUGS.md.
Update ARCHITECTURE.md when module structure changes.
────────────────────────────────────────────────────────────────────────────────
ARCHIVE (retained for reference — do not add new items here)
FluidForm – Improvement Roadmap
================================
Legend: [ ] pending  [x] done  [-] in progress

--------------------------------------------------------------------------------
HIGH PRIORITY
--------------------------------------------------------------------------------

SDF PRIMITIVES
  [x] IQ primitives set 1 — RoundedBox, Ellipsoid, HexPrism, Octahedron, RoundedCylinder, Link
  [x] IQ primitives set 2 — Cone (sdCappedCone), TriangularPrism, CutSphere, CutHollowSphere, SolidAngle
  [x] IQ primitives set 3 — RoundCone (tapered capsule), DeathStar (spherical cutout),
        Vesica (lens from two spheres); type_ids 26/27/28; 189 smoke tests pass
        (Pyramid2 omitted — existing _sdf_pyramid already uses the exact IQ formula)

FLUID / PARTICLE VISUALISATION
  [x] Wire up FluidSystem into Scene
  [x] Fluid particle metaballs (SDF smooth-union via spatial hash)
  [x] Auto-step fluid physics in render() loop
  [x] Fluid–obstacle coupling — fluid.obstacle = geometry_obj
  [ ] Interactive fluid controls in GUI: spawn particles at runtime, reset, pause/step buttons
  [ ] Fluid metaball SDF integration into ray march pipeline
        (FluidSystem.SDF() exists but not wired into render — currently billboard-only)

EXAMPLES REVIEW & CONSOLIDATION
  [x] Voxelizer showcase — Examples/example_voxelizer.py
  [x] Reduce and curate example set — 21 → 13 kept, 8 moved to Archive/
  [x] Add module docstrings to all kept examples
  [x] Write Examples/README.md with quickstart and example index per category
  [x] Verify all 14 kept examples run correctly with current API
        (syntax + AST clean; material property access verified; dynamic_spheres + voxelizer compile-tested)

SMOKE TESTS
  [x] SDF value correctness tests — test_sdf_primitives.py (all primitives, 165 pass)
  [x] Wire ALL primitives into sync_objects_to_gpu + evaluate_primitive dispatch
        Full type ID map: 0=Box, 1=Sphere, 2=Cylinder, 3=Gyroid, 4=SchwarzP, 5=SchwarzD,
        6=GridLattice, 7=Lidinoid, 8=Neovius, 9=Thread, 10=Torus, 11=Capsule, 12=Cone,
        13=Helix, 14=Pipe, 15=Pyramid, 16=RoundedBox, 17=Ellipsoid, 18=HexPrism,
        19=Octahedron, 20=RoundedCylinder, 21=Link, 22=TriangularPrism, 23=CutSphere,
        24=CutHollowSphere, 25=SolidAngle

--------------------------------------------------------------------------------
MEDIUM PRIORITY
--------------------------------------------------------------------------------

RENDERING IMPROVEMENTS
  [x] SSAO (Screen-Space Ambient Occlusion) — render_ssao() kernel post-processes
        render_standard_opaque/glass; shoots 16 hemisphere rays per hit pixel;
        evaluates scene_sdf_with_id_bvh; darkens pixels by (1 - occ * strength).
        Gram-Schmidt tangent frame per pixel; surface bias n*0.02 avoids self-hit.
        Raster mode only (RT handles AO natively). API: scene.ssao_enabled,
        scene.ssao_radius (default 0.3), scene.ssao_strength (default 0.8).
  [ ] Image-Based Lighting (IBL) — load an HDRI and sample for env specular/diffuse
  [x] Depth of Field — thin-lens model using vis_depth G-buffer
        RT mode: true thin-lens sampling in render_raytrace_sample (aperture disk +
        focal-plane convergence). Raster mode: screen-space CoC gather (Vogel-disk
        16 samples) post-process in _apply_dof_blur → pixels_dof.
        API: scene.dof_enabled = True; scene.focal_distance = 8.0; scene.aperture = 0.05
  [x] Implement oob_mode clipping in render_visibility GPU kernel
        Uses sd_box / sd_cylinder to max() the scene SDF against the build-volume
        exterior when oob_mode == 0, preventing out-of-bounds geometry hits.
  [ ] RT mode: multi-importance sampling (MIS) — balance BSDF and light sampling
  [ ] RT mode: volumetric scattering — fog / participating media for glass objects
  [ ] RT mode: denoiser — OIDN or SVGF temporal denoiser for faster convergence

  [x] RT mode: adaptive sampling — Welford online variance (rt_m2 field) + convergence
        mask (rt_converged field). render_raytrace_sample skips rt_converged pixels at
        stride=1. _rt_mark_converged() scanned every 8 full-res frames; marks pixels
        where max(variance_R, variance_G, variance_B) < rt_adaptive_threshold (default 0.001).
        All buffers cleared in _rt_clear(). API: scene.rt_adaptive_threshold = 0.001
        Expected gain: 3–10× throughput on scenes with large uniform regions.

  [ ] RT mode: dynamic scene support — currently sync_objects_to_gpu() + scene changes
        clear the RT accumulation buffer, which is correct, but there is no path-traced
        mode for animated/interactive geometry (orbit_mode fires one raster sample per
        step; non-orbit movement falls back to the rasteriser entirely).
        Approach:
          • Detect that the scene content (not just camera) has changed via a
            scene_dirty flag set by sync_objects_to_gpu()
          • On scene_dirty: clear rt_accum, recompile BVH, fire a single low-sample
            RT frame (e.g. 1–4 samples, stride=4) for immediate feedback
          • Accumulate progressively while the scene is held static between updates
          • For smooth animations (per-frame sync_objects_to_gpu() calls), add a
            "RT animation mode": fixed low sample budget per frame (e.g. 4 spp),
            no accumulation reset between frames — gives a noisy but responsive
            preview that avoids the rasteriser fallback
          • Long-term: temporal reprojection to reuse samples from the previous frame
            on pixels whose world-space geometry hasn't moved

ADAPTIVE GEOMETRY
  [ ] Adaptive LOD for lattice infills — coarser SDF far from camera, fine near camera
  [x] Feature-adaptive hit threshold in render_visibility.
        hit_eps = min(last_d * 0.5, 0.001) where last_d is the SDF value from the
        previous step — a natural proxy for local feature size.
        Open space / large surfaces: last_d large → eps = 0.001 (original, no regression).
        Thin TPMS channels: last_d small → eps shrinks → no false early exit → no rings.
        Very close geometry: last_d → 0 → extra precision automatically.
        Distance-proportional (d_total * k) was rejected: causes concentric ring artefacts
        because all pixels at the same camera distance share the same loose threshold.

GEOMETRY ADDITIONS
  [x] Smooth boolean blend radius per object pair (smooth_union, smooth_subtraction)
        Already implemented: union(other, k=0.0), subtraction(other, k=0.0),
        intersection(other, k=0.0) each accept a per-call blend radius k.
        csg_k stored on the object; smooth_union/@ti.func uses polynomial smin.
  [ ] Displacement map support — sample a texture/field to offset surface normals
  [x] Additional TPMS types: FischerKoch (type_id 29), SplitP (type_id 30),
        GyroidShell (type_id 31) — Python classes in Infills.py, GPU helpers +
        evaluate_primitive dispatch in SceneRenderer.py
  [x] SDF tiling / instancing — GeometryObject.tile(period_x, period_y, period_z,
        count_x, count_y, count_z); domain repetition via fract/clamp; O(1) cost
        regardless of copy count; infinite or bounded repetition supported
  [ ] Pipe network builder — connect Pipe primitives at joints automatically

EXPORT / SLICING
  [x] STL export resolution control exposed via API
        MarchingCubes.export_sdf_to_stl(scene, filename, resolution=128)
        resolution kwarg now documented: 64/128/256/512 for draft→very high quality
  [x] Multi-material STL export — separate mesh per material
        MarchingCubes.export_multi_material_stl(scene, base_filename, resolution=128)
        Groups objects by material colour, writes one STL per group
  [x] Slice-to-PNG export — SceneVoxelizer.to_slice_png(output_dir, axis, resolution,
        colormap); exports one PNG per layer; 'material' (RGBA per-object colour) or
        'solid' (greyscale mask); uses Pillow; requires voxelize() first
  [ ] STEP / BREP export investigation (via CadQuery)

--------------------------------------------------------------------------------
LOWER PRIORITY
--------------------------------------------------------------------------------

SCENE MANAGEMENT
  [x] Scene serialisation to JSON — fluidform/SceneIO.py: save_scene(scene, path)
        / load_scene(path); saves build volume, camera, lights, all primitive +
        TPMS objects with materials and CSG relationships; skips FluidSystem /
        MeshObject / PointCloud with warning; round-trip tested
  [x] Undo/redo stack for interactive sessions
        UndoStack class (max 32 levels): push()/undo()/redo() + can_undo/can_redo.
        Scene.push_undo_state() snapshots all serialisable object attrs + materials
        via _snapshot_state() (reuses SceneIO._PRIMITIVE_ATTRS).
        Scene._restore_state() applies in-place, calls sync_objects_to_gpu() + BVH
        rebuild + rt_clear(). Keyboard: 'z' = undo, 'y' = redo. Initial state seeded
        in __init__. MeshObject/FluidSystem/PointCloud stored as None (skipped).
  [ ] BUG: Undo snapshots omit CSG state — _snapshot_state() does not capture
        csg_type, csg_k, or csg_other (unlike _serialise_obj which stores all three).
        Undo on a scene with boolean operations restores geometry params but leaves
        CSG relationships frozen at their current values — silent data corruption.
        Fix: add csg_type/csg_k/csg_other sub-snapshot to _snapshot_state, restore
        in _restore_state (mirror the _serialise_obj / _apply_material pattern).
  [ ] Live material editor — tweak albedo/roughness/metallic sliders at runtime
  [x] Object picker — click pixel → identify hit object_id → highlight in GUI
        Ctrl+click fires camera.pick_callback → Scene.pick_object_at(norm_x, norm_y).
        Reads vis_id G-buffer; identifies matching self.objects[obj_id]; prints info.
        GPU highlight: _apply_highlight_overlay() reads pixels_accum → pixels_dof with
        warm-yellow 50% tint on selected pixels. Press 'x' to deselect.
        API: scene.picked_object, scene.picked_object_id, scene.clear_pick()

COMPLETE EXISTING STUBS
  [ ] Field.py — expose field influence strength in GUI slider
  [ ] FluidSystem particle→SDF export for printing (freeze a fluid shape)

TECHNICAL DEBT
  [x] Add type annotations to GeometryObject public API
        __init__, union/subtraction/intersection, surface_roughen annotated;
        used TYPE_CHECKING guard to avoid conflict with Taichi's eager annotation
        inspection on @ti.func methods
  [x] Wire new IQ primitives into evaluate_primitive() dispatch — DONE (all 26 types)
  [x] Torus, Helix, Capsule, Pyramid — added to sync_objects_to_gpu (type_id 10/11/13/15)
  [ ] Dead code: isinstance(current, ti.lang.matrix.VectorType) in _restore_state is
        always False — ti.lang.matrix.VectorType is a type-declaration object, not the
        type of a runtime ti.Vector instance. Falls through to the __len__ branch which
        handles it correctly. Remove the dead branch or replace with
        isinstance(current, ti.lang.matrix.Matrix).
  [ ] Misleading SSAO comment: render_ssao labels r1 = ti.random() as "cosine
        elevation" implying cosine-weighted sampling. This is uniform hemisphere
        sampling (r1 is the cosine of the polar angle, drawn uniformly). Fix comment.
  [ ] Unreachable clamp in render_ssao: `if ao_factor < 0.0: ao_factor = 0.0` can
        never trigger — strength is clamped to [0,1] in _update_uniforms and
        occluded/16 ∈ [0,1], so ao_factor ≥ 0 always. Remove.
  [ ] UndoStack.push evicts via list.pop(0) — O(N) head removal. With max_depth=32
        negligible, but collections.deque(maxlen=32) would eliminate the cap/evict
        logic entirely and be semantically clearer.
  [ ] undo()/redo() access private _undo_stack._index directly in print statements.
        Expose a current_index property on UndoStack, or simplify the log message.
  [ ] _snapshot_state imports from fluidform.SceneIO inside the method body (called
        on every push_undo_state). Python caches module imports so no runtime cost,
        but it reads as lazy/conditional. Move to module-level import.
  [ ] last_d epsilon comment says "true SDF value (before lod_min clamping)" but d
        at that point has already been modified by apply_slicing() and build-volume
        BV clamping. Near an active slice plane last_d can be artificially small,
        tightening hit_eps unnecessarily. Update comment to reflect this.
