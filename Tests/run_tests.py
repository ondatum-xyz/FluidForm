#!/usr/bin/env python3
"""
run_tests.py — CLI test runner for the FluidForm renderer test suite.

Executes each test module in its own subprocess so Taichi is initialised
fresh per suite (avoids arch/cache conflicts between modules).

This isolation isn't just convenience: it's the only reliable way to run the
full suite. Taichi 1.7.4 has no field-destruction API, so every `Scene()`
built in a process leaves its GPU allocations live until the process exits;
run enough of them in one process (i.e. `pytest Tests/` invoked directly
across multiple Taichi-touching modules) and it eventually segfaults inside
a kernel launch (issue #83). `pytest-forked` was tried as a fix and made
things worse -- os.fork() after a Metal GPU context is initialised
deadlocks silently instead. This script's subprocess-per-suite model (real
processes via `subprocess.run`, not fork) is the correct full-suite entry
point; `Tests/conftest.py` warns if a plain `pytest` invocation spans
multiple Taichi-touching modules, but can't prevent the crash.

Usage
-----
    # Run all suites
    python Tests/run_tests.py

    # Run specific suites by name (partial match OK)
    python Tests/run_tests.py sdf_primitives visibility_pass

    # List available suites
    python Tests/run_tests.py --list

    # Stop after first failing suite
    python Tests/run_tests.py --fail-fast

    # Verbose: show full stdout of every suite
    python Tests/run_tests.py --verbose

Exit code
---------
    0 — all suites passed
    1 — one or more suites failed or timed out
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Suite registry
# ---------------------------------------------------------------------------

# Optional "tags" on a suite, used by CI to pick what runs where:
#   slow       -- over ~40s locally; nightly CI only, not per-PR
#   gpu        -- runs on the GPU backend when there is one (ti.gpu/metal);
#                 hosted CI gets the CPU fallback, the self-hosted Metal job
#                 (.github/workflows/gpu-metal.yml) the real thing
#   needs_gpu  -- asserts on a real GPU backend (Metal/CUDA/Vulkan); hosted
#                 CI runners have none
#   macos      -- uses macOS-only APIs
#   timing     -- asserts on wall-clock/compile-time budgets, too noisy on
#                 shared CI runners
SUITE_TAGS = {"slow", "gpu", "needs_gpu", "macos", "timing"}

SUITES: list[dict] = [
    {
        "name":    "undo_stack",
        "file":    "test_undo_stack.py",
        "desc":    "Pure-Python UndoStack unit tests: push, eviction, undo/redo, can_undo/can_redo",
        "timeout": 10,
    },
    {
        "name":    "sdf_primitives",
        "file":    "test_sdf_primitives.py",
        "desc":    "Pure-Python SDF sign/distance correctness for all primitive types",
        "timeout": 60,
    },
    {
        "name":    "scene_sdf",
        "tags":    ["gpu"],
        "file":    "test_scene_sdf.py",
        "desc":    "GPU SDF dispatch, type_id coverage, BVH vs. linear-scan agreement",
        "timeout": 180,
    },
    {
        "name":    "sdf_ir",
        "file":    "test_sdf_ir.py",
        "desc":    "SDF IR prototype: NumPy/Taichi backends vs existing SDFs, compile cache, bounds, Lipschitz",
        "timeout": 120,
    },
    {
        "name":    "sdf_ir_routing",
        "file":    "test_sdf_ir_routing.py",
        "desc":    "SDF IR phase 2: GeometryObject operators build IR; same SDF as the closures",
        "timeout": 120,
    },
    {
        "name":    "sdf_ir_nodes",
        "file":    "test_sdf_ir_nodes.py",
        "desc":    "SDF IR: closed-form primitives and lattices as IR nodes, vs the class SDFs on NumPy/Taichi/WGSL, with sampled bounds and Lipschitz checks",
        "timeout": 300,
    },
    {
        "name":    "sdf_ir_domain",
        "file":    "test_sdf_ir_domain.py",
        "desc":    "SDF IR: bend, tile and the pattern operators as IR nodes, vs the closure path on NumPy/Taichi/WGSL, with sampled bounds and Lipschitz checks",
        "timeout": 300,
    },
    {
        "name":    "sdf_ir_sections",
        "file":    "test_sdf_ir_sections.py",
        "desc":    "SDF IR: EvolvingSection solids (Splitting, DiscSplitting, Maze, Transition, Chain, Fingering) as SectionSolid nodes (and SectionStrip), vs the library on NumPy/Taichi/WGSL, with sampled bounds",
        "timeout": 900,
    },
    {
        "name":    "sdf_ir_fractal",
        "file":    "test_sdf_ir_fractal.py",
        "desc":    "SDF IR: FractalManifold as a FractalTree node, vs the class SDF on NumPy/Taichi/WGSL, with sampled bounds and the Lipschitz constant",
        "timeout": 300,
    },
    {
        "name":    "sdf_ir_pointcloud",
        "file":    "test_sdf_ir_pointcloud.py",
        "desc":    "SDF IR: PointCloud as a PointSet node over a live Cloud: vs the class SDF on NumPy/Taichi/WGSL, edits without recompiles, WGSL refresh in a program and a scene, sampled bounds",
        "timeout": 300,
    },
    {
        "name":    "sdf_ir_references",
        "file":    "test_sdf_ir_references.py",
        "desc":    "SDF IR: RefPlane, RefLine, Gizmo and RefImage as IR trees (Slab, RoundCone, Box, GizmoAxes under a Transform), vs the class SDF on NumPy/Taichi/WGSL, with sampled bounds and Lipschitz checks",
        "timeout": 300,
    },
    {
        "name":    "geometry_evaluate",
        "file":    "test_geometry_evaluate.py",
        "desc":    "GeometryObject.evaluate(points): Taichi-free SDF sampling through the IR (NumPy, WGSL) vs the object's own Taichi .SDF; Native parts raise",
        "timeout": 300,
    },
    {
        "name":    "scene_sampling",
        "file":    "test_scene_sampling.py",
        "desc":    "scene_sampling.sample_grid: a Scene's SDF on a grid through the IR (NumPy, WGSL) vs the Taichi export kernel, unions/subtractions/disabled/reference objects; declines Native objects; mesh_scene unchanged",
        "timeout": 300,
    },
    {
        "name":    "mesh_voxelize_backends",
        "file":    "test_mesh_voxelize_backends.py",
        "desc":    "MeshObject band voxelisation without Taichi: WGSL passes vs the NumPy fallback vs trimesh's signed distance, and the GPU exact distance transform vs scipy's",
        "timeout": 300,
    },
    {
        "name":    "grid_ops",
        "file":    "test_grid_ops.py",
        "desc":    "grid_ops: the Scene's voxel-grid edits without Taichi kernels: GPU jump-flood re-distancing vs the NumPy fallback vs an analytic sphere, offset/shell/filters, booleans by world position, Scene edits end to end",
        "timeout": 300,
    },
    {
        "name":    "grid_store",
        "file":    "test_grid_store.py",
        "desc":    "GridStore: the scene's baked grid on the CPU (lazy read-back after a bake, edits write through to sdf_grid, versions), Scene edits keep both equal, the WGSL grid sampler vs scene_sampling.grid_values and Taichi's sample_sdf_grid, buffer re-upload only after a change (WGSL checks need wgpu)",
        "timeout": 300,
    },
    {
        "name":    "wgsl_path",
        "file":    "test_wgsl_path.py",
        "desc":    "WGSL path tracer (WgslScene.path_trace): background, seeded random streams and 1/sqrt(n) noise, global illumination from bounces, no bias against the committed Taichi goldens of plain opaque scenes (needs wgpu)",
        "timeout": 600,
    },
    {
        "name":    "wgsl_grid",
        "file":    "test_wgsl_grid.py",
        "desc":    "The scene's baked grid in the WGSL renderer: the grid leaf and both cache modes, the field vs Taichi's sampler, nearest-object materials and grid normals, path tracing vs the analytic scene and Taichi's grid render, edits without a recompile, device limits (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu"],
    },
    {
        "name":    "wgsl_editor",
        "file":    "test_wgsl_editor.py",
        "desc":    "The editor's view state in the WGSL renderer: slice and build-volume cuts, cut faces, the frame/floor/slice overlay vs Taichi's composite_overlays, occlusion, the picked object's tint, from_scene.editor (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu"],
    },
    {
        "name":    "wgsl_hdri",
        "file":    "test_wgsl_hdri.py",
        "desc":    "The HDRI environment in the WGSL renderer: the sky vs Scene.sample_hdri, path tracing vs Taichi with an HDRI, the session taking and dropping one (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu"],
    },
    {
        "name":    "wgsl_refs",
        "file":    "test_wgsl_refs.py",
        "desc":    "Visibility and the reference objects' colours in the WGSL renderer: disabled objects and hidden references, the Gizmo's axis colours and a RefImage's texture vs Taichi's path tracer (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu"],
    },
    {
        "name":    "wgpu_overlay",
        "file":    "test_wgpu_overlay.py",
        "desc":    "The controls panel's layer rasterised on wgpu vs the Taichi raster (byte for byte), re-raster only on change, clearing and resizing (needs wgpu)",
        "timeout": 300,
        "tags":    ["gpu"],
    },
    {
        "name":    "fluid_numpy",
        "file":    "test_fluid_numpy.py",
        "desc":    "FluidSystem's NumPy simulation vs the Taichi kernel (walls, IR obstacles, a Taichi-only obstacle), spawn/set/reset, the Taichi copy on and off, a fluid stepping in the WGSL window",
        "timeout": 900,
    },
    {
        "name":    "wgsl_viewer",
        "file":    "test_wgsl_viewer.py",
        "desc":    "The Scene's wgpu window with a stand-in OS window: SceneSync edits, the presented frame vs the display (8-bit truncation) under the panel, orbit/wheel/panel-scroll/Escape input, Ctrl+click picking, resizing, the backend choice (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu"],
    },
    {
        "name":    "wgsl_headless",
        "file":    "test_wgsl_headless.py",
        "desc":    "Headless scenes on the WGSL renderer: the backend choice, render() accumulating to render_image with no Taichi render kernel, a script's edits and res on the next frame, picking/show/start, the Taichi fallback for an unbounded direct_sdf part (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu"],
    },
    {
        "name":    "wgsl_bake",
        "file":    "test_wgsl_bake.py",
        "desc":    "direct_sdf (Native) parts baked into grids for the WGSL renderer: the field to a cell inside the box and a lower bound outside, a loose box tightened, swapped leaves under IR operators and a reused bake, the backend check, a path trace vs the composed shape, a get_material override baked as a paint vs Taichi (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu"],
    },
    {
        "name":    "wgsl_printability",
        "file":    "test_wgsl_printability.py",
        "desc":    "The Build tab's overhang and minimum-feature tints in the WGSL renderer: the plate isn't an overhang, per-pixel agreement with Taichi's overlay, thin walls magenta and gaps cyan, unprinted objects untouched, the window following the toggle (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu"],
    },
    {
        "name":    "wgsl_field",
        "file":    "test_wgsl_field.py",
        "desc":    "A Scene's point-cloud field off Taichi's renderer: field-driven lattices as FieldThickness/FieldBlend nodes on NumPy/Taichi/WGSL vs Scene.rendered_sdf, the Field tab (strength, influence) and update_field in the window, Show Volumetric's heat map, export sampling (needs wgpu)",
        "timeout": 900,
        "tags":    ["gpu"],
    },
    {
        "name":    "wgsl_progressive",
        "file":    "test_wgsl_progressive.py",
        "desc":    "WGSL path tracer's interactive loop: the 4/2/1 stride schedule, camera-move and scene-edit restarts, GPU accumulation and block display, convergence of the image, adaptive tile skipping and the idle state (needs wgpu)",
        "timeout": 600,
    },
    {
        "name":    "sdf_ir_fluid",
        "file":    "test_sdf_ir_fluid.py",
        "desc":    "SDF IR: FluidSystem as a FluidSet node over live particles, vs the class SDF (quirks included) on NumPy/Taichi/WGSL/Slang, refresh without recompile",
        "timeout": 600,
    },
    {
        "name":    "sdf_ir_slang",
        "file":    "test_sdf_ir_slang.py",
        "desc":    "SDF IR Slang backend: WGSL-to-Slang translation, every kind of IR tree compiled by slangpy (Metal) and evaluated against NumPy, point-cloud refresh (skips without slangpy and a target compiler)",
        "timeout": 1200,
    },
    {
        "name":    "direct_sdf_guide",
        "file":    "test_direct_sdf_guide.py",
        "desc":    "Docs/DIRECT_SDF_TO_IR.md run: a user direct_sdf class is Native, the composed equivalent is IR with the same field, subclass rules, bounds, WGSL/Slang refusal of Native",
        "timeout": 300,
    },
    {
        "name":    "sdf_ir_slang_targets",
        "file":    "test_sdf_ir_slang_targets.py",
        "desc":    "SDF IR Slang on every target: every IR tree and every scene kernel compiled to HLSL, GLSL, SPIR-V, CUDA, C++, Metal and WGSL with the compiler bundled in slangpy (no device; compile only)",
        "timeout": 900,
    },
    {
        "name":    "sdf_ir_slang_scene",
        "file":    "test_sdf_ir_slang_scene.py",
        "desc":    "SDF IR Slang scene tracer: SlangScene vs WgslScene on the field, primary rays (lists, BVH walk, relaxed), shading, shadows, glass and live edits (skips without slangpy and wgpu)",
        "timeout": 1200,
    },
    {
        "name":    "sdf_ir_render",
        "file":    "test_sdf_ir_render.py",
        "desc":    "SDF IR phase 3: IR bounds certify BVH leaves, twist/shear step guard (no tunnelling), rerouted CSG compositions, live edits without recompiles",
        "timeout": 300,
    },
    {
        "name":    "sdf_ir_wgsl",
        "file":    "test_sdf_ir_wgsl.py",
        "desc":    "SDF IR phase 4: WGSL emitter and wgpu runner vs NumPy reference, shared pipelines, sphere tracing vs a brute-force march (W2-W4 need the optional wgpu package)",
        "timeout": 300,
    },
    {
        "name":    "sdf_ir_wgsl_scene",
        "file":    "test_sdf_ir_wgsl_scene.py",
        "desc":    "SDF IR phase 4: multi-object WGSL scene: share groups, BVH, per-point twist guard, ray-aware culling vs a brute-force march and the Taichi renderer (needs wgpu)",
        "timeout": 600,
    },
    {
        "name":    "visibility_pass",
        "file":    "test_visibility_pass.py",
        "desc":    "G-buffer correctness: vis_id, vis_depth after ray-march pass",
        "timeout": 180,
    },
    {
        "name":    "shading_pass",
        "tags":    ["slow"],
        "file":    "test_shading_pass.py",
        "desc":    "Pixel-level shading: brightness, specular, alpha, emissivity",
        "timeout": 1200,  # measured 766s under load; 300s was never enough to finish (Sep 2026)
    },
    {
        "name":    "shading_compile_perf",
        "tags":    ["slow", "timing", "gpu"],
        "file":    "test_shading_compile_perf.py",
        "desc":    "Shading-kernel compile-time budget and static-analysis checks",
        "timeout": 600,
    },
    {
        "name":    "render_quality_tiers",
        "tags":    ["slow"],
        "file":    "test_render_quality_tiers.py",
        "desc":    "Unified render-quality slider (set_render_tier): tier state machine, cache defaults, PNG exports",
        "timeout": 600,
    },
    {
        "name":    "raytrace_mode",
        "tags":    ["slow"],
        "file":    "test_raytrace_mode.py",
        "desc":    "Ray Trace mode: accumulation, convergence, BSDF paths, ACES tonemap, PNG exports",
        # ti.init(arch=ti.cpu, offline_cache=False) forces a full cold JIT
        # compile of the SceneRenderer kernel surface on every run — measured
        # ~1000-1050s standalone (#45), well past the old 600s budget even
        # though every assertion passes.
        "timeout": 3600,  # 1740s uncapped under load once the exit-139 crash was fixed and it ran to the end (Sep 2026)
    },
    {
        "name":    "render_modes_integration",
        "tags":    ["slow"],
        "file":    "test_render_modes_integration.py",
        "desc":    "Mode switching, standard/RT comparison renders, all-themes check, PNG exports",
        "timeout": 1200,  # measured 657-749s on unmodified main under load (Sep 2026)
    },
    # ── Renderer/ sub-suite (post-refactor, comprehensive coverage) ──────────
    {
        "name":    "renderer_regression",
        "tags":    ["slow"],
        "file":    "Renderer/test_regression_fixes.py",
        "desc":    "Regression checks for 5 bugs fixed: startup blocking, RT banding, glass, floor, defaults",
        "timeout": 600,
    },
    {
        "name":    "renderer_rt_convergence",
        "tags":    ["slow"],
        "file":    "Renderer/test_rt_convergence.py",
        "desc":    "RT convergence: spatial uniformity, glass transmit, floor, ACES clamp, PNGs",
        # See raytrace_mode above (#45) — same ti.init(arch=ti.cpu,
        # offline_cache=False) cold-JIT cost.
        "timeout": 3600,  # 1685s uncapped under load once it ran to the end (Sep 2026)
    },
    {
        "name":    "renderer_mode_switching",
        "tags":    ["slow"],
        "file":    "Renderer/test_mode_switching.py",
        "desc":    "Mode state machine: set_render_mode, _rt_compiled flag, theme coverage, labels",
        # See raytrace_mode above (#45) — same ti.init(arch=ti.cpu,
        # offline_cache=False) cold-JIT cost.
        "timeout": 1800,
    },
    {
        "name":    "sphere_tracer_lod",
        "tags":    ["slow"],
        "file":    "test_sphere_tracer_lod.py",
        "desc":    "LOD/radial-artifact diagnostic: depth variance, radial uniformity, near/far camera, step exhaustion, benchmark regression, close-camera ring-artifact regression (Section H)",
        # Fourth suite with the same ti.init(arch=ti.cpu, offline_cache=False)
        # cold-JIT cost #45 raised the other three for; it was missed in that
        # pass. Measured ~50 min standalone — it builds a fresh Scene per
        # diagnostic section, so it pays the cold compile repeatedly rather
        # than once, which is why it needs a larger budget than the other
        # three. Reported TIMEOUT at 600s while every assertion in it was
        # actually running to completion.
        "timeout": 3600,
    },
    {
        "name":    "scene_undo",
        "file":    "test_scene_undo.py",
        "desc":    "Undo/redo integration: geometry, CSG state (BUG-01 regression), material, RT reset, pixel diff",
        "timeout": 120,
    },
    {
        "name":    "scene_io",
        "file":    "test_scene_io.py",
        "desc":    "SceneIO round-trip: primitive attrs, CSG, materials, build volume, camera, lights, skip classes, JSON validity",
        "timeout": 120,
    },
    {
        "name":    "export",
        "file":    "test_export.py",
        "desc":    "MarchingCubes/Voxelizer: watertight STL, volume accuracy, multi-material, slice PNGs, to_numpy_rgba",
        "timeout": 180,
    },
    {
        "name":    "issue92_export_bounds",
        "file":    "test_issue92_export_bounds.py",
        "desc":    "Issue #92 regression: export_sdf_to_stl/export_multi_material_stl use tight BVH bounds (not the ±50 fallback) when no build_volume is set",
        "timeout": 60,
    },
    {
        "name":    "issue122_single_part_export",
        "file":    "test_issue122_single_part_export.py",
        "desc":    "Exporting one part of a wide scene (printed_only) samples that part's bounds, not the whole scene's",
        "timeout": 60,
    },
    {
        "name":    "issue94_snode_tree_budget",
        "file":    "test_issue94_snode_tree_budget.py",
        "desc":    "Issue #94 regression: Spline/Polyhedron/LineSegments each cost 1 Taichi SNode tree (not 2/2/3) against Metal's ~31-buffer-per-kernel cap",
        "timeout": 60,
    },
    {
        "name":    "version_banner",
        "file":    "test_version_banner.py",
        "desc":    "Start-up declares the version: version_banner() names FluidForm/Taichi versions and backend; loading card renders with v<version>",
        "timeout": 60,
    },
    {
        "name":    "issue178_spline_numpy",
        "file":    "test_issue178_spline_numpy.py",
        "desc":    "Issue #178 regression: NumPy Spline construction matches the frozen ti.Vector reference (open/closed, uniform/adaptive, radii, degenerate, Sweep) — segments, frames, BVH, grid bounds, sampled SDF",
        "timeout": 180,
    },
    {
        "name":    "issue171_rounded_cylinder",
        "file":    "test_issue171_rounded_cylinder.py",
        "desc":    "Issue #171 regression: RoundedCylinder is `radius` wide and `height` tall — SDF probes (side, top, rounded corner, centre) on the primitive and the GPU dispatch, tight aabb_hint",
        "timeout": 180,
    },
    {
        "name":    "issue176_scene_theme_roundtrip",
        "file":    "test_issue176_scene_theme_roundtrip.py",
        "desc":    "Issue #176 regression: save_scene/load_scene keep the theme, explicit background, use_gradient and lights; pre-#176 files (zeroed background, no theme) load with the default look",
        "timeout": 120,
    },
    {
        "name":    "issue175_step_tessellated",
        "tags":    ["slow", "gpu"],
        "file":    "test_issue175_step_tessellated.py",
        "desc":    "Issue #175 regression: export_step writes faceted STEP solids (voids for cavities) for grid edits and CSG, no PLY/temp files; STEP length unit is millimetres; OpenCascade read-back when OCP is installed",
        "timeout": 600,
    },
    {
        "name":    "issue174_grid_plate",
        "tags":    ["gpu"],
        "file":    "test_issue174_grid_plate.py",
        "desc":    "Issue #174 regression: grid edits (fillet, shell, offset+) on a part resting on the plate leave the underside intact; the grid extends below the plate by the edit's growth and the shelled part exports as a closed STL",
        "timeout": 600,
    },
    {
        "name":    "issue172_primitive_sdfs",
        "file":    "test_issue172_primitive_sdfs.py",
        "desc":    "Issue #172 regression: Pyramid, Pipe (mean radius) and Octahedron are exact SDFs on both SDF() and the GPU dispatch, vs brute-force triangle / annulus ground truth; aabb_hint contains the solid",
        "timeout": 180,
    },
    {
        "name":    "lattice_invert_gpu",
        "file":    "test_lattice_invert_gpu.py",
        "desc":    "Lattice.invert reaches the GPU: inverted/non-inverted sheet TPMS are disjoint via the scene path, main and CSG aux slots",
        "timeout": 600,
    },
    {
        "name":    "pipe_network",
        "file":    "test_pipe_network.py",
        "desc":    "PipeNetworkBuilder: segment geometry, joint placement, orientation quaternions, error paths",
        "timeout": 60,
    },
    {
        "name":    "direct_sdf_objects",
        "file":    "test_direct_sdf_objects.py",
        "desc":    "direct_sdf duck-typed dispatch protocol (type_id=33, BVH AABB, queries) + name/describe() identity + SceneIO round-trip",
        "timeout": 60,
    },
    {
        "name":    "issue59_sdf_cache_sah",
        "file":    "test_issue59_sdf_cache_sah.py",
        "desc":    "Issue #59: persistent sdf_cache preference across sync/tier switch, cost-weighted SAH BVH invariants (depth ≤ GPU stack, tie-break balance), >32 grid-object unroll warning",
        "timeout": 120,
    },
    {
        "name":    "fluid_sdf",
        "tags":    ["slow"],
        "file":    "test_fluid_sdf.py",
        "desc":    "Phase 11 fluid SDF: type_id assignment, metaball SDF sign, BVH AABB tracking, per-frame dirty flag, visibility hit",
        "timeout": 180,
    },
    {
        "name":    "fluid_export",
        "file":    "test_fluid_export.py",
        "desc":    "Phase 12 fluid export: freeze_fluid no-particle None, spherical cluster mesh, volume tolerance, STL file write, Phase 10 signature regression",
        "timeout": 300,
    },
    {
        "name":    "step_export",
        "file":    "test_step_export.py",
        "desc":    "Phase 13 STEP/BREP export: ISO-10303-21 header, Box/Sphere/Cylinder entities, multi-solid, unsupported skip, CadQuery investigation",
        "timeout": 60,
    },
    {
        "name":    "ibl",
        "file":    "test_ibl.py",
        "desc":    "Phase 14 IBL/HDRI: field declarations, load_hdri, clear_hdri, sample_hdri projection, get_background override, ambient wiring in all render kernels",
        "timeout": 30,
    },
    {
        "name":    "rt_quality",
        "file":    "test_rt_quality.py",
        "desc":    "Phase 15 RT quality: temporal EMA denoiser fields/kernel/wiring, _lambert_pdf, _ggx_pdf, _mis_power_weight MIS groundwork",
        "timeout": 30,
    },
    {
        "name":    "nee_mis",
        "file":    "test_nee_mis.py",
        "desc":    "Phase 16 NEE/MIS: nee_enabled gate, _ggx_pdf/_lambert_pdf/_mis_power_weight wired into RT direct-lighting, zero overhead when disabled",
        "timeout": 30,
    },
    {
        "name":    "shadow_grid_fallback",
        "file":    "test_shadow_grid_fallback.py",
        "desc":    "Issue #37 regression: calc_hard_shadow_q0 and _ray_cast_kernel fall back to the analytic BVH on all-bakeable (unbaked-grid) scenes instead of silently zeroing shadows / false-hitting at t~=0.005",
        "timeout": 60,
    },
    {
        "name":    "ray_bvh",
        "file":    "test_ray_bvh.py",
        "desc":    "Ray-aware BVH query (scene_sdf_ray_bvh): leaf boxes bound CSG/TPMS objects, and ray-query marches hit the same object at the same depth as a brute-force linear-scan march",
        "timeout": 300,
    },
    # ── Issue-regression suites added after the initial registry pass ────────
    # These existed as runnable test files but were never added here, so
    # `run_tests.py` (each suite in its own subprocess — the whole point is
    # to avoid exactly the cross-file Taichi/Metal-backend crash you get
    # from running multiple GPU-backed test files in one process/pytest
    # session) never covered them. Timeouts below are ~3x the measured
    # standalone runtime at the time each was added.
    {
        "name":    "scene_object_helpers",
        "file":    "test_scene_object_helpers.py",
        "desc":    "Issue #9: Scene.add_object/remove_object/replace_object helpers wrapping sync_objects_to_gpu()",
        "timeout": 90,
    },
    {
        "name":    "controls_scene_dirty",
        "file":    "test_controls_scene_dirty.py",
        "desc":    "Issue #7 regression: slice + SDF-cache controls mark _scene_dirty so RT accumulation restarts cleanly",
        "timeout": 30,
    },
    {
        "name":    "controls_panel",
        "file":    "test_controls_panel.py",
        "desc":    "Custom-drawn controls panel: widget input, time-based animation, idle skipping, band binning, present bit-exactness",
        "timeout": 60,
    },
    {
        "name":    "csg_sync_hazard",
        "file":    "test_csg_sync_hazard.py",
        "desc":    "Deep CSG chains stay valid for direct .SDF sampling, only rejected once actually synced to a GPU Scene",
        "timeout": 30,
    },
    {
        "name":    "issue26_slice_contour_gradient",
        "tags":    ["slow"],
        "file":    "test_issue26_slice_contour_gradient.py",
        "desc":    "Issue #26 regression: SDF contour artifacts on thin geometry at the slice plane (render_overlays gradient renormalisation)",
        "timeout": 180,
    },
    {
        "name":    "issue50_hdri_skylight_ui",
        "file":    "test_issue50_hdri_skylight_ui.py",
        "desc":    "Issue #50 regression: HDRI/Skylight Lighting-tab clarity (load_hdri flag, warn-when-unloaded, stacking hint)",
        "timeout": 30,
    },
    {
        "name":    "issue51_control_dependencies",
        "file":    "test_issue51_control_dependencies.py",
        "desc":    "Issue #51 regression: Controls window hidden-interaction audit across all tabs",
        "timeout": 45,
    },
    {
        "name":    "issue61_precompile_ir_dedup",
        "file":    "test_issue61_precompile_ir_dedup.py",
        "desc":    "Issue #61 regression: get_normal_optimized/get_normal_forward_diff single-call-site dedup (Taichi-internal precompile() crash mitigation)",
        "timeout": 30,
    },
    {
        "name":    "issue65_phase_c_cell_lists",
        "file":    "test_issue65_phase_c_cell_lists.py",
        "desc":    "Issue #65 Phase C: per-cell candidate lists never overestimate ground-truth SDF, disabled for fluid/empty scenes",
        "timeout": 60,
    },
    {
        "name":    "issue67_relaxed_tracing",
        "tags":    ["gpu"],
        "file":    "test_issue67_relaxed_tracing.py",
        "desc":    "Issue #67 regression: auto-relaxed sphere tracing depth agreement vs. unrelaxed baseline (pytest-parametrized, no __main__)",
        "timeout": 180,  # ~15s on Metal; ~30s on hosted CI\'s CPU fallback
        "runner":  "pytest",
    },
    {
        "name":    "issue77_overlay_compile",
        "tags":    ["gpu"],
        "file":    "test_issue77_overlay_compile.py",
        "desc":    "Issue #77 regression: quality-0 (\"Direct\") kernel cold-compile cost after collapsing 4x inline scene_sdf_with_id_bvh to one call site",
        "timeout": 90,
    },
    {
        "name":    "material_editor",
        "file":    "test_material_editor.py",
        "desc":    "Material editor / f32-epsilon fix: _f32_eq correctness, controls-window Material tab presence and ordering",
        "timeout": 30,
    },
    {
        "name":    "issue86_mesh_import_sdf",
        "file":    "test_issue86_mesh_import_sdf.py",
        "desc":    "Issue #86 regression: .stl/.3mf import SDF sign, conservative out-of-band fill, GPU-vs-CPU backend agreement",
        "timeout": 120,
        "runner":  "pytest",
    },
    {
        "name":    "issue89_references_render",
        "file":    "test_issue89_references_render.py",
        "desc":    "Issue #89 regression: References (Gizmo/RefPlane/RefLine) direct_sdf dispatch, BVH bounds, ray_cast, headless render, per-axis Gizmo materials",
        "timeout": 60,
    },
    {
        "name":    "refimage_srgb",
        "file":    "test_refimage_srgb.py",
        "desc":    "RefImage decodes its image from sRGB to linear (texture values, alpha untouched, rendered dark grey stays dark)",
        "timeout": 60,
    },
    {
        "name":    "issue134_hdri_srgb",
        "file":    "test_issue134_hdri_srgb.py",
        "desc":    "Issue #134 regression: load_hdri decodes 8/16-bit images from sRGB, normalises 16-bit, leaves float HDR untouched",
        "timeout": 60,
    },
    {
        "name":    "issue90_pointcloud_aabb",
        "file":    "test_issue90_pointcloud_aabb.py",
        "desc":    "Issue #90 regression: PointCloud BVH leaf AABB no longer double-counts center (load_from_numpy + add_points paths)",
        "timeout": 60,
    },
    {
        "name":    "issue95_module_imports",
        "file":    "test_issue95_module_imports.py",
        "desc":    "Issue #95 regression: every fluidform module imports, no PEP 563 alongside Taichi kernels, PrintabilityAnalyser overhang fraction/angle on a sphere",
        "timeout": 120,
    },
    {
        "name":    "issue96_step_export_reporting",
        "file":    "test_issue96_step_export_reporting.py",
        "desc":    "Issue #96 regression: STEP writer names skipped objects, strict mode, CSG-modified primitives rejected, orientation applied, Cylinder along local y",
        "timeout": 60,
    },
    {
        "name":    "heat_exchanger_geometry",
        "file":    "test_heat_exchanger_geometry.py",
        "desc":    "main.py gyroid heat exchanger: port continuity, hot/cold/wall/housing partition, distributor rings, counterbored bolt holes clear from above, mounting frame (beams, gussets, windows, rim), flat bed, bounds, circuit connectivity, no closed cells (trapped powder) in the default and a 5 mm-cell design",
        "timeout": 600,
    },
    {
        "name":    "fractal_manifold",
        "file":    "test_fractal_manifold.py",
        "desc":    "FractalManifold: Murray radii, equal paths, folded SDF == brute-force union, blended band and Lipschitz, bounds, clearance and validation",
        "timeout": 300,
    },
    {
        "name":    "evolving_section",
        "tags":    ["slow"],
        "file":    "test_evolving_section.py",
        "desc":    "EvolvingSection: splitting fold exact, Murray radii, envelope; fingering gradient, one piece per fluid; distance never overshoots >0.1 mm vs EDT ground truth; partition, bounds, strips; coral cores reports (lean <= 45°, walls >= 0.5 mm)",
        "timeout": 600,
    },
    {
        "name":    "coral_vent",
        "file":    "test_coral_vent.py",
        "desc":    "TransitionSection: disc-then-move field, optimal matching, no closer than 2 mm on the way, envelope twins / holds every channel / 1-Lipschitz; coral vent example: 1 -> 64 channels, cold one piece, walls and lean, partition, bolted flanges, bounds, filmstrip, section plane through a channel row",
        "timeout": 600,
    },
    {
        "name":    "fractal_mixer",
        "file":    "test_fractal_mixer.py",
        "desc":    "Fractal micromixer example: sample / reagent / mixed fluid / body never overlap, fluids connected through the chamber only, ports open, jets alternate, mixing estimate consistent, bounds",
        "timeout": 300,
    },
    {
        "name":    "scramjet_injector",
        "tags":    ["slow"],
        "file":    "test_scramjet_injector.py",
        "desc":    "PlanarFractal: folded SDF == brute force, uniform pitch, equal paths, Murray, blend; axisymmetric scramjet example: parts never overlap, hydrogen connected in one series circuit port -> bore -> star -> spike jacket -> inner header -> gyroid precooler core -> outer header -> cowl layer A -> hairpin -> layer B -> crossovers -> nozzle layer A -> all 12 orifices (cut anywhere and none is reached), skins, wide air inlet, graded jacket sheet, the lattice (partition, 0.4 mm wall, one network per fluid, graded, capped faces, estimate matches), airflow lip to exit, estimate heat balance, bounds, channel slopes, layer-by-layer printability, no closed cells, flat on the bed, Taylor-Maccoll shock",
        "timeout": 600,
    },
    {
        "name":    "issue208_min_feature_check",
        "file":    "test_issue208_min_feature_check.py",
        "desc":    "Issue #208: FeatureSizeChecker flags walls and gaps below a minimum size (thick blocks, edges and corners clean; just-under/over thresholds; anisotropic voxels; grid border; regions, CSV, resolution warning; real scenes via SceneVoxelizer; viewport overlay tints walls magenta and gaps cyan, skips thick and unprinted; Build tab Minimum Feature section)",
        "timeout": 300,
    },
    {
        "name":    "issue98_printability_controls",
        "file":    "test_issue98_printability_controls.py",
        "desc":    "Issue #98: Build tab (Printability overlay settings and Analyse, Printed Objects mask, Export files), Shortcuts list, Title Case labels across every tab, Render Quality Bounces slider",
        "timeout": 300,
    },
    {
        "name":    "issue101_glass_see_through",
        "tags":    ["slow"],
        "file":    "test_issue101_glass_see_through.py",
        "desc":    "Direct glass is opaque; Ray Traced sees the red box through a glass slab; one Direct kernel instance across material changes",
        "timeout": 300,
    },
    {
        "name":    "issue99_grid_edit_export",
        "file":    "test_issue99_grid_edit_export.py",
        "desc":    "Issue #99: grid edits (shell/offset/bool_*) exported by MarchingCubes (single + multi-material), Voxelizer and export_step; grid refitted for growing edits, clipping warned; printed_only keeps edits",
        "timeout": 600,
    },
    {
        "name":    "issue150_rocket_engine",
        "file":    "test_issue150_rocket_engine.py",
        "desc":    "Issue #150: merged rocket example: liner and graded gyroid jacket, injector head plenums and 19 coaxial elements, quarter cutaway and exploded view, render script builds and renders from build_engine()",
        "timeout": 600,
    },
    {
        "name":    "issue153_live_loading",
        "file":    "test_issue153_live_loading.py",
        "desc":    "Issue #153: loading screen progress is time-based from recorded step timings, finished steps show duration and compiled/cached, frames render without a window, and the SDF cache switched on mid-session compiles inside a live boot sequence",
        "timeout": 300,
    },
    {
        "name":    "issue114_s1_materials_loads",
        "file":    "test_issue114_s1_materials_loads.py",
        "desc":    "Issue #114 S1: mechanical material library and constants; supports, forces, pressure and gravity rasterised onto voxel-grid nodes (face support, force sums, pressure = p*pi*r^2, rho*V*g); Scene -> SceneVoxelizer -> per-object densities -> ti.ndarray",
        "timeout": 300,
    },
    {
        "name":    "primitive_dispatch_parity",
        "file":    "test_primitive_dispatch_parity.py",
        "desc":    "Renderer primitive dispatch (evaluate_single_sdf) == each primitive's own SDF(p) at random points, rotated and translated, for every dispatched type (cones up, down and truncated); Pyramid, Pipe, Octahedron reported as known mismatches",
        "timeout": 600,
    },
    {
        "name":    "example_basic_new",
        "file":    "test_example_basic_new.py",
        "desc":    "New Basic examples: grid edits (shelled base has top and bottom walls, holes open and walled, gusset survives the fillet), printability (overhangs found, a small fraction), export (watertight STL at the analytic volume, three exact STEP solids, JSON reloads)",
        "timeout": 900,
    },
    {
        "name":    "example_pipes",
        "file":    "test_example_pipes.py",
        "desc":    "Basic pipes example: Pipe wall/bore and tilted pipe on the plate, hollow Spline open along its bore and at both ends with a solid wall, branching Spline union and crotch, PipeNetwork pipes per edge and joints only where edges meet, objects build in seconds",
        "timeout": 300,
    },
    {
        "name":    "example_am_showcase",
        "file":    "test_example_am_showcase.py",
        "desc":    "AM showcase example: four direct-SDF parts; round bearing seat, skin hollow throughout the cavity, one Gyroid in plate, legs and housing up to the bore's skin, denser near the loads, none outside the cavity, bore and bolt holes open, cut-away quarter empty (screws whole), references not printed, every part empty outside its bounds",
        "timeout": 300,
    },
    {
        "name":    "issue142_radial_engine",
        "file":    "test_issue142_radial_engine.py",
        "desc":    "Issue #142: radial engine example: nine solid cylinders with open gaps, graded lattice / pitched fins / compare split, pipe centrelines clear of the castings in every sector and inside their sector, intake ends in the manifold ring",
        "timeout": 600,
    },
    {
        "name":    "issue139_grid_bool_align",
        "file":    "test_issue139_grid_bool_align.py",
        "desc":    "Issue #139: grid booleans sample the other scene's grid by world position (hole/overlap where the other scene puts it); bool_add grows the grid to cover the other scene, resampling an already-edited grid",
        "timeout": 300,
    },
    {
        "name":    "issue140_fillet_smoothen",
        "file":    "test_issue140_fillet_smoothen.py",
        "desc":    "Issue #140: fillet/smoothen re-distance the grid between offsets (jump flooding): fillet rounds a cube to the rounded-box SDF, opening removes a thin fin, closing fills a narrow slot",
        "timeout": 300,
    },
    {
        "name":    "issue143_direct_sdf_cache",
        "file":    "test_issue143_direct_sdf_cache.py",
        "desc":    "Issue #143: Direct with the SDF grid matches the analytic image; a grid edit after the first frame shows; offset(+2) draws the grown rounded box",
        "timeout": 600,
    },
    {
        "name":    "issue135_overhang_colour_bar",
        "file":    "test_issue135_overhang_colour_bar.py",
        "desc":    "Issue #135: Build tab overhang colour bar sampled from the overlay's own colour function (overlay pixels match the ramp), threshold mark moves with the angle, no copied colours",
        "timeout": 300,
    },
    {
        "name":    "issue130_plate_overhang",
        "file":    "test_issue130_plate_overhang.py",
        "desc":    "Issue #130: faces resting on the build plate aren't overhangs (overlay and PrintabilityAnalyser); raised parts still flagged; drop_to_bed for orientation search",
        "timeout": 300,
    },
    {
        "name":    "issue127_132_march_overshoot",
        "tags":    ["slow"],
        "file":    "test_issue127_132_march_overshoot.py",
        "desc":    "Issues #127/#132: Direct and RT marchers recover when a step lands inside a surface (secant refine) and take grazing hits within half a pixel; roughened sphere vs a fine reference march, exact SDFs vs analytic intersections",
        "timeout": 900,
    },
    {
        "name":    "polyhedron_revolution",
        "file":    "test_polyhedron_revolution.py",
        "desc":    "Polyhedron hull planes are correct for cubes/octahedra (merged coplanar facets, degenerate input); RevolutionSolid's SDF is a lower bound and doesn't tunnel",
        "timeout": 300,
    },
    {
        "name":    "window_title",
        "file":    "test_window_title.py",
        "desc":    "Issue #102: GGUI's frame rate stripped from the window and Dock titles (macOS GLFWWindow override), other titles untouched",
        "timeout": 60,
    },
    {
        "name":    "public_api",
        "file":    "test_public_api.py",
        "desc":    "Release prep: top-level lazy API, deprecated CamelCase module aliases, fluidform.api alias, no ti.init at import",
        "timeout": 120,
    },
    {
        "name":    "cpu_cooler",
        "file":    "test_cpu_cooler.py",
        "desc":    "Optimised CPU cooler (aluminium, AM4): geometry (footprint, pads and screw wells, ribs), physics (die temperature, airflow, adjoint gradients vs finite differences with mixed gyroid types), printability (no closed pockets after sealing, min wall, self-supporting), curvilinear gyroids (N-fold symmetry, no seam, calibrated solid fraction), the g blend (solid fraction held, wetted area ~ 1/(1+g)), sphere tracing vs a brute-force ray march (>93% exact, <3% tunnelled), the effective cell-size stretch, mass cap and wall floor, fit report vs AM4/LGA sockets",
        "timeout": 300,  # 16 s with the design cached; a cold run re-optimises and scans for pockets (about 1-2 min)
    },
]

# ---------------------------------------------------------------------------
# ANSI helpers
# ---------------------------------------------------------------------------

def _col(code: str, text: str) -> str:
    if not sys.stdout.isatty():
        return text
    return f"\033[{code}m{text}\033[0m"

PASS_STR = _col("32", "PASS")
FAIL_STR = _col("31", "FAIL")
SKIP_STR = _col("33", "SKIP")
TIME_STR = _col("31", "TIMEOUT")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def run_suite(suite: dict, tests_dir: Path, repo_root: Path,
              verbose: bool, timeout: int | None) -> str:
    """
    Run one suite in a subprocess.  Returns 'pass', 'fail', or 'timeout'.
    """
    script = tests_dir / suite["file"]
    if not script.exists():
        print(f"  {SKIP_STR}  {suite['file']} — not found")
        return "skip"

    env = os.environ.copy()
    pp  = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + pp if pp else "")

    t_max = timeout if timeout is not None else suite["timeout"]

    # Most suites are plain scripts with a `__main__` block. A few (e.g.
    # pytest.mark.parametrize-based files with no __main__) need to be run
    # under pytest itself to actually execute their tests.
    if suite.get("runner") == "pytest":
        cmd = [sys.executable, "-m", "pytest", str(script), "-q"]
    else:
        cmd = [sys.executable, str(script)]

    try:
        result = subprocess.run(
            cmd,
            capture_output=not verbose,
            env=env,
            cwd=str(repo_root),
            timeout=t_max,
        )
    except subprocess.TimeoutExpired:
        return "timeout"

    if result.returncode == 0:
        return "pass"
    else:
        if not verbose and result.stdout:
            # Show last 40 lines of output on failure for context
            lines = result.stdout.decode(errors="replace").splitlines()
            excerpt = lines[-40:] if len(lines) > 40 else lines
            print("    ┌─ last output ─────────────────────────────")
            for ln in excerpt:
                print(f"    │ {ln}")
            print("    └───────────────────────────────────────────")
        return "fail"


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "suites",
        nargs="*",
        metavar="SUITE",
        help="Suite name(s) to run (default: all).  Partial name matches accepted.",
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List available suites and exit.",
    )
    parser.add_argument(
        "--fail-fast", "-x",
        action="store_true",
        help="Stop after the first failing suite.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show full output of each suite (default: show only on failure).",
    )
    parser.add_argument(
        "--tag",
        action="append",
        default=[],
        metavar="TAG",
        help="Only run suites carrying TAG (repeatable).",
    )
    parser.add_argument(
        "--exclude-tag",
        action="append",
        default=[],
        metavar="TAG",
        help="Skip suites carrying TAG (repeatable). Tags: " + ", ".join(sorted(SUITE_TAGS)) + ".",
    )
    parser.add_argument(
        "--shard",
        default=None,
        metavar="K/N",
        help="Run only the K-th of N interleaved slices of the selected suites (1-based).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=None,
        metavar="SEC",
        help="Override per-suite timeout (seconds).",
    )
    args = parser.parse_args()

    tests_dir = Path(__file__).resolve().parent
    repo_root = tests_dir.parent

    if args.list:
        print("Available test suites:")
        for s in SUITES:
            exists = "OK" if (tests_dir / s["file"]).exists() else "MISSING"
            print(f"  [{exists}]  {s['name']:<25}  {s['desc']}")
        return 0

    # Filter suites by name
    if args.suites:
        targets = []
        for pattern in args.suites:
            matched = [s for s in SUITES if pattern.lower() in s["name"].lower()]
            if not matched:
                print(f"Warning: no suite matches '{pattern}'", file=sys.stderr)
            targets.extend(matched)
        # Deduplicate while preserving order
        seen: set[str] = set()
        targets = [s for s in targets if not (s["name"] in seen or seen.add(s["name"]))]
    else:
        targets = list(SUITES)

    if args.tag:
        targets = [s for s in targets if set(args.tag) & set(s.get("tags", ()))]
    if args.exclude_tag:
        targets = [s for s in targets if not set(args.exclude_tag) & set(s.get("tags", ()))]

    if args.shard:
        k, n = (int(x) for x in args.shard.split("/"))
        if not 1 <= k <= n:
            parser.error("--shard must be K/N with 1 <= K <= N")
        targets = targets[k - 1::n]

    if not targets:
        print("No suites to run.")
        return 1

    # ── Run ──────────────────────────────────────────────────────────────────
    print("=" * 62)
    print("FluidForm Renderer Test Suite")
    print("=" * 62)

    results: list[tuple[str, str, float]] = []   # (name, status, elapsed_s)

    for suite in targets:
        label = f"[{suite['name']}]"
        print(f"\n{_col('1', label)}  {suite['desc']}")

        t0     = time.perf_counter()
        status = run_suite(suite, tests_dir, repo_root, args.verbose, args.timeout)
        elapsed = time.perf_counter() - t0

        results.append((suite["name"], status, elapsed))

        if status == "pass":
            print(f"  {PASS_STR}  {elapsed:.1f}s")
        elif status == "fail":
            print(f"  {FAIL_STR}  {elapsed:.1f}s")
            if args.fail_fast:
                print("\n[run_tests] Stopping after first failure (--fail-fast).")
                break
        elif status == "timeout":
            t_max = args.timeout or suite["timeout"]
            print(f"  {TIME_STR}  exceeded {t_max}s")
            if args.fail_fast:
                break
        elif status == "skip":
            print(f"  {SKIP_STR}")

    # ── Summary ──────────────────────────────────────────────────────────────
    n_pass    = sum(1 for _, s, _ in results if s == "pass")
    n_fail    = sum(1 for _, s, _ in results if s == "fail")
    n_timeout = sum(1 for _, s, _ in results if s == "timeout")
    n_skip    = sum(1 for _, s, _ in results if s == "skip")

    print()
    print("─" * 62)
    print(f"Results:  {n_pass} passed  |  {n_fail} failed  |  "
          f"{n_timeout} timed out  |  {n_skip} skipped")
    print()
    print(f"  {'Suite':<25}  {'Status':<10}  Elapsed")
    print(f"  {'─'*25}  {'─'*10}  ─────────")
    for name, status, elapsed in results:
        if status == "pass":
            status_col = PASS_STR
        elif status == "fail":
            status_col = FAIL_STR
        elif status == "timeout":
            status_col = TIME_STR
        else:
            status_col = SKIP_STR
        print(f"  {name:<25}  {status_col:<10}  {elapsed:.1f}s")
    print("─" * 62)

    return 0 if (n_fail == 0 and n_timeout == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
