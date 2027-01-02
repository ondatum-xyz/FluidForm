#!/usr/bin/env python3
"""
run_tests.py — CLI test runner for the FluidForm renderer test suite.

Executes each test module in its own subprocess, so every suite starts
with a fresh interpreter, wgpu device and temp folder: nothing one suite
leaves behind (module state, GPU buffers, files) can change another's result.
Most suites are plain scripts with a `__main__` block (their own `_assert`
summary sets the exit code); a few run under pytest (`"runner": "pytest"`).
(The isolation was first needed for Taichi, which could not free GPU fields
and segfaulted after enough Scenes in one process -- issue #83; Taichi is
gone since 0.4.0.)

Usage
-----
    # Run all suites
    python Tests/run_tests.py

    # Run specific suites by name (partial match OK)
    python Tests/run_tests.py sdf_primitives scene_undo

    # List available suites
    python Tests/run_tests.py --list

    # Stop after first failing suite
    python Tests/run_tests.py --fail-fast

    # Verbose: show full stdout of every suite
    python Tests/run_tests.py --verbose

Exit code
---------
    0 — all suites passed (or skipped, unless --no-skips)
    1 — one or more suites failed or timed out; with --no-skips, also when a
        suite skipped itself or any of its checks

Skips
-----
A suite that can't run here at all (no wgpu adapter, an optional package
missing) exits with SKIP_EXIT (77) and is reported as SKIP, not PASS. A suite
that runs but leaves some checks out prints a line starting "[SKIP]" for
each; it is reported as PASS with the number of skipped checks beside it.
--no-skips turns both into a failure, for the jobs where everything is meant
to run (--allow-skip NAME exempts a suite).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Suite registry
# ---------------------------------------------------------------------------

# Optional "tags" on a suite, used by CI to pick what runs where:
#   slow       -- over ~40s locally; weekly CI (weekly.yml) only, not per-PR
#   gpu        -- runs on wgpu (WGSL) when there is an adapter and falls back
#                 to NumPy without one; the self-hosted Metal job
#                 (.github/workflows/gpu-metal.yml) runs these on the GPU
#   needs_gpu  -- every check needs a real wgpu adapter (Metal/Vulkan/D3D12):
#                 without one the suite exits SKIP_EXIT. The no-adapter job
#                 (ci.yml, `no-gpu`) leaves these out
SUITE_TAGS = {"slow", "gpu", "needs_gpu"}

# Exit code of a suite that skipped itself entirely (automake's convention).
SKIP_EXIT = 77

SUITES: list[dict] = [
    {
        "name":    "run_tests_skips",
        "file":    "test_run_tests_skips.py",
        "desc":    "This runner's skip reporting: exit 77 is SKIP, \"[SKIP]\" lines are counted inside a passing suite, --no-skips fails on either and --allow-skip exempts a suite; every tag is a known one and every needs_gpu suite exits 77 without an adapter",
        "timeout": 120,
    },
    {
        "name":    "release",
        "file":    "test_release.py",
        "desc":    "PyPI release: Tests/ci_release.py (version, changelog notes, tag check), release.yml (trusted publishing, TestPyPI before PyPI, a dry run uploads X.Y.Z.devN, PyPI and the Release only from a tag push, the TestPyPI wheel hash-checked, actions pinned to SHAs, the wheel smoke-tested on three OSes), README links absolute for PyPI, setup.cfg project URLs and PEP 639 licence",
        "timeout": 60,
    },
    {
        "name":    "docs_site",
        "file":    "test_docs_site.py",
        "desc":    "Documentation site: the nav lists every manual page, the API reference covers fluidform.__all__, every public name has a docstring, links resolve (plus mkdocs build --strict when MkDocs is installed)",
        "timeout": 120,
    },
    {
        "name":    "undo_stack",
        "file":    "test_undo_stack.py",
        "desc":    "Pure-Python UndoStack unit tests: push, eviction, undo/redo, can_undo/can_redo",
        "timeout": 10,
    },
    {
        "name":    "sdf_primitives",
        "file":    "test_sdf_primitives.py",
        "desc":    "The library's primitives, two lattices and the hard booleans at points worked out by hand (NumPy)",
        "timeout": 60,
    },
    {
        "name":    "scene_sdf",
        "tags":    ["gpu"],
        "file":    "test_scene_sdf.py",
        "desc":    "Scene SDF queries through the IR: per-object distances, nearest id / union min, every primitive (incl. field-backed, CSG, MeshObject) is real geometry, Pyramid far-field sign",
        "timeout": 180,
    },
    {
        "name":    "sdf_ir",
        "file":    "test_sdf_ir.py",
        "desc":    "SDF IR prototype: closed-form NumPy formulas vs the objects, NumPy/WGSL backends vs the object API, compile cache, bounds, Lipschitz",
        "timeout": 120,
    },
    {
        "name":    "formula",
        "file":    "test_formula.py",
        "desc":    "One definition per SDF formula (ir.formula, ir.formulas): the traced vocabulary on NumPy and symbolic values, Python if/and/or on a traced value raises, every converted node NumPy vs WGSL (wgpu), a generated-text snapshot",
        "timeout": 120,
        "tags":    ["gpu"],
    },
    {
        "name":    "sdf_ir_nodes",
        "file":    "test_sdf_ir_nodes.py",
        "desc":    "SDF IR: closed-form primitives and lattices as IR nodes, vs frozen reference values (the pre-step-5 SDFs) and the field-backed shapes on NumPy/WGSL, operators vs the old closures, sampled bounds and Lipschitz, user hooks raise",
        "timeout": 300,
    },
    {
        "name":    "sdf_ir_domain",
        "file":    "test_sdf_ir_domain.py",
        "desc":    "SDF IR: bend, tile and the pattern operators as IR nodes, NumPy vs WGSL, with sampled bounds and Lipschitz checks",
        "timeout": 300,
    },
    {
        "name":    "sdf_ir_sections",
        "file":    "test_sdf_ir_sections.py",
        "desc":    "SDF IR: EvolvingSection solids (Splitting, DiscSplitting, Maze, Transition, Chain, Fingering) as SectionSolid nodes (and SectionStrip), vs the library on NumPy/WGSL, with sampled bounds",
        "timeout": 900,
    },
    {
        "name":    "sdf_ir_fractal",
        "file":    "test_sdf_ir_fractal.py",
        "desc":    "SDF IR: FractalManifold as a FractalTree node, vs the reference formula on NumPy/WGSL, with sampled bounds and the Lipschitz constant",
        "timeout": 300,
    },
    {
        "name":    "sdf_ir_pointcloud",
        "file":    "test_sdf_ir_pointcloud.py",
        "desc":    "SDF IR: PointCloud as a PointSet node over a live Cloud: vs the reference formula on NumPy/WGSL, edits without recompiles, WGSL refresh in a program and a scene, sampled bounds",
        "timeout": 300,
    },
    {
        "name":    "sdf_ir_references",
        "file":    "test_sdf_ir_references.py",
        "desc":    "SDF IR: RefPlane, RefLine, Gizmo and RefImage as IR trees (Slab, RoundCone, Box, GizmoAxes under a Transform), vs the reference formula on NumPy/WGSL, with sampled bounds and Lipschitz checks",
        "timeout": 300,
    },
    {
        "name":    "geometry_evaluate",
        "file":    "test_geometry_evaluate.py",
        "desc":    "GeometryObject.evaluate(points): SDF sampling through the IR (NumPy, WGSL) vs closed-form primitives and CSG, 4.4M points chunked on WGSL; a user SDF method raises the direct_sdf TypeError; region_distance",
        "timeout": 300,
    },
    {
        "name":    "scene_sampling",
        "file":    "test_scene_sampling.py",
        "desc":    "scene_sampling.sample_points/sample_grid vs NumPy references (unions/subtractions/disabled/reference objects), WGSL sign, min(grid, union) beside non-bakeable objects, rendered grid, mesh/printability/voxelizer, the GPU grid union (ids, chunks, ties) vs NumPy",
        "timeout": 300,
    },
    {
        "name":    "cpu_parallel",
        "file":    "test_cpu_parallel.py",
        "desc":    "cpu_parallel: NumPy SDF evaluation in chunks on a thread pool: bitwise equal to one call (sample_grid with ids, sample_points with reach, GeometryObject.evaluate), small inputs/one worker inline, exceptions reach the caller, nested calls run inline, worker settings, CustomSDF threaded only with THREAD_SAFE",
        "timeout": 300,
    },
    {
        "name":    "mesh_voxelize_backends",
        "file":    "test_mesh_voxelize_backends.py",
        "desc":    "MeshObject band voxelisation: WGSL passes vs the NumPy fallback vs trimesh's signed distance, and the GPU exact distance transform vs scipy's",
        "timeout": 300,
    },
    {
        "name":    "grid_ops",
        "file":    "test_grid_ops.py",
        "desc":    "grid_ops: the Scene's voxel-grid edits: GPU jump-flood re-distancing vs the NumPy fallback vs an analytic sphere, offset/shell/filters, booleans by world position, Scene edits end to end",
        "timeout": 300,
    },
    {
        "name":    "grid_store",
        "file":    "test_grid_store.py",
        "desc":    "GridStore: the scene's baked grid on the CPU (lazy read-back after a bake, edits write through to sdf_grid, versions), Scene edits keep both equal, the WGSL grid sampler vs scene_sampling.grid_values (a synthetic grid and a shelled scene), buffer re-upload only after a change (WGSL checks need wgpu)",
        "timeout": 300,
    },
    {
        "name":    "wgsl_path",
        "file":    "test_wgsl_path.py",
        "desc":    "WGSL path tracer (WgslScene.path_trace): background, seeded random streams and 1/sqrt(n) noise, global illumination from bounces, no bias against the committed goldens of plain opaque scenes; the tone map is finite and in [0, 1]; the build plate and every theme through Scene.render_image (needs wgpu)",
        "timeout": 600,
        "tags":    ["needs_gpu"],
    },
    {
        "name":    "volumetric_scattering",
        "file":    "test_volumetric_scattering.py",
        "desc":    "Glass media (set_medium): the material, scene files and the shader's fifth material row; legacy glass still tints once; Beer-Lambert through a slab in the preview and the path tracer; a white furnace; the scattering bounce budget (no backdrop for a path cut off inside a medium); single scattering against a NumPy integral for g = 0 and +-0.5 in linear radiance (render checks need wgpu)",
        "timeout": 600,
        "tags":    ["gpu"],
    },
    {
        "name":    "emissive_nee",
        "file":    "test_emissive_nee.py",
        "desc":    "Emissive objects as lights in the path tracer: the emitter rows (opaque, emissive, drawn, bounded; boxes and pick probabilities); the closed-form irradiance under a sphere lamp; unbiased against BSDF rays alone; under half their noise at 16 samples; the session follows set_tree and set_hidden (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu", "needs_gpu"],
    },
    {
        "name":    "denoise",
        "file":    "test_denoise.py",
        "desc":    "Open Image Denoise for path-traced renders: argument checks and the missing-package message; the first-surface albedo and normal guides (diffuse, glass, backdrop); guides leave the accumulation unchanged; error under half at 8 samples with the brightness kept; the live session denoises at 16, 32, ... samples; the Render tab toggle (needs wgpu and pyoidn)",
        "timeout": 600,
        "tags":    ["gpu"],
    },
    {
        "name":    "studio_render",
        "file":    "test_studio_render.py",
        "desc":    "Transparent backgrounds and the studio: studio_environment's layout and presets; render_image(alpha=True) coverage with the part's colour kept; the shadow catcher's alpha on the floor; set_studio_environment lighting the part; PNG and WebP keep alpha, JPEG refuses it (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu"],
    },
    {
        "name":    "wgsl_march",
        "file":    "test_wgsl_march.py",
        "desc":    "WGSL sphere tracer on a roughened sphere and a close-up Box-Gyroid against a brute-force march: no ray steps through the surface, hits lie on it, no radial falloff (needs wgpu)",
        "timeout": 900,
        "tags":    ["needs_gpu"],
    },
    {
        "name":    "wgsl_finishes",
        "file":    "test_wgsl_finishes.py",
        "desc":    "Production finishes (#221): FDM, powder bed, resin and machined surfaces as a render-only Finish node; NumPy = WGSL, to_ir/exports/grid bake untouched, the surface within its bound, no ray through it against a brute-force march, set_finish in a Scene and in scene files (rendering checks need wgpu)",
        "timeout": 900,
    },
    {
        "name":    "production_limits",
        "file":    "test_production_limits.py",
        "desc":    "Production limits (#221): each finish's limits; check_production flags overhangs, thin walls, narrow gaps, trapped powder or resin and a mill's undercuts, corners and depth; the as-made mill shape only adds material; the renderer's tint and as-made tree follow the check; limits in scene records; optimise_for_production passes each method's check and leaves the original",
        "timeout": 900,
    },
    {
        "name":    "wgsl_thin_wall",
        "file":    "test_wgsl_thin_wall.py",
        "desc":    "Rays and light through thin walls on WGSL (#286): shadow rays converge on the lattice goldens, trace hits on an over-estimating field are refined onto the surface (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu", "needs_gpu"],
    },
    {
        "name":    "low_res_mode",
        "file":    "test_low_res_mode.py",
        "desc":    "Scene.render_mode = 'low' (the low-resolution look): the API, glass drawn opaque, glass/metal/coat rendered exactly as plain diffuse, materials untouched and the full look restored, settles in 4 samples, render() follows the mode, the Render tab's Look control (rendering checks need wgpu)",
        "timeout": 300,
        "tags":    ["gpu"],
    },
    {
        "name":    "wgsl_grid",
        "file":    "test_wgsl_grid.py",
        "desc":    "The scene's baked grid in the WGSL renderer: the grid leaf and both cache modes, the field vs the NumPy grid lookup, nearest-object materials and grid normals, path tracing vs the analytic scene, edits without a recompile, device limits (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu", "needs_gpu"],
    },
    {
        "name":    "wgsl_editor",
        "file":    "test_wgsl_editor.py",
        "desc":    "The editor's view state in the WGSL renderer: slice and build-volume cuts, cut faces, the frame/floor/slice overlay, occlusion, the picked object's tint, from_scene.editor, oob_mode 0/1/2 on box and cylinder volumes (#285) (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu", "needs_gpu"],
    },
    {
        "name":    "gpu_backends",
        "file":    "test_gpu_backends.py",
        "desc":    "Vulkan / Direct3D 12 support without those backends: the DXC warning only for a D3D12 adapter (never with Vulkan forced), the golden comparison's pixel slack and its per-pixel cap, the HDRI sky's looser tolerance on software adapters only",
        "timeout": 120,
    },
    {
        "name":    "wgsl_hdri",
        "file":    "test_wgsl_hdri.py",
        "desc":    "The HDRI environment in the WGSL renderer: the sky vs Scene.sample_hdri, path tracing with an HDRI, the session taking and dropping one (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu", "needs_gpu"],
    },
    {
        "name":    "wgsl_refs",
        "file":    "test_wgsl_refs.py",
        "desc":    "Visibility and the reference objects' colours in the WGSL renderer: disabled objects and hidden references, the Gizmo's axis colours and a RefImage's texture (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu", "needs_gpu"],
    },
    {
        "name":    "wgpu_overlay",
        "file":    "test_wgpu_overlay.py",
        "desc":    "The controls panel's layer rasterised on wgpu, re-raster only on change, clearing and resizing (needs wgpu)",
        "timeout": 300,
        "tags":    ["gpu", "needs_gpu"],
    },
    {
        "name":    "fluid_numpy",
        "file":    "test_fluid_numpy.py",
        "desc":    "FluidSystem's NumPy simulation (walls and floor vs the rules per particle, IR obstacles, an obstacle with no IR form raises), spawn/set/reset, the IR following the particles, a fluid stepping in the WGSL window",
        "timeout": 900,
    },
    {
        "name":    "app_identity",
        "file":    "test_app_identity.py",
        "desc":    "FluidForm's name and icon: headless scenes don't load it, a failure never stops the window, nothing changes inside another application, the X11/Wayland and Windows calls on a stand-in glfw, the icons ship",
        "timeout": 120,
    },
    {
        "name":    "wgsl_viewer",
        "file":    "test_wgsl_viewer.py",
        "desc":    "The Scene's wgpu window with a stand-in OS window: SceneSync edits, the presented frame vs the display (8-bit truncation) under the panel, orbit/wheel/panel-scroll/Escape input, Ctrl+click picking, resizing, the backend choice (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu", "needs_gpu"],
    },
    {
        "name":    "wgsl_headless",
        "file":    "test_wgsl_headless.py",
        "desc":    "Headless scenes on the WGSL renderer: the backend choice, render() accumulating to render_image, a script's edits and res on the next frame, picking/show/start, a direct_sdf part refused at Scene build (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu", "needs_gpu"],
    },
    {
        "name":    "light_env",
        "file":    "test_light_env.py",
        "desc":    "The backdrop and the light it casts are separate (issue #255): Classic's path-traced spheres don't wash out, light_env_scale leaves the visible backdrop alone, exposure scales radiance before the tonemap (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu", "needs_gpu"],
    },
    {
        "name":    "custom_sdf",
        "file":    "test_custom_sdf.py",
        "desc":    "CustomSDF and the Custom IR node (plan step 6): a user shape as WGSL plus NumPy; the two forms agree and match the composed shape, live parameters, twist and smooth union on top, render/closest_point/mesh/voxelizer/bake in a Scene, helpers that share a name, bounds with EXACT, the refusals, a body that only indexes k reads the buffer in place (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu"],
    },
    {
        "name":    "wgsl_bake",
        "file":    "test_wgsl_bake.py",
        "desc":    "What the WGSL renderer still bakes: a get_material override as a paint (colours, cache, rendered grade), the path tracer's reach past 1000 units, glass over an opaque part keeps its tint (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu"],
    },
    {
        "name":    "wgsl_printability",
        "file":    "test_wgsl_printability.py",
        "desc":    "The Build tab's overhang and minimum-feature tints in the WGSL renderer: the plate isn't an overhang, per-pixel agreement with the NumPy overhang/feature masks, thin walls magenta and gaps cyan, unprinted objects untouched, the window following the toggle (needs wgpu)",
        "timeout": 600,
        "tags":    ["gpu", "needs_gpu"],
    },
    {
        "name":    "field_splat",
        "file":    "test_field_splat.py",
        "desc":    "PointCloudField splat: NumPy = brute force; WGSL = NumPy to float32 rounding with the same empty cells (50k/500k clouds, random far-off boxes, float64/NaN/inf/far points, boundary points and cutoff pairs handed back, chunks, slabs, hand-back overflow); BACKEND numpy/wgsl/auto (WGSL cases need wgpu)",
        "timeout": 120,
    },
    {
        "name":    "wgsl_field",
        "file":    "test_wgsl_field.py",
        "desc":    "A Scene's point-cloud field in the WGSL renderer: field-driven lattices as FieldThickness/FieldBlend nodes on NumPy/WGSL vs Scene.rendered_sdf, the Field tab (strength, influence) and update_field in the window, Show Volumetric's heat map, export sampling (needs wgpu)",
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
        "desc":    "SDF IR: FluidSystem as a FluidSet node over live particles, vs the reference formula (quirks included) on NumPy/WGSL, refresh without recompile",
        "timeout": 600,
    },
    {
        "name":    "direct_sdf_guide",
        "file":    "test_direct_sdf_guide.py",
        "desc":    "Docs/DIRECT_SDF_TO_IR.md run: a user direct_sdf class raises a TypeError naming CustomSDF (to_ir, Scene, replace_objects, CSG operand, operators, an .SDF set on an object); the composed and CustomSDF washers agree; subclass rules; the composition on WGSL",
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
        "desc":    "SDF IR phase 4: multi-object WGSL scene: share groups, BVH, per-point twist guard, ray-aware culling vs a brute-force march (needs wgpu)",
        "timeout": 600,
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
        "name":    "mesh_writers",
        "file":    "test_mesh_writers.py",
        "desc":    "Fast mesh writers: 3MF row template gives the same text; parallel deflate gives the zipfile bytes in one block and a valid zip with the same model text in many; ZIP64 records match zipfile's; STL byte-identical to trimesh's export",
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
        "name":    "version_banner",
        "file":    "test_version_banner.py",
        "desc":    "Start-up declares the version: version_banner() names the FluidForm and wgpu versions; loading card renders with v<version>",
        "timeout": 60,
    },
    {
        "name":    "issue178_spline_numpy",
        "file":    "test_issue178_spline_numpy.py",
        "desc":    "Issue #178 regression: NumPy Spline construction checked against brute force (open/closed, uniform/adaptive, radii, degenerate, Sweep) — segments, frames, BVH, grid bounds, sampled SDF; Spline/LineSegments/Sweep bakes = brute-force min on the NumPy and WGSL backends",
        "timeout": 180,
    },
    {
        "name":    "issue184_bisect_disc_warnings",
        "file":    "test_issue184_bisect_disc_warnings.py",
        "desc":    "Issue #184 regression: _bisect_disc (levels 1-8) and DiscSplittingSection build under warnings-as-errors (no spurious Accelerate matmul FP flags); the elementwise projection equals Q @ ax",
        "timeout": 60,
    },
    {
        "name":    "section_stations",
        "file":    "test_section_stations.py",
        "desc":    "Section generators at one station (coral reports, FingeringSection bake): nearest-centre = least norm bit for bit; _Disc/_Transition = the pre-0.4.1 formulas to 1e-12; one-s grid = same points among other s, bit for bit, for every coral section; no FP warnings under warnings-as-errors",
        "timeout": 120,
    },
    {
        "name":    "issue177_leaf_boxes",
        "file":    "test_issue177_leaf_boxes.py",
        "desc":    "Issue #177 regression: a local-frame grid-backed object's scene box (Polyhedron, RevolutionSolid, EvolvingSection, FractalManifold; unrotated and rotated) is its local box's 8 placed corners, not a rotation-safe cube, and still holds the solid",
        "timeout": 180,
    },
    {
        "name":    "issue186_tpms_bounds",
        "tags":    ["gpu"],
        "file":    "test_issue186_tpms_bounds.py",
        "desc":    "Issue #186 regression: every TPMS lattice's distance is a lower bound (sampled max |grad| <= GRAD, NORM * GRAD <= 1, pairwise slope <= 1, d <= fine-march first hit) and sphere tracing never steps through a thin wall; WGSL = NumPy",
        "timeout": 180,
    },
    {
        "name":    "issue171_rounded_cylinder",
        "file":    "test_issue171_rounded_cylinder.py",
        "desc":    "Issue #171 regression: RoundedCylinder is `radius` wide and `height` tall — SDF probes (side, top, rounded corner, centre) on .SDF and evaluate(), tight aabb_hint",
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
        "name":    "issue202_step_merge",
        "tags":    ["gpu"],
        "file":    "test_issue202_step_merge.py",
        "desc":    "Issue #202 regression: tessellated STEP writes coplanar marching-cubes triangles as polygon faces (outer loop + holes, tight plane tolerance; pinches and off-plane vertices stay triangles); shelled cube and holed box shrink >5x in faces and read back in OpenCascade as valid solids of the mesh's volume when OCP is installed",
        "timeout": 300,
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
        "desc":    "Issue #172 regression: Pyramid, Pipe (mean radius) and Octahedron are exact SDFs on both SDF() and evaluate(), vs brute-force triangle / annulus ground truth; aabb_hint contains the solid",
        "timeout": 180,
    },
    {
        "name":    "lattice_invert_gpu",
        "file":    "test_lattice_invert_gpu.py",
        "desc":    "Lattice.invert on the GPU: WGSL evaluate of inverted/non-inverted sheet TPMS (incl. CSG) matches NumPy (needs wgpu)",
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
        "desc":    "A direct_sdf class is refused with a TypeError naming CustomSDF; a CustomSDF replacement's queries and scene box; name/describe() identity + SceneIO round-trip",
        "timeout": 60,
    },
    {
        "name":    "issue59_sdf_cache_sah",
        "file":    "test_issue59_sdf_cache_sah.py",
        "desc":    "Issue #59: persistent sdf_cache preference across sync/tier switch, _require_grid pin; scene_aabb holds every object (overlapping, mixed, nested)",
        "timeout": 120,
    },
    {
        "name":    "fluid_sdf",
        "tags":    ["slow"],
        "file":    "test_fluid_sdf.py",
        "desc":    "Phase 11 fluid SDF: the scene registers the fluid, metaball SDF sign, the scene box tracks the particles (spawn and physics steps), visibility hit",
        "timeout": 180,
    },
    {
        "name":    "fluid_export",
        "file":    "test_fluid_export.py",
        "desc":    "Phase 12 fluid export: freeze_fluid no-particle None, spherical cluster mesh, volume tolerance, STL file write",
        "timeout": 300,
    },
    {
        "name":    "step_export",
        "file":    "test_step_export.py",
        "desc":    "Phase 13 STEP/BREP export: ISO-10303-21 header, Box/Sphere/Cylinder entities, multi-solid, unsupported skip, CadQuery investigation",
        "timeout": 60,
    },
    {
        "name":    "scene_queries",
        "file":    "test_scene_queries.py",
        "desc":    "closest_point/surface_normal, chunked sampling, the grid bake and overhang_ramp on NumPy/WGSL (step 5 of the Taichi removal)",
        "timeout": 120,
    },
    {
        "name":    "ray_cast",
        "file":    "test_ray_cast.py",
        "desc":    "Scene.ray_cast on the WGSL scene: hits and normals, a miss, axis-aligned rays, the nearer object, the same with the SDF cache baked (issue #37 false-hit at t~=0.005)",
        "timeout": 60,
    },
    # ── Issue-regression suites added after the initial registry pass ────────
    # These existed as runnable test files but were never added here, so
    # `run_tests.py` (each suite in its own subprocess — the whole point is
    # to avoid the cross-file GPU-backend crashes (historically Taichi/Metal) you got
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
        "desc":    "Deep CSG chains and composed operands compose, evaluate correctly and render whole in a Scene",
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
        "desc":    "Issue #89 regression: References (Gizmo/RefPlane/RefLine) IR forms, scene box, ray_cast, headless render, per-axis Gizmo materials",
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
        "desc":    "Issue #90 regression: PointCloud scene box no longer double-counts center (load_from_numpy + add_points paths)",
        "timeout": 60,
    },
    {
        "name":    "issue95_module_imports",
        "file":    "test_issue95_module_imports.py",
        "desc":    "Issue #95 regression: every fluidform module imports, every module imports with Taichi blocked, PrintabilityAnalyser overhang fraction/angle on a sphere",
        "timeout": 120,
    },
    {
        "name":    "issue96_step_export_reporting",
        "file":    "test_issue96_step_export_reporting.py",
        "desc":    "Issue #96 regression: STEP writer names skipped objects, strict mode, CSG-modified primitives rejected, orientation applied, Cylinder along local y",
        "timeout": 60,
    },
    {
        "name":    "heat_exchanger",
        "file":    "test_heat_exchanger.py",
        "desc":    "Gyroid counterflow heat exchanger: WGSL == NumPy, no part overlaps, fluids sealed, wall >= 0.4 mm, ports open into their own circuits, independent void count (no trapped pockets, planted-void self-check), housing overhangs <= 45 deg, layer scan spans <= half a cell and no islands, >= 2x UA at the duty vs shell-and-tube (and pessimistic), Lipschitz, round bores through the fittings/full-hot domes/M5 counterbores/flat bed, bounds",
        "timeout": 600,
    },
    {
        "name":    "fractal_manifold",
        "file":    "test_fractal_manifold.py",
        "desc":    "FractalManifold: Murray radii, equal paths, folded SDF == brute-force union, blended band and Lipschitz, bounds, clearance and validation; PlanarFractal: folded SDF == brute force, uniform pitch, equal paths, Murray, blend, too dense refused",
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
        "desc":    "Coral injector (S1-S9): CustomSDF parts, NumPy = WGSL; TransitionSection field, matching, gaps, envelope, disc field never outruns its axis rate (web close); report 1 -> 64, walls, lean; partition and bounds; DN80 PN16 flange, G1/4 port and M5 frame holes printed undersize; fuel port -> 64 tips, air one piece, no closed cells; no face under 45°, layer and island scans; >= 2x faster mixing and >= 2x more even flow than a drilled spider; measured Lipschitz <= declared",
        "timeout": 900,
    },
    {
        "name":    "coral_cores",
        "file":    "test_coral_cores.py",
        "desc":    "Coral cores example (Basic) as printable parts: WGSL == NumPy on every part; budding 1 -> 64 hot channels with cold one piece, maze and labyrinth one piece per fluid per station; walls >= 0.5 mm leaning <= 45 deg; voxel island scan of each wall; no sealed pocket in either fluid; parts partition the envelope; no overshoot > 0.1 mm vs EDT, no Lipschitz claim (scans need wgpu)",
        "timeout": 600,
    },
    {
        "name":    "issue208_min_feature_check",
        "file":    "test_issue208_min_feature_check.py",
        "desc":    "Issue #208: FeatureSizeChecker flags walls and gaps below a minimum size (thick blocks, edges and corners clean; just-under/over thresholds; anisotropic voxels; grid border; regions, CSV, resolution warning; real scenes via SceneVoxeliser; viewport overlay tints walls magenta and gaps cyan, skips thick and unprinted; Build tab Minimum Feature section)",
        "timeout": 300,
    },
    {
        "name":    "issue308_openfoam",
        "file":    "test_issue308_openfoam.py",
        "desc":    "Issue #308: OpenFOAM case export (laminar simpleFoam flow case with a passive temperature; counterflow chtMultiRegionSimpleFoam case with hot, wall and cold regions), STL in metres, snappyHexMesh points inside each region, every patch given a condition; readers average the tail and merge restarts (pressure drop, NTU, UA by LMTD); the heat exchanger's reference CFD results reproduce the manual's comparison; a real run with FLUIDFORM_OPENFOAM=1",
        "timeout": 300,
    },
    {
        "name":    "issue309_lattice_export",
        "file":    "test_issue309_lattice_export.py",
        "desc":    "Issue #309: error-bounded simplification (sphere within tolerance, box and gyroid, genus kept); block meshing welds watertight to the one-piece mesh; voxel=; 3MF (mm, named coloured objects, Z-up, deterministic, rebuilds); analytic STEP for cone, torus, pipe and capsule with every edge used once each way and outward sphere faces; mixed STEP (exact envelope, tessellated lattice); records keep tolerance and voxel; simplification stops after a round under 1% (stopping(), records keep it, older records rebuild with 0.002)",
        "timeout": 600,
    },
    {
        "name":    "sampled_domain",
        "file":    "test_sampled_domain.py",
        "desc":    "SampledDomain: its grid is the exporters' and sdf is sample_grid bit for bit; STL, 3MF and tessellated STEP through one domain sample once and write the same bytes; material groups and meshing blocks are reused; a changed scene, another scene or a different printed_only raises; NumPy sample_grid with points made chunk by chunk equals the whole array",
        "timeout": 600,
    },
    {
        "name":    "dual_contouring",
        "file":    "test_dual_contouring.py",
        "desc":    "method=\"dual_contouring\": sharp edges of a rotated box on the mesh, manifold on random fields, blocks weld to the one-piece mesh, tolerance keeps edges, exports and build record, marching cubes still the default",
        "timeout": 300,
    },
    {
        "name":    "issue310_build_record",
        "file":    "test_issue310_build_record.py",
        "desc":    "Issue #310: record=True on every export writes a build record (software and commit, settings, scene, file hashes, mesh stats); verify and rebuild match for STL, multi-material STL, analytic and tessellated STEP (FILE_NAME left out of STEP hashes); a changed file fails verify; a CustomSDF or grid edit makes it not rebuildable, named; record=path; the CLI exit codes; the geometry hash ignores the camera",
        "timeout": 300,
    },
    {
        "name":    "issue311_lattice_metrics",
        "file":    "test_issue311_lattice_metrics.py",
        "desc":    "Issue #311: analyse_lattice against known answers: 2 mm slab thickness and surface density, a sealed 4 mm pore (closed, sized, its volume), gyroid minimal-surface area (Schoen's 3.0915/a), the manual's gyroid solid fractions, sizes scaling with the period, grid-lattice struts and cell-centre pore, a Scene target, report/errors",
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
        "name":    "release_review_fixes",
        "file":    "test_release_review_fixes.py",
        "desc":    "Pre-release review fixes: tile/apply_pattern_grid make exactly `count` copies for even counts, disabled objects survive scene files, PointCloud(color=), top-level lookup_thread/list_threads, HexPrism/Vesica aabb_hint, undo/redo with push-after",
        "timeout": 300,
    },
    {
        "name":    "issue153_live_loading",
        "file":    "test_issue153_live_loading.py",
        "desc":    "Issue #153: loading screen progress is time-based from recorded step timings, finished steps show duration and compiled/cached, frames render without a window, and the SDF cache switched on mid-session compiles inside a live boot sequence",
        "timeout": 300,
    },
    {
        "name":    "displacement_maps",
        "file":    "test_displacement_maps.py",
        "desc":    "Height-map displacement (GeometryObject.displace, fluidform.textures): patterns in [0, 1] and seamless, text and pictures placed once; a flat map moves the facing face by exactly depth; planar, triplanar and cylindrical mappings; a 1-Lipschitz lower bound on the true distance on four shapes (brute force); continuous across the cylindrical seam; bounds, scene-file round trip, STL reaches radius + depth; WGSL matches NumPy and a render shows the texture",
        "timeout": 600,
    },
    {
        "name":    "issue114_s1_materials_loads",
        "file":    "test_issue114_s1_materials_loads.py",
        "desc":    "Issue #114 S1: mechanical material library and constants; supports, forces, pressure and gravity rasterised onto voxel-grid nodes (face support, force sums, pressure = p*pi*r^2, rho*V*g); Scene -> SceneVoxeliser -> per-object densities -> solver_arrays()",
        "timeout": 300,
    },
    {
        "name":    "issue114_s2_fea",
        "file":    "test_issue114_s2_fea.py",
        "desc":    "Voxel linear-elastic FEA (#114 S2/S3): brick element, patch test, cantilever vs Timoshenko, plate with a hole vs Kirsch, thick cylinder vs Lame, multigrid vs Jacobi, analyse() from parts with two materials (each voxel's own yield) and gravity",
        "timeout": 600,
    },
    {
        "name":    "issue114_s4_lattice",
        "file":    "test_issue114_s4_lattice.py",
        "desc":    "Stress-graded lattices (#114 S4): density curves, periodic unit-cell homogenisation (solid cell exact, converged, stiffer than a finite block, gyroid matches the stored Gibson-Ashby fit), fully stressed grading of a cantilever block to a target safety, infeasible overloads reported, solid skin, graded shape follows the density, kept regions solid in the exported part, fit cache keyed on settings and Poisson's ratio, gravity scaled by the graded density",
        "timeout": 600,
    },
    {
        "name":    "issue114_s5_topology",
        "file":    "test_issue114_s5_topology.py",
        "desc":    "SIMP topology optimisation (#114 S5): sensitivities vs finite differences through the filter, projection and overhang filter; the classic cantilever converges crisp, symmetric and on volume; keep/avoid regions; the overhang filter leaves no unsupported voxel; the result as a 1-Lipschitz distance-field shape with the design's stiffness; self-weight scaled by the design density; several weighted load cases (gradient, case_weights); the shape's one-piece and printable clean-ups",
        "timeout": 900,
    },
    {
        "name":    "physics_design_loop",
        "file":    "test_physics_design_loop.py",
        "desc":    "The structural design loop's pieces: RemoteMass on a distributing coupling (forces sum to m a, no moment about the centre of gravity, a cantilever's deflection vs Timoshenko); natural_frequencies vs a cantilever's exact first frequency, bare and with a tip mass; the frequency's gradient vs finite differences; fill fractions (a sphere's volume, a round bar in bending); the topology solver choice (callable, warm start, a clear ImportError without Streamwise, agreement with it when installed)",
        "timeout": 300,
    },
    {
        "name":    "issue114_s6_overlay",
        "file":    "test_issue114_s6_overlay.py",
        "desc":    "Stress overlay and Build tab Structure section (#114 S6): the colour ramp; field_at reads stress at world points, the solid voxel at the surface; show_stress paints the part red at the root fibres and blue at the tip and the scene's materials carry it; Analyse solves on a worker thread and fills the readouts, Show Stress toggles the paint, an edited part drops its analysis, failures show as text; a headless render shows the colours",
        "timeout": 600,
    },
    {
        "name":    "flow",
        "file":    "test_flow.py",
        "desc":    "Liquid flow (fluidform.physics.flow): the missing-solver error says what is missing and importing fluidform or physics loads no solver; analyse passes its arguments and result straight through; show_flow paints the wetted walls in the ramp's colours and leaves the outside and unsolved walls their own, with the range, unit and NOT settled; paint too coarse for a thin wall says so; streamlines, slices and clouds against a made-up swirl, the Flow tab's controls, and on screen where the renderer's own rays meet them, hidden by metal and not by glass, without restarting the render; refusals; a real solve against f Re = 64 where Streamwise is installed",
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
        "name":    "midsole",
        "file":    "test_midsole.py",
        "desc":    "Graded lattice midsole example (CustomSDF): WGSL/NumPy parity, solid fraction drawn = asked, grading from the pressure map, printable struts, 1-Lipschitz, bounds, skins and open sides, right-foot footprint, heel cup and arch, rocker, the cut along the pressure peaks, the comparison with uniform lattices and EVA, the docstring's numbers, a measured pressure CSV, the --render setup",
        "timeout": 120,  # ~4 s
    },
    {
        "name":    "manifold",
        "tags":    ["slow"],
        "file":    "test_manifold.py",
        "desc":    "Auto-routed hydraulic manifold example: WGSL matches NumPy, a wall of metal between nets and clear of the bolt holes, bends >= 1.5 D and straight lead-ins, no bore ceiling face flatter than 45 deg, no islands, ports open and seal faces flat, >= 2x lighter and >= 2x less pressure lost than the drilled block, Lipschitz, random port sets route, fatigue rating (infinite life to 150 bar printed), --render full look",
        "timeout": 1200,  # 673 s seen under heavy parallel load
    },
    {
        "name":    "advanced_renders",
        "file":    "test_advanced_renders.py",
        "desc":    "Advanced examples' renders as a set: the contact sheet lists every advanced example once; each render() stages 1600 x 1000 (800 x 500 quick), full mode, dark backdrop, no box, floor or build volume (save_image stubbed, nothing traced)",
        "timeout": 1800,
    },
    {
        "name":    "conformal_cooling",
        "file":    "test_conformal_cooling.py",
        "desc":    "Conformal-cooled core insert example (CustomSDF, on WGSL): parts NumPy = WGSL and empty outside bounds; one water volume port to port, spiral at depth, MIN_WEB steel to other voids; parts apart, fittings and dowels seated; machined holes printed undersize; no face over 45 deg, no islands, no sealed pockets; >=2x less surface spread than a baffled H13 insert, docstring table = compare(), hollow interior buys no cooling; temperature map spans both surfaces; viewer and render cuts; Lipschitz within declared",
        "timeout": 900,
    },
    {
        "name":    "micromixer",
        "file":    "test_micromixer.py",
        "desc":    "Multilamination micromixer chip (CustomSDF, on WGSL): every part NumPy = WGSL and empty outside its bounds; ports open into their own fluid (inlets on flat seats, the outlet on their axis in the bottom face); each fluid reaches all its slots, which alternate across the channel face; MIN_WALL between sample and reagent; printable sizes and slopes; no ceiling past 45 deg; no islands; no sealed pockets; over 2x shorter to 99 % mixed than a PEEK tee; stripes within 1 % of their shares; Lipschitz",
        "timeout": 600,
    },
    {
        "name":    "example_generative_bracket",
        "file":    "test_example_generative_bracket.py",
        "desc":    "Generative Ti-6Al-4V engine bracket (topology optimisation, CustomSDF on WGSL): every part NumPy = WGSL and empty outside its bounds; the GE challenge loads on the bores; the optimiser's result and cache; bolt seats, clevis and bores present and to size; no face over 45 deg; no islands, one piece, no sealed pockets; >=2x lighter than a billet bracket, as stiff in every case, under the allowable; Lipschitz; render staging",
        "timeout": 1500,
    },
    {
        "name":    "example_pipe_fittings",
        "file":    "test_example_pipe_fittings.py",
        "desc":    "Basic pipe fittings example (CustomSDF, on WGSL): every part NumPy = WGSL and empty outside its bounds; bores open and walls solid on the spool, coil, duct and nozzle; no overlaps; the engineering checks",
        "timeout": 300,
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
        "name":    "issue135_overhang_colour_bar",
        "file":    "test_issue135_overhang_colour_bar.py",
        "desc":    "Issue #135: Build tab overhang colour bar sampled from the overlay's own colour function (overlay pixels match the ramp), threshold mark moves with the angle, no copied colours",
        "timeout": 300,
    },
    {
        "name":    "printability_resolution",
        "file":    "test_printability_resolution.py",
        "desc":    "PrintabilityAnalyser's grid: resolution= sets it (32/64/128, bad values raise), the default 64 unchanged, and pending grid edits (offset) are analysed",
        "timeout": 300,
    },
    {
        "name":    "issue130_plate_overhang",
        "file":    "test_issue130_plate_overhang.py",
        "desc":    "Issue #130: faces resting on the build plate aren't overhangs (PrintabilityAnalyser; the overlay is wgsl_printability R1); raised parts still flagged; drop_to_bed for orientation search",
        "timeout": 300,
    },
    {
        "name":    "polyhedron_revolution",
        "file":    "test_polyhedron_revolution.py",
        "desc":    "Polyhedron hull planes are correct for cubes/octahedra (merged coplanar facets, degenerate input); RevolutionSolid's SDF is a lower bound and doesn't tunnel",
        "timeout": 300,
    },
    {
        "name":    "public_api",
        "file":    "test_public_api.py",
        "desc":    "Release prep: top-level lazy API, deprecated CamelCase module aliases, fluidform.api alias, import works with Taichi blocked",
        "timeout": 120,
    },
    {
        "name":    "bend_warp",
        "file":    "test_bend_warp.py",
        "desc":    "GeometryObject.apply_bend: arc radius 1/k, continuity and Lipschitz bound, pivot about center, k=0 identity",
        "timeout": 60,
    },
    {
        "name":    "certified_bounds",
        "file":    "test_certified_bounds.py",
        "desc":    "Bounds certificates: validated and invalidated after edits, a certificate wins over the shape box and falls back when stale, the scene box holds unions",
        "timeout": 180,  # ~27 s locally
        "runner":  "pytest",
    },
    {
        "name":    "eos_alsi10mg_material",
        "file":    "test_eos_alsi10mg_material.py",
        "desc":    "EOS AlSi10Mg datasheet entries in the physics material library and get_material lookup",
        "timeout": 30,
        "runner":  "pytest",
    },
    {
        "name":    "issue312_medical",
        "file":    "test_issue312_medical.py",
        "desc":    "Medical imaging volumes as SDFs: NIfTI-1 and DICOM read built in (explicit/implicit VR, sequences skipped, slice order, flipped axes, HU, uneven spacing), anisotropic PixelSpacing, gantry-tilted/sheared stacks resampled, mixed orientations refused, ImportError naming the medical extra, crop/resample/smooth, ScanObject within half a voxel of a CT phantom's exact distance and a lower bound on the distance to its own surface, keep_largest/fill_holes/band, orientation, lattice CSG, the CT vertebra example",
        "timeout": 300,
    },
    {
        "name":    "library_boundary",
        "file":    "test_library_boundary.py",
        "desc":    "Core never imports a domain library: building, sampling, STL export and saving in a fresh interpreter leave fluidform.medical/physics/flow unloaded; static check of every core module's imports (only extensions.py may, inside a function); lazy names and old imports still reach the libraries; the extension hook (Build tab's Structure section from physics, scene-file object types, a broken extension warns)",
        "timeout": 300,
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

_TEMP_PREFIX = "fluidform-test-"


def _sweep_stale_temp(max_age_s: float = 3600.0) -> None:
    """Delete per-suite temp folders an earlier run left behind (it was killed
    before its `finally` ran). Only our own prefix, and only folders older
    than an hour, so a run going on alongside this one keeps its files."""
    root = Path(tempfile.gettempdir())
    now = time.time()
    for d in root.glob(_TEMP_PREFIX + "*"):
        try:
            if d.is_dir() and now - d.stat().st_mtime > max_age_s:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass


def run_suite(suite: dict, tests_dir: Path, repo_root: Path,
              verbose: bool, timeout: int | None) -> tuple[str, int]:
    """
    Run one suite in a subprocess.  Returns (status, skipped checks): status is
    'pass', 'fail', 'timeout' or 'skip' (the suite exited SKIP_EXIT); the count
    is the lines starting "[SKIP]" that a passing suite printed.
    """
    script = tests_dir / suite["file"]
    if not script.exists():
        print(f"  {SKIP_STR}  {suite['file']} — not found")
        return "skip", 0

    env = os.environ.copy()
    pp  = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(repo_root) + (os.pathsep + pp if pp else "")
    # Each suite gets its own temp folder, deleted when it ends, so files a
    # test writes with `tempfile` and never removes (a 200 MB STEP export,
    # say) don't pile up run after run. See _sweep_stale_temp for killed runs.
    tmp = tempfile.mkdtemp(prefix=_TEMP_PREFIX + suite["name"] + "-")
    env["TMPDIR"] = env["TEMP"] = env["TMP"] = tmp

    t_max = timeout if timeout is not None else suite["timeout"]

    # Most suites are plain scripts with a `__main__` block. A few (e.g.
    # pytest.mark.parametrize-based files with no __main__) need to be run
    # under pytest itself to actually execute their tests.
    if suite.get("runner") == "pytest":
        cmd = [sys.executable, "-m", "pytest", str(script), "-q"]
    else:
        cmd = [sys.executable, str(script)]

    # Output is always captured (the skip count is read from it); --verbose
    # prints it once the suite ends.
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            env=env,
            cwd=str(repo_root),
            timeout=t_max,
        )
    except subprocess.TimeoutExpired as e:
        if verbose:
            sys.stdout.write((e.stdout or b"").decode(errors="replace"))
            sys.stderr.write((e.stderr or b"").decode(errors="replace"))
        return "timeout", 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    out = (result.stdout or b"").decode(errors="replace")
    if verbose:
        sys.stdout.write(out)
        sys.stderr.write((result.stderr or b"").decode(errors="replace"))
        sys.stdout.flush()
    skip_lines = [ln.strip() for ln in out.splitlines() if ln.lstrip().startswith("[SKIP]")]
    n_skipped = len(skip_lines)

    if result.returncode == 0:
        return "pass", n_skipped
    elif result.returncode == SKIP_EXIT:
        why = skip_lines[0] if skip_lines else ""
        if why and not verbose:
            print(f"    {why}")
        return "skip", n_skipped
    else:
        if not verbose:
            # Show the last 40 lines of each stream on failure for context
            # (a suite that raises leaves its traceback on stderr)
            for label, stream in (("last output", result.stdout), ("stderr", result.stderr)):
                lines = (stream or b"").decode(errors="replace").splitlines()
                if not lines:
                    continue
                print(f"    ┌─ {label} " + "─" * (40 - len(label)))
                for ln in lines[-40:]:
                    print(f"    │ {ln}")
                print("    └───────────────────────────────────────────")
        return "fail", 0


def _shard(suites: list[dict], k: int, n: int) -> list[dict]:
    """The ``k``-th of ``n`` parts of ``suites`` (1-based), in their order.
    The longest time limits are dealt out first, each to the part with the least
    so far: taking every n-th suite put both long ones in the same part."""
    load, part = [0] * n, {}
    for s in sorted(suites, key=lambda s: -s.get("timeout", 300)):
        i = load.index(min(load))
        load[i] += s.get("timeout", 300)
        part[s["name"]] = i
    return [s for s in suites if part[s["name"]] == k - 1]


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
        "--no-skips",
        action="store_true",
        help="Fail if a suite skipped itself or any of its checks (for jobs where everything should run).",
    )
    parser.add_argument(
        "--allow-skip",
        action="append",
        default=[],
        metavar="SUITE",
        help="With --no-skips: exact name of a suite that may skip (repeatable).",
    )
    parser.add_argument(
        "--shard",
        default=None,
        metavar="K/N",
        help="Run only the K-th of N parts of the selected suites (1-based), evened out by the suites' time limits.",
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
        targets = _shard(targets, k, n)

    if not targets:
        print("No suites to run.")
        return 1

    # ── Run ──────────────────────────────────────────────────────────────────
    print("=" * 62)
    print("FluidForm Renderer Test Suite")
    print("=" * 62)

    results: list[tuple[str, str, float, int]] = []   # (name, status, elapsed_s, skipped checks)
    _sweep_stale_temp()

    for suite in targets:
        label = f"[{suite['name']}]"
        print(f"\n{_col('1', label)}  {suite['desc']}")

        t0     = time.perf_counter()
        status, n_skipped = run_suite(suite, tests_dir, repo_root, args.verbose, args.timeout)
        elapsed = time.perf_counter() - t0

        results.append((suite["name"], status, elapsed, n_skipped))

        if status == "pass":
            note = f"  ({n_skipped} check{'s' if n_skipped != 1 else ''} skipped)" if n_skipped else ""
            print(f"  {PASS_STR}  {elapsed:.1f}s{note}")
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
    n_pass    = sum(1 for _, s, _, _ in results if s == "pass")
    n_fail    = sum(1 for _, s, _, _ in results if s == "fail")
    n_timeout = sum(1 for _, s, _, _ in results if s == "timeout")
    n_skip    = sum(1 for _, s, _, _ in results if s == "skip")
    n_partial = sum(1 for _, s, _, k in results if s == "pass" and k)
    n_checks  = sum(k for _, s, _, k in results if s == "pass")

    print()
    print("─" * 62)
    print(f"Results:  {n_pass} passed  |  {n_fail} failed  |  "
          f"{n_timeout} timed out  |  {n_skip} skipped")
    if n_partial:
        print(f"          {n_checks} check{'s' if n_checks != 1 else ''} skipped inside "
              f"{n_partial} passing suite{'s' if n_partial != 1 else ''}")
    print()
    print(f"  {'Suite':<25}  {'Status':<10}  Elapsed")
    print(f"  {'─'*25}  {'─'*10}  ─────────")
    for name, status, elapsed, n_skipped in results:
        if status == "pass":
            status_col = PASS_STR
        elif status == "fail":
            status_col = FAIL_STR
        elif status == "timeout":
            status_col = TIME_STR
        else:
            status_col = SKIP_STR
        note = f"  ({n_skipped} skipped)" if status == "pass" and n_skipped else ""
        print(f"  {name:<25}  {status_col:<10}  {elapsed:.1f}s{note}")
    print("─" * 62)

    ok = n_fail == 0 and n_timeout == 0
    if args.no_skips:
        unknown = sorted(set(args.allow_skip) - {s["name"] for s in SUITES})
        if unknown:
            print(f"--allow-skip: no such suite: {', '.join(unknown)}")
            ok = False
        skipped = [name for name, s, _, k in results
                   if (s == "skip" or (s == "pass" and k)) and name not in args.allow_skip]
        if skipped:
            print(f"--no-skips: skipped here, in whole or in part: {', '.join(skipped)}")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
