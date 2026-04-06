⚠ This file is superseded. Completed work is now tracked in Docs/CHANGELOG.md.
────────────────────────────────────────────────────────────────────────────────
ARCHIVE (retained for reference)
FluidForm – Completed Work
==========================

--------------------------------------------------------------------------------
RENDERING
--------------------------------------------------------------------------------

  [x] Standard rendering mode — cel-shading with 3-band tone quantisation
        (n·l → 0.2 / 0.55 / 1.0); glass objects get Fresnel rim + alpha blend;
        replaces quality 0/1/2 presets; no edge-detection pass

  [x] Ray Trace rendering mode — unidirectional path tracer, 8 bounces,
        AABB-bounded ray start, Lambertian direct lighting, cosine-weighted
        hemisphere sampling, ACES tonemapping + γ2.2

  [x] Progressive RT refinement — stride 4 → 2 → 1; block-fill display
        (_rt_fill_blocks) during coarse phases; continuous accumulation at stride=1

  [x] RT orbit mode fix — orbit now renders one fresh single-sample RT frame per
        step (noisy but live); progressive accumulation restarts when orbit stops.
        Previously orbit froze the image because is_moving=True blocked accumulation.

  [x] RT orbit preview — hold last path-traced frame during pan/zoom instead of
        strided rasteriser (eliminated jagged gaps from stride=4 raster preview)

  [x] RT glass BSDF fix — 8 bounces (was 5), RR from bounce 3, refraction offset
        0.001; glass is now transparent not metallic

  [x] RT metal BSDF fix — fresnel_schlick(cos_i, F0) throughput; correct
        energy-conserving conductor response

  [x] Lazy RT compilation — first use of Ray Trace triggers one-time JIT compile
        with loading screen; precompile() covers Standard only (no startup freeze)

  [x] Build plate / floor visible in both modes — render_overlays() in Standard;
        get_background() for RT missed rays

  [x] Glass refraction fix in RT — origin offset along refracted direction (rd×0.02)

  [x] Progressive quality rendering — pixel stride tapers 4 → 2 → 1 as scene settles

  [x] TAA — temporal frame accumulation when camera is stationary

  [x] Precompile verbose status — step descriptions + elapsed times in GUI & console

  [x] Adaptive LOD (d_scene fix) — lod_min uses d_scene (within-scene depth),
        NOT d_total (camera distance); prevents radial artifact from inflated min-step

  [x] RT mode: adaptive sampling — Welford online variance per RGB channel stored in
        rt_m2 (vec3 field).  rt_converged mask (i32 field) set by _rt_mark_converged()
        every 8 full-resolution frames.  render_raytrace_sample skips converged pixels
        (stride==1 only).  All buffers zeroed in _rt_clear(). Convergence threshold
        exposed as scene.rt_adaptive_threshold (default 0.001).
        Expected 3–10× throughput gain on scenes with large uniform regions.

  [x] Depth of Field — thin-lens model + screen-space CoC
        RT mode: per-sample aperture-disk jitter in render_raytrace_sample; ray
        converged to focal_distance world units from camera. Physically accurate.
        Raster mode: _apply_dof_blur() gathers 16-sample Vogel-disk kernel per pixel,
        radius = aperture * |depth - focal_distance| / focal_distance, capped at 20 px.
        Output written to pixels_dof; displayed in show() when render_mode == 0.
        API: scene.dof_enabled = True; scene.focal_distance = 8.0; scene.aperture = 0.05
        New uniform fields: dof_enabled (i32), focal_distance (f32), aperture (f32).

  [x] Remove recording mode — Capture tab and video_manager removed from ControlsWindow

  [x] SDF slice visualisation without build volume — clip to BVH scene AABB

--------------------------------------------------------------------------------
PERFORMANCE
--------------------------------------------------------------------------------

  [x] BVH GPU traversal — stack-based O(log N) SDF evaluation via bvh_nodes[]

  [x] Over-relaxation in sphere tracing — ω = 1.2× step when d > 1.0

  [x] Shadow optimisation — BVH in calc_soft_shadow_optimized, min step size

  [x] BVH dirty flag — _bvh_dirty; _build_bvh() is no-op on clean frames

  [x] FPS counter + 60 FPS frame limiter

  [x] Pixel stride fix — quality=2 gets stride during motion too

--------------------------------------------------------------------------------
BUG FIXES
--------------------------------------------------------------------------------

  [x] Metal reflection multi-light fix — calculate_lighting for all lights on hit

  [x] Reflection back-face normal fix — flip n_ref when n_ref·view_ref < 0

  [x] Quality=0 metal/glass fix — Fresnel ambient + alpha blend for cheap path

  [x] Camera clipping fix — removed t_exit hard boundary; increased AABB padding

  [x] Controls freeze fix — GUI controls moved to separate tkinter OS window
        (ControlsWindow.py); Taichi window no longer freezes when mouse is over panel

  [x] RT orbit freeze — see RENDERING above

--------------------------------------------------------------------------------
GEOMETRY PRIMITIVES
--------------------------------------------------------------------------------

  [x] IQ set 1 — RoundedBox, Ellipsoid, HexPrism, Octahedron, RoundedCylinder, Link
        (fluidform/Primitives.py)

  [x] IQ set 2 — Cone (sdCappedCone), TriangularPrism (sdTriPrism), CutSphere
        (sdCutSphere), CutHollowSphere (sdCutHollowSphere), SolidAngle (sdSolidAngle)
        (fluidform/Primitives.py)

  [x] IQ set 3 — RoundCone (sdRoundCone, type_id 26), DeathStar (sdDeathStar, type_id 27),
        Vesica (sdVesica, type_id 28); Python classes in Primitives.py; GPU helpers
        _sdf_round_cone/_sdf_death_star/_sdf_vesica in SceneRenderer.py; 189 smoke tests pass

  [x] Full type_id dispatch — ALL 26 primitive types now mapped in sync_objects_to_gpu
        and evaluate_primitive; 14 new _sdf_* GPU helpers added to SceneRenderer.py;
        duplicate Cone class removed from Primitives.py; 165 smoke tests pass

  [x] GPU helper Taichi compatibility fixes — three bugs introduced with the new helpers:
        • _sdf_pyramid: ti.sign() doesn't exist in Taichi 1.7.4; rewrote with proper IQ
          sdPyramid formula (normalised unit-base space, explicit sign conditional)
        • _sdf_octahedron: return inside else branch → "return inside non-static if"
          error; restructured with dist variable initialised before branches
        • _sdf_cut_hollow_sphere: variable d declared inside if/else → "name not defined"
          at return site; initialised d before the branch

  [x] Dynamic scene example — example_dynamic_spheres.py: solid gold sphere vs
        gyroid-infilled sphere counter-orbiting; driven by per-frame attribute
        mutation + sync_objects_to_gpu()

  [x] RevolutionSolid — analytic SDF for 2D (r, z) profile swept around Z axis;
        primary use: nozzle contours from nozzle_design.py

--------------------------------------------------------------------------------
FLUID / PARTICLE VISUALISATION
--------------------------------------------------------------------------------

  [x] Wire up FluidSystem into Scene — pass as objects[]; rendered via
        gui_scene.particles() (billboard rendering, not ray-marched)

  [x] Fluid particle metaballs — FluidSystem.SDF() uses smooth-union over 3×3×3
        spatial-hash neighbourhood

  [x] Auto-step fluid physics in render() loop — Scene.render() calls
        fs.update(min(dt, 1/30) × fluid_speed) each frame

  [x] Fluid–obstacle coupling — fluid.obstacle = geometry_obj; passed to
        step_physics() automatically each frame

--------------------------------------------------------------------------------
VOXELIZER
--------------------------------------------------------------------------------

  [x] Voxelizer.py — GPU kernel converts scene SDF → solid-fill voxel grid;
        to_csv(), to_numpy_rgba(), show() (rotating point-cloud viewer)

  [x] Voxelizer showcase example — Examples/example_voxelizer.py:
        gyroid cube, Schwarz-P sphere, solid torus; stats printout + CSV export

  [x] Deleted Vozelizer.py orphan — replaced by correctly-spelled Voxelizer.py

--------------------------------------------------------------------------------
PHYSICS LAYER  (fluidform/Physics/)
--------------------------------------------------------------------------------

  [x] #11 gas_models.py — CaloricallyPerfectGas, VanDerWaals, PengRobinson EOS

  [x] #12 isentropic_flow.py — Mach ratios, A/A*, CF, Isp, Vandenkerckhove Γ

  [x] #13 shock_models.py — normal shock, oblique shock, Prandtl-Meyer expansion

  [x] #14 heat_transfer.py — Bartz correlation, Dittus-Boelter, 1D wall resistance

  [x] #15 pipe_hydraulics.py — Darcy-Weisbach, Moody chart, choked orifice, injector

  [x] #16 combustion.py — frozen-equilibrium adiabatic T, O/F sweep, NASA-CEA wrapper

  [x] #17 nozzle_design.py — Rao 80% bell, conical, convergent-arc contour generator

  [x] optimization.py — multi-variable constrained cooling channel optimiser

--------------------------------------------------------------------------------
EXAMPLES
--------------------------------------------------------------------------------

  [x] advanced_rocket_engine.py — full 1 kN N2O/Ethanol design chain: combustion →
        isentropic → Rao nozzle → Bartz thermal → cooling optimisation → injector

  [x] example_voxelizer.py — voxelizer showcase (see VOXELIZER above)

  [x] example_fluid_system.py / example_fluid_gyroid.py — fluid examples updated
        with obstacle coupling and auto-step (no manual render loop boilerplate)

  [x] Examples consolidated — 21 → 13 curated examples; 8 archived to Archive/;
        all kept examples given module docstrings; Examples/README.md written

--------------------------------------------------------------------------------
TEST SUITE
--------------------------------------------------------------------------------

  [x] Tests/Renderer/ — regression, standard mode, RT convergence, mode-switching
        (57 tests); all registered in run_tests.py

  [x] test_sdf_primitives.py — SDF value + sign + Lipschitz tests for Box, Sphere,
        Cylinder, Torus, Capsule, Cone, Pipe, Gyroid; plus 6 new IQ cases

  [x] test_sphere_tracer_lod.py — 7-section diagnostic suite (A–G):
        CSG values, depth variance, radial uniformity, near/far LOD, step exhaustion,
        normal variation, ComplexGyroid benchmark — all 7 sections pass

--------------------------------------------------------------------------------
TECHNICAL DEBT CLEARED
--------------------------------------------------------------------------------

  [x] Deleted SceneRenderer_Optimizations_Implementation.py (superseded)
  [x] Deleted SceneRenderer_Optimization_Guide.md (superseded)
  [x] Deleted SceneRenderer_Performance_Analysis.md (superseded)
  [x] Deleted capture_examples.py (used removed Capture tab)
  [x] "SceneRenderer copy.py" — confirmed already deleted
  [x] Vozelizer.py misspelled orphan — replaced by Voxelizer.py

  [x] oob_mode clipping in render_visibility GPU kernel — oob_mode == 0 now properly
        clips geometry to the build volume by max()-ing the scene SDF against the BV
        exterior SDF (sd_box or sd_cylinder) before the hit test. Previously oob_mode
        was passed to the kernel signature but completely ignored inside the loop body.

--------------------------------------------------------------------------------
GEOMETRY ADDITIONS
--------------------------------------------------------------------------------

  [x] Additional TPMS types — FischerKoch, SplitP, GyroidShell (Apr 2026)
        Python classes in fluidform/Infills.py; GPU helpers _sdf_fischerkoch /
        _sdf_splitp / _sdf_gyroidshell in SceneRenderer.py; dispatched at type_id
        29 / 30 / 31 respectively; coord_type (Cartesian/Cylindrical/Polar) and
        field-driven thickness/blending fully supported.

  [x] IQ set 3 primitives — RoundCone (26), DeathStar (27), Vesica (28)
        Python classes, GPU helpers, sync + dispatch; 189 smoke tests pass.

--------------------------------------------------------------------------------
EXPORT / SLICING
--------------------------------------------------------------------------------

  [x] STL export resolution control — MarchingCubes.export_sdf_to_stl(scene,
        filename, resolution=128).  ``resolution`` kwarg was always present but
        undocumented; now documented with guidance: 64=draft, 128=standard,
        256=high, 512=very high quality.

  [x] Multi-material STL export — MarchingCubes.export_multi_material_stl(scene,
        base_filename, resolution=128).  Groups objects by material colour,
        samples each group's union SDF separately, writes one STL per group
        (e.g. part_mat0.stl, part_mat1.stl …).

--------------------------------------------------------------------------------
TECHNICAL DEBT CLEARED (continued)
--------------------------------------------------------------------------------

  [x] Type annotations on GeometryObject public API — __init__, union /
        subtraction / intersection, surface_roughen annotated with standard
        Python typing.  Used TYPE_CHECKING guard to avoid conflict with Taichi's
        eager annotation inspection on @ti.func-decorated methods.

  [x] oob_mode clipping in render_visibility GPU kernel (fix, Apr 2026) —
        d_bv initialised before the branch (Taichi requires vars declared before
        conditionals); bv_shape read from uniforms inside the kernel.

  [x] Slice-to-PNG export — SceneVoxelizer.to_slice_png(output_dir, axis='z',
        resolution=None, colormap='material').  Exports one PNG per layer along
        the chosen axis; 'material' mode: RGBA with per-object colour + solid
        mask in alpha; 'solid' mode: greyscale mask.  Requires Pillow.
        Intended for layer-by-layer review and image-stack slicers.

  [x] SDF domain repetition / tiling — GeometryObject.tile(period_x, period_y,
        period_z, count_x, count_y, count_z).  Wraps the existing SDF with domain
        repetition (fract/clamp fold) at compile time.  O(1) GPU cost for any
        number of copies; supports infinite or bounded grids per axis.

  [x] Scene serialisation to JSON — fluidform/SceneIO.py, save_scene() +
        load_scene().  Serialises all primitives (Sphere, Box, Cylinder, all IQ
        set 1/2/3, all TPMS, Thread, Pipe, …), materials, CSG trees, build volume,
        camera pose, and lights.  FluidSystem / MeshObject / PointCloud skipped
        with warning.  Round-trip tested (2-object scene with CSG intersection).

--------------------------------------------------------------------------------
SCENE MANAGEMENT (Apr 2026)
--------------------------------------------------------------------------------

  [x] Object picker — Ctrl+click to identify the scene object under the cursor.
        camera.update() fires pick_callback on Ctrl+LMB PRESS event.
        Scene.pick_object_at(norm_x, norm_y) reads vis_id G-buffer at pixel,
        returns the matching GeometryObject, prints one-line summary to console.
        GPU highlight via _apply_highlight_overlay(): copies pixels_accum →
        pixels_dof with a 50% warm-yellow tint on selected object pixels.
        Press 'x' to deselect. API: scene.picked_object, scene.picked_object_id,
        scene.clear_pick().

--------------------------------------------------------------------------------
RENDERING (Apr 2026)
--------------------------------------------------------------------------------

  [x] RT adaptive sampling — Welford M2 variance per RGB channel (rt_m2 field).
        _rt_mark_converged() scanned every 8 full-res frames; pixels below
        rt_adaptive_threshold (default 0.001) skipped in render_raytrace_sample.
        All buffers cleared in _rt_clear(). 3–10× throughput gain on uniform
        regions (background, flat walls). API: scene.rt_adaptive_threshold.

  [x] Depth of Field — thin-lens + screen-space CoC (Apr 2026).
        RT: thin-lens sampling per path-trace sample: aperture disk jitter +
        focal-plane ray convergence. Raster: _apply_dof_blur() Vogel-disk 16-
        sample CoC gather → pixels_dof. Blended with highlight in show().
        API: scene.dof_enabled, scene.focal_distance, scene.aperture.
