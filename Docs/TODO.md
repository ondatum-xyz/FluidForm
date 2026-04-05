FluidForm – Improvement Roadmap
Once items are complete, review the TODO list, move fully completed projects to DONE.md.
Update ARCHITECTURE.md. Review and update TODO.md.
================================
Legend: [ ] pending  [x] done  [-] in progress

--------------------------------------------------------------------------------
PHYSICS LAYER  (new: fluidform/Physics/)
--------------------------------------------------------------------------------

  [x] #11 Gas models — CaloricallyPerfectGas, Van der Waals, Peng-Robinson EOS
          Input: γ, M_mol, or species name
          Output: ρ, a, h, Z (compressibility), Cp, Cv
          File: fluidform/Physics/gas_models.py

  [x] #12 Isentropic compressible flow
          Mach-stagnation ratios, A/A*, choked throat sizing,
          thrust coefficient CF, Isp, exit velocity, Vandenkerckhove Γ
          File: fluidform/Physics/isentropic_flow.py
          Depends: #11

  [x] #13 Shock models — normal shock, oblique shock, Prandtl-Meyer expansion
          Rankine-Hugoniot normal shock, θ-β-M oblique shock,
          Prandtl-Meyer fan, over/under-expanded nozzle regime analysis
          File: fluidform/Physics/shock_models.py
          Depends: #11, #12

  [x] #14 Heat transfer — Bartz correlation, wall conduction, regen cooling
          Hot-gas h via Bartz, adiabatic wall T, 1D resistance stack,
          Dittus-Boelter coolant-side h, axial T_wall(z) and q(z) profiles
          File: fluidform/Physics/heat_transfer.py
          Depends: #11, #12

  [x] #15 Pipe hydraulics — Darcy-Weisbach, Moody chart, choked orifice, injector
          Friction factor (Colebrook-White / Haaland), minor losses,
          compressible orifice (choked/unchoked), showerhead injector sizing
          File: fluidform/Physics/pipe_hydraulics.py
          Depends: #11, #12

  [x] #16 Combustion thermochemistry — adiabatic T, O/F sweep, propellant library
          Frozen-equilibrium energy balance, γ_eff, M_mol, c*, Isp vs O/F curve
          Propellant library: LOx, LH2, Ethanol, Methane, Kerosene, H2O2, MMH, N2O
          Optional NASA CEA backend via rocketcea
          File: fluidform/Physics/combustion.py
          Depends: #11

  [x] #17 Nozzle design — Rao parabolic bell, conical, full contour generator
          Rao 80% bell (industry standard), conical, convergent arc,
          outputs [(r, z)] profile consumed directly by RevolutionSolid
          File: fluidform/Physics/nozzle_design.py
          Depends: #11, #12

--------------------------------------------------------------------------------
NEW GEOMETRY PRIMITIVES
--------------------------------------------------------------------------------

  [x] #18 RevolutionSolid — sweep 2D profile [(r,z)] around Z axis
          Analytic SDF via closest-point-on-polyline in r-z half-plane,
          or pre-baked to SDF grid (reuse MeshObject infrastructure).
          Primary consumer: nozzle wall, combustion chamber, injector plate.
          File: fluidform/Primitives.py
          Depends: nothing (standalone geometry primitive)

--------------------------------------------------------------------------------
ADVANCED EXAMPLES
--------------------------------------------------------------------------------

  [x] #19 1 kN N2O/Ethanol rocket engine (capstone example)
          Full design chain: combustion → isentropic sizing → Rao nozzle →
          Bartz thermal → multi-variable cooling optimisation → injector hydraulics.
          Geometry: nozzle wall (RevolutionSolid), helical cooling channels
          (Helix primitives), injector plate, cutaway section.
          Printed design summary with material trade-off analysis.
          File: Examples/advanced_rocket_engine.py
          Depends: #11–#18

--------------------------------------------------------------------------------
PERFORMANCE SPRINT  (priority: launch fast, feel snappy)
--------------------------------------------------------------------------------

  [x] #2  Progressive quality rendering — fast first frame + auto-refinement
          On launch: compile quality=0 only, show first frame immediately.
          When camera stops: auto-step quality 0 → 1 → 2 after 0.3 s / 1.0 s still.
          Pixel stride tapers 4 → 2 → 1 as scene settles.
          Files: SceneRenderer.py — precompile(), render(), run() loop

  [x] #3  Adaptive LOD for lattice SDF (Gyroid, Schwarz P, TPMS, Grid)
          Near pixels: full sin/cos evaluation.
          Mid/far pixels: drop harmonics, then fall back to parent bounding SDF.
          Extend over-relaxation step scale for far-field lattice rays.
          Files: SceneRenderer.py render_visibility kernel, Infills.py

  [x] #4  TAA — temporal frame accumulation when camera is stationary
          Add pixels_accum buffer; blend new frames in with 1/N weight.
          Jitter ray origin by sub-pixel Halton offset each frame.
          Reset on camera move or scene change.
          16 accumulated frames ≈ quality-2 result at quality-0 cost.
          Files: SceneRenderer.py — render(), render_visibility

  [x] #5  BVH dirty flag — skip rebuild when scene hasn't changed
          Add _bvh_dirty flag; set True on add/remove/move object.
          _build_bvh() becomes a no-op when clean.
          Prerequisite for interactive editing and fluid integration.
          Files: SceneRenderer.py — Scene.__init__, _build_bvh, add/remove/move helpers

--------------------------------------------------------------------------------
HIGH PRIORITY
--------------------------------------------------------------------------------

SDF updates:
  [x] Implement useful SDF's (RoundedBox, Ellipsoid, HexPrism, Octahedron, RoundedCylinder, Link) from iquilezles.org
  [ ] Further IQ primitives: Triangular prism, Cone, Solid angle, Cut sphere, Cut hollow sphere

  [x] Implement Voxeliser — fluidform/Voxelizer.py: GPU kernel, to_csv(), to_numpy_rgba(), show()

FLUID / PARTICLE VISUALISATION
  [x] Wire up FluidSystem into Scene — pass fluid as objects[]; detected as FluidSystem, rendered via gui_scene.particles()
  [x] Render fluid particles as metaballs (SDF smooth-union in FluidSystem.SDF via spatial hash 3×3×3 neighbourhood)
  [x] Auto-step fluid physics in render() loop — Scene.render() calls fs.update(dt) each frame;
        clamped to 1/30 s; controlled via renderer.fluid_paused and renderer.fluid_speed
  [x] Fluid–obstacle coupling — set fluid.obstacle = geometry_obj; render() passes it to step_physics()
  [ ] Interactive fluid controls in GUI: spawn particles at runtime, reset, pause/step buttons
  [ ] Fluid metaball SDF integration into ray march pipeline
        (currently particles rendered as billboards only; FluidSystem.SDF() exists but unused in render)

CONTROLS FREEZE
  [x] GUI freezes when mouse over the control/slicing/capture menu — moved to separate tkinter OS window (ControlsWindow.py).

IMPROVED EXAMPLES
  [ ] Work through the example files to identify the best examples
  [ ] Reduce the number of examples to highlight basic functionality and visually or technically impressive examples.
  [ ] Divide examples into these catagories in thew folder strucutre.
  [ ] Overall reduce and clean up the number of examples.

ADAPTIVE GEOMETRY
  [ ] Adaptive LOD for lattice infills — coarser SDF far from camera, fine near camera
  [ ] Adaptive hit threshold in render_visibility: tighter epsilon near camera (d < 0.001 * d_total * pixel_radius)

EXAMPLES REFRESH
  [ ] Clean up main.py into a minimal showcase scene
  [ ] Add an examples/ folder with individual demo scripts:
        examples/gyroid_box.py       — single gyroid-infilled box
        examples/schwarz_lattice.py  — skeletal Schwarz P structure
        examples/boolean_ops.py      — intersection / subtraction / union demo
        examples/fluid_sim.py        — fluid in a container
        examples/multi_material.py   — glass + metal + ceramic
  [ ] Add a README quickstart showing how to run each example

--------------------------------------------------------------------------------
MEDIUM PRIORITY
--------------------------------------------------------------------------------

RENDERING IMPROVEMENTS
  [ ] SSAO (Screen-Space Ambient Occlusion) — sample hemisphere in render_shading
  [ ] Image-Based Lighting (IBL) — load an HDRI and sample for env specular/diffuse
  [ ] Depth of Field — thin-lens model using vis_depth G-buffer
  [ ] Implement oob_mode clipping in render_visibility GPU kernel
        (parameter is passed but never used inside the kernel body)
  [ ] RT mode: multi-importance sampling (MIS) — balance BSDF and light sampling
  [ ] RT mode: volumetric scattering — fog / participating media for glass objects
  [ ] RT mode: denoiser — OIDN or SVGF temporal denoiser for faster convergence

GEOMETRY ADDITIONS
  [ ] Smooth boolean blend radius per object pair (smooth_union, smooth_subtraction)
  [ ] Displacement map support — sample a texture/field to offset surface normals
  [ ] Additional TPMS types: FischerKoch, SplitP, Gyroid-Shell
  [ ] SDF tiling / instancing — repeat objects in a grid without N copies in BVH
  [ ] Pipe network builder — connect Pipe primitives at joints automatically

EXPORT / SLICING
  [ ] STL export resolution control exposed via API (default voxel size argument)
  [ ] Multi-material STL export — separate mesh per material
  [ ] Slice-to-PNG export — render cross-section images for layer-by-layer review
  [ ] STEP / BREP export investigation (via external lib like CadQuery)

--------------------------------------------------------------------------------
LOWER PRIORITY
--------------------------------------------------------------------------------

SCENE MANAGEMENT
  [ ] Scene serialisation to JSON — save/load object list, materials, camera pose
  [ ] Undo/redo stack for interactive sessions
  [ ] Live material editor — tweak albedo/roughness/metallic sliders at runtime
  [ ] Object picker — click pixel → identify hit object_id → highlight in GUI

COMPLETE EXISTING STUBS
  [x] Vozelizer.py — replaced by Voxelizer.py (full GPU voxeliser with CSV/numpy export)
  [ ] Field.py — expose field influence strength in GUI slider
  [ ] FluidSystem particle→SDF export for printing (freeze a fluid shape)

TECHNICAL DEBT
  [x] Delete fluidform/SceneRenderer_Optimizations_Implementation.py (superseded)
  [x] Delete fluidform/SceneRenderer_Optimization_Guide.md (superseded)
  [x] Delete fluidform/SceneRenderer_Performance_Analysis.md (superseded)
  [x] Remove unused "SceneRenderer copy.py" artefact (not found — already gone)
  [ ] Add type annotations to GeometryObject public API
  [ ] Write at least smoke-test unit tests (SDF value checks for Box, Sphere, Gyroid)

--------------------------------------------------------------------------------
DONE (reference)
--------------------------------------------------------------------------------

  [x] Remove recording mode — Capture tab and video_manager removed from controls
  [x] SDF slice visualisation without build volume — clip slice to BVH scene AABB;
        fix slice_sdf_density_nom to scale from object extents not grid_bounds
  [x] RT compilation at startup — precompile() now compiles RT as step 4/4;
        switching to Ray Trace is instant with no mid-session freeze
  [x] RT orbit preview — hold last path-traced frame during camera movement instead
        of strided raster (eliminated jagged gaps from stride=4 rendering)
  [x] RT glass BSDF fix — 8 bounces (was 5), RR from bounce 3 (was 2),
        refraction offset 0.001 (was 0.02); glass now transparent not metallic
  [x] RT metal BSDF fix — Fresnel-weighted throughput fresnel_schlick(cos_i, F0)
        replaces raw albedo; correct energy-conserving conductor response
  [x] BVH GPU traversal — stack-based O(log N) SDF evaluation
  [x] Over-relaxation in sphere tracing (ω = 1.2 when d > 1.0)
  [x] Shadow optimisation — BVH in calc_soft_shadow_optimized, min step size
  [x] Metal reflection multi-light fix — calculate_lighting for all lights on hit
  [x] Reflection back-face normal fix — flip n_ref when n_ref·view_ref < 0
  [x] Quality=0 metal/glass fix — Fresnel ambient + alpha blend for cheap path
  [x] Camera clipping fix — removed t_exit hard boundary; increased AABB padding
  [x] FPS counter + 60 FPS frame limiter
  [x] Pixel stride fix — quality=2 gets stride during motion too
  [x] Precompile verbose status — step descriptions + elapsed times in GUI & console
  [x] Standard rendering mode — cel-shading with 3-band tone quantisation (n·l → 0.2/0.55/1.0);
        glass objects get lightweight Fresnel rim + alpha blend; replaces quality 0/1/2 presets
        as the default fast mode; no edge-detection pass
  [x] Ray Trace rendering mode — unidirectional path tracer with 5-bounce throughput,
        AABB-bounded ray start (fixes step-budget stripe artefacts), Lambertian direct
        lighting, cosine-weighted hemisphere sampling, ACES tonemapping
  [x] Lazy RT compilation — first use of Ray Trace mode triggers a one-time JIT compile
        with a loading screen; precompile() covers Standard only (no startup freeze)
  [x] Build plate / floor visible in both modes — render_overlays() called in Standard
        kernel; get_background() used for RT missed rays
  [x] Glass refraction fix in RT — origin offset along refracted direction (rd*0.02)
        prevents self-re-intersection inside glass geometry
  [x] Physics layer — fluidform/Physics/: gas_models, isentropic_flow, shock_models,
        heat_transfer, pipe_hydraulics, combustion, nozzle_design, optimization (#11–#17)
  [x] RevolutionSolid primitive — analytic SDF for 2D profile swept around an axis (#18)
  [x] 1 kN rocket engine example — full physics-driven design chain with multi-variable
        cooling optimisation and FluidForm geometry (#19)
  [x] Renderer test suite — Tests/Renderer/ with regression, standard, RT convergence,
        and mode-switching test files (57 tests); updated existing wireframe/RT/integration
        tests; all suites registered in run_tests.py
