# Rocket Engine — Printability Roadmap

Progress tracker for the `advanced_rocket_engine.py` example.
Goal: a single-file script that produces a **watertight, slicer-ready STL** of a
complete 1 kN regeneratively-cooled engine, validated for FDM/SLA printing.

Legend: `[ ]` pending · `[-]` in progress · `[x]` done

---

## Done

- [x] `CircularHolePattern` — O(1) SDF primitive for N holes on a bolt-circle
- [x] `make_injector_plate()` — ox + fuel orifices, manifold pockets, igniter port, bolt holes
- [x] Hollow regenerative cooling jacket — helical channels subtracted from chamber wall
- [x] Chamber–injector flange with bolt holes
- [x] Nozzle-exit flange with bolt holes
- [x] Propellant inlet ports (ox + fuel) with bores through the jacket
- [x] STL export — full assembly + cutaway via `MarchingCubes` at 256³
- [x] Printability report — overhang fraction, score, build height via `PrintabilityAnalyser`
- [x] Minimum feature-size check printed to console
- [x] **1.1** Angled unlike-doublet orifices — `tilt_deg` on `CircularHolePattern`; ox tilts outward, fuel inward; impingement height `h_imp` printed
- [x] **2.2** Coolant manifold end-cap rings — `Pipe` annular grooves subtracted at top & bottom of cooling jacket
- [x] **2.3** Nozzle convergent cooling channels — helical channels subtracted from `RevolutionSolid` nozzle wall
- [x] **2.4** Min wall thickness check — land-width computed; FDM/SLA thresholds printed in feature table
- [x] **3.1** Build-direction recommendation — both ±Y orientations analysed; best reported; split-body warning if > 20 %
- [x] **4.2** Watertight validation — `trimesh` post-export check with auto-repair fallback
- [x] **6.3** `CircularHolePattern`, `make_injector_plate`, `EngineGeometry`, `BuildPlate`, `AxialChannelPattern` exported from `fluidform/__init__.py`
- [x] **6.1** Unit tests — `Tests/test_injector_plate.py` (CircularHolePattern, make_injector_plate, EngineGeometry)
- [x] **6.4** `EngineGeometry` dataclass — consolidates all derived mm-scale dimensions; `from_physics()` factory; `check_wall_thickness()` / `check_feature_sizes()` / `print_feature_summary()`
- [x] **BuildPlate** — extends `BuildVolume` with `build_direction` vector; `optimal_channel_params()` adapts helix pitch or switches to `AxialChannelPattern`; TECHNOLOGY_PRESETS for FDM/SLA/SLM/SLS
- [x] **AxialChannelPattern** — O(1) straight-channel SDF fallback for builds perpendicular to engine axis
- [x] **4.1** Adaptive export resolution — min feature size → required voxel count; clamped to [128, 512]; printed before export
- [x] **5.2** Pressure-tap instrumentation ports — 3× Ø1.5 mm radial bores at head-end, half-L*, throat-entrance
- [x] **3.2** Support-pillar geometry — `PrintabilityAnalyser.support_pillars()` integrated; pillars added to "with supports" STL export
- [x] **4.3** Multi-material STL export — separate STL files for nozzle wall, chamber wall, injector plate, flanges
- [x] **2.1** `RectangularHelix` primitive — rectangular cross-section helix SDF; `CHANNEL_SHAPE` setting switches between circular and rectangular
- [x] **5.1** Throat liner — separate `RevolutionSolid` sleeve at throat; gold/copper tint; distinct material zone for slicer
- [x] **3.3** Split-body design — `SPLIT_BODY` flag; clips assembly at chamber–nozzle junction; mating flange with bolt holes + alignment-pin holes; Part A + Part B STL exported when engine height exceeds `MAX_PART_HEIGHT_MM`

---

## 1 · Injector Head — Geometry Improvements

### 1.2 Separate propellant manifold volumes
- [ ] Replace the shallow `Pipe` pocket with a proper manifold cavity:  
      an annular gallery with a tangential inlet connected directly to the
      propellant port tube.  
      _Approach_: annular `Torus` or closed `RevolutionSolid` manifold body unioned
      to the plate, then inlet bore subtracted.

### 1.3 Face seal groove
- [x] O-ring face-seal grooves added to **all** bolted interfaces (injector, exit, split-body)
      via `Pipe` SDF subtraction.  Groove dimensions sized from AS568 / ISO 3601
      cross-section table based on bore diameter.  Integrated through `BoltedFlangeDesign`.

### 1.4 Spark-igniter counterbore
- [ ] Replace the simple through-bore with a stepped counterbore:  
      large-diameter recess (fits igniter body) + smaller through-hole (thread minor Ø).  
      _Approach_: two coaxial `Cylinder` subtractions of different radii and depths.

### 1.6 TVC gimbal mounting features
- [x] `fluidform/Physics/gimbal_design.py` — `GimbalMountDesign`:
      - Inner trunnion pin sizing: double-shear at SF ≥ 3× (Von Mises τ_y = σ_y/√3)
      - Trunnion boss: outer Ø ≥ 3× pin, reach beyond jacket OD = 1 boss-diameter minimum
      - Actuator force from moment balance: F_act = F_thrust × sin(α) × L_cm / r_lug
      - Actuator lug pin sizing: single-shear, snapped to standard series
      - Outer gimbal ring: ID = jacket OD + clearance, wall = 3× pin, height = boss + 4 mm
      - `GimbalSpec` dataclass; `print_summary()` report
      - `GIMBAL_MOUNT = True` / `GIMBAL_ANGLE_DEG = 7.5` settings
      - `advanced_rocket_engine.py` integration:
          - 2× inner trunnion bosses (X and Z axes) unioned to chamber wall, bore subtracted
          - 4× actuator lugs (at 45°/135°/225°/315°) unioned with vertical clevis-pin bores
          - Outer gimbal ring (Pipe + bearing pockets + outer trunnion stubs) as separate assembly object
          - `_radial_quat()` helper computes correct quaternion for any radial angle

### 1.5 Physics-based bolted-flange design
- [x] `fluidform/Physics/flange_design.py` — `BoltedFlangeDesign`:
      - Pressure end force F = P_c × π × r_bore²  (+  optional thrust / external load)
      - Metric M-series bolt sizing (M2–M12): minimum size achieving SF ≥ 3× at A2-70 SS
      - N_bolts rounded to multiple of 4 with max_bolt_pitch_deg constraint (default 60°)
      - Bolt circle, flange OD, and flange thickness from ring-plate bending analysis
      - O-ring groove: AS568 face-seal geometry (CS selected by bore Ø, depth/width per standard)
      - Counterbore: ISO 6580 cap-screw head dimensions (1.08× head AF, +0.5 mm)
      - Alignment pins sized at d_bolt/3 (round to 0.5 mm), N/4 count, at half-pitch offset
      - `FlangeSpec` dataclass; `print_summary()` report
      - Wired into `EngineGeometry.from_physics(thrust_N, wall_material)`:
        injector-end + nozzle-exit specs computed; `inj_flange_r`, `exit_flange_r`,
        `INFL_THICK`, `EXFL_THICK` all physics-derived
      - `advanced_rocket_engine.py`: `_build_flange_sdf()` helper; injector, exit, and
        split-body flanges rebuilt from `FlangeSpec`; O-ring groove and counterbores
        subtracted as SDF primitives

---

## 2 · Cooling System — Channel Geometry

### 2.1 Rectangular channel cross-section
- [x] `RectangularHelix` SDF primitive added; same helix approximation as `Helix` but
      evaluates a 2D box SDF in the (radial, axial) cross-section plane.  `CHANNEL_SHAPE`
      setting in example selects `"rectangular"` (default) or `"circular"`.

### 2.5 Physics-driven adaptive channels
- [x] `fluidform/Physics/channel_optimizer.py` — `AdaptiveChannelOptimizer`:
      - Divides cooled region into N axial zones (default 5)
      - Per-zone binary search on `ch_w` to match local Bartz `h_c_req = q̄/(T_wall_max − T̄_cool)`
        exploiting `h_c ∝ ch_w^{−1.8}` for fixed depth + channel count
      - Turns allocated proportionally to heat flux — tighter winding near the throat
      - Constraints: `ch_w ≥ min_feature`, land width `≥ min_wall`, pitch angle `≥ BuildPlate.helix_min_pitch_angle_deg()`
      - Phase continuity: `phase_start_rad = 2π × Σ(n_turns_k for k < j)` per zone
      - `ChannelZoneSpec` dataclass; `print_zone_table()` report; `to_sdf_params()` for SDF builder
      - `ADAPTIVE_CHANNELS = True` setting in `advanced_rocket_engine.py` activates zone-based loop
      - 1-D CFD section picks representative throat-zone geometry when `ADAPTIVE_CHANNELS` is active

---

## 3 · Nozzle Bell — Printability

### 3.3 Split-body design for assembly
- [x] `SPLIT_BODY = True` flag added; clips at chamber–nozzle junction; mating flanges
      with 8× M4 bolt holes + 4× alignment-pin holes; Part A + Part B STL only exported
      when engine height exceeds `MAX_PART_HEIGHT_MM = 200 mm`.

---

## 8 · CFD Verification

### 8.1 1-D channel flow solver (ChannelCFD)
- [x] `fluidform/Physics/channel_cfd.py` — `HelicalChannelFlow` 1-D FVM solver:
      - Petukhov–Filonenko friction factor (laminar/turbulent/transition)
      - Ito (1959) / Mishra & Gupta (1979) Dean-number helical correction: `f_helix/f_straight = 1 + 0.033(log₁₀ De)⁴`
      - Gnielinski Nusselt + Kalb & Seader (1974) helical enhancement
      - 1-D FVM along arc length: coupled P(s) and T(s) profiles
      - `CoolingCircuit` adds manifold minor losses (entry K=0.5, exit K=1.0, annulus)
      - `ChannelResult.verify()` checks ΔP/Pc against 20% design target
      - Integrated into `advanced_rocket_engine.py` after geometry build

### 8.2 OpenFOAM case generator
- [x] `fluidform/Physics/openfoam_export.py` — `OpenFOAMExport`:
      - Writes complete `simpleFoam` (steady RANS k-ε) case for a single channel
      - `blockMeshDict`: hex mesh, Nx²×Nz cells, rectangular cross-section
      - Boundary conditions: inlet U/T/k/ε, outlet p, wall heat flux via `externalWallHeatFluxTemperature`
      - `transportProperties`, `turbulenceProperties`, `controlDict`, `fvSchemes`, `fvSolution`
      - `run.sh` + `README.txt` with cross-validation guidance
      - `EXPORT_OPENFOAM = True` flag in example; writes to `of_channel_case/`

### 8.3 Next CFD steps (pending)
- [ ] Helical geometry in blockMesh using `m4` macro or `blockMesh` grading — replaces equivalent-straight-duct approximation
- [ ] Compare OpenFOAM ΔP vs 1-D result; calibrate Dean correction for specific aspect ratio
- [ ] Conjugate heat transfer: add wall solid region + Bartz gas-side BC to OpenFOAM case
- [ ] `paraview_postprocess.py` — extract P/T profiles from OpenFOAM time-step data for comparison plots
- [ ] Extend 1-D solver to two-phase (boiling) coolant using quality-dependent properties

---

## 4 · STL Export Quality

### 4.4 STEP / BREP export investigation
- [ ] For downstream CAD integration, investigate exporting via `cadquery` or
      `build123d` from the marching-cubes mesh.  Needed for tolerance analysis
      and CNC finish machining of sealing faces.

---

## 5 · Physics Enhancements

### 5.1 Throat insert / nozzle liner sizing
- [x] Throat liner added: thin sleeve of thickness `max(0.6, wall_mm × 0.8)`, axial
      half-length `r_throat × 1.4`; gold/copper material colour; separate object in
      assembly for per-material slicer assignment.

### 5.3 Feed-line hydraulic sizing
- [ ] Use `PipeLine` to size the ox and fuel feed lines end-to-end:
      tank → valve → inlet port → manifold → injector orifice.  
      Print total ΔP budget and check it against NPSH / self-pressurisation margin.

### 5.4 Film-cooling annulus geometry
- [ ] When `FILM_COOLING_ETA > 0`, add a thin annular slot just downstream of
      the injector plate to represent the film-cooling injection gap.  
      _Approach_: `Pipe(height=1.5, radius=r_ch-0.5, thickness=1.0)` subtracted
      from the chamber bore.

---

## 6 · Code Quality & Tests

### 6.2 Export smoke test
- [ ] CI test: run `advanced_rocket_engine.py --no-render` in headless mode and
      assert that `rocket_engine_1kN.stl` is created and has `> 0` triangles.
      _Requires headless Taichi GPU in CI — pending environment setup._

---

## 7 · Render / Visualisation

### 7.1 Per-component colour coding in cutaway
- [ ] Assign visually distinct materials:
      - Chamber jacket + nozzle wall → wall material colour
      - Cooling channels (exposed cross-section) → bright copper/highlight
      - Injector plate → neutral steel grey
      - Flanges → slightly darker than chamber
      - Inlet ports → accent colour

### 7.2 Annotated cross-section screenshot
- [ ] Auto-capture a labelled cutaway PNG on launch (use `capture_examples.py`
      pattern) annotating: throat, chamber, cooling channels, injector plate,
      manifold pockets, flanges.

### 7.3 Animated channel flow path
- [ ] Overlay a `Spline` path tracing the coolant route (inlet → channels → outlet)
      in a contrasting colour so the cooling circuit is visually obvious.

---

## Priority Order

| # | Item | Effort | Status |
|---|------|--------|--------|
| 1 | 2.2 Manifold end-caps | S | **done** |
| 2 | 4.2 Watertight validation | S | **done** |
| 3 | 2.4 Min wall thickness check | S | **done** |
| 4 | 3.1 Overhang check + recommendation | M | **done** |
| 5 | 1.1 Angled orifice doublets | M | **done** |
| 6 | 2.3 Nozzle cooling channels | M | **done** |
| 7 | 6.1–6.4 Tests, API, dataclass | M | **done** |
| 8 | BuildPlate + AxialChannelPattern | M | **done** |
| 9 | 4.1 Adaptive export resolution | S | **done** |
| 10 | 5.2 Pressure-tap ports | S | **done** |
| 11 | 3.2 Support-pillar geometry | M | **done** |
| 12 | 4.3 Multi-material STL | M | **done** |
| 13 | 3.3 Split-body design | L | **done** |
| 14 | 2.1 Rectangular channels (RectangularHelix) | M | **done** |
| 15 | 5.1 Throat insert / liner | M | **done** |
| 16 | 8.1 ChannelCFD 1-D FVM solver | M | **done** |
| 17 | 8.2 OpenFOAM case generator | M | **done** |
| 18 | 2.5 Adaptive channels (channel_optimizer) | L | **done** |
| 19 | 1.5 Physics-based bolted flanges | L | **done** |
| 20 | 1.6 TVC gimbal mounting           | L | **done** |
| 20 | 6.2 CI smoke test (headless STL) | M | pending |
| 19 | 8.3 Helical blockMesh / CHT | L | pending |
| 20 | 1.2 Propellant manifold volumes | M | pending |
| 21 | 5.4 Film-cooling annulus | S | pending |
