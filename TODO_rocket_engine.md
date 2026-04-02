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
- [ ] Add a shallow O-ring groove on the chamber-facing side of the plate
      for metal-to-metal seal (per AS568 / MS29512 cross-section).  
      _Approach_: `Torus(tx=seal_r, ty=groove_depth/2)` subtracted from plate face.

### 1.4 Spark-igniter counterbore
- [ ] Replace the simple through-bore with a stepped counterbore:  
      large-diameter recess (fits igniter body) + smaller through-hole (thread minor Ø).  
      _Approach_: two coaxial `Cylinder` subtractions of different radii and depths.

---

## 2 · Cooling System — Channel Geometry

### 2.1 Rectangular channel cross-section
- [x] `RectangularHelix` SDF primitive added; same helix approximation as `Helix` but
      evaluates a 2D box SDF in the (radial, axial) cross-section plane.  `CHANNEL_SHAPE`
      setting in example selects `"rectangular"` (default) or `"circular"`.

---

## 3 · Nozzle Bell — Printability

### 3.3 Split-body design for assembly
- [x] `SPLIT_BODY = True` flag added; clips at chamber–nozzle junction; mating flanges
      with 8× M4 bolt holes + 4× alignment-pin holes; Part A + Part B STL only exported
      when engine height exceeds `MAX_PART_HEIGHT_MM = 200 mm`.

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
| 16 | 6.2 CI smoke test (headless STL) | M | pending |
| 17 | 1.2 Propellant manifold volumes | M | pending |
| 18 | 5.4 Film-cooling annulus | S | pending |
