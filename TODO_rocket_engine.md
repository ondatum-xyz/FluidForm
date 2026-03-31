# Rocket Engine — Printability Roadmap

Progress tracker for the `advanced_rocket_engine.py` example.
Goal: a single-file script that produces a **watertight, slicer-ready STL** of a
complete 1 kN regeneratively-cooled engine, validated for FDM/SLA printing.

Legend: `[ ]` pending · `[-]` in progress · `[x]` done

---

## Done (this session)

- [x] `CircularHolePattern` — O(1) SDF primitive for N holes on a bolt-circle
- [x] `make_injector_plate()` — ox + fuel orifices, manifold pockets, igniter port, bolt holes
- [x] Hollow regenerative cooling jacket — helical channels subtracted from chamber wall
- [x] Chamber–injector flange with bolt holes
- [x] Nozzle-exit flange with bolt holes
- [x] Propellant inlet ports (ox + fuel) with bores through the jacket
- [x] STL export — full assembly + cutaway via `MarchingCubes` at 256³
- [x] Printability report — overhang fraction, score, build height via `PrintabilityAnalyser`
- [x] Minimum feature-size check printed to console

---

## 1 · Injector Head — Geometry Improvements

### 1.1 Angled (doublet / triplet) orifices
- [ ] Rotate each orifice `Cylinder` by ±15–30° toward its partner so that
      the jets impinge at a design point above the plate face.  
      _Physics input_: impingement half-angle from `ShowerheadInjector.oxidiser_fuel_ratio_check()`
      momentum-flux ratio J.  
      _Approach_: add an `orientation` quaternion to `CircularHolePattern` (or switch to a
      `Sweep`-based slot per hole pair).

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
- [ ] The current `Helix` SDF creates **circular** tube cross-sections.  
      Real regen channels are rectangular (milled or 3D-printed slots).  
      _Approach_: `Sweep(path_points=helix_spine, primitive=Box(w, h, 1))` for each channel.  
      _Blocker_: `Sweep` needs tested with helical paths; benchmark compile time for N_ch sweeps.

### 2.2 Manifold end-caps (coolant inlet / outlet rings)
- [ ] Add annular collector rings at the top and bottom of the cooling jacket
      so every channel connects to the inlet and outlet manifolds.  
      _Approach_: two `Pipe` rings (height ≈ channel_height, radius = channel_r)
      unioned to the jacket at ±chamber_h/2.  
      Connect to `ox_port` / `fuel_port` via subtract-through.

### 2.3 Extend cooling into the convergent nozzle section
- [ ] The nozzle RevolutionSolid currently has no internal channels — the
      throat is the highest heat-flux region and must be cooled.  
      _Approach_: subtract axial cooling slots from the nozzle RevolutionSolid using
      `Helix` or `Sweep` objects clipped to the convergent profile height.

### 2.4 Minimum wall thickness enforcement
- [ ] After channel subtraction, the thin land between adjacent channels
      (`land_width = 2π·r_ch / N_ch − channel_width`) must be ≥ `min_print_wall`.  
      _Approach_: compute `land_width_mm` from optimised design vars; warn and
      increase `wall_mm` or reduce `N_ch` if below threshold (e.g. 0.4 mm FDM,
      0.2 mm SLA).

---

## 3 · Nozzle Bell — Printability

### 3.1 Overhang angle check on diverging section
- [ ] The Rao bell diverges at angles that often exceed the self-supporting limit
      (≈ 45° for FDM, ≈ 65° for SLA).  
      _Approach_: parse the `PrintabilityAnalyser` report per-region; highlight the
      axial range where overhangs exceed the threshold and recommend either:
      - printing bell upward (nozzle-exit face down), or
      - splitting into chamber + nozzle sections.

### 3.2 Support-pillar geometry
- [ ] `PrintabilityAnalyser.support_pillars()` already returns pillar positions —
      union those `Cylinder` pillars into the assembly so they export to STL
      and are visible in the cutaway render.

### 3.3 Split-body design for assembly
- [ ] For long engines (length > 150 mm) the assembly may exceed typical build volumes.  
      Add an optional `SPLIT_BODY = True` flag that generates:
      - **Part A**: injector plate + chamber + cooling jacket (prints with nozzle face up)
      - **Part B**: nozzle bell + exit flange (prints nozzle-exit down)
      - Mating flange with 4× alignment pins between parts.

---

## 4 · STL Export Quality

### 4.1 Adaptive export resolution
- [ ] At 256³ the smallest features (orifice Ø < 0.5 mm, channel Ø < 0.4 mm)
      may alias.  
      _Approach_: compute `required_voxels = engine_bbox / min_feature_size`; clamp
      to `[128, 512]` and print recommended vs used resolution.

### 4.2 Watertight mesh validation
- [ ] After marching cubes, validate the mesh for:
      - open boundary edges (non-watertight)
      - degenerate / zero-area triangles
      - inverted normals  
      _Approach_: use `trimesh.is_watertight` and `trimesh.fix_normals` post-export;
      report pass/fail and auto-repair where possible.

### 4.3 Multi-material export
- [ ] Export chamber wall and injector plate as **separate STL files** so the
      slicer can assign different materials (e.g. copper alloy filament for wall,
      stainless for injector plate).  
      _Approach_: call `MarchingCubes.export_sdf_to_stl` once per sub-assembly
      using `headless=True` scenes containing only that part.

### 4.4 STEP / BREP export investigation
- [ ] For downstream CAD integration, investigate exporting via `cadquery` or
      `build123d` from the marching-cubes mesh.  Needed for tolerance analysis
      and CNC finish machining of sealing faces.

---

## 5 · Physics Enhancements

### 5.1 Throat insert / nozzle liner sizing
- [ ] High-conductivity throat liner (e.g. Tungsten, C/C composite) sized by
      Bartz peak flux.  Geometry: a separate `RevolutionSolid` at the throat
      section with a distinct material colour in the render.

### 5.2 Pressure-tap ports
- [ ] Add N instrumentation ports (Ø 1–2 mm) along the chamber wall at physics
      design points: chamber head-end, 0.5× L*, throat.  
      _Approach_: `CircularHolePattern(n_holes=1, ...)` offset to each axial station,
      subtracted radially through the jacket wall.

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

### 6.1 Unit tests for `InjectorPlate.py`
- [ ] `test_circular_hole_pattern.py`:
      - SDF value outside all holes is positive
      - SDF value at a hole centre is `≤ −hole_radius`
      - N=1 equals a single centred cylinder
- [ ] `test_make_injector_plate.py`:
      - Returned object has correct plate radius
      - Bolt circle is within plate bounds
      - Smoke test: SDF evaluates without error

### 6.2 Export smoke test
- [ ] CI test: run `advanced_rocket_engine.py --no-render` in headless mode and
      assert that `rocket_engine_1kN.stl` is created and has `> 0` triangles.

### 6.3 Expose `make_injector_plate` in `fluidform/__init__.py`
- [ ] Add `from fluidform.InjectorPlate import CircularHolePattern, make_injector_plate`
      so users can `from fluidform import make_injector_plate` directly.

### 6.4 Parameter dataclass
- [ ] Introduce an `EngineGeometry` dataclass that holds all derived mm-scale
      dimensions (r_ch_mm, wall_mm, jacket_or, ch_h_mm, …) so they are not
      scattered as locals throughout the example script.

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

| # | Item | Effort | Impact |
|---|------|--------|--------|
| 1 | 2.2 Manifold end-caps | S | required for printable coolant circuit |
| 2 | 4.2 Watertight validation | S | ensures STL is slicer-ready |
| 3 | 2.4 Min wall thickness check | S | prevents unprintable geometries |
| 4 | 3.1 Overhang check + recommendation | M | direct printability gating |
| 5 | 2.1 Rectangular channels | M | accuracy + visual quality |
| 6 | 1.1 Angled orifice doublets | M | combustion performance |
| 7 | 2.3 Nozzle cooling channels | M | thermal completeness |
| 8 | 6.1–6.2 Tests + CI | M | stability |
| 9 | 3.3 Split-body design | L | large-engine printability |
| 10 | 4.3 Multi-material STL | L | advanced print workflow |
