# Controls Panel

FluidForm ships a built-in GGUI panel (`fluidform/controls/`) so you can tune a scene without editing code and re-running. Turn it on with `Scene(show_controls=True, ...)`.

The panel always shows **Render**, **Lighting**, **Slicing**, **Object**, and **Reference** tabs, plus these conditionally:
- **Field** — only if the scene has a field (`field=` was passed to `Scene`)
- **Material** — only if `material_selection=True`
- **Fluid** — only if the scene's `objects` include at least one `FluidSystem`

## Render

- **Render Quality** — the Quality slider driving `set_render_tier` (0 = Reflections, 1 = Ray Traced — see [Rendering Modes](Rendering-Modes)); shows the current tier name and, in Ray Traced mode, the accumulated sample count.
- **OOB & Visibility** — a Mode button cycling Clip / Red / On for out-of-bounds geometry, plus checkboxes for Show Overlap, Show BBox, Show Floor, Show References.
- **SDF Cache** — a checkbox that triggers `bake_sdf_grid()` when enabled.
- **Lattice LOD** — LOD Enabled checkbox, LOD Factor (0–2), Near (0–50) and Far (1–200) distance sliders.
- **Camera** — Reset Camera button, Auto-Orbit checkbox.

## Lighting

- **Skylight** — enabled checkbox, intensity slider (0–2), color picker.
- **SSAO** — enabled checkbox, radius (0.05–1.0), strength (0–1.5).
- **HDRI** — enabled checkbox, exposure (0–4). Loading a new HDRI file (`load_hdri(path)`) is code-only — there's no file picker in the panel.
- **God Rays** — enabled checkbox, color, intensity (0–2), decay (0.8–0.999), weight (0–1), samples (8–128).
- **Theme** — a cycle button over the scene's available themes (`renderer.themes`).
- **Lights** — one collapsible sub-section per light (default `num_lights=3`): color, intensity (0–10), type (Point/Directional cycle).

## Slicing

- Slice Index slider (0..`num_slices - 1`), and a State button cycling Off / Normal / Reverse / Cut.
- **Visuals** — Show Plane / Show SDF / Show Field checkboxes (bitmask).
- **Parameters** — SDF Density slider, Position slider, Normal Direction X/Y/Z sliders (-1 to 1, auto-normalized), Reset Slice button.

The slice plane clips to the scene's `BuildVolume` AABB when one is present, or to the BVH-computed scene bounds otherwise.

## Object

One collapsible section per object, labeled `"[i] ClassName"`: an Enabled checkbox that toggles `obj.enabled` and re-syncs the GPU buffer, and — if `material_selection=True` — a "Select for Material tab" button.

## Reference

Controls for the picture-in-picture reference-image overlay loaded via `scene.import_reference_image(path)`: Show Overlay checkbox, Scale slider (0.2–3.0), Opacity slider (0–1), Pan X/Y sliders, Reset Placement and Clear Image buttons. See `Examples/Advanced/example_reference_image.py`.

## Field *(conditional)*

Show Volumetric checkbox, Viz Density slider (0.01–2.0), Apply to Geometry checkbox, Influence Strength slider (0–2). See [Fields & Point Clouds](Fields-and-Point-Clouds).

## Material *(conditional on `material_selection=True`)*

A live editor for whatever object is currently picked (`renderer.picked_object`): Color picker, Alpha / Metallic / Roughness sliders (0–1), IOR slider (1–3), Diffusivity / Emissivity sliders (0–1), Radiance color picker. Edits write a new `Material` struct and call `sync_materials()` immediately. See [Materials](Materials).

## Fluid *(conditional — appears whenever the scene has a `FluidSystem`)*

- **Physics** — Paused checkbox, a Step button (visible when paused), Speed slider (0.1–3.0).
- **Spawn Controls** — Count (50–1000), Height (1–15), Size (0.5–5) sliders, Spawn Particles and Reset Particles buttons (calling `spawn_cube()`/`reset()`). See [Fluid Simulation](Fluid-Simulation).

## Second, independent GGUI panels

The controls panel is one `gui.sub_window`, but nothing stops you from drawing your own alongside it for scene-specific parameters (a radius, a blend `k`, an animation speed) that don't belong in the built-in tabs — see the Taichi GGUI `gui.sub_window` API. Note that Taichi GGUI's sub-window API only exposes text/checkbox/slider_int/slider_float/color_edit_3/button — there's no image-display widget and no dropdown/file-picker, which is why HDRI/reference-image loading above is code-only.
