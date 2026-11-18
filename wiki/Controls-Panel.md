# Controls Panel

FluidForm ships a built-in controls panel (`fluidform/controls/`) so you can tune a scene without editing code and re-running. Turn it on with `Scene(show_controls=True, ...)`.

The panel is drawn by FluidForm itself inside the render window, with rounded cards, animated sections and live numeric readouts. It works the same way on macOS (Metal), Windows and Linux.

## Using the panel

| Action | How |
|---|---|
| Change a value precisely | Click the number on the right of a slider (or a colour channel), type, then press **Return**. **Escape** cancels the edit. Values outside the slider range are clamped. |
| Drag a slider | Drag anywhere on the track. Hold **Shift** for 10× finer control. |
| Nudge a slider | Hover it and press **←** / **→** (1 % of its range; hold **Shift** for 0.1 %). |
| Pick a colour | Click the swatch to open the picker: drag in the square for saturation and brightness, and along the bar for hue. |
| Open or close a section | Click its header. While a section is collapsed, its header shows a one-line summary of its state. |
| Move the panel | Drag its header. |
| Collapse the panel | Click the round chevron button at the top right. |
| Scroll a tall tab | Drag the rail on the right, or press **↑** / **↓** while hovering the panel. |

The header shows the live frame rate and frame time, and the sample count. While a value is being typed, keystrokes go to the panel: **R** won't reset the camera, and **Escape** won't close the window.

With `material_selection=True`, a small **Selection** card at the top right shows the picked object's identity and its `describe()` values, whether or not the controls panel is open.

The panel always shows **Render**, **Lighting**, **Slicing**, **Object**, and **Reference** tabs, plus these conditionally:
- **Field** — only if the scene has a field (`field=` was passed to `Scene`)
- **Material** — only if `material_selection=True`
- **Fluid** — only if the scene's `objects` include at least one `FluidSystem`

## Render

- **Render Quality** — the accumulated sample count and the Bounces slider (see [Rendering](Rendering-Modes)).
- **OOB & Visibility** — a Clip / Red / On choice for out-of-bounds geometry, plus Show BBox, Show Floor and Show References toggles.
- **SDF Cache** — a checkbox that triggers `bake_sdf_grid()` when enabled.
- **Camera** — preset views (Front, Back, Left, Right, Top, Bottom, Iso), the Auto-Orbit toggle and Reset Camera. A preset keeps the current target and zoom, and the view the camera is in is highlighted. Top looks straight down with the front (+Z) of the part toward the bottom of the screen. From code: `scene.camera.set_view("Top")`.

## Lighting

- **Theme** — a choice over the scene's themes (`renderer.themes`). The theme sets the background, the light environment, the fill and rim lights and the ambient colour; switching it resets them.
- **Exposure** — `scene.exposure`, a multiplier (0.1–4) on the light before tone mapping. Changing it keeps the accumulated samples.
- **Key Light** — Light 0's colour, intensity (0–10) and type (Point / Directional).
- **Ambient** — skylight Enabled toggle and intensity (0–2).
- **HDRI** — enabled toggle and exposure (0–4). Only shown once an HDRI has been loaded with `load_hdri(path)`; the panel has no file picker.

Theme-owned settings that aren't in the panel can still be changed from code: `scene.lights[i]` for the other lights, `set_skylight(color=...)` for the ambient colour, `scene.active_theme_bg` / `active_theme_sky` with `use_gradient` for the background, and `set_light_environment(color, sky_color)` for the light environment.

The background is only what the camera sees. What lights the scene (the ambient term, and every reflected or scattered ray that leaves it) is the theme's light environment (`light_env` / `light_env_sky` in a theme), with the skylight on top, so a pale studio backdrop doesn't wash the scene out. A theme without a light environment is lit by its background colours.

## Slicing

- Slice Index slider (0..`num_slices - 1`), and a State choice: Off / Normal / Reverse / Cut.
- **Visuals** — Show Plane / Show SDF / Show Field checkboxes (bitmask).
- **Parameters** — SDF Density slider, Position slider (mm), Normal Direction X/Y/Z sliders (-1 to 1, auto-normalized), Reset Slice button.

The slice plane clips to the scene's `BuildVolume` AABB when one is present, or to the BVH-computed scene bounds otherwise.

## Object

One row per object: its index and name, with an inline Enabled toggle that sets `obj.enabled` and re-syncs the GPU buffer. A disabled object's name is dimmed. With `material_selection=True`, clicking a name selects that object for the Material tab and the selection card, the same as Ctrl+clicking it in the viewport. The selected row is tinted amber.

## Reference

Controls for the picture-in-picture reference-image overlay loaded via `scene.import_reference_image(path)`: Show Overlay checkbox, Scale slider (0.2–3.0), Opacity slider (0–1), Pan X/Y sliders, Reset Placement and Clear Image buttons. See `Examples/Basic/example_references.py`.

## Field *(conditional)*

Show Volumetric checkbox, Viz Density slider (0.01–2.0), Apply to Geometry checkbox, Influence Strength slider (0–2). See [Fields & Point Clouds](Fields-and-Point-Clouds).

## Material *(conditional on `material_selection=True`)*

A live editor for whatever object is currently picked (`renderer.picked_object`): Color picker, Alpha / Metallic / Roughness sliders (0–1), IOR slider (1–3), Diffusivity / Emissivity sliders (0–1), Radiance color picker. Edits write a new `Material` struct and call `sync_materials()` immediately. See [Materials](Materials).

## Fluid *(conditional — appears whenever the scene has a `FluidSystem`)*

- **Physics** — Paused checkbox, a Step button (visible when paused), Speed slider (0.1–3.0).
- **Spawn Controls** — Count (50–1000), Height (1–15), Size (0.5–5) sliders, Spawn Particles and Reset Particles buttons (calling `spawn_cube()`/`reset()`). See [Fluid Simulation](Fluid-Simulation).

## Second, independent GGUI panels

Your own Taichi GGUI `gui.sub_window` panels still work alongside the built-in one, which is useful for scene-specific parameters (a radius, a blend `k`, an animation speed) that don't belong in the built-in tabs. GGUI windows draw on top of the FluidForm panel and use ImGui's default styling. GGUI's widget set is limited to text, checkbox, slider_int, slider_float, color_edit_3 and button.
