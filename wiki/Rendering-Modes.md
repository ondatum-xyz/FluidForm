# Rendering Modes

FluidForm has exactly two render tiers, selected by one dial (`Scene.set_render_tier(tier)`, `tier` 0 or 1 — internally `set_render_mode(mode)`). There is no separate "Cartoon" or cel-shading mode in the current renderer — earlier project documentation mentioned one, but the source (`fluidform/scene_renderer.py`) only implements the two below. If you find "Cartoon" referenced elsewhere in the repo's older docs, treat it as historical.

## Tier 0 — Reflections (default)

Instant raster preview: a visibility pass (sphere-traced G-buffer) followed by single-bounce reflections + glass shading, lit from the HDRI only. Rays continue through glass for up to four surfaces, so what is behind a glass part shows through it. No JIT compile delay beyond what `precompile()` already warms — this is the mode a scene starts in unless you ask for the other one.

```python
scene = Scene(..., rt_enabled=False)   # default
```

## Tier 1 — Ray Traced

A progressive, unidirectional path tracer: multiple light bounces per ray, cosine-weighted hemisphere sampling, ACES tonemapping. Each still frame accumulates one more sample; the image converges as you hold the camera still. The first time a scene switches into this mode it JIT-compiles the RT kernel (one-time cost, roughly 10–30 seconds depending on scene complexity and GPU); every switch after that is instant since the compiled kernel is cached.

```python
scene = Scene(..., rt_enabled=True)   # start directly in Ray Traced mode
# or, at runtime:
scene.set_render_tier(1)
```

Glass, metal reflectivity, and refraction are all far more physically accurate here than in Reflections mode — this is the mode to use for a final beauty render, or whenever `Material.alpha < 1` needs to actually look like glass rather than a flat reflection approximation.

## Switching at runtime

The **Render** tab in the controls panel exposes this as a single Quality control (0 → Reflections, 1 → Ray Traced) plus an FPS/sample-count readout — see [Controls Panel](Controls-Panel). Programmatically, call `scene.set_render_tier(0)` or `scene.set_render_tier(1)` (or the lower-level `scene.set_render_mode(mode)`) at any point after the scene exists.

## Performance

| Mode | Typical behavior |
|---|---|
| Reflections | Real-time at interactive frame rates even on complex lattice scenes; no compile wait |
| Ray Traced | Starts near-black/noisy, progressively converges over seconds while the camera is still; drops back to a lower sample count the moment the camera moves again |

BVH spatial acceleration (`_build_bvh()`) and the SDF cache grid both apply to whichever mode is active — see [Performance](Performance) for the details that affect both tiers (BVH, SDF caching).

## Other render-quality controls

Independent of the Reflections/Ray Traced dial, the **Render** and **Lighting** tabs expose out-of-bounds visualisation, the SDF cache toggle, theme, key light, ambient light, and (once an HDRI is loaded) HDRI exposure — all covered in [Controls Panel](Controls-Panel).
