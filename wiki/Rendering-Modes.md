# Rendering

FluidForm renders with one progressive path tracer, written in WGSL and run through wgpu (Metal, Vulkan or Direct3D 12). There is no mode to pick: the window and `Scene.render_image` use the same renderer. Earlier versions also had a Taichi raster tier ("Direct") and a separate Taichi path tracer, switched with `Scene.set_render_tier`; those were removed in 0.3.

## How a frame builds up

Each still frame adds one more sample per pixel, so the image converges while the camera is held still. While the camera moves, a cheap low-sample preview is shown, and accumulation restarts when it stops. The Render tab shows the sample count; changing **Bounces** (how many times a ray may bounce, 1 to 8) restarts the accumulation at the new depth. More bounces show more through glass and reflections, and each sample costs more.

```python
scene = Scene(...)       # opens the window; show() and start() drive the frames
scene.start()
```

`Scene(..., rt_enabled=...)` is still accepted and does nothing. `Scene.set_render_tier()` is a deprecated no-op that warns, and goes in 0.4.

## Rendering to a file

`Scene.render_image` path-traces without a window, so a headless scene works:

```python
scene = Scene(..., headless=True)
image = scene.render_image(samples=128, seed=0)      # float32 (H, W, 3) in [0, 1], top row first
scene.save_image("part.png", samples=128)
```

The same `seed` gives the same image. It needs wgpu with an adapter; building, exporting and voxelising a headless scene do not.

## Requirements

A window needs wgpu with a GPU adapter, `rendercanvas` and `glfw` (`pip install 'fluidform[wgpu]'`). If the window cannot open, or the scene has a part the renderer cannot draw (a `direct_sdf` part with no bounds to bake it over: give it `grid_min` / `grid_max` or call `set_sdf_bounds`), `Scene` raises with the reason. `Scene(backend="taichi")` raises, and `FLUIDFORM_BACKEND=taichi` is ignored with a warning.

## Performance

| | Typical behavior |
|---|---|
| Moving the camera | A low-sample preview at interactive rates, even on complex lattice scenes |
| Holding still | Starts noisy and converges over seconds |

The BVH and the optional SDF bake grid apply underneath; see [Performance](Performance).

## Other render controls

The **Render** and **Lighting** tabs expose out-of-bounds visualisation, the SDF cache toggle, theme, key light, ambient light, and (once an HDRI is loaded) HDRI exposure; see [Controls Panel](Controls-Panel).
