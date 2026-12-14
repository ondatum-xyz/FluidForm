# Rendering

FluidForm has one renderer: a progressive path tracer written in WGSL and run through [wgpu](https://github.com/pygfx/wgpu-py). The window, `render()` and `render_image()` all use it. It has two looks: a cheap [low-resolution mode](#low-resolution-mode) (the default) for quick previews, and the full path-traced one.

`Scene.set_render_tier()` and `Scene.sync_uniforms()` did nothing since 0.4.0 and are removed: delete the calls. The `rt_enabled` and `cell_lists` arguments of `Scene` are still accepted and ignored, with a `DeprecationWarning`, and will be removed; `verbose` is accepted and ignored.

## Requirements

| Need | Detail |
|---|---|
| A GPU that wgpu can open | Metal, Vulkan or Direct3D 12. Metal (Apple Silicon) is tested on hardware; Vulkan and Direct3D 12 on software adapters (see [Installation](Installation.md)). |
| `wgpu` | Needed for every render, windowed or headless. |
| `rendercanvas` and `glfw` | Needed for the window only. All three install with FluidForm. |
| Storage buffers | The path tracer binds 10 storage buffers, and the SDF cache is a 64 MiB buffer. FluidForm asks the adapter for its own limits, so a device with a low limit fails when the renderer is created. |

The only backend is `"wgsl"`. `Scene(backend="taichi")` raises `ValueError`.

Geometry code that does not render needs no GPU: `obj.evaluate()`, the grid bakes, the printability checks and the STL and STEP exports run in NumPy. With an adapter, their grid sampling runs on the GPU instead (see [Performance](Performance.md#meshing-and-export)).

## A first render

```python
from fluidform import Scene, BuildVolume, Box, Sphere

block = Box(center=(0, 5, 0), bounds=(20, 10, 20), color=(0.8, 0.8, 0.8))
ball = Sphere(center=(0, 16, 0), radius=6,
              color=(0.9, 0.95, 1.0), alpha=0.1, roughness=0.0, ior=1.5)

scene = Scene(name="Path tracer", res=(1280, 720),
              build_volume=BuildVolume(center=(0, 15, 0), size=(60, 30, 60)),
              objects=[block, ball])
scene.rt_max_bounces = 5      # glass behind glass needs more bounces
scene.start()
```

`start()` opens the window and runs until it is closed. The shaders compile at the first frame.

## Samples and accumulation

The image is built up one sample per pixel per frame. Frames are averaged, so noise falls while the view stays still.

| Event | What the renderer does |
|---|---|
| Camera moves (window) | Draws a preview: one sample with one bounce (direct light plus ambient) on every pixel, or on every 2nd, 3rd or 4th pixel when a full frame would take longer than 14 ms. |
| Camera stops | Drops the preview samples and starts the accumulation again. The last moving frame fades out as the new image comes in. |
| First 8 frames after a restart | 4 frames at every 4th pixel, then 4 at every 2nd, so a whole image appears quickly. |
| After that | One full-resolution sample per frame, with `rt_max_bounces` bounces. |
| Every 8th full-resolution sample | Checks each 8 x 8 pixel tile. A tile whose pixels all have more than 8 samples and a low variance is marked as converged and skipped from then on. |
| Every tile converged | Frames do no work. `start()` sleeps between them. |
| Scene edit | Any change to an object, material, light or setting restarts the accumulation. |

Settings:

| Attribute | Default | Meaning |
|---|---|---|
| `scene.rt_max_bounces` | `3` | Longest light path while the image refines. The panel slider runs from 1 to 8. |
| `scene.exposure` | `1.0` | Brightness multiplier applied before tone mapping. `scene.set_exposure(x)` sets it. |

The image is tone mapped (ACES) and gamma corrected (2.2) for display. With the controls panel open, its header shows the frame rate and the samples per pixel so far.

## Denoising

A path-traced picture needs hundreds of samples before its noise is gone. Intel Open Image Denoise (OIDN) gets a clean picture from 8 to 32 of them. It is optional: install it with `pip install "fluidform[denoise]"`.

```python
scene.save_image("room.png", samples=16, denoise=True)   # or render_image(..., denoise=True)
scene.rt_denoise = True                                  # the window: the Render tab's Denoise toggle
```

The path tracer hands OIDN the linear colour, before exposure and tone mapping, with two guides: the colour (albedo) and the facing (normal) of the first surface each pixel sees. The guides keep edges, textures and thin lattice struts sharp. Glass and other clear surfaces count as white in the albedo guide, as OIDN expects. Overlays such as the build volume and the slice plane are part of the albedo guide too, so their lines stay sharp.

| Setting | Values | Meaning |
|---|---|---|
| `render_image(denoise=...)` | `False` (default), `True` or `"high"`, `"balanced"`, `"fast"` | Denoise the finished image, at that quality. |
| `scene.rt_denoise` | the same | The window denoises when the Render tab's Samples counter reaches 16, 32, 64 ..., and once more when the picture settles. It shows the last denoised picture in between, and the noisy preview while the camera moves. If OIDN fails (a device or driver error), the window logs one warning, switches the toggle off and keeps rendering. |

OIDN runs on the GPU where its library supports it (Metal on Apple silicon; CUDA, HIP or SYCL elsewhere), otherwise on the CPU. On an M-series Mac a 1600 x 900 frame takes about 0.15 s on Metal and about 1 s on the CPU. `fluidform.denoise.device_name()` says which one is in use. Without the package, `denoise=True` raises `ImportError` before rendering, and the Render tab shows how to install it in place of the toggle.

A denoised picture is a good estimate, not the converged image: in the lamp-lit room of `Examples/Features/example_denoise.py`, 8 samples come out about 6 times closer to a 1024-sample reference than without denoising. Very fine detail that the samples have not reached yet can be smoothed away. Use more samples for final images of thin features.

## Low-resolution mode

`scene.render_mode = "low"`, the default, gives a lightweight, flat look for previewing a design quickly. Set `"full"` for glass, reflections and bounced light:

| | `"full"` | `"low"` (default) |
|---|---|---|
| Glass (`alpha` below 0.99) | Refracts and reflects | Opaque |
| Glass media (`set_medium`) | Absorb and scatter inside the glass | Opaque |
| Metals (`metallic` above 0.5) | Mirror-like, with highlights | Plain diffuse in their colour |
| Clearcoat | Glossy layer | None |
| Light | Direct, shadows, ambient and bounced light | Direct light plus ambient. With no bounced light to fill them, shadows keep half the light and the ambient is 3 times stronger, so shaded sides stay readable |
| Samples to settle | Hundreds, more with glass | About 4 inside a surface; edges take a few more |

```python
from fluidform import Scene, Box, Sphere

block = Box(center=(0, 5, 0), bounds=(20, 10, 20), color=(0.8, 0.8, 0.8))
ball = Sphere(center=(0, 16, 0), radius=6,
              color=(0.9, 0.95, 1.0), alpha=0.1, roughness=0.0, ior=1.5)

scene = Scene(objects=[block, ball], render_mode="full")  # or scene.render_mode = "full"
scene.start()
```

Notes:

- The mode changes how materials are drawn, not the materials themselves. Set `scene.render_mode = "full"` to get the full look back, identical to before.
- `render_image()` and `save_image()` follow the mode. In `"low"` a few samples are enough: `scene.render_image(samples=4)`.
- `rt_max_bounces` has no effect in `"low"`, except that a ray still passes through a reference image to the surface behind it. A reference image keeps its opacity.
- Emissive objects still glow, but no longer light their neighbours.
- The Render tab's Look control (Full or Low) sets the same attribute.
- Any other value raises `ValueError`.

## Lights

A scene has three lights, in `scene.lights`. Each is a `SceneLight`:

| Attribute | Meaning |
|---|---|
| `pos` | Position of a point light. For a directional light, the direction the light comes from. |
| `color` | RGB, 0 to 1. |
| `intensity` | Brightness multiplier. |
| `type` | `0` point, `1` directional. |

Every theme sets all three lights. Pass `lights=` to `Scene` to replace them:

```python
from fluidform import Scene, Sphere

lights = [
    {"pos": (40, 60, 40), "color": (1.0, 0.95, 0.9), "intensity": 1.5},
    {"pos": (-1, 1, 0.5), "color": (0.6, 0.7, 1.0), "intensity": 0.5,
     "type": "directional"},
]
scene = Scene(theme="Dark", lights=lights, objects=[Sphere(center=(0, 0, 0), radius=1.0)])

scene.lights[0].intensity = 2.0             # edit a light in place
scene.set_skylight(color=(0.5, 0.6, 0.8), intensity=0.4)
scene.set_exposure(1.2)
scene.start()
```

Each entry needs `pos` and `color`. `intensity` defaults to `1.0` and `type` to `"point"`.

- With fewer than three entries, the theme's lights keep the remaining slots.
- With more than three, FluidForm warns and uses the first three.

Other light sources:

| Call | Effect |
|---|---|
| `scene.set_skylight(color=None, intensity=None, enabled=None)` | Ambient light from all directions. On by default; the theme sets its colour and strength. Arguments left as `None` are not changed. |
| `scene.set_sun_lighting(direction=(-0.5, 0.8, 0.5), color=(1.0, 0.92, 0.85), intensity=4.5)` | Outdoor preset. Light 0 becomes a directional sun, light 1 a sky fill and light 2 a ground bounce. |
| `scene.set_light_env(scale)` | How much the backdrop colour lights the scene. `0` gives none. The theme sets the default. |
| A material with `emissivity` above 0 | The object glows and lights its neighbours. In `"full"` mode it is sampled directly, so even a small lamp lights the scene cleanly. See [Lamps](Materials.md#lamps). |

```python
from fluidform import Scene, Sphere

scene = Scene(theme="Golden Hour", objects=[Sphere(center=(0, 0, 0), radius=1.0)])
scene.set_sun_lighting(direction=(-0.5, 0.8, 0.5), color=(1.0, 0.92, 0.85), intensity=4.5)
scene.start()
```

## Background and themes

| Theme | Look |
|---|---|
| `"Classic"` | Warm white backdrop. The default. |
| `"Dark"` | Black backdrop. |
| `"Golden Hour"` | Warm, low sun. |

A theme sets the backdrop, the floor and build volume colours, the slice colours, the skylight and the three lights.

| `Scene` argument | Default | Meaning |
|---|---|---|
| `theme` | `"Classic"` | Starting theme. |
| `background_color` | `None` | RGB that replaces the theme's backdrop colour. |
| `use_gradient` | `True` | Blend from the backdrop colour at the horizon to the theme's sky colour overhead. `False` gives a flat backdrop. |

```python
from fluidform import Scene, Sphere

scene = Scene(theme="Classic", background_color=(0.02, 0.02, 0.03), use_gradient=False,
              objects=[Sphere(center=(0, 0, 0), radius=1.0)])
scene.set_theme("Dark")       # switch later; resets lights and skylight too
scene.set_light_env(0.5)      # halve the light the backdrop casts
scene.start()
```

`set_theme()` ignores a name it does not know, without an error.

## HDRI environment

`scene.load_hdri(path)` loads an equirectangular image and uses it as the sky. It replaces the backdrop colours for the background, for reflections and for ambient light.

```python
from fluidform import Scene, Sphere

ball = Sphere(center=(0, 0, 0), radius=1.0, color=(0.9, 0.9, 0.9), metallic=1.0, roughness=0.1)
scene = Scene(objects=[ball])
scene.load_hdri("studio.hdr")
scene.hdri_exposure = 0.8
scene.start()
```

| Item | Detail |
|---|---|
| File types | Anything `imageio` or Pillow can read. `.hdr` and `.exr` keep their linear values. 8 and 16 bit images are converted from sRGB. |
| Size | Resampled to 1024 x 512. |
| `scene.hdri_exposure` | Brightness multiplier, default `1.0`. |
| `scene.hdri_enabled` | `1` after loading. Set `0` to go back to the theme backdrop without unloading. |
| `scene.clear_hdri()` | Turns the HDRI off and resets its exposure. |

## Studio environment

`scene.set_studio_environment()` lights the scene like a photographic studio without an HDRI file. `fluidform.studio` computes the environment map from softboxes (soft-edged rectangles of light) over a dim gradient from ceiling to floor, and installs it as the HDRI. It lights the scene, shows in reflections and through glass, and adds nothing to the repository or the package.

```python
from fluidform import Camera, Scene, Sphere
from fluidform.studio import Softbox

ball = Sphere(center=(0, 1, 0), radius=1.0, color=(0.9, 0.9, 0.92), metallic=1.0, roughness=0.15)
scene = Scene(headless=True, res=(480, 320), objects=[ball], camera=Camera(pos=(0, 2.5, 6), target=(0, 1, 0)))
scene.set_studio_environment("product", rotation=20.0)
scene.render_image(samples=32)

# your own softboxes: azimuth and elevation in degrees, then width and height in degrees
scene.set_studio_environment(softboxes=[Softbox(-45, 30, 50, 40, intensity=6.0),
                                        Softbox(150, 20, 12, 60, intensity=3.0)],
                             ceiling=0.03, horizon=0.06, floor=0.01)
```

| Argument | Detail |
|---|---|
| `preset` | `"product"` (a large key, a strip fill, two rim strips and a top light; the default), `"dramatic"` (a key and a rim on a dark surround) , `"soft"` (broad and bright, almost shadowless) or `"sweep"` (a white sweep: bright surroundings, for glass and clear resin). |
| `rotation` | Turns the studio about +y, in degrees. |
| `exposure` | Sets `scene.hdri_exposure`. |
| `softboxes`, `ceiling`, `horizon`, `floor` | Replace the preset's softboxes and its gradient's radiance straight up, at the horizon and straight down. |

A `Softbox` faces the origin from `azimuth` (degrees about +y, 0 along +z, 90 along +x) and `elevation` (degrees above the horizon). `width` and `height` are its size in degrees, `intensity` its radiance, and `softness` the share of its edge that fades out. The call turns the skylight on with intensity 0: the path tracer only reads the environment where a ray escapes while the skylight is on, and the studio replaces its flat fill. `scene.clear_hdri()` removes the studio.

## Transparent backgrounds

`render_image(alpha=True)` returns `(H, W, 4)` with the background transparent. Alpha is how much of each pixel the scene covers: 1 on the part, 0 where the camera sees past it, and fractional along edges. The colour is not premultiplied, so an edge pixel keeps the part's colour. Glass counts as covered and shows the environment through itself.

`scene.shadow_catcher = True` adds an invisible floor that shows only the shadow the scene casts on it, as alpha. The part then sits on whatever it's placed over, instead of floating. The floor is at `scene.shadow_catcher_height`; the default, `None`, is the bottom of the scene's box. `scene.shadow_catcher_strength` (default 1.0) scales the shadow. The shadow weighs each light and the sky by how much light they bring to the floor, so a scene lit mostly by one light casts a crisp, dark shadow, and a studio lit from all round casts a soft one.

```python
from fluidform import Box, Camera, Scene

part = Box(center=(0, 1, 0), bounds=(1, 1, 1), color=(0.8, 0.35, 0.15))
scene = Scene(headless=True, res=(480, 320), objects=[part], camera=Camera(pos=(3, 3, 5), target=(0, 0.8, 0)))
scene.set_studio_environment("product")
scene.set_sun_lighting(direction=(-0.5, 0.8, 0.4), intensity=2.0)
scene.shadow_catcher = True
image = scene.save_image("part.webp", samples=64, alpha=True, quality=90)
print(image.shape)                       # (320, 480, 4)
```

`save_image` writes the alpha to PNG and WebP. JPEG has no alpha channel, so asking for it raises `ValueError`. One transparent render works on light and dark pages alike, or composited onto any backdrop.

## Rendering without a window

`Scene(headless=True)` creates no window. Three ways to get an image:

```python
from fluidform import Scene, Sphere

scene = Scene(headless=True, res=(640, 360),
              objects=[Sphere(center=(0, 0, 0), radius=1.0, color=(0.8, 0.3, 0.2))])

# 1. One call: a finished image.
image = scene.render_image(samples=64, res=(1280, 720),
                           camera=((0, 2, 6), (0, 0, 0)), seed=1)
print(image.shape, image.dtype)          # (720, 1280, 3) float32

# 2. The same, written to disk as an 8-bit image.
scene.save_image("sphere.png", samples=64)

# 3. Frame by frame, as the window does it.
scene.precompile()
for _ in range(32):
    scene.render()
frame = scene.frame_image()              # (360, 640, 3) float32
print(frame.shape, float(frame.max()))
```

| Call | Returns |
|---|---|
| `scene.render_image(samples=64, res=None, camera=None, bounces=None, seed=0, denoise=False, alpha=False)` | `float32` array `(H, W, 3)` in 0 to 1, top row first. `res` is `(W, H)` and defaults to the scene's. `camera` is a `Camera` or a `(pos, target)` pair and defaults to the scene's. `bounces` defaults to `rt_max_bounces`. The same `seed` gives the same image. `denoise` is described under [Denoising](#denoising). `alpha=True` returns `(H, W, 4)` with the background transparent ([Transparent backgrounds](#transparent-backgrounds)). |
| `scene.save_image(path, quality=None, **kwargs)` | Calls `render_image(**kwargs)`, saves it with Pillow (PNG, JPEG, WebP, ... by extension; `quality` for the lossy ones), and returns the array. |
| `scene.precompile()` | Builds the renderer now, so the first `render()` does not pay for it. |
| `scene.render()` | Adds one frame to the accumulation, following the schedule above. |
| `scene.frame_image()` | What `render()` has accumulated so far, in the same format as `render_image`. |

Notes:

- `render_image` and `save_image` also work on a windowed scene.
- `render_image` does not draw the reference image overlay.
- `render()` and `render_image()` raise `RuntimeError` when wgpu finds no adapter.
- `start()` raises `RuntimeError` on a headless scene.
- Setting `scene.res` on a headless scene resizes the next render.

## Your own render loop

`start()` is this loop. Write it out to change the scene between frames:

```python
from fluidform import Scene, Sphere

ball = Sphere(center=(0, 0, 0), radius=1.0)
scene = Scene(objects=[ball])

scene.precompile()
frame = 0
while scene.window.running:
    scene.camera.update(scene.window, scene.handle_input)
    if frame % 120 == 0:                       # an edit restarts accumulation
        ball.radius = 1.0 if ball.radius > 1.0 else 1.2
        scene.sync_objects_to_gpu()
    scene.render()
    scene.show()
    frame += 1
```

A scene that changes every frame never accumulates, so it stays at preview quality. Leave still frames between edits if the image should refine.

## See also

- [Controls Panel](Controls-Panel.md) for the same settings in the window.
- [Camera & Keyboard](Camera-and-Keyboard.md) for navigation.
- [Performance](Performance.md) for what makes a frame slow.
