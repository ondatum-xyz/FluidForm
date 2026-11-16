> **Archived.** Kept as a historical record; module names and line numbers refer to the code as of its date.

# Direct glass performance reversal

Direct shades its first surface, including glass, and stops. Glass retains
its material tint and Fresnel environment reflection. Seeing geometry through
glass belongs to progressive Ray Traced rendering; the Ray Traced camera-motion
preview shares Direct's inexpensive opaque shading.

Measured 2026-10-05 on Metal using the default gyroid heat exchanger,
`build_heat_exchanger_scene(res=(960, 540), headless=True)`, its default camera,
Classic theme and original material alpha values `[0.3, 0.3, 1.0, 0.3]`.
The before version is FluidForm HEAD `d9b126e`; the after version removes
Direct glass continuation. Both use the same geometry and settings.
Five warmup frames precede 41 synchronized `render_raster` frames per version;
the reported value is the median. Offline caching is disabled for cold timing.

| Measurement | Before | After |
|---|---:|---:|
| Heat exchanger Direct frame, 960×540 | 61.64 ms | 26.97 ms |
| Heat exchanger cold Direct kernel | 11.19 s | 9.10 s |

The frame reduction is **56.2%**, or **2.29×** faster, meeting the roughly
28 ms reference target. The exported 960×540 image is bit-for-bit identical
to the previous kernel with glass continuation disabled. The heat exchanger's cold timing is distinct from the
small-scene cold figures quoted in #146.

`Tests/test_shading_compile_perf.py` now compares isolated fresh-process cold
Direct compilations of the same seven-primitive scene with glass and opaque
materials. The final measured pair was **3.52 s glass / 3.48 s opaque**.
Changing alpha then reused the same Direct kernel and took approximately
**1 ms** in either direction. These are renderer-kernel timings, excluding
scene setup and auxiliary kernels, not complete application startup times.

The benchmark passes its cache-directory override explicitly to `ti.init` so
cold/warm checks use the directory they clear. Previously setting
`TAICHI_OFFLINE_CACHE_FILE_PATH` only changed the path the benchmark deleted;
Taichi still used its default directory. This could silently measure warm
kernels and invalidate the synthetic compile reference.

`Tests/test_issue101_glass_see_through.py` checks that adding/removing a hidden
red box leaves Direct's image unchanged, that Ray Traced reveals it through
the glass slab, and that material/visibility changes add no Direct instance.
The progressive `render_raytrace_sample` implementation is unchanged.

Run the regression and compile benchmark from the FluidForm checkout:

```sh
python Tests/test_issue101_glass_see_through.py
TAICHI_OFFLINE_CACHE_FILE_PATH=/tmp/fluidform-direct-cache python Tests/test_shading_compile_perf.py
```
