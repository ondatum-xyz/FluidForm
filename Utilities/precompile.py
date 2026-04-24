#!/usr/bin/env python3
"""
precompile.py
=============
Warm the Taichi offline kernel cache for ALL FluidForm kernels so that
subsequent runs start instantly.

Run this after:
  • A fresh install or Taichi upgrade
  • Any change to a @ti.kernel or @ti.func in SceneRenderer.py or Primitives.py
  • After clearing the cache with clear_cache.py

Usage
-----
    python precompile.py

What it compiles
----------------
    1/4  Visibility kernel       — ray march + BVH traversal + G-buffer write
    2/4  Motion Preview kernel   — fast PBR path used during camera movement
    3/4  Standard kernel         — 3-tone cel-shading (opaque + glass)
    4/4  Ray Trace kernel        — unidirectional path tracer, adaptive sampling

A brief window will open while compiling — this is required because the
loading-screen display needs a live Taichi window.  The window closes on exit.

Note
----
Taichi's offline cache (ti.init offline_cache=True) stores compiled PTX/SPIR-V
on disk keyed to the kernel source hash.  Once cached, the kernels load in
milliseconds on subsequent runs regardless of scene content.
"""

import time
import sys

import taichi as ti

# ti.init must be called before any FluidForm imports so the module-level
# auto-init guard in SceneRenderer.py finds an existing runtime and skips.
ti.init(arch=ti.gpu, offline_cache=True)

from fluidform.Primitives import Box
from fluidform.SceneRenderer import Scene, BuildVolume


def main() -> int:
    t_start = time.time()
    print("[FluidForm] Precompile — warming Taichi offline kernel cache")
    print("[FluidForm] Building minimal scene…", flush=True)

    # A single box is sufficient to exercise every kernel code-path.
    # Scene content does not affect which kernels are compiled — only the
    # kernel source hash matters for the cache key.
    box = Box(center=ti.Vector([0.0, 5.0, 0.0]), bounds=ti.Vector([8.0, 8.0, 8.0]))
    bv  = BuildVolume(center=[0.0, 5.0, 0.0], size=[20.0, 20.0, 20.0], shape='box')

    renderer = Scene(
        name="FluidForm Precompile",
        build_volume=bv,
        show_controls=False,
        objects=[box],
    )

    # -----------------------------------------------------------------------
    # Stages 1–3: Standard kernels (visibility, motion preview, cel-shading)
    # These are compiled by the existing precompile() method.
    # -----------------------------------------------------------------------
    renderer.precompile()

    # -----------------------------------------------------------------------
    # Stage 4: Ray Trace kernel
    # render_raytrace_sample is intentionally excluded from precompile() to
    # avoid a 30–60 s startup freeze on normal runs.  We compile it here.
    # -----------------------------------------------------------------------
    renderer.sync_uniforms()
    cam = renderer.camera
    print("[FluidForm] Compiling Ray Trace Kernel (4/4)…", flush=True)
    t4 = time.time()
    # Pass plain Python ints — Taichi auto-converts to ti.i32 at the kernel
    # boundary.  ti.i32(0) is a type cast, illegal outside @ti.kernel/@ti.func.
    renderer.render_raytrace_sample(cam.pos, cam.target, 0, 1)
    renderer._rt_tonemap()
    renderer._rt_clear()
    renderer._rt_compiled = True
    t4_elapsed = time.time() - t4
    print(f"[FluidForm] Ray Trace ready  ({t4_elapsed:.1f}s)", flush=True)

    t_total = time.time() - t_start
    print(f"[FluidForm] All kernels compiled in {t_total:.1f}s total.")
    print("[FluidForm] Cache is warm — future runs will start instantly.")

    # Let the process exit cleanly so Taichi flushes the cache to disk.
    return 0


if __name__ == "__main__":
    sys.exit(main())
