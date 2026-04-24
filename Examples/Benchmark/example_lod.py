"""
Adaptive LOD for Lattice Infills  (Phase 10)
============================================
Demonstrates how the Phase 10 adaptive-LOD system coarsens the effective TPMS
period at camera distance to accelerate sphere tracing for fine lattices.

Scene
-----
A Gyroid lattice (period=3 mm, non-bakeable after the Phase 10 threshold
rise to 4 mm) is enclosed inside a Box.  The camera starts close, then
orbits out to 150 mm — you can watch the LOD kick in smoothly.

Controls (in-window)
--------------------
- LOD Enabled  : toggle Phase 10 period scaling on/off
- LOD Factor   : scale of period increase  (default 0.5)
- LOD Near     : onset distance in mm      (default 5.0)
- LOD Far      : full-factor distance in mm (default 50.0)

Observing the effect
--------------------
With LOD *off*, the tracer struggles with the sub-pixel lattice channels at
distance, showing noisy miss-pixels (step-budget exhaustion).  With LOD *on*
those channels are smoothly coarsened and render with fewer march steps.

Run:
    python Examples/Benchmark/example_lod.py
"""

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True)

from fluidform.Primitives   import Box, Sphere
from fluidform.Infills      import Gyroid
from fluidform.SceneRenderer import Scene

# ── Scene objects ──────────────────────────────────────────────────────────

# period=3 mm: below the Phase 10 BAKEABLE_MIN_PERIOD=4 mm, so this lattice
# is rendered via the analytic BVH path rather than the baked SDF grid.
# This is precisely the path that benefits from Phase 10 LOD.
gyroid = Gyroid(period=3.0, thickness=0.25)

# Bounding box (fully bakeable) provides the outer shell.
shell = Box(
    center=ti.Vector([0.0, 0.0, 0.0]),
    bounds=ti.Vector([10.0, 10.0, 10.0]),
)

# A small sphere marker at the origin so the scene has something to look at
# even with LOD completely maxed out.
marker = Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=1.5)

scene = Scene(
    objects=[gyroid, shell, marker],
    res=(720, 540),
    show_controls=True,
    background_color=[0.08, 0.08, 0.12],
)

# ── LOD defaults ───────────────────────────────────────────────────────────
# These match the kernel defaults but are set explicitly so the example is
# self-documenting and the user can diff against ControlsWindow sliders.
scene.lod_enabled[None] = 1
scene.lod_factor[None]  = 0.5    # period doubles at d_total = lod_near + lod_far
scene.lod_near[None]    = 5.0    # mm — LOD starts here
scene.lod_far[None]     = 50.0   # mm — full lod_factor applied here

# Print a quick reference of the LOD ramp at representative distances.
print("Phase 10 LOD period scale at various camera distances:")
print(f"  {'d_total':>8}  {'p_eff/p':>8}")
for d in (0, 5, 25, 55, 105):
    lf  = float(scene.lod_factor[None])
    ln  = float(scene.lod_near[None])
    lfa = float(scene.lod_far[None])
    ramp = max(d - ln, 0.0) / max(lfa, 1e-4)
    scale = 1.0 + lf * ramp
    print(f"  {d:>8} mm  {scale:>8.3f}×")
print()

# ── Main loop ─────────────────────────────────────────────────────────────
while scene.window.running:
    scene.render()
    scene.window.show()
