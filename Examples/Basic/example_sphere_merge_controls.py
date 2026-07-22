"""
Interactive Sphere Merge — Second Control Window
==================================================
Demonstrates driving live SDF parameters from a dedicated GGUI panel that is
separate from the main FluidForm controls window (top-left). This project
uses Taichi's built-in `gui.sub_window` immediate-mode API rather than a
separate OS-level window toolkit — a previous attempt at a tkinter-based
controls window was reverted due to conflicts with the single-threaded GPU
render loop. Multiple `sub_window` panels inside the same `ti.ui.Window`
give the same "second window" effect without that risk.

Two spheres are combined with `union(k=...)`. A top-right panel exposes:

  Sphere A / B Radius — independent radius sliders
  Distance Apart      — separation between the two sphere centres
  Blend Radius (k)     — CSG smooth-union blend; 0 = hard intersection seam,
                          higher = a wide, rounded fillet at the join

Drag "Distance Apart" down until the spheres overlap to watch them merge;
raise "Blend Radius (k)" to round out the seam once they touch.

Controls (standard):
  LMB drag  — orbit camera
  Scroll    — zoom
  R         — switch to Ray Trace mode

Run:
    python Examples/Basic/example_sphere_merge_controls.py
"""

import taichi as ti

from fluidform.Primitives import Sphere
from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.Assets.Library import MaterialsLibrary

mat = MaterialsLibrary()

Y = 8.0  # sphere height above the floor

# ── Two spheres, combined into a single smooth-union CSG object ─────────────
radius_a = 6.0
radius_b = 6.0
distance = 20.0   # centre-to-centre separation
blend_k  = 3.0    # smooth-union blend radius

sphere_a = Sphere(center=ti.Vector([-distance / 2.0, Y, 0.0]), radius=radius_a)
sphere_b = Sphere(center=ti.Vector([ distance / 2.0, Y, 0.0]), radius=radius_b)

# sphere_a.union(...) mutates and returns sphere_a itself — sphere_b becomes
# its csg_other. From here on, updating sphere_a/sphere_b's own attributes
# plus `merged.csg_k` and re-syncing is all that's needed to animate the CSG.
merged = sphere_a.union(sphere_b, k=blend_k)
merged.material = mat.platinum

# ── Scene ────────────────────────────────────────────────────────────────────
bv = BuildVolume(center=[0.0, Y, 0.0], size=[70.0, 30.0, 40.0], shape='box')

scene = Scene(
    name="Sphere Merge — Second Control Window",
    res=(1280, 720),
    build_volume=bv,
    objects=[merged],
    show_controls=True,   # main FluidForm controls panel, top-left
)

scene.precompile()

# ── Render loop ──────────────────────────────────────────────────────────────
while scene.window.running:
    scene.render()

    # Second, independent GGUI panel — top-right, separate from the main
    # controls window — driving this example's own variables directly.
    gui = scene.window.get_gui()
    with gui.sub_window("Sphere Merge Controls", 0.72, 0.02, 0.26, 0.28) as w:
        radius_a = w.slider_float("Sphere A Radius", radius_a, 1.0, 12.0)
        radius_b = w.slider_float("Sphere B Radius", radius_b, 1.0, 12.0)
        distance = w.slider_float("Distance Apart", distance, 0.0, 30.0)
        blend_k  = w.slider_float("Blend Radius (k)", blend_k, 0.0, 10.0)

        overlap = (radius_a + radius_b) - distance
        if overlap > 0.0:
            w.text(f"Overlapping by {overlap:.1f} — merged", color=(0.3, 0.9, 0.4))
        else:
            w.text("Separated — no contact yet", color=(0.9, 0.7, 0.3))

    # Apply the slider values to the live geometry, then push to the GPU.
    sphere_a.radius = radius_a
    sphere_b.radius = radius_b
    sphere_a.center = ti.Vector([-distance / 2.0, Y, 0.0])
    sphere_b.center = ti.Vector([ distance / 2.0, Y, 0.0])
    merged.csg_k = blend_k
    scene.sync_objects_to_gpu()

    scene.show()
