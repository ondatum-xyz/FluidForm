"""
RISC Voxel Operators
====================
Demonstrates the RISC optimisation overhaul: bake geometry into a 256³ voxel
grid, then apply field-level operators (offset, shell, smoothen, fillet,
Gaussian blur, boolean operations) without re-evaluating analytic SDFs.

Each operator mutates the baked grid in-place, so they can be chained:

    scene.offset(2.0).smoothen(1.0).shell(0.8)

This is the FluidForm equivalent of PicoGK's voxel operator pipeline.

Also demonstrates the Query API:
    scene.ray_cast(origin, direction)
    scene.closest_point(point)
    scene.surface_normal(point)

Run:
    python Examples/Benchmark/example_risc_ops.py
"""

import taichi as ti
from fluidform.primitives import Box, Sphere, Cylinder
from fluidform.scene_renderer import Scene

# ── Build a simple multi-primitive scene ─────────────────────────────────

box = Box(
    center=ti.Vector([0.0, 10.0, 0.0]),
    bounds=ti.Vector([8.0, 8.0, 8.0]),
    color=(0.9, 0.4, 0.2),
    roughness=0.3,
)
sphere = Sphere(
    center=ti.Vector([10.0, 10.0, 0.0]),
    radius=6.0,
    color=(0.2, 0.6, 0.9),
    roughness=0.2,
    metallic=0.8,
)
cyl = Cylinder(
    center=ti.Vector([-10.0, 10.0, 0.0]),
    radius=4.0,
    height=12.0,
    color=(0.3, 0.8, 0.3),
    roughness=0.5,
)

scene = Scene(
    "RISC Ops Demo",
    objects=[box, sphere, cyl],
    show_controls=True,
)

# ── Verify the grid auto-enabled (all objects are bakeable) ──────────────

print(f"\n{'=' * 50}")
print("RISC Voxel Operator Demo")
print(f"{'=' * 50}")
print(f"Objects:         {len(scene.objects)}")
print(f"All bakeable:    {not scene.has_analytic_objects}")
print(f"Grid active:     {bool(scene.use_sdf_cache[None])}")
print(f"Grid resolution: {scene.sdf_grid.shape}")

# ── Bake and apply operators ─────────────────────────────────────────────

scene._ensure_grid_clean()
print(f"Grid baked:      {not scene._grid_dirty}")

# Demonstrate chained operators:
# 1. Offset: grow surfaces outward by 1mm
# 2. Smoothen: close gaps and round concave edges up to 0.5mm
# 3. Shell: hollow to 0.8mm wall thickness
print("\nApplying: offset(1.0) → smoothen(0.5) → shell(0.8)")
scene.offset(1.0).smoothen(0.5).shell(0.8)
print("  Done — grid mutated in-place, no analytic SDF re-evaluation.")

# ── Query API demo ───────────────────────────────────────────────────────

print("\n── Query API ──")

# Ray cast from above
result = scene.ray_cast(
    origin=(0.0, 50.0, 0.0),
    direction=(0.0, -1.0, 0.0),
)
if result['hit']:
    print(f"ray_cast:        hit at {tuple(f'{x:.2f}' for x in result['point'])}, "
          f"obj_id={result['obj_id']}, depth={result['depth']:.2f}")
else:
    print("ray_cast:        miss")

# Closest point to an arbitrary location
cp = scene.closest_point((5.0, 10.0, 5.0))
print(f"closest_point:   dist={cp['dist']:.3f}, "
      f"point={tuple(f'{x:.2f}' for x in cp['point'])}")

# Surface normal at the box centre-top
n = scene.surface_normal((0.0, 18.0, 0.0))
print(f"surface_normal:  ({n[0]:.3f}, {n[1]:.3f}, {n[2]:.3f})")

print(f"\n{'=' * 50}")
print("Rendering — close the window to exit.")
print(f"{'=' * 50}\n")

# ── Render loop ──────────────────────────────────────────────────────────

while scene.window.running:
    scene.render()
    scene.window.show()
