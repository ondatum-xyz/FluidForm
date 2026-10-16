"""
Voxelizer Showcase
==================
Demonstrates the FluidForm SceneVoxelizer:

  1. Build a multi-object scene (gyroid lattice cube, sphere, torus column)
  2. Voxelise at 64³ resolution using the GPU
  3. Print fill statistics and export a CSV point cloud
  4. Open the interactive rotating point-cloud viewer (press Q to exit)

The voxeliser converts the full SDF scene into a solid-fill voxel grid
with per-voxel material colours, ready for slicing, export, or analysis.

Startup: about 9 minutes on a cold kernel cache (the voxeliser kernels are slow to compile), about 10 s once cached.
"""

import taichi as ti

from fluidform.infills   import Gyroid, SchwarzP
from fluidform.primitives import Box, Sphere, Torus, Cylinder
from fluidform.scene_renderer import Scene, BuildVolume
from fluidform.voxelizer import SceneVoxelizer
from fluidform.assets.library import MaterialsLibrary

mat = MaterialsLibrary()

# ─── 1. Gyroid-infilled cube (centre-left) ────────────────────────────────────
cube_center = ti.Vector([-30.0, 20.0, 0.0])
cube  = Box(center=cube_center, bounds=ti.Vector([18.0, 18.0, 18.0]))
gyr   = Gyroid(period=14.0, thickness=2.0, center=cube_center, lattice_type='sheet')
gyroid_cube = cube.intersection(gyr)
gyroid_cube.material = mat.copper

# ─── 2. Schwarz-P sphere (centre) ─────────────────────────────────────────────
sph_center = ti.Vector([0.0, 20.0, 0.0])
sph   = Sphere(center=sph_center, radius=18.0)
schwp = SchwarzP(period=12.0, thickness=1.8, center=sph_center, lattice_type='skeletal')
schwarz_sphere = sph.intersection(schwp)
schwarz_sphere.material = mat.stainless_steel

# ─── 3. Solid torus column (centre-right) ─────────────────────────────────────
torus_center = ti.Vector([30.0, 20.0, 0.0])
torus = Torus(center=torus_center, tx=12.0, ty=5.0)
torus.material = mat.gold

# ─── 4. Thin base plate spanning all objects ──────────────────────────────────
base = Box(
    center=ti.Vector([0.0, 1.0, 0.0]),
    bounds=ti.Vector([55.0, 1.0, 20.0]),
)
base.material = mat.matte_white

# ─── Scene assembly ───────────────────────────────────────────────────────────
bv = BuildVolume(center=[0, 20, 0], size=[120, 50, 50])

scene = Scene(
    name       = "Voxelizer Showcase",
    res        = (1280, 720),
    build_volume = bv,
    objects    = [gyroid_cube, schwarz_sphere, torus, base],
    headless   = False,
    show_controls = True,
)

# ─── Voxelise ─────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("  FluidForm – Voxelizer Showcase")
print("="*60)

vox = SceneVoxelizer(scene, resolution=64, padding=0.05)
result = vox.voxelize()

# Print statistics
import numpy as np
solid  = result["solid"]
colors = result["colors"]
gmin   = result["gmin"]
gmax   = result["gmax"]
cell   = result["cell"]
N      = result["resolution"]

n_solid  = int(solid.sum())
pct_fill = 100.0 * n_solid / solid.size
vol_mm3  = n_solid * float(np.prod(cell))

print(f"\n  Resolution : {N}³  ({N**3:,} voxels total)")
print(f"  Solid voxels: {n_solid:,}  ({pct_fill:.1f}% fill)")
print(f"  Approx volume: {vol_mm3:,.0f} mm³  ({vol_mm3/1000:.1f} cm³)")
print(f"  Bounding box : [{gmin[0]:.1f}, {gmin[1]:.1f}, {gmin[2]:.1f}]"
      f" → [{gmax[0]:.1f}, {gmax[1]:.1f}, {gmax[2]:.1f}]")
print(f"  Cell size    : {cell[0]:.3f} × {cell[1]:.3f} × {cell[2]:.3f} mm")

# Per-object colour distribution
obj_ids = result["obj_ids"]
unique_ids = np.unique(obj_ids[solid])
print(f"\n  Objects with voxels: {len(unique_ids)}")
for uid in sorted(unique_ids):
    mask = solid & (obj_ids == uid)
    n = int(mask.sum())
    mean_col = colors[mask].mean(axis=0)
    print(f"    obj_id={uid:2d}  {n:6,} voxels  "
          f"mean colour rgb({mean_col[0]:.2f}, {mean_col[1]:.2f}, {mean_col[2]:.2f})")

# Export CSV
csv_path = "voxelizer_output.csv"
vox.to_csv(csv_path)
print(f"\n  CSV exported → {csv_path}")

# RGBA numpy array (for downstream use)
rgba = vox.to_numpy_rgba()
print(f"  RGBA array shape: {rgba.shape}  dtype: {rgba.dtype}")

print("\n" + "="*60)
print("  Opening interactive voxel viewer  (press Q or Escape to exit)")
print("="*60 + "\n")

# ─── Interactive viewer ───────────────────────────────────────────────────────
vox.show()

print("\nDone.")
