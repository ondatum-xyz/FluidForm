"""
Mesh Import & Round-Trip Workflow
==================================
End-to-end implicit geometry pipeline using an imported polygon mesh:

  1. Load STL (Stanford Bunny) via MeshObject — trimesh reads the triangle
     soup, then voxelises it into a 128³ signed-distance grid. From this
     point the mesh is a first-class SDF: ray-march rendering, CSG boolean
     operations, and lattice intersection all work transparently.
  2. Orient and place it — the STL is Z-up, so `up_axis='z'` stands it upright
     (scene is Y-up) and `place_on_floor=True` centres it on the build plate
     with its lowest point resting on y = 0.
  3. Overhang analysis — press 'H' to toggle the heat-map overlay that
     flags faces steeper than the self-supporting angle (red = needs
     support structures in FDM/SLM printing).
  4. Export back to STL — press 'E' and Marching Cubes extracts a polygon
     mesh from the current scene SDF, ready for slicing.

Requires model file:
    Examples/Models/Stanford_Bunny_sample.stl

Run:
    python Examples/Basic/example_mesh_import.py

Startup: about 8 s on a cold kernel cache, about 2 s once cached.
"""

import os

import taichi as ti

from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.MeshObject import MeshObject
from fluidform.GeometryObject import Material
from fluidform.MarchingCubes import MarchingCubes

STL_PATH = "Examples/Models/Stanford_Bunny_sample.stl"

if not os.path.exists(STL_PATH):
    raise FileNotFoundError(
        f"Mesh file not found: {STL_PATH}\n"
        "Place any STL in Examples/Models/ and update STL_PATH."
    )

print(f"Loading and voxelising {STL_PATH} ...")
print("(converts the explicit mesh triangles into an implicit SDF grid)")

# ── Load the mesh as an SDF ─────────────────────────────────────────────────
bunny = MeshObject(
    mesh_path=STL_PATH,
    grid_res=128,
    up_axis='z',          # the STL is Z-up; the scene is Y-up
    place_on_floor=True,  # centred on X/Z, base resting on the build plate (y=0)
    material=Material(
        color=ti.Vector([0.85, 0.75, 0.65]),
        alpha=1.0,
        metallic=0.0,
        roughness=0.2,
        ior=1.45,
        diffusivity=1.0,
        emissivity=0.0,
        radiance=ti.Vector([0.0, 0.0, 0.0]),
    ),
)

# ── Scene ───────────────────────────────────────────────────────────────────
# The bunny is ~108 wide x 108 tall x 88 deep after orientation; the plate is y = 0.
chamber = BuildVolume(center=[0.0, 60.0, 0.0], size=[140.0, 120.0, 140.0], shape='box')

scene = Scene(
    name="Mesh Import — Stanford Bunny",
    res=(1280, 720),
    objects=[bunny],
    build_volume=chamber,
    theme="Classic",
    show_controls=True,
)

scene.start()
