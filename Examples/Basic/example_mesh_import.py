"""
Mesh Import & Round-Trip Workflow
==================================
End-to-end implicit geometry pipeline using an imported polygon mesh:

  1. Load STL (Stanford Bunny) via MeshObject — trimesh reads the triangle
     soup, then voxelises it into a 128³ signed-distance grid. From this
     point the mesh is a first-class SDF: ray-march rendering, CSG boolean
     operations, and lattice intersection all work transparently.
  2. Combine with an SDF primitive — the bunny is smooth-unioned with a
     Sphere (k=3.0 blend) to demonstrate mesh + primitive CSG.
  3. Overhang analysis — press 'H' to toggle the heat-map overlay that
     flags faces steeper than the self-supporting angle (red = needs
     support structures in FDM/SLM printing).
  4. Export back to STL — press 'E' and Marching Cubes extracts a polygon
     mesh from the current scene SDF, ready for slicing.

Requires model file:
    Examples/Models/Stanford_Bunny_sample.stl

Run:
    python Examples/Basic/example_mesh_import.py
"""

import os

import taichi as ti

from fluidform.SceneRenderer import Scene, BuildVolume
from fluidform.MeshObject import MeshObject
from fluidform.GeometryObject import Material
from fluidform.Primitives import Sphere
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

# ── Mesh + primitive CSG demo ───────────────────────────────────────────────
# The Stanford Bunny sits in roughly (x: -23..84, y: -42..45, z: 5..113).
# Drop a sphere on its back to show a mesh SDF unions seamlessly with any
# primitive SDF — the smooth-union blend (k=3) fillets the join.
_back_sphere = Sphere(center=ti.Vector([30.0, 45.0, 59.0]), radius=18.0)
bunny = bunny.union(_back_sphere, k=3.0)

# ── Scene ───────────────────────────────────────────────────────────────────
chamber = BuildVolume(center=[30.0, 0.0, 59.0], size=[140.0, 140.0, 140.0], shape='box')

scene = Scene(
    name="Mesh Import — Stanford Bunny",
    res=(1280, 720),
    objects=[bunny],
    build_volume=chamber,
    theme="Classic",
    show_controls=True,
)

print("Scene initialised.")
print("------------------------------------------------")
print(" Controls:")
print("  [LMB] Orbit Camera")
print("  [RMB] Zoom")
print("  [MMB] Pan")
print("  [H]   Toggle overhang overlay (red = unsupported faces)")
print("  [E]   Export current scene SDF back to STL")
print("  [ESC] Quit")
print("------------------------------------------------")

is_compiled = False

while scene.window.running:
    if not is_compiled:
        scene.precompile()
        is_compiled = True
    else:
        if scene.window.get_event(ti.ui.PRESS):
            key = scene.window.event.key
            if key == ti.ui.ESCAPE:
                scene.window.running = False
            elif key == 'h':
                scene.show_overhang = not scene.show_overhang
                print(f"Overhang overlay: {'ON' if scene.show_overhang else 'OFF'}")
            elif key == 'e':
                output_file = "bunny_implicit_export.stl"
                MarchingCubes.export_sdf_to_stl(scene, output_file, resolution=128)

        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()
