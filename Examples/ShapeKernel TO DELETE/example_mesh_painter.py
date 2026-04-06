"""
ShapeKernel — Mesh Painter Showcase
=====================================
FluidForm equivalent of Ex_MeshPainterShowCase.cs

ShapeKernel's MeshPainter colours a mesh by overhang angle and custom per-triangle properties.
FluidForm's equivalent: MeshObject loaded from STL + Scene's `show_overhang` flag,
which overlays a heat-map colouring on faces steeper than the self-supporting angle.

This example loads a mesh from STL, sets a build orientation, and enables overhang
visualisation. Regions shown in red exceed the critical overhang angle and would
require support structures in FDM/SLM printing.

SETUP: Place any STL file at Examples/ShapeKernel/assets/model.stl
       (export one from example_primitives.py via MarchingCubes, for instance).
       The example will raise FileNotFoundError with a clear message if not found.

Run:
    python Examples/ShapeKernel/example_mesh_painter.py
"""

import os
import taichi as ti

from fluidform.MeshObject import MeshObject
from fluidform.SceneRenderer import Scene, BuildVolume, Camera
from fluidform.Assets.Library import MaterialsLibrary

MESH_PATH = os.path.join(os.path.dirname(__file__), "assets", "model.stl")

if not os.path.exists(MESH_PATH):
    raise FileNotFoundError(
        f"Mesh file not found: {MESH_PATH}\n"
        "Export any scene to STL first:\n"
        "  from fluidform.MarchingCubes import MarchingCubes\n"
        "  MarchingCubes.export_sdf_to_stl(scene, 'Examples/ShapeKernel/assets/model.stl')\n"
        "Then rerun this example."
    )

mat = MaterialsLibrary()

mesh = MeshObject(path=MESH_PATH, center=ti.Vector([0.0, 0.0, 0.0]), grid_res=64)
mesh.material = mat.stainless_steel

bv = BuildVolume(center=[0.0, 10.0, 0.0], size=[40.0, 30.0, 40.0], shape='box')
camera = Camera(pos=(0, 25, 55), target=(0, 10, 0))

scene = Scene(
    name="ShapeKernel — Mesh Painter (Overhang)",
    res=(1280, 720),
    build_volume=bv,
    camera=camera,
    show_controls=True,
    objects=[mesh],
)

# Enable overhang overlay — colours faces red where overhang angle exceeds threshold
scene.show_overhang = True

is_compiled = False
while scene.window.running:
    if not is_compiled:
        scene.precompile()
        is_compiled = True
    else:
        scene.camera.update(scene.window, scene.handle_input)
        scene.render()
        scene.show()
