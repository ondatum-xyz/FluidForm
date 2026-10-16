"""
Export: STL, STEP and Saved Scenes
==================================
Getting a design out of FluidForm, three ways:

  MarchingCubes.export_sdf_to_stl(scene, path)   a triangle mesh, for a slicer.
                                                 Any geometry, including
                                                 lattices and grid edits.
  scene.export_step(path)                        STEP, for CAD. Plain Box, Sphere
                                                 and Cylinder objects are written
                                                 as exact B-rep surfaces; anything
                                                 else (CSG, lattices, grid edits)
                                                 as faceted solids from the same
                                                 mesh as the STL.
  save_scene(scene, path) / load_scene(path)     the scene itself as JSON
                                                 (objects, CSG, materials,
                                                 camera, build volume), to
                                                 reopen and keep editing.

Here a dome-ended locating pin, made of plain primitives so that STEP can
describe it exactly, is built in a headless scene (no window), written to
exports/ in all three formats, and the window then shows the scene
loaded back from the JSON file: what you see is what came back from disk.
(For voxel output, see Examples/Features/example_voxelizer.py.)

Run:
    python Examples/Basic/example_export.py

Startup: about 4 s on a cold kernel cache, about 1.3 s once cached (the
files are written on every run).
"""

import os

import taichi as ti

from fluidform.primitives import Cylinder, Sphere
from fluidform.scene_renderer import Scene, BuildVolume, Camera
from fluidform.marching_cubes import MarchingCubes
from fluidform.scene_io import save_scene, load_scene
from fluidform.assets.library import MaterialsLibrary

OUT = "exports"
STL_RES = 160      # samples along the part's longest side: finer = bigger file


def build_pin():
    """A locating pin: a base flange, a shank and a dome, all plain primitives
    (no CSG), so the STEP export is exact."""
    mat = MaterialsLibrary()
    flange = Cylinder(center=ti.Vector([0.0, 1.5, 0.0]), radius=12.0, height=3.0)
    shank = Cylinder(center=ti.Vector([0.0, 9.0, 0.0]), radius=6.0, height=12.0)
    dome = Sphere(center=ti.Vector([0.0, 15.0, 0.0]), radius=6.0)
    for part in (flange, shank, dome):
        part.material = mat.bronze
    return [flange, shank, dome]


def export_all(scene, out=OUT):
    """Write the scene as STL, STEP and JSON. Returns the three paths."""
    os.makedirs(out, exist_ok=True)
    stl, step, json_path = (os.path.join(out, "pin" + ext) for ext in (".stl", ".step", ".json"))

    mesh = MarchingCubes.export_sdf_to_stl(scene, stl, resolution=STL_RES)
    print(f"  STL : {len(mesh.faces)} triangles, watertight {mesh.is_watertight}, "
          f"volume {mesh.volume:.0f} mm³")

    if scene.export_step(step):      # True when a solid was written
        print(f"  STEP: {os.path.getsize(step) / 1024:.0f} KiB, exact surfaces")

    save_scene(scene, json_path)
    print(f"  JSON: {os.path.getsize(json_path)} bytes")
    return stl, step, json_path


def build_scene(headless=True, res=(1280, 720)):
    bv = BuildVolume(center=[0.0, 12.0, 0.0], size=[40.0, 24.0, 40.0], shape='box')
    return Scene(name="Locating Pin", res=res, build_volume=bv, objects=build_pin(),
                 camera=Camera(pos=(36.0, 34.0, 48.0), target=(0.0, 7.0, 0.0)), headless=headless)


if __name__ == "__main__":
    print(f"Exporting to {OUT}/ ...")
    _, _, json_path = export_all(build_scene(headless=True))
    # Reopen the saved scene, with a window this time.
    load_scene(json_path, show_controls=True).start()
