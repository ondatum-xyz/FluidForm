"""Installed-package smoke test: import, build a lattice part headless on the
CPU backend, export a watertight STL.

Run from outside the repo against an installed wheel, so it exercises what
users get from pip rather than the checkout. Exits non-zero on failure.
"""
import os
import sys
import tempfile

import taichi as ti

import fluidform

assert "site-packages" in fluidform.__file__ or os.environ.get("FLUIDFORM_SMOKE_ALLOW_CHECKOUT"), (
    f"testing the checkout, not the installed package: {fluidform.__file__}")

fluidform.init(arch=ti.cpu)
box = fluidform.Box(center=ti.Vector([0, 0, 0]), bounds=ti.Vector([20, 20, 20]))
part = box.intersection(fluidform.Gyroid(period=10.0, thickness=0.8, lattice_type="skeletal"))
part.material = fluidform.MaterialsLibrary().copper
scene = fluidform.Scene(headless=True, objects=[part])

with tempfile.TemporaryDirectory() as d:
    mesh = fluidform.MarchingCubes.export_sdf_to_stl(scene, os.path.join(d, "part.stl"), resolution=48)
    assert mesh is not None and len(mesh.faces) > 1000, "no mesh exported"
    assert mesh.is_watertight, "exported mesh isn't watertight"

print(f"fluidform {fluidform.__version__} smoke OK on {sys.platform}, "
      f"Python {sys.version.split()[0]}: {len(mesh.faces):,} triangles")
