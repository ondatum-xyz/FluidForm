#!/usr/bin/env python3
"""
test_issue95_module_imports.py — Issue #95 regression: every fluidform module
imports, and PrintabilityAnalyser actually runs.

Background
----------
`fluidform/Printability.py` opened with `from __future__ import annotations`.
PEP 563 turns every annotation into a string, and Taichi resolves kernel
argument types from annotations when the kernel is defined, so `_classify`'s
`res: ti.i32` arrived as the string "ti.i32" and the module raised
TaichiSyntaxError at class-definition time. Nothing imported the module, so
it went unnoticed.

Once importable, `analyse()` turned out to report `max_overhang_angle_deg`
as 0.0 for every scene: `_classify` stored the excess angle with its sign
flipped (always negative for an overhang voxel), so the max over the grid
was the 0.0 of the non-overhang voxels.

Checks
------
1. No module under fluidform/ that defines a @ti.kernel / @ti.func also has
   `from __future__ import annotations` (static, via ast).
2. Every module under fluidform/ imports.
3. PrintabilityAnalyser on a sphere: overhang fraction matches the analytic
   cap fraction (1 - sin θ) / 2, and the max overhang angle is near
   90° - θ (the flat underside), not 0.

Usage
-----
    python Tests/test_issue95_module_imports.py
"""

import ast
import importlib
import math
import os
import pkgutil
import sys
import traceback

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import fluidform

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _module_names() -> list:
    return sorted(m.name for m in pkgutil.walk_packages(fluidform.__path__, "fluidform."))


def _module_path(name: str) -> str:
    rel = name.split(".")[1:]
    base = os.path.join(ROOT, "fluidform", *rel)
    return os.path.join(base, "__init__.py") if os.path.isdir(base) else base + ".py"


def _is_taichi_decorator(dec: ast.expr) -> bool:
    # @ti.kernel, @ti.func, @ti.real_func (optionally called, e.g. @ti.func())
    if isinstance(dec, ast.Call):
        dec = dec.func
    return (isinstance(dec, ast.Attribute) and dec.attr in ("kernel", "func", "real_func")
            and isinstance(dec.value, ast.Name) and dec.value.id == "ti")


def test_no_future_annotations_with_taichi_kernels():
    print("\n1  No `from __future__ import annotations` in modules with Taichi kernels")
    offenders = []
    for name in _module_names():
        with open(_module_path(name), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        has_future = any(
            isinstance(node, ast.ImportFrom) and node.module == "__future__"
            and any(a.name == "annotations" for a in node.names)
            for node in tree.body)
        has_kernel = any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and any(_is_taichi_decorator(d) for d in node.decorator_list)
            for node in ast.walk(tree))
        if has_future and has_kernel:
            offenders.append(name)
    _assert(not offenders,
            "no module mixes PEP 563 with @ti.kernel/@ti.func",
            f"offenders={offenders}")


def test_every_module_imports():
    print("\n2  Every fluidform module imports")
    names = _module_names()
    broken = {}
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 — report every failure, not just the first
            broken[name] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
    _assert(not broken, f"all {len(names)} modules import", f"broken={broken}")
    _assert("fluidform.Printability" in names, "fluidform.Printability is among them")


def test_printability_analyser_runs():
    print("\n3  PrintabilityAnalyser on a sphere")
    from fluidform.SceneRenderer import Scene, BuildVolume
    from fluidform.Primitives import Sphere
    from fluidform.Printability import PrintabilityAnalyser

    theta = 45.0
    bv = BuildVolume(center=[0, 0, 0], size=[100, 100, 100],
                     self_supporting_angle_deg=theta)
    scene = Scene(headless=True, build_volume=bv,
                  objects=[Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=20.0)])
    scene.sync_objects_to_gpu()

    report = PrintabilityAnalyser(scene).analyse()

    # Overhang = normals within (90° - θ) of straight down: a polar cap whose
    # area fraction is (1 - cos(90° - θ)) / 2 = (1 - sin θ) / 2 ≈ 14.6% at 45°.
    expected = (1.0 - math.sin(math.radians(theta))) / 2.0
    _assert(report.n_surface_voxels > 0, "surface voxels found",
            f"n_surface_voxels={report.n_surface_voxels}")
    _assert(abs(report.overhang_fraction - expected) < 0.03,
            f"overhang fraction ≈ {expected:.3f}",
            f"got {report.overhang_fraction:.3f}")
    # The sphere's bottom is a flat ceiling: excess ≈ 90° - θ. Voxel normals
    # are central differences, so allow a few degrees of slack.
    _assert(abs(report.max_overhang_angle_deg - (90.0 - theta)) < 5.0,
            f"max overhang beyond θ ≈ {90.0 - theta:.0f}° (was always 0.0)",
            f"got {report.max_overhang_angle_deg:.1f}°")


def main() -> int:
    test_no_future_annotations_with_taichi_kernels()
    test_every_module_imports()
    test_printability_analyser_runs()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    else:
        print("All tests passed.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
