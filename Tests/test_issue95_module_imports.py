#!/usr/bin/env python3
"""
test_issue95_module_imports.py — Issue #95 regression: every fluidform module
imports, and PrintabilityAnalyser actually runs.

Background
----------
`fluidform/printability.py` opened with `from __future__ import annotations`.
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
1. No module under fluidform/ imports Taichi at module level (static, via
   ast). This replaced the 0.3 check that no module mixed PEP 563 with
   @ti.kernel / @ti.func: there are no kernels left (0.4.0).
2. Every module under fluidform/ imports (run with Taichi blocked, this
   proves the package works without it).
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

from fluidform.vec import as_vec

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


def _imports_taichi(node: ast.AST) -> bool:
    if isinstance(node, ast.Import):
        return any(a.name == "taichi" or a.name.startswith("taichi.") for a in node.names)
    if isinstance(node, ast.ImportFrom):
        return bool(node.module) and (node.module == "taichi" or node.module.startswith("taichi."))
    return False


def _module_level(body):
    """Statements run at import time: the module body and its if/try blocks
    (not function or class bodies' functions)."""
    for node in body:
        yield node
        if isinstance(node, (ast.If, ast.Try, ast.With)):
            for field in ("body", "orelse", "finalbody"):
                yield from _module_level(getattr(node, field, []))
            for h in getattr(node, "handlers", []):
                yield from _module_level(h.body)


def test_no_module_level_taichi_import():
    print("\n1  No fluidform module imports Taichi when it's imported")
    offenders = []
    for name in _module_names():
        with open(_module_path(name), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        if any(_imports_taichi(node) for node in _module_level(tree.body)):
            offenders.append(name)
    _assert(not offenders, "no module-level `import taichi`", f"offenders={offenders}")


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
    _assert("fluidform.printability" in names, "fluidform.printability is among them")


def test_printability_analyser_runs():
    print("\n3  PrintabilityAnalyser on a sphere")
    from fluidform.scene_renderer import Scene, BuildVolume
    from fluidform.primitives import Sphere
    from fluidform.printability import PrintabilityAnalyser

    theta = 45.0
    bv = BuildVolume(center=[0, 0, 0], size=[100, 100, 100],
                     self_supporting_angle_deg=theta)
    scene = Scene(headless=True, build_volume=bv,
                  objects=[Sphere(center=as_vec([0.0, 0.0, 0.0]), radius=20.0)])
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
    # The sphere floats above the build plate (#130), so its pole counts:
    # the worst overhang is near-flat, between a flat ceiling (90° - θ past
    # the limit) and the angle of the ring a quarter cell up from the pole
    # (cos a = 1 - (cell / 4) / r, ≈ 34° past it); where in that range
    # depends on how the grid falls on the pole.
    a = math.degrees(math.acos(1.0 - (100.0 / 64 / 4) / 20.0))
    lo, hi = 90.0 - theta - a - 3.0, 90.0 - theta + 2.0
    _assert(lo <= report.max_overhang_angle_deg <= hi,
            f"max overhang beyond θ is near-flat, {lo:.0f}°-{hi:.0f}°, (was always 0.0)",
            f"got {report.max_overhang_angle_deg:.1f}°")


def test_printability_report_fixes():
    """Issue #98: build height and footprint are the part's (they were the
    build volume's), a flat face resting on the bed isn't an overhang, the
    build volume's settings are read on each call, and printed_only leaves
    out objects with printed = False."""
    print("\n4  PrintabilityAnalyser: part extents, bed contact, live settings")
    from fluidform.scene_renderer import Scene, BuildVolume
    from fluidform.primitives import Box, Sphere
    from fluidform.printability import PrintabilityAnalyser

    bv = BuildVolume(center=[0, 0, 0], size=[100, 100, 100], self_supporting_angle_deg=45.0)
    box = Box(center=as_vec([0.0, -40.0, 0.0]), bounds=as_vec([15.0, 10.0, 20.0]))  # 30 x 20 x 40
    ball = Sphere(center=as_vec([0.0, 20.0, 0.0]), radius=10.0)
    scene = Scene(headless=True, build_volume=bv, objects=[box, ball])
    scene.sync_objects_to_gpu()
    a = PrintabilityAnalyser(scene)

    ball.printed = False
    box_only = a.analyse(printed_only=True)
    _assert(box_only.n_overhang_voxels == 0,
            "a box standing on its flat bottom has no overhangs", f"{box_only.n_overhang_voxels} overhang voxels")
    cell = 100.0 / 64
    _assert(abs(box_only.build_height - 20.0) < cell, "build height is the part's (20), not the volume's (100)",
            f"{box_only.build_height:.1f}")
    _assert(abs(box_only.build_footprint_area - 30.0 * 40.0) < 0.15 * 1200.0,
            "footprint is the part's (1200)", f"{box_only.build_footprint_area:.0f}")
    _assert(box.enabled and ball.enabled, "printed_only leaves every object enabled afterwards")

    both = a.analyse()
    _assert(both.n_overhang_voxels > 0, "without printed_only the floating ball's underside counts")

    flat_on_side = a.analyse(build_direction=(1.0, 0.0, 0.0), printed_only=True)
    _assert(abs(flat_on_side.build_height - 30.0) < cell, "build height follows the build direction",
            f"{flat_on_side.build_height:.1f}")
    bv.self_supporting_angle_deg, bv.self_supporting_angle = 89.0, math.radians(89.0)
    _assert(a.analyse().n_overhang_voxels == 0, "a changed self-supporting angle applies to the next call")


def main() -> int:
    test_no_module_level_taichi_import()
    test_every_module_imports()
    test_printability_analyser_runs()
    test_printability_report_fixes()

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
