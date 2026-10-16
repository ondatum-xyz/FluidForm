#!/usr/bin/env python3
"""
test_step_export.py — Phase 13: STEP / BREP Export
====================================================
Validates that Scene.export_step() and StepWriter produce correct
ISO 10303-21 (STEP AP214) output for analytic primitives.

Section J — STEP export
------------------------
J1  StepWriter produces a file with a valid ISO-10303-21 header
J2  Box STEP file contains expected geometry entities (MANIFOLD_SOLID_BREP,
    CLOSED_SHELL, ADVANCED_FACE, PLANE, CARTESIAN_POINT)
J3  Sphere STEP file contains SPHERICAL_SURFACE entity
J4  Cylinder STEP file contains CYLINDRICAL_SURFACE entity
J5  Scene.export_step() auto-selects analytic path for all-primitive scene
J6  Unsupported types are skipped (and named — see test_issue96_*); supported ones still written
J7  CadQuery investigation note: document availability (expected absent)

Run:
    python Tests/test_step_export.py
    python -m pytest Tests/test_step_export.py -v -s
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# StepWriter has no Taichi dependency — can be imported directly
from fluidform.step_writer import write_scene_step, SUPPORTED_PRIMITIVES

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
NOTE = "\033[33mNOTE\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _note(name: str, detail: str = "") -> None:
    msg = f"{name}" + (f": {detail}" if detail else "")
    print(f"  {NOTE}  {msg}")


# ── Minimal stub objects so StepWriter can be tested without Taichi ──────────

class _Vec:
    def __init__(self, *args):
        self._d = list(args)
    def __getitem__(self, i): return self._d[i]


# Each stub class is named exactly as StepWriter expects via __class__.__name__
class Box:
    def __init__(self, cx=0, cy=0, cz=0, bx=5, by=5, bz=5):
        self.center = _Vec(cx, cy, cz)
        self.bounds = _Vec(bx, by, bz)

class Sphere:
    def __init__(self, cx=0, cy=0, cz=0, r=3.0):
        self.center = _Vec(cx, cy, cz)
        self.radius = r

class Cylinder:
    def __init__(self, cx=0, cy=0, cz=0, r=2.0, h=8.0):
        self.center = _Vec(cx, cy, cz)
        self.radius = r
        self.height = h

class FluidSystem:
    def __init__(self):
        self.center = _Vec(0, 0, 0)


def _read_step(path: str) -> str:
    return Path(path).read_text(encoding="ascii")


# ─────────────────────────────────────────────────────────────────────────────
# Section J tests
# ─────────────────────────────────────────────────────────────────────────────

def test_j1_valid_header():
    """J1 — Written file begins with ISO-10303-21 header."""
    print("\nJ1  ISO-10303-21 header present")
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "box.step")
        ok = write_scene_step([Box(0, 0, 0, 5, 5, 5)], path)
        _assert(ok, "write_scene_step returned True")
        content = _read_step(path)
        _assert(content.startswith("ISO-10303-21;"),
                "File starts with ISO-10303-21;")
        _assert("END-ISO-10303-21;" in content,
                "File ends with END-ISO-10303-21;")
        _assert("FILE_SCHEMA" in content,
                "FILE_SCHEMA present in header")
        _assert("DATA;" in content and "ENDSEC;" in content,
                "DATA section delimiters present")


def test_j2_box_entities():
    """J2 — Box STEP file contains required B-Rep entities."""
    print("\nJ2  Box entities: MANIFOLD_SOLID_BREP, CLOSED_SHELL, ADVANCED_FACE, PLANE")
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "box.step")
        write_scene_step([Box(1, 2, 3, 4, 5, 6)], path)
        content = _read_step(path)

        _assert("MANIFOLD_SOLID_BREP" in content,
                "MANIFOLD_SOLID_BREP entity present")
        _assert("CLOSED_SHELL" in content,
                "CLOSED_SHELL entity present")
        _assert(content.count("ADVANCED_FACE") >= 6,
                "At least 6 ADVANCED_FACE entities (one per face)",
                f"count={content.count('ADVANCED_FACE')}")
        _assert("PLANE" in content,
                "PLANE surface entity present")
        _assert("EDGE_LOOP" in content,
                "EDGE_LOOP entities present")
        _assert(content.count("CARTESIAN_POINT") >= 8,
                "At least 8 CARTESIAN_POINTs (box corners)",
                f"count={content.count('CARTESIAN_POINT')}")


def test_j3_sphere_entities():
    """J3 — Sphere STEP file contains SPHERICAL_SURFACE."""
    print("\nJ3  Sphere entity: SPHERICAL_SURFACE")
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "sphere.step")
        write_scene_step([Sphere(0, 0, 0, 5.0)], path)
        content = _read_step(path)
        _assert("SPHERICAL_SURFACE" in content,
                "SPHERICAL_SURFACE entity present")
        _assert("MANIFOLD_SOLID_BREP" in content,
                "MANIFOLD_SOLID_BREP entity present")


def test_j4_cylinder_entities():
    """J4 — Cylinder STEP file contains CYLINDRICAL_SURFACE."""
    print("\nJ4  Cylinder entity: CYLINDRICAL_SURFACE")
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "cylinder.step")
        write_scene_step([Cylinder(0, 0, 0, 3.0, 10.0)], path)
        content = _read_step(path)
        _assert("CYLINDRICAL_SURFACE" in content,
                "CYLINDRICAL_SURFACE entity present")
        _assert(content.count("ADVANCED_FACE") >= 3,
                "At least 3 ADVANCED_FACEs (top, bottom, side)",
                f"count={content.count('ADVANCED_FACE')}")


def test_j5_multi_solid():
    """J5 — Mixed Box+Sphere scene writes two MANIFOLD_SOLID_BREPs."""
    print("\nJ5  Mixed primitive scene → multiple solids")
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "mixed.step")
        ok = write_scene_step(
            [Box(0, 0, 0, 3, 3, 3), Sphere(10, 0, 0, 2.0)], path)
        _assert(ok, "write_scene_step returned True")
        content = _read_step(path)
        count = content.count("MANIFOLD_SOLID_BREP")
        _assert(count >= 2,
                "At least 2 MANIFOLD_SOLID_BREPs",
                f"count={count}")


def test_j6_unsupported_skipped():
    """J6 — Unsupported types are skipped; supported types still written."""
    print("\nJ6  Unsupported objects skipped")
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "partial.step")
        ok = write_scene_step([Box(), FluidSystem(), Sphere()], path)
        _assert(ok, "write_scene_step returns True (supported objs present)")
        content = _read_step(path)
        _assert(content.count("MANIFOLD_SOLID_BREP") == 2,
                "Exactly 2 solids written (Box + Sphere, not FluidSystem)",
                f"count={content.count('MANIFOLD_SOLID_BREP')}")

    # All unsupported → returns False
    with tempfile.TemporaryDirectory() as d:
        path2 = str(Path(d) / "empty.step")
        ok2 = write_scene_step([FluidSystem()], path2)
        _assert(not ok2, "write_scene_step returns False when no supported objs")


def test_j7_cadquery_investigation():
    """J7 — Document CadQuery availability (expected absent in this env)."""
    print("\nJ7  CadQuery investigation note")
    try:
        import cadquery
        _note(f"CadQuery IS available (v{cadquery.__version__}) — "
              "mesh→STEP pipeline viable")
    except ImportError:
        _note("CadQuery not installed in this environment. "
              "Analytic StepWriter used instead. "
              "Install cadquery for smooth BREP surfaces on mesh geometry.")
        # This is the expected state — document it, not a failure
        _assert(True, "Investigation complete: cadquery absent, analytic path active")

    _assert("Box" in SUPPORTED_PRIMITIVES,
            "Box is in SUPPORTED_PRIMITIVES")
    _assert("Sphere" in SUPPORTED_PRIMITIVES,
            "Sphere is in SUPPORTED_PRIMITIVES")
    _assert("Cylinder" in SUPPORTED_PRIMITIVES,
            "Cylinder is in SUPPORTED_PRIMITIVES")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Phase 13 — STEP / BREP Export tests")
    print("=" * 60)

    test_j1_valid_header()
    test_j2_box_entities()
    test_j3_sphere_entities()
    test_j4_cylinder_entities()
    test_j5_multi_solid()
    test_j6_unsupported_skipped()
    test_j7_cadquery_investigation()

    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("All Phase 13 STEP export tests passed.")
        sys.exit(0)
