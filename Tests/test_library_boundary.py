#!/usr/bin/env python3
"""
test_library_boundary.py — The geometry core never imports a domain library.

Background
----------
The top-level ``fluidform`` package is the geometry core; the domain libraries
(``fluidform.medical``, ``fluidform.physics``, later ``fluidform.flow``) are
subpackages beside it, listed in ``fluidform/_libraries.py``. The rule (0.5.1
plan, section A): core never imports a library; a library may import core.
Core reaches a library only through the extension hook
(``fluidform.extensions``) and the lazy top-level names
(``from fluidform import ScanObject``).

Checks
------
1. In a fresh interpreter, ``import fluidform``, building a scene headless,
   sampling a grid on NumPy, exporting an STL and saving the scene leave every
   library out of ``sys.modules``.
2. Static (ast): no core module imports a library at module level, and none
   imports one inside a function either, except ``fluidform/extensions.py``.
3. The lazy names and the deprecated aliases still reach the libraries:
   ``from fluidform import ScanObject``, ``fluidform.medical``'s public names,
   ``import fluidform.Physics``.
4. The extension hook: the Build tab's Structure section comes from
   ``fluidform.physics`` and loads it only when asked for; a scene-file object
   type registered by an extension saves and loads; a broken extension warns
   instead of raising.

Usage
-----
    python Tests/test_library_boundary.py
"""

import ast
import os
import subprocess
import sys
import tempfile
import textwrap
import warnings

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from fluidform import _libraries  # noqa: E402

PKG = os.path.join(ROOT, "fluidform")
LIBS = _libraries.LIBRARIES
# The one core module allowed to import a library, and only inside a function.
HOOK = os.path.join("fluidform", "extensions.py")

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


def _run(code: str):
    """Run ``code`` in a fresh interpreter; (returncode, stdout, stderr)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True,
                       env=env, cwd=ROOT, timeout=600)
    return p.returncode, p.stdout, p.stderr


def _library_of(module: str):
    """The library ``module`` belongs to (``fluidform.physics.fea`` -> physics), or None."""
    parts = module.split(".")
    if len(parts) >= 2 and parts[0] == "fluidform" and parts[1] in LIBS:
        return parts[1]
    return None


# ---------------------------------------------------------------------------
# 1  Core alone loads no library
# ---------------------------------------------------------------------------

def test_core_loads_no_library():
    print("\n1  Building, sampling and exporting load no library")
    out = tempfile.mkdtemp(prefix="boundary_")
    code = f"""
        import os, sys
        import numpy as np
        import fluidform
        from fluidform import Box, Gyroid, Scene, Sphere
        from fluidform.marching_cubes import MarchingCubes
        from fluidform.scene_io import save_scene
        from fluidform.scene_sampling import sample_grid

        part = Box(center=(0, 0, 0), bounds=(10, 10, 10)).union(Sphere(center=(5, 0, 0), radius=4), k=1.0)
        core = Gyroid(period=4.0, thickness=0.6).intersection(Box(center=(0, 0, 0), bounds=(8, 8, 8)))
        scene = Scene(headless=True, res=(32, 32), objects=[part, core], build_volume=None)
        d = sample_grid(scene, (-12, -12, -12), (1.0, 1.0, 1.0), (25, 25, 25), backend="numpy")
        assert d.size == 25 ** 3 and float(d.min()) < 0 < float(d.max()), (d.min(), d.max())
        stl = os.path.join({out!r}, "part.stl")
        mesh = MarchingCubes.export_sdf_to_stl(scene, stl, resolution=32)
        assert mesh is not None and os.path.getsize(stl) > 0
        save_scene(scene, os.path.join({out!r}, "part.json"))
        libs = {tuple(LIBS)!r}
        print("LOADED", sorted(m for m in sys.modules if m.split(".")[:2][-1] in libs and m.startswith("fluidform.")))
    """
    rc, so, se = _run(code)
    _assert(rc == 0, "the core workflow ran", se.strip().splitlines()[-1] if rc and se.strip() else "")
    line = next((x for x in so.splitlines() if x.startswith("LOADED")), "LOADED ?")
    _assert(line == "LOADED []", "no fluidform.medical / physics / flow module is in sys.modules", line)

    rc, so, se = _run("""
        import sys, fluidform
        print("MODS", sorted(m for m in sys.modules if m.startswith("fluidform")))
    """)
    line = next((x for x in so.splitlines() if x.startswith("MODS")), "MODS ?")
    _assert(rc == 0 and line == "MODS ['fluidform']", "`import fluidform` alone imports only the package", line)


# ---------------------------------------------------------------------------
# 2  Static check
# ---------------------------------------------------------------------------

def _core_files():
    """Every .py file of core: under fluidform/, minus the library packages
    and modules."""
    for dirpath, dirnames, filenames in os.walk(PKG):
        rel = os.path.relpath(dirpath, PKG)
        if rel == ".":
            dirnames[:] = [d for d in dirnames if d not in LIBS]
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for f in filenames:
            if not f.endswith(".py"):
                continue
            if rel == "." and f[:-3] in LIBS:
                continue
            yield os.path.join(dirpath, f)


def _package_of(path):
    """The dotted package a file's relative imports start from."""
    rel = os.path.relpath(path, ROOT)[:-3].split(os.sep)
    return rel[:-1]          # fluidform/controls/build_tab.py -> [fluidform, controls]


def _imported(node, path):
    """The modules an import statement names, absolute."""
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    if node.level:
        pkg = _package_of(path)
        base = pkg[:len(pkg) - (node.level - 1)] if node.level > 1 else pkg
        prefix = ".".join(base)
        mod = f"{prefix}.{node.module}" if node.module else prefix
    else:
        mod = node.module or ""
    # `from fluidform import physics` names the library as an attribute.
    return [mod] + [f"{mod}.{a.name}" for a in node.names]


def _walk(body, in_function=False):
    """(node, in_function) for every statement, recursing into blocks, classes
    and functions."""
    for node in body:
        yield node, in_function
        inner = in_function or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        for field in ("body", "orelse", "finalbody", "handlers"):
            sub = getattr(node, field, None)
            if isinstance(sub, list):
                yield from _walk(sub, inner)
        for case in getattr(node, "cases", []) or []:      # match statements
            yield from _walk(case.body, inner)


def _offences(path):
    with open(path, encoding="utf-8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    rel = os.path.relpath(path, ROOT)
    found = []
    for node, in_function in _walk(tree.body):
        libs = {lib for m in _imported(node, path) if (lib := _library_of(m))}
        if not libs:
            continue
        if in_function and rel == HOOK:
            continue
        where = "inside a function" if in_function else "at module level"
        found.append(f"{rel}:{node.lineno} imports fluidform.{'/'.join(sorted(libs))} {where}")
    return found


def test_static():
    print("\n2  No core module imports a library")
    files = list(_core_files())
    _assert(len(files) > 40 and any(f.endswith("scene_renderer.py") for f in files)
            and not any(os.sep + "physics" + os.sep in f or f.endswith("medical.py") for f in files),
            f"core is {len(files)} files, libraries left out")
    offences = [o for f in files for o in _offences(f)]
    _assert(not offences, "no core module imports fluidform." + "/".join(LIBS), "; ".join(offences))

    # The checker itself catches the forms an import can take (read as if
    # the source sat at fluidform/controls/_probe.py).
    probe = os.path.join(PKG, "controls", "_probe.py")
    samples = {
        "import fluidform.physics": True, "from fluidform.physics import fea": True,
        "from fluidform import medical": True, "from ..physics.view import x": True,
        "from .. import physics": True, "def f():\n    from ..medical import ScanObject": True,
        "from ..ir import nodes": False, "import fluidform.vec": False, "from . import widgets": False,
    }
    wrong = []
    for src, bad in samples.items():
        tree = ast.parse(src)
        hits = [m for node, _ in _walk(tree.body) for m in _imported(node, probe) if _library_of(m)]
        if bool(hits) != bad:
            wrong.append(src)
    _assert(not wrong, "the checker resolves absolute, relative and function-level imports", f"misread: {wrong}")


# ---------------------------------------------------------------------------
# 3  The 0.5.0 names still reach the libraries
# ---------------------------------------------------------------------------

def test_names():
    print("\n3  Lazy names and old imports still work")
    rc, so, se = _run("""
        import sys, warnings
        import fluidform
        from fluidform import ScanObject, ImageVolume, read_dicom, read_nifti, write_nifti
        print("NAMES", ScanObject.__name__, "fluidform.medical" in sys.modules,
              "fluidform.physics" in sys.modules)
        from fluidform.medical import ImageVolume as IV, ScanObject as SO, THRESHOLDS, volume_sdf
        import fluidform.medical as md
        print("SAME", SO is ScanObject and IV is ImageVolume and md.read_dicom is read_dicom)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            import fluidform.Physics
        import fluidform.physics
        print("ALIAS", fluidform.Physics is fluidform.physics,
              any(issubclass(x.category, DeprecationWarning) for x in w))
        from fluidform.physics import PLA, LoadCase, analyse
        print("PHYSICS", PLA.name if hasattr(PLA, "name") else "ok")
    """)
    lines = dict(x.split(" ", 1) for x in so.splitlines() if " " in x)
    _assert(rc == 0, "the imports ran", se.strip().splitlines()[-1] if rc and se.strip() else "")
    _assert(lines.get("NAMES") == "ScanObject True False",
            "from fluidform import ScanObject loads medical (and not physics)", lines.get("NAMES"))
    _assert(lines.get("SAME") == "True", "fluidform.medical re-exports the same objects", lines.get("SAME"))
    _assert(lines.get("ALIAS") == "True True", "import fluidform.Physics still works, with its warning",
            lines.get("ALIAS"))
    _assert("PHYSICS" in lines, "from fluidform.physics import ... works")

    import fluidform
    medical = sorted(n for n, m in fluidform._EXPORTS.items() if m.split(".")[0] in LIBS)
    _assert(set(medical) >= {"ScanObject", "ImageVolume", "read_dicom", "read_nifti", "write_nifti"},
            "the lazy map still lists the medical names", f"{medical}")


# ---------------------------------------------------------------------------
# 4  The extension hook
# ---------------------------------------------------------------------------

def test_hook():
    print("\n4  The extension hook")
    rc, so, se = _run("""
        import sys
        from fluidform import extensions
        print("BEFORE", "fluidform.physics" in sys.modules)
        extensions.object_type("Box")              # scene types: physics registers none
        print("SCENE", "fluidform.physics" in sys.modules)
        keys = [s.key for s in extensions.panel_sections("build")]
        print("PANEL", keys, "fluidform.physics" in sys.modules, "fluidform.medical" in sys.modules)
        from fluidform.physics.panel import draw_structure
        print("DRAW", extensions.panel_section("build", "structure").draw is draw_structure)
    """)
    lines = dict(x.split(" ", 1) for x in so.splitlines() if " " in x)
    _assert(rc == 0, "the hook ran", se.strip().splitlines()[-1] if rc and se.strip() else "")
    _assert(lines.get("BEFORE") == "False" and lines.get("SCENE") == "False",
            "physics stays unloaded until a panel section is asked for", f"{lines.get('BEFORE')}, {lines.get('SCENE')}")
    _assert(lines.get("PANEL") == "['structure'] True False",
            "the Build tab's sections: Structure, from physics (medical untouched)", lines.get("PANEL"))
    _assert(lines.get("DRAW") == "True", "drawn by fluidform.physics.panel.draw_structure", lines.get("DRAW"))

    # A scene-file object type registered by an extension saves and loads.
    from fluidform import extensions
    from fluidform.primitives import Box
    from fluidform.scene_io import can_save, scene_from_dict, scene_to_dict
    from fluidform.scene_renderer import Scene

    class Brick(Box):
        pass

    extensions.register_object_type(
        "Brick", ("center", "bounds"),
        lambda a: Brick(center=a["center"], bounds=a["bounds"]))
    try:
        b = Brick(center=(1, 2, 3), bounds=(4, 5, 6))
        scene = Scene(headless=True, res=(16, 16), objects=[b], build_volume=None)
        _assert(can_save(b), "a registered type can be saved")
        data = scene_to_dict(scene)
        back = scene_from_dict(data, headless=True)
        got = back.objects[0] if back.objects else None
        _assert(type(got).__name__ == "Brick" and tuple(float(v) for v in got.bounds) == (4.0, 5.0, 6.0),
                "and loads back as itself", f"{type(got).__name__}")
    finally:
        extensions._object_types.pop("Brick", None)

    # A broken extension warns; it never breaks core.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        extensions._run("broken", "fluidform.no_such_module:register")
    _assert(any("failed to load" in str(x.message) for x in w), "a broken extension warns instead of raising")


if __name__ == "__main__":
    for t in (test_core_loads_no_library, test_static, test_names, test_hook):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failed")
        sys.exit(1)
    print("all passed")
