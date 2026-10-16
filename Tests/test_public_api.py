"""Public API surface and release-prep library behaviour (roadmap Phases 1-2).

A1  `import fluidform` doesn't import Taichi (names resolve lazily)
A2  every name in fluidform.__all__ resolves
A3  the old CamelCase module names still import, with a DeprecationWarning,
    and give back the renamed module (with its own __spec__ intact)
A4  fluidform.api is an alias for the top-level names
A5  Taichi isn't initialised until something allocates fields, and
    fluidform.init() refuses to re-initialise
"""
import subprocess
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_failures = []


def _assert(cond, name, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if detail and not cond else ""))
    if not cond:
        _failures.append(name)


def test_a1_lazy_import():
    out = subprocess.run(
        [sys.executable, "-c", "import sys, fluidform; print('taichi' in sys.modules)"],
        capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    _assert(out.stdout.strip() == "False", "import fluidform doesn't import taichi", out.stderr[-300:])


def test_a2_all_names():
    import fluidform
    missing = [n for n in fluidform.__all__ if not hasattr(fluidform, n)]
    _assert(not missing, "every __all__ name resolves", str(missing))


def test_a3_legacy_modules():
    import fluidform.scene_renderer as new
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        import fluidform.SceneRenderer as old
        from fluidform.Assets.Library import MaterialsLibrary
    _assert(old is new, "fluidform.SceneRenderer is fluidform.scene_renderer")
    _assert(any(issubclass(x.category, DeprecationWarning) for x in w), "and warns it's deprecated")
    _assert(new.__spec__.name == "fluidform.scene_renderer", "real module keeps its __spec__",
            new.__spec__.name)
    import fluidform
    _assert(MaterialsLibrary is fluidform.MaterialsLibrary, "fluidform.Assets.Library aliases too")


def test_a4_api_alias():
    import fluidform
    from fluidform.api import Scene, Gyroid
    _assert(Scene is fluidform.Scene and Gyroid is fluidform.Gyroid, "fluidform.api re-exports")


def test_a5_lazy_init():
    import taichi as ti
    import fluidform
    from fluidform._runtime import is_initialised
    _assert(not is_initialised(), "Taichi not initialised by importing classes")
    fluidform.init(arch=ti.cpu)
    _assert(is_initialised(), "fluidform.init() initialises it")
    try:
        fluidform.init(arch=ti.cpu)
        _assert(False, "second fluidform.init() raises")
    except RuntimeError:
        _assert(True, "second fluidform.init() raises")
    fluidform.Sphere(center=ti.Vector([0, 0, 0]), radius=1.0)
    _assert(True, "primitives construct after init")


if __name__ == "__main__":
    for t in (test_a1_lazy_import, test_a2_all_names, test_a3_legacy_modules,
              test_a4_api_alias, test_a5_lazy_init):
        t()
    if _failures:
        print(f"{len(_failures)} failed")
        sys.exit(1)
    print("all passed")
