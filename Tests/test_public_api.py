"""Public API surface and release-prep library behaviour (roadmap Phases 1-2).

A1  `import fluidform` doesn't import Taichi (names resolve lazily)
A2  every name in fluidform.__all__ resolves
A3  the old CamelCase module names still import, with a DeprecationWarning,
    and give back the renamed module (with its own __spec__ intact)
A4  fluidform.api is an alias for the top-level names
A5  No Taichi: nothing imports it; fluidform.init(), Scene.set_render_tier()
    and Scene.sync_uniforms() are gone; Scene(rt_enabled=) and
    Scene(cell_lists=) warn that they do nothing; Vec / vec3 / vec4 are
    exported and fluidform.SpatialHash is gone
"""
import subprocess
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform.vec import as_vec

_failures = []


def _assert(cond, name, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if detail and not cond else ""))
    if not cond:
        _failures.append(name)


def test_a1_lazy_import():
    out = subprocess.run(
        [sys.executable, "-c", "import sys, fluidform; print(sys.modules.get('taichi') is not None)"],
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


def test_a5_no_taichi():
    import fluidform
    _assert(not hasattr(fluidform, "init") and "init" not in fluidform.__all__,
            "fluidform.init() is gone (it was a no-op that warned since 0.4.0)")
    sphere = fluidform.Sphere(center=as_vec([0, 0, 0]), radius=1.0)
    _assert(abs(float(sphere.evaluate([[2.0, 0.0, 0.0]])[0]) - 1.0) < 1e-9, "primitives construct and evaluate")
    _assert(sys.modules.get("taichi") is None, "nothing imported Taichi")

    v = fluidform.vec3(1, 2, 3)
    _assert(isinstance(v, fluidform.Vec) and (v.x, v.y, v.z) == (1.0, 2.0, 3.0)
            and len(fluidform.vec4(0, 0, 0, 1)) == 4, "Vec / vec3 / vec4 are exported")
    _assert({"Vec", "vec3", "vec4"} <= set(fluidform.__all__), "and listed in __all__")
    _assert(not hasattr(fluidform, "SpatialHash") and "SpatialHash" not in fluidform.__all__,
            "fluidform.SpatialHash is gone")

    scene = fluidform.Scene(name="public_api", headless=True, objects=[sphere])
    _assert(not hasattr(scene, "set_render_tier") and not hasattr(scene, "sync_uniforms"),
            "Scene.set_render_tier() and sync_uniforms() are gone")
    for name in ("rt_enabled", "cell_lists"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fluidform.Scene(name="public_api", headless=True, objects=[sphere], **{name: False})
        _assert(any(issubclass(x.category, DeprecationWarning) and name in str(x.message) for x in w),
                f"Scene({name}=...) warns it does nothing")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fluidform.Scene(name="public_api", headless=True, objects=[sphere])
    _assert(not any(issubclass(x.category, DeprecationWarning) for x in w), "a Scene without them does not warn")


if __name__ == "__main__":
    for t in (test_a1_lazy_import, test_a2_all_names, test_a3_legacy_modules,
              test_a4_api_alias, test_a5_no_taichi):
        t()
    if _failures:
        print(f"{len(_failures)} failed")
        sys.exit(1)
    print("all passed")
