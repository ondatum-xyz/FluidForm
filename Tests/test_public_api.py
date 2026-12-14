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
A6  Names settled for 1.0 (British spelling, ``path`` for a file): each old
    name still works, gives the same result and warns naming its replacement;
    the new names don't warn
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
    import sys
    sys.modules.pop("fluidform.api", None)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        from fluidform.api import Scene, Gyroid
    _assert(Scene is fluidform.Scene and Gyroid is fluidform.Gyroid, "fluidform.api re-exports")
    _assert(any(issubclass(x.category, DeprecationWarning) and "1.0" in str(x.message) for x in w),
            "and warns that it goes in 1.0")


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


def _warned(fn, *needles):
    """(result, whether fn() raised a DeprecationWarning mentioning 1.0 and every needle)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn()
    msgs = [str(x.message) for x in w if issubclass(x.category, DeprecationWarning)]
    return out, any("1.0" in m and all(n in m for n in needles) for m in msgs)


def test_a6_renamed():
    import os
    import tempfile
    import numpy as np
    import fluidform
    from fluidform import MarchingCubes, PrintabilityAnalyser, SceneVoxeliser, Sphere

    def scene():
        return fluidform.Scene(name="renamed", headless=True, objects=[Sphere((0, 0, 0), 4.0)])

    cls, warned = _warned(lambda: fluidform.SceneVoxelizer, "SceneVoxeliser")
    _assert(cls is SceneVoxeliser and warned, "fluidform.SceneVoxelizer is SceneVoxeliser, with a warning")
    from fluidform import voxelizer
    cls, warned = _warned(lambda: voxelizer.SceneVoxelizer, "SceneVoxeliser")
    _assert(cls is SceneVoxeliser and warned, "and so is fluidform.voxelizer.SceneVoxelizer")
    _assert("SceneVoxelizer" not in fluidform.__all__ and "SceneVoxeliser" in fluidform.__all__,
            "only the new name is in __all__")

    new, quiet = _warned(lambda: SceneVoxeliser(scene(), resolution=16).voxelise())
    old, warned = _warned(lambda: SceneVoxeliser(scene(), resolution=16).voxelize(), "voxelise()")
    _assert(not quiet and warned and np.array_equal(new["solid"], old["solid"]) and new["solid"].any(),
            "voxelize() warns and gives voxelise()'s result; voxelise() doesn't warn")

    an = PrintabilityAnalyser(scene(), resolution=16,
                              build_volume=fluidform.BuildVolume(center=(0, 0, 0), size=(12, 12, 12)))
    (d_new, _), quiet = _warned(lambda: an.optimise_orientation(n_candidates=6))
    (d_old, _), warned = _warned(lambda: an.optimize_orientation(n_candidates=6), "optimise_orientation()")
    _assert(not quiet and warned and np.allclose(d_new, d_old), "optimize_orientation() likewise")

    with tempfile.TemporaryDirectory() as d:
        sc = scene()
        _, quiet = _warned(lambda: MarchingCubes.export_sdf_to_stl(sc, path=f"{d}/a.stl", resolution=24))
        _, warned = _warned(lambda: MarchingCubes.export_sdf_to_stl(sc, filename=f"{d}/b.stl", resolution=24), "path=")
        same = open(f"{d}/a.stl", "rb").read() == open(f"{d}/b.stl", "rb").read()
        _assert(not quiet and warned and same, "export_sdf_to_stl(filename=) warns and writes the same file as path=")
        _, warned = _warned(lambda: MarchingCubes.export_3mf(sc, filename=f"{d}/c.3mf", resolution=24), "path=")
        _assert(warned and os.path.exists(f"{d}/c.3mf"), "export_3mf(filename=) likewise")
        out, warned = _warned(lambda: MarchingCubes.export_multi_material_stl(sc, base_filename=f"{d}/m", resolution=24),
                              "path=")
        _assert(warned and out == [f"{d}/m_mat0.stl"] and os.path.exists(out[0]),
                "export_multi_material_stl(base_filename=) likewise")
        _, quiet = _warned(lambda: MarchingCubes.export_sdf_to_stl(sc, f"{d}/p.stl", resolution=24))
        _assert(not quiet, "a positional file argument doesn't warn")
        try:
            MarchingCubes.export_sdf_to_stl(sc, path=f"{d}/x.stl", filename=f"{d}/y.stl")
            both = False
        except TypeError as e:
            both = "path=" in str(e) and "filename=" in str(e)
        _assert(both, "passing both the new and the old name is a TypeError")


if __name__ == "__main__":
    for t in (test_a1_lazy_import, test_a2_all_names, test_a3_legacy_modules,
              test_a4_api_alias, test_a5_no_taichi, test_a6_renamed):
        t()
    if _failures:
        print(f"{len(_failures)} failed")
        sys.exit(1)
    print("all passed")
