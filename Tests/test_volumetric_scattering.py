"""
Tests/test_volumetric_scattering.py
===================================
A glass object's medium (``GeometryObject.set_medium``: ``Material.attenuation_distance``,
``scatter``, ``anisotropy``) in the WGSL renderers.

  V1  the material: defaults, ``set_medium`` (makes the object glass, checks its
      arguments), a scene file round trip, ``from_scene.materials`` and the shader's
      fifth material row
  V2  legacy glass (no medium) is still tinted once: a slab of IOR 1 passes ``color``
      times the backdrop, in the preview and the path tracer
  V3  Beer-Lambert: through a slab 2 mm thick with an attenuation distance of 1 mm the
      backdrop is ``color ** 2``, in the preview and (converged) the path tracer
  V4  a white furnace: a scattering, non-absorbing sphere (IOR 1 and 1.5) in a uniform
      sky is exactly the sky (scattering moves light, it neither makes nor loses it)
  V5  single scattering: with two bounces, a thin scattering sphere lit from the side
      by a sun matches the NumPy integral of the light reaching each point along the
      camera ray (extinction both ways, Henyey-Greenstein phase)

Needs the optional `wgpu` package.

Run standalone:
    python Tests/test_volumetric_scattering.py
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _aces_gamma(c):
    x = np.asarray(c, np.float64)
    m = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    return m ** (1 / 2.2)


CAM, TGT = (0.0, 0.0, 10.0), (0.0, 0.0, 0.0)


def test_material():
    print("V1 material")
    from fluidform import Scene, scene_io
    from fluidform.geometry_object import Material
    from fluidform.ir import from_scene
    from fluidform.primitives import Sphere
    m = Material()
    check("defaults are no medium", (m.attenuation_distance, m.scatter, m.anisotropy) == (0.0, 0.0, 0.0))
    s = Sphere(center=(0, 0, 0), radius=1.0)
    out = s.set_medium(attenuation_distance=5.0, scatter=0.4, anisotropy=0.6, color=(0.9, 0.5, 0.2))
    mm = s.material
    check("set_medium returns the object and fills the material",
          out is s and (mm.attenuation_distance, mm.scatter, mm.anisotropy) == (5.0, 0.4, 0.6)
          and tuple(float(c) for c in mm.color) == (0.9, 0.5, 0.2))
    check("an opaque object becomes glass", float(mm.alpha) < 0.99, f"alpha {mm.alpha}")
    bad = 0
    for kw in ({"anisotropy": 1.0}, {"scatter": -1.0}, {"attenuation_distance": -2.0}):
        try:
            Sphere(center=(0, 0, 0), radius=1.0).set_medium(**kw)
        except ValueError:
            bad += 1
    check("bad arguments raise", bad == 3, f"{bad}/3")

    scene = Scene(headless=True, objects=[s], build_volume=None)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "medium.json"
        scene_io.save_scene(scene, str(path))
        rec = json.loads(path.read_text())
        back = scene_io.load_scene(str(path), headless=True)
    bm = back.objects[0].material
    check("a scene file keeps the medium",
          (bm.attenuation_distance, bm.scatter, bm.anisotropy) == (5.0, 0.4, 0.6))
    old = json.loads(json.dumps(rec))
    for o in old.get("objects", []):
        for k in ("attenuation_distance", "scatter", "anisotropy"):
            o.get("material", {}).pop(k, None)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "old.json"
        path.write_text(json.dumps(old))
        om = scene_io.load_scene(str(path), headless=True).objects[0].material
    check("an older file without them loads as no medium",
          (om.attenuation_distance, om.scatter, om.anisotropy) == (0.0, 0.0, 0.0))
    wm = from_scene.materials(scene)[0]
    check("from_scene passes them to the WGSL material",
          (wm.attenuation_distance, wm.scatter, wm.anisotropy) == (5.0, 0.4, 0.6))
    from fluidform.ir import wgsl_scene
    check("the shader has five material rows", wgsl_scene.MAT_ROWS == 5)


def test_legacy(wgsl_run):
    print("V2 legacy glass")
    from fluidform.ir.wgsl_scene import Environment, Material
    from fluidform.primitives import Box
    env = Environment(bg_color=(0.5, 0.5, 0.5), use_gradient=False, skylight_enabled=True, skylight_intensity=0.0)
    ws = wgsl_run.WgslScene([Box(center=[0, 0, 0], bounds=[3, 3, 1.0]).to_ir()])
    col = np.array([0.6, 0.3, 0.9])
    m = Material(tuple(col), alpha=0.1, ior=1.0)
    want = _aces_gamma(0.5 * col)
    a = ws.render(CAM, TGT, [m], [], env, res=(21, 21), glass=True)[10, 10]
    b = ws.path_trace(CAM, TGT, [m], [], env, res=(21, 21), samples=4, max_bounces=6)[10, 10]
    check("the preview tints once", float(np.abs(a - want).max()) < 2e-3, f"{a} vs {want}")
    check("the path tracer tints once", float(np.abs(b - want).max()) < 2e-3, f"{b} vs {want}")


def test_beer_lambert(wgsl_run):
    print("V3 Beer-Lambert")
    from fluidform.ir.wgsl_scene import Environment, Material
    from fluidform.primitives import Box
    env = Environment(bg_color=(0.5, 0.5, 0.5), use_gradient=False, skylight_enabled=True, skylight_intensity=0.0)
    ws = wgsl_run.WgslScene([Box(center=[0, 0, 0], bounds=[3, 3, 1.0]).to_ir()])
    col = np.array([0.6, 0.3, 0.9])
    m = Material(tuple(col), alpha=0.1, ior=1.0, attenuation_distance=1.0)
    want = _aces_gamma(0.5 * col ** 2)
    a = ws.render(CAM, TGT, [m], [], env, res=(21, 21), glass=True)[10, 10]
    b = ws.path_trace(CAM, TGT, [m], [], env, res=(21, 21), samples=256, max_bounces=6)[8:13, 8:13].mean(axis=(0, 1))
    check("the preview absorbs color ** (L / d)", float(np.abs(a - want).max()) < 5e-3, f"{a} vs {want}")
    check("the path tracer converges to it", float(np.abs(b - want).max()) < 1e-2, f"{b} vs {want}")
    thin = Material(tuple(col), alpha=0.1, ior=1.0, attenuation_distance=4.0)
    c = ws.render(CAM, TGT, [thin], [], env, res=(21, 21), glass=True)[10, 10]
    check("a longer attenuation distance absorbs less", bool(np.all(c > a)), f"{c} vs {a}")


def test_furnace(wgsl_run):
    print("V4 white furnace")
    from fluidform.ir.wgsl_scene import Environment, Material
    from fluidform.primitives import Sphere
    env = Environment(bg_color=(0.5, 0.5, 0.5), use_gradient=False, skylight_enabled=True, skylight_intensity=0.0)
    ws = wgsl_run.WgslScene([Sphere(radius=2.0, center=[0, 0, 0]).to_ir()])
    want = _aces_gamma(0.5)
    for ior in (1.0, 1.5):
        m = Material((1, 1, 1), alpha=0.1, ior=ior, scatter=1.5, anisotropy=0.3)
        img = ws.path_trace(CAM, TGT, [m], [], env, res=(31, 31), samples=32, max_bounces=16)
        err = float(np.abs(img - want).max())
        check(f"IOR {ior}: every pixel is the sky", err < 1e-4, f"{err:.1e}")


def _single_scatter(sig, g, intensity, radius=2.0, n=4000):
    """The light scattered toward the camera along the ray through a sphere's
    centre (along -z), the sun along +x: sum of sig e^{-sig s} e^{-sig t(s)} E p(90 deg)."""
    s = (np.arange(n) + 0.5) * (2 * radius / n)
    z = radius - s
    t = np.sqrt(np.maximum(radius ** 2 - z ** 2, 0.0))
    phase = (1 - g * g) / (4 * np.pi * (1 + g * g) ** 1.5)
    return float(np.sum(sig * np.exp(-sig * s) * np.exp(-sig * t) * intensity * phase) * (2 * radius / n))


def test_single_scatter(wgsl_run):
    print("V5 single scattering")
    from fluidform.ir.wgsl_scene import Environment, Light, Material
    from fluidform.primitives import Sphere
    env = Environment(bg_color=(0.0, 0.0, 0.0), use_gradient=False, skylight_enabled=False)
    ws = wgsl_run.WgslScene([Sphere(radius=2.0, center=[0, 0, 0]).to_ir()])
    sun = [Light(pos=(1.0, 0.0, 0.0), intensity=20.0, type=1)]
    for g in (0.0, 0.5):
        m = Material((1, 1, 1), alpha=0.1, ior=1.0, scatter=0.3, anisotropy=g)
        img = ws.path_trace(CAM, TGT, [m], sun, env, res=(41, 41), samples=512, max_bounces=2)
        got = img[19:22, 19:22].mean()
        want = float(_aces_gamma(_single_scatter(0.3, g, 20.0)))
        check(f"g {g}: the centre pixel matches the integral", abs(got - want) < 0.02 * want + 2e-3,
              f"{got:.4f} vs {want:.4f}")


if __name__ == "__main__":
    test_material()
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:
        print(f"  [SKIP] wgpu unavailable ({e})")
        wgsl_run = None
    if wgsl_run is not None:
        test_legacy(wgsl_run)
        test_beer_lambert(wgsl_run)
        test_furnace(wgsl_run)
        test_single_scatter(wgsl_run)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
