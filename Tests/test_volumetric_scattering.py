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
      sky is the sky (scattering moves light, it neither makes nor loses it)
  V4b the bounce budget: scattering has its own (``volume_bounces``), and a path that runs
      out of bounces inside the medium adds nothing (it used to add the backdrop, about
      90% too bright at 3 bounces). A cloudy, absorbing sphere at 3 surface bounces is
      within 10% of 64 and at 6 within 2%, in linear radiance, and never brighter
  V5  single scattering: with ``volume_bounces=1``, a thin scattering sphere lit by a sun
      at 45 degrees matches the NumPy integral of the light reaching each point along the
      camera ray (extinction both ways, Henyey-Greenstein phase), in linear radiance, for
      g = 0, +0.5 and -0.5 (forward and back scattering give clearly different answers)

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
    # IOR 1.5 traps light inside (total internal reflection), so a path can bounce and
    # scatter many times: with budgets this large the share cut off is negligible
    for ior, tol in ((1.0, 1e-4), (1.5, 1e-3)):
        m = Material((1, 1, 1), alpha=0.1, ior=ior, scatter=1.5, anisotropy=0.3)
        img = ws.path_trace(CAM, TGT, [m], [], env, res=(31, 31), samples=32, max_bounces=64,
                            volume_bounces=1024)
        err = float(np.abs(img - want).max())
        check(f"IOR {ior}: every pixel is the sky", err < tol, f"{err:.1e}")


def _linear(ws, mats, lights, env, res, samples, **kw):
    """The path tracer's accumulated mean radiance, linear and before tone mapping, (w, h, 3)."""
    sess = ws.session(res, mats, lights, env, **kw)
    sess.set_camera(CAM, TGT)
    sess._build_tiles()
    for k in range(samples):
        sess.sample(k)
    acc = np.frombuffer(sess.device.queue.read_buffer(sess.b_acc), np.float32).reshape(res[0], res[1], 4)
    return acc[..., :3] / np.maximum(acc[..., 3:], 1.0)


def test_budget(wgsl_run):
    print("V4b bounce budget")
    from fluidform.ir.wgsl_scene import Environment, Material
    from fluidform.primitives import Sphere
    env = Environment(bg_color=(0.5, 0.5, 0.5), use_gradient=False, skylight_enabled=True, skylight_intensity=0.0)
    ws = wgsl_run.WgslScene([Sphere(radius=2.0, center=[0, 0, 0]).to_ir()])
    m = Material((0.3, 0.3, 0.3), alpha=0.1, ior=1.5, scatter=3.0, anisotropy=0.0, attenuation_distance=2.0)
    res = (31, 31)
    ref = _linear(ws, [m], [], env, res, 256, max_bounces=64, volume_bounces=256)[10:21, 10:21].mean()
    # cut-off paths are dropped, so fewer bounces read a little dark (light trapped by
    # internal reflection), never bright
    for b, lo in ((3, 0.90), (6, 0.98)):
        got = _linear(ws, [m], [], env, res, 256, max_bounces=b)[10:21, 10:21].mean()
        r = got / ref
        check(f"{b} surface bounces: within {100 * (1 - lo):.0f}% of 64, not brighter", lo < r < 1.01,
              f"ratio {r:.3f}")
    few = _linear(ws, [m], [], env, res, 64, max_bounces=64, volume_bounces=1)[10:21, 10:21].mean()
    check("a scattering budget of 1 is darker than 256 (multiple scattering dropped)", few < ref,
          f"{few:.4f} vs {ref:.4f}")


def _single_scatter(sig, g, intensity, l_dir, radius=2.0, n=4000):
    """The light scattered toward the camera along the ray through a sphere's centre
    (travelling along -z), the sun toward ``l_dir``: the integral of
    sig e^{-sig s} e^{-sig t(s)} E p(d . l) ds, with t(s) the way out toward the sun
    (the shader's medium_direct: Fresnel 1 at IOR 1)."""
    l_dir = np.asarray(l_dir, np.float64) / np.linalg.norm(l_dir)
    s = (np.arange(n) + 0.5) * (2 * radius / n)
    q = np.stack([np.zeros(n), np.zeros(n), radius - s], axis=1)
    b = q @ l_dir
    t = -b + np.sqrt(np.maximum(b * b - ((q * q).sum(axis=1) - radius ** 2), 0.0))
    cos_t = float(np.dot([0.0, 0.0, -1.0], l_dir))
    d = 1 + g * g - 2 * g * cos_t
    phase = (1 - g * g) / (4 * np.pi * d ** 1.5)
    return float(np.sum(sig * np.exp(-sig * s) * np.exp(-sig * t) * intensity * phase) * (2 * radius / n))


def test_single_scatter(wgsl_run):
    print("V5 single scattering")
    from fluidform.ir.wgsl_scene import Environment, Light, Material
    from fluidform.primitives import Sphere
    env = Environment(bg_color=(0.0, 0.0, 0.0), use_gradient=False, skylight_enabled=False)
    ws = wgsl_run.WgslScene([Sphere(radius=2.0, center=[0, 0, 0]).to_ir()])
    l_dir = (1.0, 0.0, -1.0)            # 45 degrees ahead of the camera ray: forward scattering
    sun = [Light(pos=l_dir, intensity=20.0, type=1)]
    wants = {}
    for g in (0.0, 0.5, -0.5):
        m = Material((1, 1, 1), alpha=0.1, ior=1.0, scatter=0.3, anisotropy=g)
        img = _linear(ws, [m], sun, env, (41, 41), 1024, max_bounces=2, volume_bounces=1)
        got = float(img[20, 20].mean())
        want = wants[g] = _single_scatter(0.3, g, 20.0, l_dir)
        check(f"g {g:+.1f}: the centre pixel matches the integral (linear, 3%)", abs(got - want) < 0.03 * want,
              f"{got:.4f} vs {want:.4f}")
    check("forward and back scattering differ by more than 2x here", wants[0.5] > 2 * wants[-0.5],
          f"{wants[0.5]:.3f} vs {wants[-0.5]:.3f}")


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
        test_budget(wgsl_run)
        test_single_scatter(wgsl_run)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
