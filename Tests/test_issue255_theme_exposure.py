"""
Tests/test_issue255_theme_exposure.py
=====================================
Issue #255: under the default Classic theme path-traced scenes were washed out (76-81 % of
pixels past 0.9 luminance), because the camera-visible backdrop doubled as the light dome
round the scene (and had the skylight added on top).

  E1  every built-in theme: test spheres (copper, steel, a white dielectric, a blue plastic)
      through Scene.render_image keep the share of pixels past 0.9 luminance under 5 %; under
      Classic the white sphere's shadow side stands apart from the pale backdrop
  E2  the backdrop and the light environment are apart: a ray that misses shows the
      backdrop alone (no skylight on it); changing the backdrop leaves a lit sphere as it
      was, changing the light environment does not
  E3  exposure: Environment.exposure scales the radiance before ACES (a miss pixel is
      aces(bg * exposure)); Scene.exposure reaches render_image; PathSession.set_exposure
      re-tone-maps without dropping the accumulated samples

Needs wgpu (skips without an adapter) and Taichi for the Scene checks.

Run standalone:
    python Tests/test_issue255_theme_exposure.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform.ir.wgsl_scene import Environment, Light, Material

_results = []
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _aces_gamma(c):
    x = np.asarray(c, np.float64)
    m = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    return m ** (1 / 2.2)


def _spheres():
    import taichi as ti
    from fluidform.primitives import Sphere

    def mk(x, color, metallic, roughness):
        s = Sphere(radius=2.0, center=ti.Vector([x, 0.0, 0.0]))
        s.material.color = ti.Vector(list(color))
        s.material.metallic, s.material.roughness = metallic, roughness
        return s
    return [mk(-6.6, (0.95, 0.64, 0.54), 1.0, 0.3),    # copper
            mk(-2.2, (0.56, 0.57, 0.58), 1.0, 0.35),   # steel
            mk(2.2, (0.92, 0.92, 0.90), 0.0, 0.5),     # white dielectric
            mk(6.6, (0.15, 0.3, 0.8), 0.0, 0.4)]       # blue plastic


CAM = ((0.0, 3.0, 14.0), (0.0, 0.0, 0.0))
RES = (192, 80)


def test_themes():
    print("E1 every built-in theme: not washed out")
    from fluidform.assets.themes import themes
    from fluidform.scene_renderer import Scene
    for name in sorted(themes):
        sc = Scene(name="t255", res=RES, objects=_spheres(), theme=name, headless=True, sdf_cache=False)
        img = sc.render_image(samples=16, camera=CAM, seed=0)
        lum = img @ LUMA
        over = float((lum > 0.9).mean())
        check(f"{name}: under 5 % of pixels past 0.9 luminance", over < 0.05, f"{100 * over:.1f} %")
        if name != "Classic":
            continue
        # the white sphere (centre about (0.6 w, h / 2), radius about h / 5): the lower-left
        # quarter faces away from the key; its median colour against the backdrop's above the
        # sphere. Classic only: the pale backdrop the issue's white parts vanished into (Golden
        # Hour's warm fill puts its shadow side in its sky's tan by design)
        h, w = lum.shape
        shadow = np.median(img[h // 2 + 2: h // 2 + h // 6, int(0.6 * w) - h // 8: int(0.6 * w)].reshape(-1, 3), 0)
        backdrop = np.median(img[2: h // 8, int(0.55 * w): int(0.65 * w)].reshape(-1, 3), 0)
        gap = float(np.abs(shadow - backdrop).max())
        check(f"{name}: the white sphere's shadow side stands off the backdrop", gap > 0.15,
              f"shadow {np.round(shadow, 3)} vs backdrop {np.round(backdrop, 3)}")


def _one_sphere(wgsl_run):
    from fluidform import ir
    return wgsl_run.WgslScene([ir.Sphere(1.0)])


def test_split(wgsl_run):
    print("E2 the backdrop and the light environment are apart")
    ws = _one_sphere(wgsl_run)
    mats = [Material((0.8, 0.8, 0.8))]
    sun = [Light(pos=(0.5, 0.8, 0.5), intensity=2.0, type=1)]
    cam, tgt, res = np.array([0.0, 0.0, 4.0]), np.zeros(3), (48, 32)
    base = dict(use_gradient=False, skylight_enabled=True, skylight_color=(1.0, 1.0, 1.0), skylight_intensity=0.3,
                light_color=(0.1, 0.1, 0.1))
    a = ws.path_trace(cam, tgt, mats, sun, Environment(bg_color=(0.9, 0.85, 0.8), **base), res, samples=32, seed=1)
    want = _aces_gamma((0.9, 0.85, 0.8))
    check("a miss shows the backdrop alone, without the skylight", np.abs(a[0, 0] - want).max() < 2e-3,
          f"{a[0, 0]} vs {want}")
    b = ws.path_trace(cam, tgt, mats, sun, Environment(bg_color=(0.1, 0.2, 0.3), **base), res, samples=32, seed=1)
    c = (res[0] // 2, res[1] // 2)
    check("another backdrop leaves the lit sphere as it was", np.abs(a[c] - b[c]).max() < 1e-5,
          f"{a[c]} vs {b[c]}")
    base2 = dict(base, light_color=(0.6, 0.6, 0.6))
    d = ws.path_trace(cam, tgt, mats, sun, Environment(bg_color=(0.9, 0.85, 0.8), **base2), res, samples=32, seed=1)
    check("a brighter light environment brightens it", float((d[c] - a[c]).min()) > 0.02, f"{a[c]} -> {d[c]}")
    check("the backdrop stays the same", np.abs(d[0, 0] - a[0, 0]).max() < 1e-6)
    legacy = Environment(bg_color=(0.3, 0.3, 0.3))
    check("no light_color: lit by the backdrop's colours, as before",
          legacy.light_rows() == ((0.3, 0.3, 0.3), (0.0, 0.0, 0.0)))


def test_exposure(wgsl_run):
    print("E3 exposure")
    ws = _one_sphere(wgsl_run)
    mats = [Material((0.8, 0.8, 0.8))]
    sun = [Light(pos=(0.5, 0.8, 0.5), intensity=2.0, type=1)]
    cam, tgt, res = np.array([0.0, 0.0, 4.0]), np.zeros(3), (48, 32)
    env = Environment(bg_color=(0.4, 0.35, 0.3), use_gradient=False, light_color=(0.1, 0.1, 0.1))
    one = ws.path_trace(cam, tgt, mats, sun, env, res, samples=8, seed=2)
    import dataclasses
    two = ws.path_trace(cam, tgt, mats, sun, dataclasses.replace(env, exposure=2.0), res, samples=8, seed=2)
    want = _aces_gamma(np.array([0.4, 0.35, 0.3]) * 2.0)
    check("a miss pixel is aces(bg * exposure)", np.abs(two[0, 0] - want).max() < 2e-3, f"{two[0, 0]} vs {want}")
    c = (res[0] // 2, res[1] // 2)
    check("and the sphere brightens too", float((two[c] - one[c]).min()) > 0.02)
    shade = ws.render(cam, tgt, mats, sun, dataclasses.replace(env, exposure=2.0), res)
    check("the shade kernel applies it as well", np.abs(shade[0, 0] - want).max() < 2e-3, f"{shade[0, 0]}")
    # a session: the exposure re-tone-maps the accumulation, no restart
    sess = ws.session(res, mats, sun, env, seed=2)
    sess.set_camera(cam, tgt)
    for k in range(8):
        sess.frame(cam, tgt)
    counts = sess.sample_counts.copy()
    sess.set_exposure(2.0)
    check("set_exposure keeps the samples", np.array_equal(sess.sample_counts, counts))
    check("... and re-tone-maps the display", np.abs(sess.image()[0, 0] - want).max() < 2e-3,
          f"{sess.image()[0, 0]}")
    try:
        from fluidform.scene_renderer import Scene
    except Exception as e:
        print(f"  [SKIP] Taichi not importable ({e})")
        return
    sc = Scene(name="t255e", res=(48, 32), objects=_spheres()[2:3], headless=True, sdf_cache=False)
    cam2 = ((2.2, 0.0, 9.0), (2.2, 0.0, 0.0))
    a = sc.render_image(samples=4, camera=cam2, seed=0)
    sc.exposure = 0.5
    b = sc.render_image(samples=4, camera=cam2, seed=0)
    check("Scene.exposure reaches render_image", float(a.mean() - b.mean()) > 0.05,
          f"mean {a.mean():.3f} -> {b.mean():.3f}")


if __name__ == "__main__":
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:
        print(f"  [SKIP] wgpu unavailable ({e})")
        sys.exit(0)
    test_split(wgsl_run)
    test_exposure(wgsl_run)
    try:
        import taichi  # noqa: F401
        test_themes()
    except ImportError as e:
        print(f"  [SKIP] Taichi not importable ({e})")
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
