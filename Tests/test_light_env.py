"""The backdrop and the light it casts are separate (issue #255), and exposure.

  L1  Classic's path-traced test spheres don't wash out: few pixels above 0.9
      luminance, and the copper sphere is not near-white
  L2  light_env_scale only changes the lighting, not the backdrop the camera sees
  L3  exposure scales the radiance before the tonemap: higher is brighter, 1.0
      matches the default, and a theme without 'light_env' is unscaled
  L4  the ENV rows: light_env_scale/exposure at row 4, the lights after them
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.geometry_object import Material
from fluidform.primitives import Sphere
from fluidform.scene_renderer import Camera, Scene

_results = []
V = lambda *a: ti.Vector([float(x) for x in a])
RES = (160, 90)
COPPER = (0.95, 0.64, 0.54)


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _wgpu():
    try:
        from fluidform.ir import wgsl_run  # noqa: F401
        import wgpu  # noqa: F401
        return True
    except Exception:
        return False


def _scene(theme="Classic"):
    objs = []
    for k, (c, m, r) in enumerate([(COPPER, 1.0, 0.25), ((0.8, 0.8, 0.82), 1.0, 0.3), ((0.9, 0.9, 0.9), 0.0, 0.5)]):
        s = Sphere(center=V(-26 + 26 * k, 0, 0), radius=11.0)
        s.material = Material(color=V(*c), metallic=m, roughness=r, alpha=1.0)
        objs.append(s)
    sc = Scene(name="le", res=RES, objects=objs, headless=True, theme=theme, camera=Camera((0, 14, 80), (0, 0, 0)))
    sc.show_bbox = sc.show_floor = False
    return sc


def _render(sc, samples=24):
    img = np.asarray(sc.render_image(samples=samples))[..., :3].astype(np.float32)
    return img / 255.0 if img.max() > 1.5 else img


def _lum(img):
    return img @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def test_classic():
    sc = _scene()
    img = _render(sc)
    lum = _lum(img)
    over = float((lum > 0.9).mean())
    check("Classic's spheres are not washed out", over < 0.08, f"{100 * over:.1f}% above 0.9")
    # the copper sphere's middle, away from the highlights: still orange, not near-white
    h, w = lum.shape
    px = img[int(h * 0.55), int(w * 0.25)]
    check("copper stays copper", px[0] > px[2] * 1.15 and px.max() < 0.9, f"rgb {np.round(px, 2)}")


def test_light_env():
    sc = _scene()
    sc.set_light_env(0.0)
    dark = _render(sc)
    sc.set_light_env(1.0)
    lit = _render(sc)
    corner = (slice(0, 8), slice(0, 8))   # the backdrop alone
    check("the backdrop doesn't move with light_env_scale", np.abs(dark[corner] - lit[corner]).max() < 0.02,
          f"{float(np.abs(dark[corner] - lit[corner]).max()):.3f}")
    check("the scene's lighting does", _lum(lit).mean() > _lum(dark).mean() and
          np.abs(dark - lit)[40:60, 20:140].mean() > 0.01,
          f"{float(_lum(dark).mean()):.3f} -> {float(_lum(lit).mean()):.3f}")


def test_exposure():
    sc = _scene()
    base = float(_lum(_render(sc)).mean())
    sc.set_exposure(1.0)
    same = float(_lum(_render(sc)).mean())
    sc.set_exposure(0.5)
    dim = float(_lum(_render(sc)).mean())
    sc.set_exposure(2.0)
    bright = float(_lum(_render(sc)).mean())
    check("exposure 1.0 is the default", abs(same - base) < 0.01, f"{base:.3f} vs {same:.3f}")
    check("less exposure is darker, more is brighter", dim < base < bright, f"{dim:.3f} < {base:.3f} < {bright:.3f}")
    check("a theme without 'light_env' is unscaled", _scene("Dark").light_env_scale == 1.0 and _scene().light_env_scale < 1.0)


def test_rows():
    from fluidform.ir import wgsl_scene as ws, wgsl_run
    src = Path(wgsl_run.__file__).read_text()
    env = ws.Environment(light_env_scale=0.3, exposure=1.7)
    check("Environment carries the new fields", env.light_env_scale == 0.3 and env.exposure == 1.7)
    check("the rows are packed after the fixed four", "e[4, 0], e[4, 1] = env.light_env_scale, env.exposure" in src
          and "e[5 + 3 * k, :3]" in src)


if __name__ == "__main__":
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        sys.exit(0)
    test_classic()
    test_light_env()
    test_exposure()
    test_rows()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
