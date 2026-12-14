#!/usr/bin/env python3
"""Transparent backgrounds, the shadow catcher and the procedural studio.

  T1  studio_environment: shape, finite, row 0 straight up, a softbox lands where the
      renderer samples its direction, rotation turns it, bad arguments raise (no GPU)
  T2  render_image(alpha=True): (H, W, 4); alpha 1 on the part and 0 past it; the part's
      colour matches the opaque render's; the background adds no colour; the same with the
      SDF cache
  T3  the shadow catcher: alpha under the part on the floor, none far from it, none with
      the catcher off; the height defaults to the bottom of the scene's box
  T4  set_studio_environment installs an HDRI that lights the part and turns the skylight
      on with no light of its own
  T5  save_image keeps alpha in PNG and WebP and refuses JPEG

Run with pytest or ``python Tests/run_tests.py studio_render``. T2 to T5 need wgpu.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fluidform.geometry_object import Material
from fluidform.primitives import Sphere
from fluidform.scene_renderer import Camera, Scene
from fluidform.studio import Softbox, studio_environment

W, H = 96, 64


def _wgpu():
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


def _scene(**kw):
    ball = Sphere(center=(0.0, 5.0, 0.0), radius=5.0)
    ball.material = Material(color=(0.8, 0.3, 0.1), alpha=1.0, roughness=0.5, ior=1.5)
    scene = Scene(name="test_studio", res=(W, H), camera=Camera(pos=(0.0, 14.0, 30.0), target=(0.0, 3.0, 0.0)),
                  objects=[ball], headless=True, build_volume=None, background_color=(0.2, 0.6, 0.2),
                  use_gradient=False, render_mode="full")
    scene.show_bbox = False
    scene.show_floor = False
    scene.set_sun_lighting(direction=(0.3, 0.7, -0.6), intensity=3.0)   # behind: the shadow falls toward the camera
    for k, v in kw.items():
        setattr(scene, k, v)
    return scene


def _px(img, x, y):
    """The pixel at fractions (x, y) of the width and height, y down."""
    return img[int(y * (img.shape[0] - 1)), int(x * (img.shape[1] - 1))]


def test_studio_environment():
    img = studio_environment()
    assert img.shape == (512, 1024, 3) and img.dtype == np.float32
    assert np.isfinite(img).all() and img.min() >= 0.0
    top = studio_environment(softboxes=[Softbox(0.0, 90.0, 20.0, 20.0, 10.0)], ceiling=0.0, horizon=0.0, floor=0.0,
                             size=(64, 32))
    assert top[0].mean() > 5.0 and top[-1].max() == 0.0, "a softbox straight up lights row 0 only"
    # a box along +x: phi = atan2(z, x) = 0 is the middle column, on the horizon row
    side = studio_environment(softboxes=[Softbox(90.0, 0.0, 20.0, 20.0, 10.0)], ceiling=0.0, horizon=0.0,
                              floor=0.0, size=(65, 33))
    r, c = np.unravel_index(np.argmax(side[..., 0]), side.shape[:2])
    assert abs(r - 16) <= 1 and abs(c - 32) <= 1, (r, c)
    turned = studio_environment(softboxes=[Softbox(90.0, 0.0, 20.0, 20.0, 10.0)], ceiling=0.0, horizon=0.0,
                                floor=0.0, rotation=90.0, size=(65, 33))
    r2, c2 = np.unravel_index(np.argmax(turned[..., 0]), turned.shape[:2])
    assert abs(r2 - 16) <= 1 and abs(c2 - 32) > 8, "rotation moves the box"
    for bad in (dict(preset="nope"), dict(size=(4, 2))):
        try:
            studio_environment(**bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} should raise")


def test_alpha():
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return
    scene = _scene()
    rgb = scene.render_image(samples=16, seed=1)
    rgba = scene.render_image(samples=16, seed=1, alpha=True)
    assert rgba.shape == (H, W, 4) and rgba.dtype == np.float32
    assert np.isfinite(rgba).all() and rgba.min() >= 0.0 and rgba.max() <= 1.0
    centre, corner = _px(rgba, 0.5, 0.45), _px(rgba, 0.02, 0.02)
    assert centre[3] > 0.99, centre
    assert corner[3] < 1e-3, corner
    assert np.abs(centre[:3] - _px(rgb, 0.5, 0.45)).max() < 0.02, "the part's colour is unchanged"
    # the opaque render shows the green background where the alpha one is clear
    assert _px(rgb, 0.02, 0.02)[1] > 0.3
    # the same through the baked grid (sdf_cache), the largest path kernel, with and
    # without the shadow catcher (whose shadow rays march the grid again). Direct3D 12's
    # software adapter (WARP) mis-runs these kernels (as it has others with the baked
    # grid, see wgsl_run._use_dxc): there they are reported, not failed. Metal, Vulkan
    # (lavapipe included) and hardware D3D12 are checked
    cached = _scene(sdf_cache=True)
    for catcher, corner_max in ((False, 1e-3), (True, 0.15)):
        cached.shadow_catcher = catcher
        img = cached.render_image(samples=8, seed=1, alpha=True)
        centre, corner = _px(img, 0.5, 0.45), _px(img, 0.02, 0.02)
        ok = np.isfinite(img).all() and centre[3] > 0.99 and corner[3] < corner_max
        label = "sdf_cache" + (" + shadow catcher" if catcher else "")
        if not ok and _d3d12_software():
            print(f"KNOWN {label} on D3D12 WARP: centre {centre}, corner {corner}")
        else:
            assert ok, (label, centre, corner)

def _d3d12_software():
    """True on Direct3D 12's software adapter (WARP)."""
    from fluidform.ir import wgsl_run
    info = dict(wgsl_run._get_device().adapter.info)
    return info.get("adapter_type") == "CPU" and "d3d12" in str(info.get("backend_type", "")).lower()


def test_shadow_catcher():
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return
    scene = _scene(shadow_catcher=True)
    assert abs(scene._shadow_catcher_height()) < 1e-3, "the catcher sits at the bottom of the scene's box"
    img = scene.render_image(samples=32, seed=2, alpha=True)
    # the sun is behind and to the right: the shadow falls toward the camera, to the left
    under = _px(img, 0.42, 0.8)
    far = _px(img, 0.02, 0.98)
    assert under[3] > 0.3, under
    assert far[3] < 0.15, far
    assert under[:3].max() < 0.05, "the shadow is black, carried by alpha"
    scene.shadow_catcher = False
    off = scene.render_image(samples=8, seed=2, alpha=True)
    assert _px(off, 0.42, 0.8)[3] < 1e-3
    scene.shadow_catcher_height = -100.0
    assert scene._shadow_catcher_height() == -100.0


def test_studio_lights_the_part():
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return
    scene = _scene()
    scene.set_sun_lighting(intensity=0.0)
    scene.set_skylight(enabled=False)
    dark = _px(scene.render_image(samples=16, seed=3, alpha=True), 0.5, 0.45)
    scene.set_studio_environment("soft")
    assert scene.hdri_enabled == 1 and scene.hdri_image.shape == (512, 1024, 3)
    assert scene.skylight_enabled and scene.skylight_intensity == 0.0
    lit = _px(scene.render_image(samples=16, seed=3, alpha=True), 0.5, 0.45)
    assert lit[:3].mean() > dark[:3].mean() + 0.1, (dark, lit)


def test_save_image_alpha():
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        return
    from PIL import Image
    scene = _scene()
    with tempfile.TemporaryDirectory() as d:
        for ext in ("png", "webp"):
            path = os.path.join(d, f"a.{ext}")
            scene.save_image(path, samples=4, alpha=True, quality=90)
            im = Image.open(path)
            assert im.mode == "RGBA", (ext, im.mode)
            a = np.asarray(im)[..., 3]
            assert a.max() == 255 and a.min() == 0, ext
        try:
            scene.save_image(os.path.join(d, "a.jpg"), samples=4, alpha=True)
        except ValueError:
            pass
        else:
            raise AssertionError("JPEG with alpha should raise")
        scene.save_image(os.path.join(d, "b.jpg"), samples=4)
        assert Image.open(os.path.join(d, "b.jpg")).mode == "RGB"


if __name__ == "__main__":
    for check in (test_studio_environment, test_alpha, test_shadow_catcher, test_studio_lights_the_part,
                  test_save_image_alpha):
        check()
        print(f"PASS {check.__name__}")
    print("All passed")
