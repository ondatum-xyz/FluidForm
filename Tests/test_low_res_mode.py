#!/usr/bin/env python3
"""The low-resolution render mode (``Scene.render_mode = "low"``).

A cheap preview look: every surface opaque, non-metallic and uncoated, and each
path stops at its first hit (direct light with shadows, plus ambient).

  L1  the API: "low" by default, Scene(render_mode=...), the setter checks its value
  L2  glass goes opaque: a red box seen through a glass slab in "full" is hidden in "low"
  L3  in "low" a glass, metal or coated object renders exactly as the same object made
      plain diffuse (same colour), so no transparency, reflection or clearcoat is left
  L4  "low" does not change the materials, and going back to "full" gives the
      same image as never leaving it
  L5  "low" settles quickly: two seeds at 4 samples agree far better than in "full"
  L6  the window path: render() follows render_mode into the path session
  L7  the Render tab's Look control switches the mode both ways; an idle frame
      changes nothing

Needs wgpu for L2-L6 (skipped without an adapter). Run with
``python Tests/run_tests.py low_res_mode``.
"""
import copy
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fluidform.geometry_object import Material
from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []

W, H = 120, 90
CAM = ((-1.5, 0.0, 22.0), (-1.5, 0.0, 0.0))


def _assert(cond, name, detail=""):
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _wgpu():
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


def _mat(color, **kw):
    """A Material (its constructor defaults alpha and ior to 0: glass, so set them)."""
    kw = {"alpha": 1.0, "ior": 1.45, "metallic": 0.0, **kw}
    return Material(color=list(color), **kw)


def _scene():
    """A red box behind a glass slab, beside a mirror sphere and a coated sphere."""
    red = Box(center=[-3.0, 0.0, -6.0], bounds=[2.0, 2.0, 2.0])
    red.material = _mat((0.9, 0.05, 0.05), roughness=0.5)
    slab = Box(center=[-1.5, 0.0, 0.0], bounds=[4.0, 3.0, 0.3])
    slab.material = _mat((0.95, 0.95, 0.95), alpha=0.2, roughness=0.0, ior=1.05)
    mirror = Sphere(center=[6.0, 0.0, 2.0], radius=2.0)
    mirror.material = _mat((0.9, 0.9, 0.9), metallic=1.0, roughness=0.05)
    coated = Sphere(center=[-9.0, 0.0, 2.0], radius=2.0)
    coated.material = _mat((0.2, 0.3, 0.8), roughness=0.6, coat=1.0, coat_roughness=0.05)
    # a steep light: the slab's shadow falls short of the box
    lights = [{"pos": (0.0, 1.0, 0.6), "color": (1.0, 1.0, 1.0), "intensity": 3.0, "type": "directional"}]
    sc = Scene(name="test_low_res_mode", res=(W, H), headless=True, objects=[red, slab, mirror, coated],
               lights=lights, background_color=[0.05, 0.08, 0.05], use_gradient=False)
    return sc


def _render(sc, samples=16, seed=0, **kw):
    return sc.render_image(samples=samples, seed=seed, bounces=6, camera=CAM, **kw)


def _box_pixels(sc, img):
    """Mean colour over the pixels where the red box sits behind the slab (box hit,
    slab disabled)."""
    slab = sc.objects[1]
    slab.enabled = False
    sc.sync_objects_to_gpu()
    mode = sc.render_mode
    sc.render_mode = "low"
    alone = _render(sc, samples=1)
    sc.render_mode = mode
    slab.enabled = True
    sc.sync_objects_to_gpu()
    mask = (alone[..., 0] > 0.3) & (alone[..., 1] < 0.2)
    return img[mask].mean(axis=0), int(mask.sum())


def test_api():
    print("\n[L1 the render_mode API]")
    sc = Scene(name="t", res=(32, 32), headless=True, objects=[Sphere(center=[0.0, 0.0, 0.0], radius=1.0)])
    _assert(sc.render_mode == "low", "low by default", sc.render_mode)
    sc.render_mode = "LOW"
    _assert(sc.render_mode == "low", "the setter takes any case")
    try:
        sc.render_mode = "cartoon"
        _assert(False, "an unknown mode raises ValueError")
    except ValueError:
        _assert(True, "an unknown mode raises ValueError")
    _assert(sc.render_mode == "low", "a rejected value leaves the mode alone")
    sc2 = Scene(name="t2", res=(32, 32), headless=True, objects=[Sphere(center=[0.0, 0.0, 0.0], radius=1.0)], render_mode="low")
    _assert(sc2.render_mode == "low", "Scene(render_mode='low')")
    try:
        Scene(name="t3", res=(32, 32), headless=True, objects=[Sphere(center=[0.0, 0.0, 0.0], radius=1.0)], render_mode="fast")
        _assert(False, "Scene(render_mode=<unknown>) raises ValueError")
    except ValueError:
        _assert(True, "Scene(render_mode=<unknown>) raises ValueError")


def test_glass_opaque(sc):
    print("\n[L2 glass goes opaque]")
    sc.render_mode = "full"
    full = _render(sc, samples=32)
    sc.render_mode = "low"
    low = _render(sc, samples=4)
    sc.render_mode = "full"
    f_mean, n = _box_pixels(sc, full)
    l_mean, _ = _box_pixels(sc, low)
    _assert(n > 50, "the box covers enough pixels to check", f"{n}")
    _assert(f_mean[0] > f_mean[1] + 0.15, "full: the red box shows through the glass", f"{f_mean}")
    _assert(abs(l_mean[0] - l_mean[1]) < 0.1, "low: the slab hides the box (no red cast)", f"{l_mean}")


def test_matches_diffuse(sc):
    print("\n[L3 low draws glass, metal and coat as plain diffuse]")
    sc.render_mode = "low"
    low = _render(sc, samples=4, seed=3)
    saved = [copy.copy(o.material) for o in sc.objects]
    for o in sc.objects:
        m = o.material
        o.material = _mat(tuple(m.color.to_numpy()) if hasattr(m.color, "to_numpy") else tuple(m.color),
                          roughness=float(m.roughness), ior=float(m.ior))
    sc.sync_objects_to_gpu()
    plain = _render(sc, samples=4, seed=3)
    for o, m in zip(sc.objects, saved):
        o.material = m
    sc.sync_objects_to_gpu()
    sc.render_mode = "full"
    diff = float(np.abs(low - plain).max())
    _assert(diff < 1e-5, "same image as the scene with every material plain diffuse", f"max diff {diff:.2e}")


def test_materials_kept(sc):
    print("\n[L4 materials untouched, full look restored]")
    sc.render_mode = "full"
    before = _render(sc, samples=8, seed=5)
    sc.render_mode = "low"
    _render(sc, samples=2)
    m = sc.objects[1].material
    _assert(abs(float(m.alpha) - 0.2) < 1e-6, "the glass keeps its alpha", f"{m.alpha}")
    _assert(abs(float(sc.objects[2].material.metallic) - 1.0) < 1e-6, "the mirror stays metallic")
    sc.render_mode = "full"
    after = _render(sc, samples=8, seed=5)
    diff = float(np.abs(before - after).max())
    _assert(diff < 1e-5, "full after low is the same image as full before it", f"max diff {diff:.2e}")


def _interior(ref):
    """Object pixels away from edges: not the background, and within 0.03 of all 8
    neighbours (anti-aliasing noise at edges is the same in both modes)."""
    from numpy.lib.stride_tricks import sliding_window_view
    lum = ref.mean(-1)
    win = sliding_window_view(np.pad(lum, 1, mode="edge"), (3, 3))
    smooth = (win.max(axis=(-1, -2)) - win.min(axis=(-1, -2))) < 0.03
    return smooth & (np.abs(ref - ref[0, 0]).max(-1) > 1e-3)


def test_settles_fast(sc):
    print("\n[L5 low settles in a few samples]")
    out = {}
    for mode in ("full", "low"):
        sc.render_mode = mode
        mask = _interior(_render(sc, samples=32, seed=9))
        a = _render(sc, samples=4, seed=1)
        b = _render(sc, samples=4, seed=2)
        d = np.abs(a - b).max(-1)[mask]
        out[mode] = (int(mask.sum()), float(d.max()), float((d > 0.01).mean()))
    sc.render_mode = "full"
    n, worst, _ = out["low"]
    _assert(n > 500, "enough interior pixels to compare", f"{n}")
    _assert(worst < 0.01, "low: two seeds at 4 samples agree within 0.01 inside every surface",
            f"worst {worst:.4f}")
    _assert(out["full"][2] > 0.02, "full is still noisy at 4 samples (so the check means something)",
            f"{out['full'][2]:.3f} of pixels off by > 0.01")


def test_window_path(sc):
    print("\n[L6 render() follows render_mode]")
    sc.render_mode = "full"
    sc.precompile()
    sc.render()
    sess = sc._viewer.session
    _assert(sess.low is False, "full: the session is not low")
    sc.render_mode = "low"
    sc.render()
    _assert(sc._viewer.session.low is True, "low: the next frame switches the session")
    for _ in range(4):
        sc.render()
    img = sc.frame_image()
    _assert(np.isfinite(img).all() and img.shape == (H, W, 3), "the frame is a finite image")
    sc.render_mode = "full"
    sc.render()
    _assert(sc._viewer.session.low is False, "back to full")


class FakeGui:
    def __init__(self, presses=()):
        self.presses = set(presses)

    def text(self, *a, **k):
        pass

    def button(self, label):
        return label in self.presses

    def checkbox(self, label, value):
        return value

    def slider_int(self, label, value, lo, hi):
        return value

    def slider_float(self, label, value, lo, hi):
        return value


def test_render_tab():
    print("\n[L7 the Render tab's Look control]")
    from fluidform.controls import render_tab
    sc = Scene(name="t", res=(32, 32), headless=True, objects=[Sphere(center=[0.0, 0.0, 0.0], radius=1.0)])
    render_tab.draw(FakeGui(), sc, {})
    _assert(sc.render_mode == "low", "an idle frame leaves it at low")
    render_tab.draw(FakeGui({"Look: Low"}), sc, {})
    _assert(sc.render_mode == "full", "clicking Look switches to full")
    render_tab.draw(FakeGui(), sc, {})
    _assert(sc.render_mode == "full", "an idle frame keeps full")
    render_tab.draw(FakeGui({"Look: Full"}), sc, {})
    _assert(sc.render_mode == "low", "clicking again switches back to low")


def main() -> int:
    test_api()
    test_render_tab()
    if _wgpu():
        sc = _scene()
        test_glass_opaque(sc)
        test_matches_diffuse(sc)
        test_materials_kept(sc)
        test_settles_fast(sc)
        test_window_path(sc)
    else:
        print("\n  [SKIP] no wgpu adapter: L2-L6 skipped")
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        return 1
    print("all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
