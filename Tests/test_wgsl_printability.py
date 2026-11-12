"""
Tests/test_wgsl_printability.py
===============================
The Build tab's printability tints in the WGSL renderer (``wgsl_scene.Printability``,
``from_scene.printability``), as ``Scene.apply_overhang_overlay`` and
``apply_feature_overlay`` draw them in Taichi's window: blended over the displayed
colour on the camera ray's hit.

  R1  overhangs: a box resting on the plate, seen from below, has no red bottom;
      raised off it, it has (issue #130's check, through the WGSL path tracer)
  R2  the tint per pixel agrees with Taichi's overlay (red / yellow / green classes)
      on a sphere above the plate
  R3  minimum features: a thin wall is magenta, a narrow gap cyan, a thick block and
      an unprinted object are left alone (issue #208's checks)
  R4  the state: no printability when both are off (no PRINT kernels); the window
      follows the Build tab's toggle

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_printability.py
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR)

from fluidform.geometry_object import Material
from fluidform.ir import from_scene
from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import BuildVolume, Scene

_results = []
V = lambda *a: ti.Vector([float(x) for x in a])


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _wgpu():
    try:
        from fluidform.ir import wgsl_run
        return wgsl_run.available()
    except Exception:
        return False


def _grey(o):
    o.material = Material(color=V(0.5, 0.5, 0.5), metallic=0.0, roughness=0.6, alpha=1.0)
    return o


def _red(img):
    return (img[..., 0] >= 0.85) & (img[..., 1] <= 0.3) & (img[..., 2] <= 0.3)


def test_plate():
    print("R1 overhangs: the plate is not one")
    box = _grey(Box(center=V(0, -40, 0), bounds=V(10, 10, 10)))
    bv = BuildVolume(center=[0.0, 0.0, 0.0], size=[100.0, 100.0, 100.0])
    sc = Scene(name="p", res=(96, 64), objects=[box], build_volume=bv, headless=True)
    sc.show_bbox = sc.show_floor = False
    sc.show_overhang, sc.overhang_overlay_alpha = True, 1.0
    for y, want in ((-40.0, False), (-30.0, True)):
        box.center = V(0, y, 0)
        sc.sync_objects_to_gpu()
        img = sc.render_image(samples=4, camera=((0.0, y - 50.0, 70.0), (0.0, y - 10.0, 0.0)), backend="wgsl")
        part = np.abs(img - img[0, 0]).max(axis=2) > 0.05          # the box's pixels
        frac = float(_red(img)[part].mean()) if part.any() else 0.0
        if want:
            check("raised 10 off the plate, the bottom is red", frac > 0.2, f"{100 * frac:.1f}% of the box")
        else:
            check("on the plate, nothing is red", part.sum() > 200 and frac == 0.0,
                  f"{100 * frac:.2f}% of {part.sum()} px")


def _classes(img):
    """0 none, 1 green (self-supporting), 2 yellow (near), 3 red (needs support)."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    c = np.zeros(img.shape[:2], np.int8)
    c[(g > r + 0.15) & (g > b + 0.15)] = 1
    c[(r > 0.7) & (g > 0.55) & (b < 0.35)] = 2
    c[(r > 0.7) & (g < 0.4) & (b < 0.35)] = 3
    return c


def test_vs_taichi():
    print("R2 the tints agree with Taichi's")
    sph = _grey(Sphere(center=V(0, 0, 0), radius=12.0))
    bv = BuildVolume(center=[0.0, 0.0, 0.0], size=[100.0, 100.0, 100.0])
    sc = Scene(name="p", res=(96, 64), objects=[sph], build_volume=bv, headless=True)
    sc.show_bbox = sc.show_floor = False
    sc.show_overhang, sc.overhang_overlay_alpha = True, 1.0
    sc.sync_objects_to_gpu()
    cam, tgt = (0.0, -25.0, 45.0), (0.0, 0.0, 0.0)
    w = sc.render_image(samples=4, camera=(cam, tgt), backend="wgsl")
    sc.render_raster(V(*cam), V(*tgt), 1)
    sc.apply_overhang_overlay(V(*cam), V(*tgt), bv.build_direction, float(bv.self_supporting_angle), 1.0, 1,
                              float(bv.plate_height()), sc._plate_tolerance())
    t = np.ascontiguousarray(sc.pixels_accum.to_numpy().transpose(1, 0, 2)[::-1])
    hit = (sc.vis_id.to_numpy() == 0).T[::-1]
    cw, ct = _classes(w)[hit], _classes(t)[hit]
    agree = float((cw == ct).mean())
    check("the sphere shows all three tints", set(np.unique(cw)) >= {1, 2, 3}, f"{sorted(set(np.unique(cw)))}")
    check("pixel classes agree with Taichi's overlay", agree > 0.95, f"{100 * agree:.1f}% of {hit.sum()} pixels")


def test_features():
    print("R3 minimum features")
    plate = _grey(Box(center=V(0, 0, 0), bounds=V(0.2, 1.5, 1.5)))
    block = _grey(Box(center=V(-6, 0, 0), bounds=V(1.5, 1.5, 1.5)))
    slot_a = _grey(Box(center=V(5.25, 0, 0), bounds=V(1.0, 1.5, 1.5)))
    slot_b = _grey(Box(center=V(7.75, 0, 0), bounds=V(1.0, 1.5, 1.5)))
    sc = Scene(name="f", res=(33, 33), objects=[plate, block, slot_a, slot_b], headless=True)
    sc.show_bbox = sc.show_floor = False
    sc.sync_objects_to_gpu()
    with contextlib.redirect_stdout(io.StringIO()):
        sc.check_min_feature(1.0, resolution=120)
    sc.feature_overlay_alpha = 1.0

    def centre(point, side=(0.0, 0.0, 4.0)):
        cam = tuple(p + s for p, s in zip(point, side))
        return sc.render_image(samples=2, camera=(cam, point), backend="wgsl")[16, 16]

    c = centre((0.0, 0.0, 0.0), (4.0, 0.0, 0.0))
    check("a thin wall is magenta", c[0] > 0.8 and c[1] < 0.3 and c[2] > 0.6, f"{np.round(c, 2)}")
    c = centre((6.74, 0.0, 0.0), (-0.44, 0.0, 4.0))     # down into the gap, onto the far slot's wall
    check("beside a narrow gap is cyan", c[2] > 0.8 and c[0] < 0.3 and c[1] > 0.6, f"{np.round(c, 2)}")
    c = centre((-6.0, 0.0, 1.5))
    check("a thick block is left alone", abs(c[0] - c[1]) < 0.1 and abs(c[1] - c[2]) < 0.1, f"{np.round(c, 2)}")
    plate.printed = False
    c = centre((0.0, 0.0, 0.0), (4.0, 0.0, 0.0))
    check("an unprinted object keeps its colour", abs(c[0] - c[1]) < 0.1, f"{np.round(c, 2)}")
    plate.printed = True


def test_state():
    print("R4 the state and the window")
    box = _grey(Box(center=V(0, -30, 0), bounds=V(10, 10, 10)))
    bv = BuildVolume(center=[0.0, 0.0, 0.0], size=[100.0, 100.0, 100.0])
    sc = Scene(name="s", res=(96, 64), objects=[box], build_volume=bv, headless=True)
    check("both off: no printability", from_scene.printability(sc) is None)
    sc.show_overhang = True
    pr = from_scene.printability(sc)
    check("overhangs on: the build volume's direction and plate", pr is not None and pr.overhang
          and pr.build_dir == (0.0, 1.0, 0.0) and abs(pr.plate_h + 50.0) < 1e-6, f"{pr}")
    import test_wgsl_viewer as TV
    sc2, win, vw = TV._scene([box])
    sc2.build_volume = bv
    TV._frame(sc2, win, 2)
    check("the window's kernels have no tint while it is off", vw.session._printing is False)
    sc2.show_overhang = True
    vw._view_t = -1e9
    TV._frame(sc2, win, 2)
    check("toggled on: the window draws it", vw.session._printing is True)


if __name__ == "__main__":
    if not _wgpu():
        print("  [SKIP] wgpu unavailable")
        sys.exit(0)
    test_plate()
    test_vs_taichi()
    test_features()
    test_state()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
