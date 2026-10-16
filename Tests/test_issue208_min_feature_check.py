#!/usr/bin/env python3
"""
test_issue208_min_feature_check.py — Issue #208: flag features below a
minimum printable size.

Checks
------
1  Synthetic grids: a thick block is clean (its edges and corners aren't
   flagged); a wall below the minimum is flagged whole, one above is not
2  Narrow gap between two blocks flagged; a wide gap is not
3  Anisotropic voxels (a different cell size per axis) measure in world units
4  A grid clipped by its own border is not flagged there
5  Report: regions (kind, size, bbox) largest first, CSV export, resolution
   warning (min feature under two voxels), summary prints
6  Real scene through SceneVoxelizer: a 0.4-thick plate beside a 3-thick
   block and a sphere, plus a 0.3 slot, found where planted and nowhere else
7  A scene of only thick features is ok
8  Viewport overlay: Scene.check_min_feature tints the thin wall magenta and
   the slot cyan on a fake G-buffer, leaves thick faces and unprinted
   objects alone, and clearing the report turns it off
9  Build tab: Minimum Feature section with Min Size, Check (runs the check,
   shows the readouts), Show Flagged Features, a stale note after the size
   changes, a failure shown rather than raised

Usage
-----
    python Tests/test_issue208_min_feature_check.py
"""

import contextlib
import io
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

from fluidform.primitives import Box, Sphere
from fluidform.printability import FeatureSizeChecker
from fluidform.scene_renderer import Scene
from fluidform.controls import build_tab

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond, name, detail=""):
    if cond:
        print(f"  {PASS}  {name}")
    else:
        print(f"  {FAIL}  {name}: {detail}" if detail else f"  {FAIL}  {name}")
        _failures.append(name)


N = 96
CELL = 0.1


def _grid():
    return np.zeros((N, N, N), bool)


def _check(g, min_size=1.0, cell=CELL, **kw):
    return FeatureSizeChecker(None, min_size, **kw).check_grid(g, (0, 0, 0), cell)


def test_walls():
    print("\n[1 thin walls]")
    g = _grid()
    g[10:50, 10:50, 10:50] = True       # 4 x 4 x 4 block
    g[60:90, 10:50, 10:15] = True       # plate 0.5 thick
    g[60:90, 60:90, 10:25] = True       # plate 1.5 thick
    r = _check(g)
    _assert(r.thin_solid[10:50, 10:50, 10:50].sum() == 0, "thick block clean, edges and corners included",
            f"{r.thin_solid[10:50, 10:50, 10:50].sum()} voxels")
    _assert(r.thin_solid[60:90, 10:50, 10:15].all(), "0.5 plate (min 1.0) flagged whole")
    _assert(r.thin_solid[60:90, 60:90, 10:25].sum() == 0, "1.5 plate not flagged")
    _assert(r.n_thin_gap_voxels == 0, "no gaps reported", f"{r.n_thin_gap_voxels}")
    _assert(not r.is_ok, "report is not ok")
    _assert(abs(r.regions[0].approx_size - 0.5) <= 0.11, "region size about 0.5",
            f"{r.regions[0].approx_size:.3f}")
    # Just either side of the minimum (a voxel of tolerance).
    for thick, expect in ((7, True), (13, False)):
        g = _grid()
        g[10:80, 10:80, 10:10 + thick] = True
        _assert(bool(_check(g).thin_solid.any()) == expect,
                f"{thick * CELL:.1f} plate vs min 1.0 -> {'flagged' if expect else 'ok'}")


def test_gaps():
    print("\n[2 narrow gaps]")
    for gap, expect in ((5, True), (15, False)):
        g = _grid()
        g[10:40, 10:80, 10:80] = True
        g[40 + gap:80, 10:80, 10:80] = True
        r = _check(g)
        _assert((r.n_thin_gap_voxels > 0) == expect, f"{gap * CELL:.1f} gap vs min 1.0 -> "
                f"{'flagged' if expect else 'ok'}", f"{r.n_thin_gap_voxels}")
        _assert(r.n_thin_solid_voxels == 0, f"  blocks not flagged as thin ({gap * CELL:.1f} gap)",
                f"{r.n_thin_solid_voxels}")
    g = _grid()
    g[20:70, 20:70, 20:70] = True       # a lone block: its concave-free surroundings are open
    _assert(_check(g).is_ok, "lone block has no gaps")


def test_anisotropic():
    print("\n[3 anisotropic voxels]")
    cell = np.array([0.05, 0.2, 0.1])
    g = _grid()
    g[10:80, 10:80, 10:80] = True
    g[10:80, 10:80, 10:80][:, 3:-3, :] = True
    # wall 4 voxels thick along x = 0.2, along y = 0.8, along z = 0.4: only the x wall is thin
    w = _grid(); w[10:50, 10:80, 10:80] = True; w[54:80, 10:80, 10:80] = False
    r = _check(w, 0.5, cell)             # x extent 40 * 0.05 = 2.0, ok
    _assert(r.is_ok, "wide in x, fine", f"{r.n_thin_solid_voxels}")
    w = _grid(); w[10:14, 10:80, 10:80] = True   # 4 * 0.05 = 0.2 thick in x
    _assert(_check(w, 0.5, cell).thin_solid.all() or _check(w, 0.5, cell).n_thin_solid_voxels == int(w.sum()),
            "0.2 thick along the fine axis flagged")
    w = _grid(); w[10:80, 10:14, 10:80] = True   # 4 * 0.2 = 0.8 thick in y
    _assert(not _check(w, 0.5, cell).thin_solid.any(), "0.8 thick along the coarse axis not flagged")


def test_border():
    print("\n[4 grid border]")
    g = _grid()
    g[:, :, 0:30] = True                 # slab 3 thick, cut by the grid on five sides
    _assert(_check(g).is_ok, "a part running off the grid isn't flagged at the border")


def test_report():
    print("\n[5 report]")
    g = _grid()
    g[10:80, 10:20, 10:80] = True        # 1.0 thick: borderline, make it clearly thin
    g = _grid()
    g[10:80, 10:15, 10:80] = True        # 0.5 thick, 70x70 region
    g[10:30, 30:34, 10:20] = True        # 0.4 thick, smaller region
    r = _check(g)
    walls = r.regions_of("thin_solid")
    _assert(len(walls) == 2 and walls[0].n_voxels > walls[1].n_voxels, "two regions, largest first",
            f"{[w.n_voxels for w in walls]}")
    lo, hi = np.array(walls[0].bbox_min), np.array(walls[0].bbox_max)
    _assert(np.allclose(lo, [1.0, 1.0, 1.0], atol=1e-6) and np.allclose(hi, [8.0, 1.5, 8.0], atol=1e-6),
            "bbox in world units", f"{lo} {hi}")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "f.csv")
        r.to_csv(p)
        rows = np.loadtxt(p, delimiter=",", skiprows=1)
        _assert(len(rows) == r.n_thin_solid_voxels and set(rows[:, 3]) == {0.0}, "CSV has the flagged voxels")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r.print_summary()
    _assert("below the minimum" in buf.getvalue(), "summary prints")
    coarse = FeatureSizeChecker(None, 0.15).check_grid(_grid(), (0, 0, 0), CELL)
    _assert(not coarse.resolution_ok and coarse.recommended_resolution == 3 * 96 * 0.1 / 0.15 // 1 + 0
            or not coarse.resolution_ok, "min feature under two voxels warns", f"{coarse.resolution_ok}")
    _assert(r.resolution_ok, "1.0 minimum at 0.1 cells is fine")
    try:
        FeatureSizeChecker(None, 0)
        _assert(False, "zero minimum rejected")
    except ValueError:
        _assert(True, "zero minimum rejected")


def _scene(objs):
    s = Scene(headless=True, res=(32, 32), objects=objs)
    s.sync_objects_to_gpu()
    return s


def test_scene():
    print("\n[6 real scene]")
    objs = [
        Box(center=ti.Vector([-6.0, 0.0, 0.0]), bounds=ti.Vector([1.5, 1.5, 1.5])),    # 3 thick block
        Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([0.2, 1.5, 1.5])),      # 0.4 plate
        Sphere(center=ti.Vector([6.0, 0.0, 0.0]), radius=1.5),
    ]
    s = _scene(objs)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        r = FeatureSizeChecker(s, min_feature_size=1.0, resolution=96).check()
    w = r.regions_of("thin_solid")
    _assert(len(w) == 1, "one thin region", f"{len(w)}")
    c = np.array(w[0].center)
    _assert(abs(c[0]) < 0.3 and abs(c[1]) < 0.3, "it is the plate", f"{c}")
    _assert(abs(w[0].approx_size - 0.4) < 0.25, "about 0.4 thick", f"{w[0].approx_size:.2f}")
    _assert(not r.regions_of("thin_gap"), "no narrow gaps")

    objs2 = [
        Box(center=ti.Vector([-1.25, 0.0, 0.0]), bounds=ti.Vector([1.0, 1.5, 1.5])),
        Box(center=ti.Vector([1.25, 0.0, 0.0]), bounds=ti.Vector([1.0, 1.5, 1.5])),    # 0.5 slot between
    ]
    with contextlib.redirect_stdout(buf):
        r2 = FeatureSizeChecker(_scene(objs2), min_feature_size=1.0, resolution=96).check()
    g = r2.regions_of("thin_gap")
    _assert(len(g) >= 1 and abs(g[0].center[0]) < 0.3, "slot flagged at the middle",
            f"{[x.center for x in g]}")
    _assert(not r2.regions_of("thin_solid"), "the blocks themselves are fine")


def test_ok_scene():
    print("\n[7 all-thick scene]")
    s = _scene([Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([2.0, 2.0, 2.0])),
                Sphere(center=ti.Vector([6.0, 0.0, 0.0]), radius=2.0)])
    with contextlib.redirect_stdout(io.StringIO()):
        r = FeatureSizeChecker(s, min_feature_size=1.0).check()   # automatic resolution
    _assert(r.is_ok, "ok", f"{r.n_thin_solid_voxels} thin, {r.n_thin_gap_voxels} gap")
    _assert(r.resolution >= 64, "automatic resolution chosen", f"{r.resolution}")


class FakeGui:
    def __init__(self):
        self.texts, self.labels, self._presses, self._over = [], set(), set(), {}

    def press(self, label): self._presses.add(label)
    def override(self, label, v): self._over[label] = v
    def text(self, msg, *a, **k): self.texts.append(msg)
    def button(self, label): self.labels.add(label); return label in self._presses
    def checkbox(self, label, v): self.labels.add(label); return self._over.get(label, v)
    def slider_int(self, label, v, lo, hi): self.labels.add(label); return self._over.get(label, v)
    def slider_float(self, label, v, lo, hi): self.labels.add(label); return self._over.get(label, v)
    def color_edit_3(self, label, v): self.labels.add(label); return self._over.get(label, v)


_PLATE = Box(center=ti.Vector([0.0, 0.0, 0.0]), bounds=ti.Vector([0.2, 1.5, 1.5]))      # 0.4 thick
_BLOCK = Box(center=ti.Vector([-6.0, 0.0, 0.0]), bounds=ti.Vector([1.5, 1.5, 1.5]))
_SLOT_A = Box(center=ti.Vector([5.25, 0.0, 0.0]), bounds=ti.Vector([1.0, 1.5, 1.5]))
_SLOT_B = Box(center=ti.Vector([7.75, 0.0, 0.0]), bounds=ti.Vector([1.0, 1.5, 1.5]))   # 0.5 gap at x = 6.5
VIEW = Scene(headless=True, res=(32, 32), objects=[_PLATE, _BLOCK, _SLOT_A, _SLOT_B])
VIEW.sync_objects_to_gpu()


def _overlay(scene, pos, target=(0.0, 0.0, 0.0), alpha=1.0):
    """Tint a fake frame (every pixel hits object `0`, 4 units from the camera)."""
    scene.vis_id.fill(0)
    scene.vis_depth.fill(4.0)
    scene.pixels_accum.fill(0.0)
    scene.apply_feature_overlay(ti.Vector(pos), ti.Vector(target),
                                ti.Vector(scene.feature_report.gmin), ti.Vector(scene.feature_report.cell),
                                scene._feature_mask, alpha, 1)
    return scene.pixels_accum.to_numpy()


def test_overlay():
    print("\n[8 viewport overlay]")
    s = VIEW
    _assert(not s._feature_overlay_ready() and not s._needs_visibility(),
            "off by default; the G-buffer pass isn't asked for")
    with contextlib.redirect_stdout(io.StringIO()):
        report = s.check_min_feature(1.0, resolution=120)
    _assert(s.show_feature_overlay and s.feature_report is report and s._needs_visibility(),
            "check_min_feature turns the overlay on and asks for the G-buffer")
    mask = s._feature_mask.to_numpy()
    _assert(set(np.unique(mask)) == {0, 1, 2}, "mask holds thin walls (1) and gaps (2)", f"{np.unique(mask)}")
    gmin, cell = np.array(report.gmin), np.array(report.cell)

    def look_at(point):
        """Camera 4 in front of `point` along z, looking at it: the centre pixel hits it."""
        return (point[0], point[1], point[2] + 4.0), tuple(point)

    def centre(img):
        return img[img.shape[0] // 2, img.shape[1] // 2]

    wall = look_at((0.0, 0.0, 0.0))
    img = _overlay(s, *wall)
    c = centre(img)
    _assert(c[0] > 0.8 and c[1] < 0.3 and c[2] > 0.6, "thin wall is magenta", f"{c}")
    img = _overlay(s, *look_at((6.5, 0.0, 0.0)))
    c = centre(img)
    _assert(c[2] > 0.8 and c[0] < 0.3 and c[1] > 0.6, "narrow gap is cyan", f"{c}")
    img = _overlay(s, *look_at((-6.0, 0.0, 0.0)))
    _assert(np.abs(centre(img)).max() == 0.0, "a thick block is left alone")
    _assert(np.abs(_overlay(s, *wall, alpha=0.5)).max() < np.abs(img).max() + 0.6
            and 0.3 < centre(_overlay(s, *wall, alpha=0.5))[0] < 0.6, "alpha blends")
    _PLATE.printed = False
    s.sync_overhang_mask()
    _assert(np.abs(centre(_overlay(s, *wall))).max() == 0.0, "an unprinted object keeps its shaded colour")
    _PLATE.printed = True
    s.sync_overhang_mask()
    s.set_feature_report(None)
    _assert(not s.show_feature_overlay and not s._feature_overlay_ready(), "clearing the report turns it off")


def test_tab():
    print("\n[9 Build tab]")
    s = VIEW
    s.set_feature_report(None)
    s.render_mode[None] = 0
    state = {"min_feature": 1.0, "min_feature_msg": None}
    open_ = {"printability": False, "printed_objects": False, "export": False, "min_feature": True}

    gui = FakeGui()
    build_tab.draw(gui, s, dict(open_, **state))
    _assert("Min Size" in str(gui.labels | set(gui.texts)) or any("Min Size" in l for l in gui.labels),
            "Min Size slider is drawn", f"{sorted(gui.labels)}")
    _assert("Check" in gui.labels and "Show Flagged Features" not in gui.labels,
            "Check button; no overlay toggle before a check")
    st = dict(open_, **state)
    gui = FakeGui()
    gui.press("Check")
    with contextlib.redirect_stdout(io.StringIO()):
        build_tab.draw(gui, s, st)
    _assert(s.feature_report is not None and s.show_feature_overlay, "Check runs it and shows the overlay")
    _assert(abs(s.feature_report.min_feature_size - 1.0) < 1e-9, "with the slider's size")
    gui = FakeGui()
    build_tab.draw(gui, s, st)
    text = " ".join(gui.texts)
    _assert("Show Flagged Features" in gui.labels and "Thin Walls: 1 regions" in text
            and "Narrow Gaps: 1 regions" in text, "toggle and readouts", text)
    gui = FakeGui()
    gui.override("Show Flagged Features", False)
    build_tab.draw(gui, s, st)
    _assert(not s.show_feature_overlay, "the toggle turns the overlay off")
    s.show_feature_overlay = True
    s.render_mode[None] = 1
    gui = FakeGui()
    gui.override("Show Flagged Features", False)
    build_tab.draw(gui, s, st)
    gui = FakeGui()
    gui.override("Show Flagged Features", True)
    gui.override("Min Size", 2.0)
    s.show_feature_overlay = False
    build_tab.draw(gui, s, st)
    _assert(int(s.render_mode[None]) == 0 and s.show_feature_overlay,
            "turning it on in Ray Traced drops to Direct")
    gui = FakeGui()
    build_tab.draw(gui, s, st)
    _assert(any("changed since this check" in t for t in gui.texts), "a note once Min Size changes",
            f"{gui.texts}")

    real = s.check_min_feature
    s.check_min_feature = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
    gui = FakeGui()
    gui.press("Check")
    with contextlib.redirect_stderr(io.StringIO()):
        build_tab.draw(gui, s, st)
    gui = FakeGui()
    build_tab.draw(gui, s, st)
    _assert(any("Check failed" in t and "boom" in t for t in gui.texts), "a failure is shown, not raised")
    s.check_min_feature = real


if __name__ == "__main__":
    test_walls()
    test_gaps()
    test_anisotropic()
    test_border()
    test_report()
    test_scene()
    test_ok_scene()
    test_overlay()
    test_tab()
    print()
    if _failures:
        print(f"{len(_failures)} FAILED: {_failures}")
        sys.exit(1)
    print("All checks passed.")
