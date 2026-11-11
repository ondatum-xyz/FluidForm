"""
Tests/test_wgsl_progressive.py
==============================
The interactive loop of the WGSL path tracer: `progressive.Progressive` (the schedule) and
`wgsl_run.PathSession` (accumulation, display and convergence on the GPU).

  R1  the schedule (no GPU): 4 frames at stride 4, 4 at stride 2, then full resolution and a
      convergence scan every 8 frames; a moving camera restarts with a two-sample frame; a
      scene edit restarts, two in a row hold the coarse stride; a settled view is idle unless
      the pointer is over the panel
  R2  progressive passes: after the first frame only every 4th pixel has a sample and the
      display repeats it over its block; the counts grow to every pixel
  R3  the converged image: after the passes and 64 frames the session matches a 512-sample
      `path_trace` to within noise
  R4  a camera move restarts the accumulation (two samples per pixel); a scene edit moves the object
  R5  adaptive sampling: converged tiles stop being sampled while the others carry on; once
      every tile has converged a frame does nothing, and a frame with the pointer over the
      panel does not

R2-R5 need the optional `wgpu` package.

Run standalone:
    python Tests/test_wgsl_progressive.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform.ir import progressive
from fluidform.ir.wgsl_scene import Environment, Light, Material

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def test_schedule():
    print("R1 schedule")
    p = progressive.Progressive(total_tiles=10)
    steps = [p.plan() for _ in range(25)]
    check("first frame: one sample at stride 4, shown as blocks, nothing cleared",
          (steps[0].samples, steps[0].stride, steps[0].display, steps[0].clear) == (1, 4, "blocks", False))
    check("frames 1-4 at stride 4, 5-8 at stride 2, then 1",
          [s.stride for s in steps] == [4] * 4 + [2] * 4 + [1] * 17, str([s.stride for s in steps]))
    check("sample indices count up", [s.first_sample for s in steps] == list(range(25)))
    check("full-resolution frames display fully and may skip converged tiles",
          all(s.display == "full" and s.adaptive for s in steps[8:]))
    check("the scan is asked for at every 8th sample, at full resolution",
          [i for i, s in enumerate(steps) if s.mark] == [15, 23])
    p.scanned(9)
    check("not settled until every tile has converged", not p.settled)
    p.plan()
    p.scanned(10)
    check("settled when they all have", p.settled)
    check("a settled view does nothing", p.plan().samples == 0)
    check("... unless the pointer is over the panel", p.plan(over_ui=True).samples == 1)
    s = p.plan(moving=True)
    check("a moving camera clears and takes two full-resolution samples",
          (s.clear, s.samples, s.stride, s.display, s.adaptive) == (True, 2, 1, "full", False))
    s = p.plan()
    check("when it stops the passes start again at stride 4, after the two samples",
          (s.stride, s.first_sample, s.clear) == (4, 2, False))
    p2 = progressive.Progressive(4)
    a = p2.plan(scene_dirty=True)
    check("a scene edit restarts and clears", a.clear and a.stride == 4 and a.first_sample == 0)
    b = p2.plan(scene_dirty=True)
    check("two edits in a row: animation mode holds the stride", p2.anim_mode)
    for _ in range(10):
        s = p2.plan(scene_dirty=True)
    check("... at 4 however many frames", s.stride == 4 and s.display == "blocks")
    check("a calm frame ends it", not (p2.plan(), p2.anim_mode)[1])


def test_governor():
    print("R6 governor")
    g = progressive.Governor(10.0)
    check("starts at stride 1", g.stride == 1)
    check("over budget: stride 2, then 3, then 4", [g.record(30.0), g.record(30.0), g.record(30.0)] == [2, 3, 4])
    check("never past 4", g.record(99.0) == 4)
    check("at 4, a frame whose next finer stride (x(4/3)^2) would fit goes finer",
          g.record(4.0) == 3, f"{g.stride}")
    check("... but not when it would not fit", g.record(7.0) == 3, f"7 x 1.56 = 11 > 8.5: {g.stride}")
    check("a cheap frame walks it down to 1", [g.record(1.0), g.record(1.0)] == [2, 1])
    check("never below 1", g.record(0.1) == 1)
    p = progressive.Progressive(4, 1, 1)
    p.plan()
    s = p.plan(moving=True, motion_stride=3)
    check("governed moving frame: clear, one sample, 1 bounce, the given stride, blocks",
          (s.clear, s.samples, s.bounces, s.stride, s.display) == (True, 1, 1, 3, "blocks"))
    s = p.plan()
    check("when the camera stops the preview sample is dropped and the passes restart",
          (s.clear, s.first_sample, s.stride, s.bounces) == (True, 0, 4, None))
    s = p.plan()
    check("... once", (s.clear, s.first_sample) == (False, 1))
    q = progressive.Progressive(4)
    q.plan(moving=True)
    check("ungoverned (Taichi's) moving samples are kept", not q.plan().clear)


def _scene(wgsl_run):
    from fluidform.primitives import Box, Sphere
    objs = [Sphere(radius=1.0, center=[0, 0, 0]), Box(center=[0, -1.6, 0], bounds=[4, 0.5, 4])]
    mats = [Material((0.8, 0.3, 0.2)), Material((0.6, 0.6, 0.7))]
    return objs, mats, wgsl_run.WgslScene([o.to_ir() for o in objs])


def test_session(wgsl_run):
    print("R2-R4 session")
    objs, mats, ws = _scene(wgsl_run)
    L = [Light(pos=(0.5, 0.8, -0.5), intensity=3.0, type=1)]
    cam, tgt, res = np.array([0, 1.0, -6.0]), np.zeros(3), (64, 40)
    s = ws.session(res, mats, L, None, threshold=1e-9)
    check("the first frame draws", s.frame(cam, tgt))
    n = s.sample_counts
    ii, jj = np.meshgrid(np.arange(res[0]), np.arange(res[1]), indexing="ij")
    on = (ii % 4 == 0) & (jj % 4 == 0)
    check("R2 only every 4th pixel has a sample", bool((n[on] == 1).all() and (n[~on] == 0).all()))
    img = s.image()
    check("... and the display repeats it over each block",
          float(np.abs(img[1, 1] - img[0, 0]).max()) < 1e-7 and float(np.abs(img[3, 3] - img[0, 0]).max()) < 1e-7)
    for _ in range(11):
        s.frame(cam, tgt)
    n = s.sample_counts
    check("after 12 frames: 4 (stride 1) off the 4-grid, 12 on it (4 + 4 + 4)",
          int(n[~on].min()) == 4 and int(n[on].min()) == 12, f"off {n[~on].min()}, on {n[on].min()}")
    for _ in range(64):
        s.frame(cam, tgt)
    ref = ws.path_trace(cam, tgt, mats, L, None, res, samples=512, seed=9)
    err = float(np.abs(s.image() - ref).mean())
    check("R3 after 76 frames: within noise of a 512-sample render", err < 0.01, f"MAE {err:.4f}")

    s.frame(cam + np.array([0.3, 0, 0]), tgt)
    n = s.sample_counts
    check("R4 a camera move restarts: two samples per pixel", bool((n == 2).all()), f"{n.min()}..{n.max()}")
    s.frame(cam + np.array([0.3, 0, 0]), tgt)
    check("... and the next, still camera, passes begin", int(s.sample_counts.max()) == 3)

    s.frame(cam + np.array([0.3, 0, 0]), tgt)
    s.frame(cam + np.array([0.3, 0, 0]), tgt)
    s.frame(cam + np.array([0.3, 0, 2.0]), tgt, moving=False)     # a zoom the caller did not flag
    check("a camera that changed restarts even when the caller says not moving",
          bool((s.sample_counts == 2).all()), f"{s.sample_counts.min()}..{s.sample_counts.max()}")
    s.frame(cam + np.array([0.3, 0, 0]), tgt)

    before = s.image()
    ws.set_tree(0, type(objs[0])(radius=1.0, center=[1.5, 0, 0]).to_ir())
    s.mark_scene_dirty()
    s.frame(cam + np.array([0.3, 0, 0]), tgt)
    check("a scene edit restarts", int(s.sample_counts.max()) == 1)
    for _ in range(12):
        s.frame(cam + np.array([0.3, 0, 0]), tgt)
    check("... and the object moves", float(np.abs(s.image() - before).max()) > 0.1)


def test_adaptive(wgsl_run):
    print("R5 adaptive sampling")
    objs, mats, ws = _scene(wgsl_run)
    L = [Light(pos=(0.5, 0.8, -0.5), intensity=3.0, type=1)]
    cam, tgt, res = np.array([0, 1.0, -6.0]), np.zeros(3), (64, 40)
    s = ws.session(res, mats, L, None, threshold=2e-3)
    for _ in range(40):
        s.frame(cam, tgt)
    conv = s.converged_tiles
    total = s.state.total_tiles
    check("some tiles converge, not all (the sphere is noisy)", 0 < conv < total, f"{conv} of {total}")
    n0 = s.sample_counts
    for _ in range(8):
        s.frame(cam, tgt)
    n1 = s.sample_counts
    grew = n1 > n0
    check("converged tiles stopped and the rest carry on", bool(grew.any()) and bool((n1 == n0).any()),
          f"{int(grew.sum())} pixels grew, {int((n1 == n0).sum())} did not")
    s2 = ws.session(res, mats, L, None, threshold=10.0)
    drew = [s2.frame(cam, tgt) for _ in range(40)]
    check("with a loose threshold everything converges and frames stop drawing",
          s2.state.fully_converged and not drew[-1], f"drew {sum(drew)} of 40")
    check("... until the pointer is over the panel", s2.frame(cam, tgt, over_ui=True))


def test_stop(wgsl_run):
    print("R8 the camera stops")
    from fluidform.primitives import Box, Sphere
    objs = [Sphere(radius=1.0, center=[0, 0, 0]), Box(center=[0, -1.6, 0], bounds=[4, 0.5, 4])]
    mats = [Material((0.8, 0.3, 0.2)), Material((0.6, 0.6, 0.7))]
    ws = wgsl_run.WgslScene([o.to_ir() for o in objs])
    L = [Light(pos=(0.5, 0.8, -0.5), intensity=3.0, type=1)]
    tgt, res = np.zeros(3), (128, 80)
    for name, budget in (("ungoverned (2 full samples)", None), ("governed, stride 4", 1e-6)):
        s = ws.session(res, mats, L, None, budget_ms=budget)
        for k in range(20):
            s.frame(np.array([0.02 * k, 1.0, -6.0]), tgt)
        c = np.array([0.38, 1.0, -6.0])
        s.frame(c, tgt)                              # the last moving frame
        moving = s.image()
        grid = np.zeros(res, bool); grid[::4, ::4] = True
        s.frame(c, tgt)                              # the first still frame
        first = s.image()
        ref = ws.path_trace(c, tgt, mats, L, None, res, samples=512, seed=9)
        d_move = float(np.abs(first - moving).mean())
        # sharpness: the image's own gradient energy against a block-repeated copy of its grid
        gx = lambda im: float(np.abs(np.diff(im, axis=0)).mean())
        blocky = np.repeat(np.repeat(first[::4, ::4], 4, 0), 4, 1)[:res[0], :res[1]]
        check(f"{name}: the first still frame is not blockier than the last moving one"
              + ("" if budget else " (and far sharper than 4x4 blocks)"),
              gx(first) >= 0.8 * gx(moving) and (budget is not None or gx(first) > 1.5 * gx(blocky)),
              f"edges {gx(first):.4f} vs {gx(moving):.4f}, 4x4 blocks {gx(blocky):.4f}")
        check(f"{name}: and close to it (no jump)", d_move < 0.03, f"mean change {d_move:.4f}")
        for _ in range(40):
            s.frame(c, tgt)
        check(f"{name}: and it converges to the unbiased image", float(np.abs(s.image() - ref).mean()) < 0.012,
              f"MAE {np.abs(s.image() - ref).mean():.4f}")


def test_resize(wgsl_run):
    print("R9 resize")
    objs, mats, ws = _scene(wgsl_run)
    L = [Light(pos=(0.5, 0.8, -0.5), intensity=3.0, type=1)]
    cam, tgt = np.array([0, 1.0, -6.0]), np.zeros(3)
    s = ws.session((64, 40), mats, L, None, budget_ms=14)
    for _ in range(12):
        s.frame(cam, tgt)
    old_display = s.display
    s.resize((100, 70))
    check("the render takes the new size", s.res == (100, 70) and s.image().shape == (100, 70, 3))
    check("... with a new display buffer (a presenter must re-bind it)", s.display is not old_display)
    check("... and no samples", int(s.sample_counts.max()) == 0)
    s.frame(cam, tgt)
    n = s.sample_counts
    check("the next frame restarts the passes at the new size", n.shape == (100, 70) and int(n.max()) == 1)
    for _ in range(40):
        s.frame(cam, tgt)
    ref = ws.path_trace(cam, tgt, mats, L, None, (100, 70), samples=256, seed=9)
    err = float(np.abs(s.image() - ref).mean())
    check("it converges to the image a fresh render of that size gives", err < 0.012, f"MAE {err:.4f}")
    s.resize((100, 70))
    check("resizing to the same size changes nothing", int(s.sample_counts.max()) > 1)
    s.resize((33, 17))                  # not a multiple of the 8x8 tile
    for _ in range(14):
        s.frame(cam, tgt)
    check("a size that is not a multiple of the tile works", s.image().shape == (33, 17, 3)
          and float(s.image().max()) > 0.1)


def test_governed(wgsl_run):
    print("R7 governed session")
    objs, mats, ws = _scene(wgsl_run)
    L = [Light(pos=(0.5, 0.8, -0.5), intensity=3.0, type=1)]
    cam, tgt, res = np.array([0, 1.0, -6.0]), np.zeros(3), (64, 40)
    s = ws.session(res, mats, L, None, budget_ms=1e-6)
    for k in range(20):
        s.frame(cam + np.array([0.02 * k, 0, 0]), tgt)
    check("an impossible budget drives the stride to 4", s.governor.stride == 4, f"{s.governor.stride}")
    n = s.sample_counts
    ii, jj = np.meshgrid(np.arange(res[0]), np.arange(res[1]), indexing="ij")
    on = (ii % 4 == 0) & (jj % 4 == 0)
    check("... the moving frame samples every 4th pixel once and the display is not empty",
          bool((n[on] == 1).all() and (n[~on] == 0).all()) and float(s.image().max()) > 0.1)
    g = ws.session(res, mats, L, None, budget_ms=1e6)
    for k in range(20):
        g.frame(cam + np.array([0.02 * k, 0, 0]), tgt)
    check("a generous budget keeps it at 1", g.governor.stride == 1 and int(g.sample_counts.min()) == 1)
    c2 = cam + np.array([0.38, 0, 0])
    for _ in range(70):
        s.frame(c2, tgt)
    ref = ws.path_trace(c2, tgt, mats, L, None, res, samples=512, seed=9)
    err = float(np.abs(s.image() - ref).mean())
    check("the still image after a governed move is unbiased (within noise of 512 samples)", err < 0.01,
          f"MAE {err:.4f}")


if __name__ == "__main__":
    test_schedule()
    test_governor()
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
    except Exception as e:
        print(f"  [SKIP] R2-R5: wgpu unavailable ({e})")
    else:
        test_session(wgsl_run)
        test_adaptive(wgsl_run)
        test_governed(wgsl_run)
        test_stop(wgsl_run)
        test_resize(wgsl_run)
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
