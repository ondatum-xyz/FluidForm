#!/usr/bin/env python3
"""
test_issue153_live_loading.py — Issue #153: loading screens show live progress
==========================================================================
The loading screen used to change only at stage boundaries ("1/2", "2/2")
and said nothing about what was going on. It is now driven by a
BootSequence: progress is estimated from elapsed time against the
durations recorded on the last run, finished steps show their timing and
whether they compiled or came from the offline cache, and the screen is
redrawn just before each kernel's C++ compile. A kernel compiled for the
first time outside precompile() (the SDF cache switched on mid-session,
#160) goes through the same screen.

1  Progress moves within a step on a fake clock, never runs backwards, and
   holds short of the step's end until the step really finishes
2  Recorded timings drive the next run: the same sources expect cached
   kernels, and a step far faster than its recorded cold time is "cached"
3  The frame renders for each state (no window): in progress with a hint
   and a kernel name, finished with timings, and the old plain log
4  Turning the SDF cache on after start-up compiles the grid-aware Direct
   instance inside a live boot sequence that names the kernel, and only once

Run:
    python Tests/run_tests.py issue153_live_loading
    python Tests/test_issue153_live_loading.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np
import taichi.lang.kernel_impl as K

from fluidform.controls import loading
from fluidform.controls.loading import BootSequence, TimingStore
from fluidform.controls.text import Fonts
from fluidform.primitives import Sphere
from fluidform.scene_renderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0
_FONTS = Fonts(1.0)


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_progress_moves_within_a_step():
    print("\n1  Progress moves within a step")
    clk = _Clock()
    b = BootSequence("Starting", ["visibility", "direct"], clock=clk)
    b.begin("visibility", "Visibility kernel")
    seen = [b.progress()]
    for _ in range(10):
        clk.t += 2.0
        seen.append(b.progress())
    _assert(all(y >= x for x, y in zip(seen, seen[1:])), "never runs backwards", f"{seen}")
    _assert(seen[3] > seen[0] + 0.05, "advances while the step is still running",
            f"{seen[0]:.3f} -> {seen[3]:.3f}")
    share = loading.DEFAULT_ESTIMATES["visibility"] / (
        loading.DEFAULT_ESTIMATES["visibility"] + loading.DEFAULT_ESTIMATES["direct"])
    _assert(seen[-1] < share, "an overrunning step holds short of its end",
            f"{seen[-1]:.3f} vs step end {share:.3f}")
    b.begin("direct", "Direct kernel")
    _assert(b.progress() >= share - 1e-6, "finishing the step jumps to its end", f"{b.progress():.3f}")
    _assert(b.remaining() > 0, "time left is estimated", f"{b.remaining()}")
    b.complete()
    _assert(b.progress() == 1.0, "complete is 100%")
    log = b.log()
    _assert([e.get("duration") for e in log] == [20.0, 0.0], "steps record their durations",
            f"{[e.get('duration') for e in log]}")


def test_recorded_timings():
    print("\n2  Recorded timings drive the next run")
    path = os.path.join(tempfile.mkdtemp(), "timings.json")
    clk = _Clock()
    b = BootSequence("Starting", ["direct"], TimingStore(path), "demo.py", 7.0, True, clk)
    _assert(not b.expect_cached, "no history: expects a compile")
    b.begin("direct", "Direct kernel")
    clk.t += 30.0
    st = b.finish()
    _assert(st["status"] == "compiled", "first run is a compile", st["status"])
    b.complete()

    b2 = BootSequence("Starting", ["direct"], TimingStore(path), "demo.py", 7.0, True, clk)
    _assert(b2.expect_cached, "same fingerprint: expects the cache")
    _assert(abs(b2.estimate("direct") - 30.0) < 1e-6, "estimate is last run's cold time",
            f"{b2.estimate('direct')}")
    b2.begin("direct", "Direct kernel")
    clk.t += 2.0
    _assert(b2.finish()["status"] == "cached", "a much faster run is from the cache")
    b2.complete()

    b3 = BootSequence("Starting", ["direct"], TimingStore(path), "demo.py", 7.0, True, clk)
    _assert(abs(b3.estimate("direct") - 2.0) < 1e-6, "with a warm time on record, it's the estimate",
            f"{b3.estimate('direct')}")
    b4 = BootSequence("Starting", ["direct"], TimingStore(path), "demo.py", 8.0, True, clk)
    _assert(not b4.expect_cached and abs(b4.estimate("direct") - 30.0) < 1e-6,
            "edited sources: back to the cold estimate", f"{b4.estimate('direct')}")
    b5 = BootSequence("Starting", ["direct"], TimingStore(path), "demo.py", 7.0, False, clk)
    b5.begin("direct", "Direct kernel")
    clk.t += 1.0
    _assert(b5.finish()["status"] == "compiled", "offline cache off: always compiled")

    with open(path, "w") as fh:
        fh.write("{not json")
    _assert(TimingStore(path).data == {}, "a corrupt file means no history")


def _nonbg(img):
    return int(np.count_nonzero(img != img[0, 0]))


def test_frames_render():
    print("\n3  Frames render for each state")
    clk = _Clock()
    b = BootSequence("Ray Trace", ["visibility", "raytrace"], clock=clk)
    b.begin("visibility", "Visibility kernel")
    clk.t += 4.0
    b.begin("raytrace", "Ray Trace kernel", "Path tracer", "Compiles once — about 45 s the first time")
    b.note_kernel("render_raytrace_sample")
    clk.t += 10.0
    log = b.log()
    _assert(log[0].get("duration") == 4.0 and log[0].get("status"), "finished step has timing + status")
    _assert(log[1].get("kernel") == "render_raytrace_sample" and log[1].get("hint"),
            "current step names its kernel and hint")
    live = loading.render((640, 400), _FONTS, log, b.elapsed(), 1.0, title=b.title,
                          note=b.cache_note(), remaining=b.remaining())
    _assert(live.shape == (640, 400) and live.dtype == np.uint32, "in-progress frame shape",
            f"{live.shape} {live.dtype}")
    b.complete()
    done = loading.render((640, 400), _FONTS, b.log(), b.elapsed(), 1.0, title=b.title,
                          note=b.cache_note(), remaining=b.remaining())
    plain = loading.render((640, 400), _FONTS, [{"message": "Loading", "detail": "x", "progress": 0.5}], 1.2)
    _assert(_nonbg(live) > 0 and _nonbg(done) > 0 and _nonbg(plain) > 0, "all frames draw a card")
    _assert(np.count_nonzero(live != done) > 0, "finished frame differs from the live one")


def test_sdf_cache_mid_session():
    print("\n4  SDF cache switched on mid-session uses the boot screen")
    sc = Scene(name="test_issue153", res=(64, 48), headless=True,
               objects=[Sphere(center=(0, 0, 0), radius=1.0)])
    sc.sync_uniforms()
    cam = sc.camera
    sc.render_raster(cam.pos, cam.target, 1)            # cache-off instance
    # Pretend there's a window: record frames instead of drawing them, and
    # keep the timing file out of the real cache directory.
    frames = []
    sc._boot_draw = lambda: frames.append(sc._boot.log() if sc._boot else None)
    sc.headless = False
    sc.is_initialized = True
    old_file = loading.TIMINGS_FILE
    loading.TIMINGS_FILE = os.path.join(tempfile.mkdtemp(), "t.json")
    orig = K.Kernel.materialize
    try:
        sc.sdf_cache = True
        sc.render_raster(cam.pos, cam.target, 1)
        n_after_first = len(frames)
        sc.render_raster(cam.pos, cam.target, 1)
    finally:
        loading.TIMINGS_FILE = old_file
        sc.headless = True
    _assert(True in sc._motion_variants, "grid-aware Direct instance compiled", f"{sc._motion_variants}")
    keys = [e["message"] for f in frames if f for e in f]
    _assert(any("SDF cache" in m for m in keys), "a boot step for the grid-aware kernel", f"{keys}")
    kernels = [e.get("kernel") for f in frames if f for e in f if e.get("kernel")]
    _assert("render_raytrace_motion" in kernels, "the screen named the kernel being compiled", f"{kernels}")
    _assert(len(frames) == n_after_first, "the next frame compiles nothing and shows no screen",
            f"{n_after_first} -> {len(frames)}")
    _assert(K.Kernel.materialize is orig, "the compile hook is removed afterwards")


if __name__ == "__main__":
    test_progress_moves_within_a_step()
    test_recorded_timings()
    test_frames_render()
    test_sdf_cache_mid_session()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failure(s)'}")
    sys.exit(1 if _failures else 0)
