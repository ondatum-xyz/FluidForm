"""Load-independent yardstick for compile-time budget tests.

Wall-clock compile budgets (e.g. "tier 0 compiles in < 9 s") only hold on an
idle machine: under background CPU load every compile stretches ~2x — process
CPU time too, since the scheduler moves work onto efficiency cores and clocks
drop — so they fail on unmodified code without anything having regressed.

`reference_compile_s()` times the cold compile of a fixed kernel that has
nothing to do with FluidForm. Load slows it by the same factor as a Scene's
kernels, so `scene_compile_s / reference_compile_s()` is stable across load
while a real regression still moves it (measured Sep 2026, Apple Silicon,
Metal, under heavy background load: the 19-type tier-0 scene ~31-39x the
reference; the same scene with SSAO forcing render_visibility back on ~67-78x).

Kept out of the (retired) test_shading_compile_perf.py because that module used
`from __future__ import annotations`, which stringifies the `ti.template()`
annotation Taichi needs to read off the kernel signature. Kept in 3c as the
model for the WGSL compile-time guard (gap 6 in Docs/plans/3c_test_mapping.md):
nothing imports it until that lands.
"""
import time

import taichi as ti

# 24 x 24 = 576 unrolled trig terms: big enough that timer noise and kernel
# launch overhead are negligible, split into two <= 32-iteration static loops
# so Taichi doesn't warn about a long unroll.
_UNROLL = 24

_field = None
_salt = 0


def reference_compile_s() -> float:
    """Wall-clock seconds to compile (cold) and run a fixed synthetic kernel.

    Each call passes a new template value, so it is a genuine cold compile
    even with Taichi's offline cache enabled. Call after ti.init().
    """
    global _field, _salt
    if _field is None:
        _field = ti.field(ti.f32, shape=64)
    _salt += 1
    f = _field

    @ti.kernel
    def ref(salt: ti.template()):
        for i in f:
            v = f[i] + salt
            for a in ti.static(range(_UNROLL)):
                for b in ti.static(range(_UNROLL)):
                    v = ti.sin(v * (1.0 + 0.01 * a)) + ti.cos(v * 0.7 + b)
            f[i] = v

    t0 = time.perf_counter()
    ref(_salt)
    ti.sync()
    return time.perf_counter() - t0


def timed_against_reference(fn):
    """Run fn(), returning (fn_seconds, reference_seconds).

    The reference is measured immediately before and after fn and averaged,
    so it sees the same background load fn did.
    """
    r0 = reference_compile_s()
    t0 = time.perf_counter()
    fn()
    t = time.perf_counter() - t0
    r1 = reference_compile_s()
    return t, 0.5 * (r0 + r1)
