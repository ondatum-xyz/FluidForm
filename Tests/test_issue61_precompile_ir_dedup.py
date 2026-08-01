#!/usr/bin/env python3
"""
test_issue61_precompile_ir_dedup.py — Issue #61 regression: normal-stencil
call-site deduplication to avoid a Taichi internal compiler crash.

Background
----------
Issue #61: `Scene.precompile()` crashed with a Taichi-internal
`IndexError` in `ast_transformer.transform_as_kernel` while compiling the
Reflections-tier `render_raytrace_motion` kernel, but only once a scene's
object count crossed a threshold (~36 total / ~21 grid-backed objects in
the reporter's repro). Root-cause investigation found no FluidForm-side
argpack usage at all — the crash is internal to Taichi's kernel-argument
machinery — but it is a real, reproducible, compile-complexity-triggered
threshold effect (matching the issue's own hypothesis and the parallel
diagnosis in issue #20).

`get_normal_optimized` (tetrahedron stencil, 4 SDF taps) and
`get_normal_forward_diff` (forward-difference stencil, 3 SDF taps) were
each written as N separately-authored calls to `_eval_obj_sdf`, which
itself inlines `evaluate_primitive` — a dispatch tree with one branch per
registered type ID plus per-object `ti.static` unrolls over
`grid_objects`/`fluid_systems`. Because Taichi's `@ti.func` always inlines
at the call site, each of those N calls duplicated the *entire* dispatch
tree in the compiled IR. `get_normal_optimized` has 5 call sites and
`get_normal_forward_diff` has 2 call sites project-wide, so this
contributed roughly (4-1)*5 + (3-1)*2 = 19 redundant copies of the full
per-object dispatch tree to compiled kernels' IR size.

Fix: collapse each stencil to a single serialized runtime loop
(`ti.loop_config(serialize=True)` + `for s in range(N)`), so the dispatch
tree is compiled once per stencil regardless of tap count. `serialize`
is required (not just cosmetic) because two call sites
(`_closest_point_kernel`, `_surface_normal_kernel`) invoke
`get_normal_optimized` directly from kernel top-level scope with no
enclosing pixel loop — without forcing serial execution, Taichi would
treat the stencil loop as the kernel's outermost loop and auto-parallelize
it across GPU threads, racing the shared normal accumulator (the same
hazard already documented on `apply_slicing`).

Covers:
  A — Source-structure: each stencil function contains exactly one call
      to `_eval_obj_sdf`, not one per tap (regression guard against
      re-introducing the duplication).
  B — Both stencils use `ti.loop_config(serialize=True)` before their loop.
  C — Numeric correctness: `Scene.surface_normal()` / `Scene.closest_point()`
      still report the analytically-correct outward normal on a sphere and
      an axis-aligned box face after the refactor.

Usage
-----
    python Tests/test_issue61_precompile_ir_dedup.py
    python -m pytest Tests/test_issue61_precompile_ir_dedup.py -v
"""

import math
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.Primitives import Box, Sphere
from fluidform.SceneRenderer import Camera, Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


_SRC_PATH = os.path.join(
    os.path.dirname(__file__), "..", "fluidform", "SceneRenderer.py"
)
with open(_SRC_PATH) as _f:
    _SRC = _f.read()


def _extract_func_body(func_name: str) -> str:
    """Return the source text of a `@ti.func` method body by name.

    Slices from `def {func_name}(` to the next top-level `@ti.func`/`@ti.kernel`
    decorator or `def ` at the same indentation, whichever comes first.
    """
    start = _SRC.index(f"def {func_name}(")
    rest = _SRC[start:]
    # Body ends at the next line that starts a new method (4-space indent
    # `@ti.func`, `@ti.kernel`, or `def `) after the first line.
    m = re.search(r"\n    (@ti\.(func|kernel)|def )", rest[1:])
    end = 1 + m.start() if m else len(rest)
    return rest[:end]


def test_get_normal_optimized_single_call_site():
    """get_normal_optimized must call _eval_obj_sdf exactly once (not 4x)."""
    print("\n[test_get_normal_optimized_single_call_site]")
    body = _extract_func_body("get_normal_optimized")
    n_calls = len(re.findall(r"self\._eval_obj_sdf\(", body))
    _assert(n_calls == 1, "exactly one _eval_obj_sdf call site",
            f"found {n_calls}")
    _assert("ti.loop_config(serialize=True)" in body,
            "loop is forced serial (GPU race guard)")


def test_get_normal_forward_diff_single_call_site():
    """get_normal_forward_diff must call _eval_obj_sdf exactly once (not 3x)."""
    print("\n[test_get_normal_forward_diff_single_call_site]")
    body = _extract_func_body("get_normal_forward_diff")
    n_calls = len(re.findall(r"self\._eval_obj_sdf\(", body))
    _assert(n_calls == 1, "exactly one _eval_obj_sdf call site",
            f"found {n_calls}")
    _assert("ti.loop_config(serialize=True)" in body,
            "loop is forced serial (GPU race guard)")


def test_surface_normal_sphere():
    """surface_normal() still reports the analytic outward normal on a sphere."""
    print("\n[test_surface_normal_sphere]")
    cam = Camera(pos=[20, 20, 20], target=[0, 0, 0])
    scene = Scene(name="t61_sphere", res=(32, 32), camera=cam,
                  objects=[Sphere(radius=5.0, center=[0, 0, 0])],
                  headless=True, show_controls=False)

    for p, expected in [
        ((5.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        ((0.0, 5.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.0, 0.0, -5.0), (0.0, 0.0, -1.0)),
    ]:
        n = scene.surface_normal(p)
        err = math.dist(n, expected)
        _assert(err < 0.01, f"normal at {p} ~= {expected}", f"got {n}")


def test_closest_point_box():
    """closest_point() still projects onto the correct axis-aligned face."""
    print("\n[test_closest_point_box]")
    cam = Camera(pos=[20, 20, 20], target=[0, 0, 0])
    scene = Scene(name="t61_box", res=(32, 32), camera=cam,
                  objects=[Box(bounds=[3, 3, 3], center=[10, 0, 0])],
                  headless=True, show_controls=False)

    result = scene.closest_point((10, 1.5, 0.0))
    _assert(abs(result["point"][1] - 3.0) < 0.01,
            "closest point on +Y face lands at y=3", f"got {result['point']}")
    _assert(math.dist(result["normal"], (0.0, 1.0, 0.0)) < 0.01,
            "closest-point normal points +Y", f"got {result['normal']}")


def _run_all():
    test_get_normal_optimized_single_call_site()
    test_get_normal_forward_diff_single_call_site()
    test_surface_normal_sphere()
    test_closest_point_box()

    print()
    if _failures:
        print(f"{FAIL} {len(_failures)} failure(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print(f"{PASS} all tests passed")


if __name__ == "__main__":
    _run_all()
