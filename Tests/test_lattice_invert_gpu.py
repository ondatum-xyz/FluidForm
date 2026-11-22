#!/usr/bin/env python3
"""
test_lattice_invert_gpu.py — `Lattice.invert` survives the trip to the GPU.

Background
----------
`Lattice.invert` negates a TPMS level set before thresholding, so
`Gyroid(lattice_type='sheet', thickness=-t, invert=True)` carves the
complementary labyrinth of the same surface — the documented way to split
a heat-exchanger core into two non-mixing fluid domains (see the comment in
`Lattice.__init__`, fluidform/infills.py).

`Lattice.SDF` honoured it on the CPU, but `Scene.sync_objects_to_gpu` packed
lattice params as `(period, thickness, lattice_type, coord_type)` with no
invert flag, for both the main and the CSG aux slot. The GPU's analytic
lattice branches therefore always evaluated the non-inverted side, so an
inverted and a non-inverted sheet lattice rendered as the *same* shape.

That packing went with the type-id dispatch (plan step 5): the renderer draws
each object's IR (`to_ir()`) on WGSL. This test samples every object the way
the renderer does (its IR compiled to WGSL) and checks that:

  * an inverted and a non-inverted sheet lattice are disjoint and both
    non-empty, standalone (main slot) and as a Box ∩ lattice CSG operand
    (aux slot), for several TPMS types; and
  * the GPU inside/outside classification agrees with NumPy (`obj.evaluate`).

Usage
-----
    python Tests/test_lattice_invert_gpu.py
    python -m pytest Tests/test_lattice_invert_gpu.py -v
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform.infills import Gyroid, SchwarzD, SchwarzP
from fluidform.primitives import Box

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


_N = 4000
_HALF = 9.0  # sample cube half-extent; the Box container matches it
_PERIOD = 8.0
_LEVEL = 0.2  # sheet thickness -_LEVEL leaves a wall of |val| <= _LEVEL

_rng = np.random.default_rng(0)
# Keep samples 0.25 inside the box so the Box ∩ lattice case isn't
# classifying points on the container's own boundary.
_PTS = _rng.uniform(-_HALF + 0.25, _HALF - 0.25, size=(_N, 3)).astype(np.float32)



def _gpu(obj):
    from fluidform.ir import wgsl_run
    return wgsl_run.compile(obj.to_ir()).evaluate(_PTS)


def _lattice(cls, invert):
    return cls(period=_PERIOD, thickness=-_LEVEL, lattice_type='sheet', invert=invert)


def _check_pair(label, make_pair):
    """make_pair() -> (non_inverted_obj, inverted_obj), fresh instances."""
    plain, inv = make_pair()
    cpu_plain = plain.evaluate(_PTS) < 0.0
    cpu_inv = inv.evaluate(_PTS) < 0.0
    gpu_plain = _gpu(plain) < 0.0
    gpu_inv = _gpu(inv) < 0.0

    overlap = int(np.sum(gpu_plain & gpu_inv))
    _assert(gpu_plain.any() and gpu_inv.any(),
            f"{label}: both labyrinths non-empty on the GPU path",
            f"plain={gpu_plain.sum()} inverted={gpu_inv.sum()}")
    _assert(overlap == 0,
            f"{label}: inverted and non-inverted domains are disjoint on the GPU path",
            f"{overlap}/{_N} sample points inside both")
    for name, gpu, cpu in (("non-inverted", gpu_plain, cpu_plain),
                           ("inverted", gpu_inv, cpu_inv)):
        mismatch = int(np.sum(gpu != cpu))
        # A handful of points can land within float noise of the surface.
        _assert(mismatch <= _N // 500,
                f"{label}: {name} GPU classification matches NumPy",
                f"{mismatch}/{_N} points disagree")


def test_main_slot():
    print("\n[test_main_slot] standalone sheet lattices")
    for cls in (Gyroid, SchwarzP, SchwarzD):
        _check_pair(cls.__name__, lambda cls=cls: (_lattice(cls, False), _lattice(cls, True)))


def test_aux_slot():
    print("\n[test_aux_slot] Box ∩ sheet lattice (lattice as CSG operand)")

    def box():
        return Box(center=ti.Vector([0.0, 0.0, 0.0]),
                   bounds=ti.Vector([_HALF, _HALF, _HALF]))

    for cls in (Gyroid, SchwarzP):
        _check_pair(f"Box ∩ {cls.__name__}", lambda cls=cls: (
            box().intersection(_lattice(cls, False), k=0.0),
            box().intersection(_lattice(cls, True), k=0.0)))


def main() -> int:
    from fluidform.ir import wgsl_run
    if not wgsl_run.available():
        print("SKIP: no wgpu adapter")
        return 0
    test_main_slot()
    test_aux_slot()

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} test(s) failed:")
        for f in _failures:
            print(f"  - {f}")
        return 1
    print("All tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
