#!/usr/bin/env python3
"""
test_issue94_snode_tree_budget.py — Issue #94 regression: grid-backed
primitives must cost ONE Taichi SNode tree per instance.

Background
----------
Metal binds one buffer per SNode tree that a kernel actually references and
caps compute-kernel bindings at 31 (indices 0-30). `evaluate_primitive`'s
type_id=33 branch ti.static-unrolls over every grid-backed object, so a
single scene-sampling kernel references all of their fields at once and
their distinct trees all count against that one budget. Past it,
compilation fails inside generated Metal source with "'buffer' attribute
parameter is out of bounds: must be between 0 and 30" -- naming nothing in
this codebase.

The determinant is SNode TREES, not field count (the original issue assumed
fields). Taichi accumulates ti.field() calls into one pending FieldsBuilder
and materializes them as a single tree at the next kernel launch OR
Python-scope field access; from_numpy() and a bake kernel both count. So a
primitive allocating ten fields up front then baking costs one tree, while
one interleaving allocate/bake/allocate/bake costs one per round. Measured
directly: 100 fields in one batch compiles fine; 30 fields in 30 batches
does not.

Spline, Polyhedron and LineSegments each used to interleave (2, 2 and 3
trees per instance respectively) purely because their sdf_field/BVH
allocations sat next to their bakes rather than with their other
allocations. Reordering the allocations -- no behaviour change -- brought
all three to 1.

This test pins that: it asserts trees-per-instance rather than any Metal
behaviour, so it is meaningful on every backend (the tree accounting is
arch-independent; only the consequence of exceeding it is Metal-specific).

Usage
-----
    python Tests/test_issue94_snode_tree_budget.py
    python -m pytest Tests/test_issue94_snode_tree_budget.py -v
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.primitives import LineSegments, Polyhedron, Spline
from fluidform.scene_renderer import _grid_object_snode_trees

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list[str] = []

_prog = ti.lang.impl.get_runtime().prog

_CUBE = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
         [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _trees_per_instance(make, n=3):
    """Build `n` instances; return (trees_added / n, instances)."""
    before = _prog.get_snode_tree_size()
    objs = [make(i) for i in range(n)]
    return (_prog.get_snode_tree_size() - before) / n, objs


def test_grid_backed_primitives_cost_one_tree_each():
    print("\n[test_grid_backed_primitives_cost_one_tree_each]")
    cases = [
        ("Spline", lambda i: Spline(
            points=[[0.0, float(j), float(i)] for j in range(4)],
            radius=0.4, subdivisions=8, grid_res=16)),
        ("Polyhedron", lambda i: Polyhedron(
            points=[[c[0] + i, c[1], c[2]] for c in _CUBE], grid_res=16)),
        ("LineSegments", lambda i: LineSegments(
            vertices=[[0.0, 0.0, float(i)], [1.0, 0.0, float(i)], [1.0, 1.0, float(i)]],
            indices=[[0, 1], [1, 2]], thickness=0.05, grid_res=16)),
    ]
    for label, make in cases:
        per, _ = _trees_per_instance(make)
        # Was 2.0 / 2.0 / 3.0 respectively before the #94 reordering.
        _assert(per == 1.0, f"{label} costs exactly 1 SNode tree per instance",
                f"got {per} trees/instance")


def test_tree_counter_sees_grid_object_fields():
    print("\n[test_tree_counter_sees_grid_object_fields]")
    # _grid_object_snode_trees is what the Metal-budget warning is built on;
    # if it silently found nothing the guard would never fire.
    sp = Spline(points=[[0.0, float(j), 99.0] for j in range(4)],
                radius=0.4, subdivisions=8, grid_res=16)
    trees = _grid_object_snode_trees([sp])
    _assert(len(trees) == 1,
            "_grid_object_snode_trees reports exactly 1 tree for one Spline",
            f"got {trees}")
    _assert(len(_grid_object_snode_trees([])) == 0,
            "_grid_object_snode_trees is empty for no objects")


def main() -> int:
    test_grid_backed_primitives_cost_one_tree_each()
    test_tree_counter_sees_grid_object_fields()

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
