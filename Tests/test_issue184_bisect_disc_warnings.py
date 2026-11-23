#!/usr/bin/env python3
"""
test_issue184_bisect_disc_warnings.py — Issue #184 regression: building a
DiscSplittingSection raises no floating-point warnings.

Background
----------
`_bisect_disc` projected each region's points on its cut axis with
``Q @ ax``. Under numpy 2 on Apple Silicon, the Accelerate matmul raises
spurious divide/overflow/invalid flags there, so every DiscSplittingSection
(and TransitionSection, and the coral examples) printed three
RuntimeWarnings although the result was finite. The projection is now two
elementwise products.

Checks
------
* `_bisect_disc(levels)` for every allowed level (1..8) runs under
  ``warnings.simplefilter("error")``, returns finite offsets of the right
  shape, and each projection matches the matmul it replaced.
* A DiscSplittingSection builds under the same filter.

Usage
-----
    python Tests/test_issue184_bisect_disc_warnings.py
    python -m pytest Tests/test_issue184_bisect_disc_warnings.py -v
"""

import os
import sys
import warnings

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from fluidform import evolving_section as es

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


def test_bisect_disc_no_warnings():
    print("\n[_bisect_disc under warnings-as-errors]")
    for k in range(1, 9):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                d = es._bisect_disc(k)
            ok, why = True, ""
        except Warning as e:          # noqa: PERF203
            ok, why, d = False, f"{type(e).__name__}: {e}", None
        _assert(ok, f"levels={k}: no warning", why)
        if d is not None:
            _assert(d.shape == (2 ** k - 1, 2) and np.isfinite(d).all(),
                    f"levels={k}: {2 ** k - 1} finite child offsets", f"shape {d.shape}")


def test_projection_matches_matmul():
    # The elementwise projection is the matmul it replaced (to rounding).
    print("\n[projection = Q @ ax]")
    rng = np.random.default_rng(184)
    Q = rng.normal(size=(5000, 2))
    ax = rng.normal(size=2)
    with np.errstate(all="ignore"):
        ref = Q @ ax
    got = Q[:, 0] * ax[0] + Q[:, 1] * ax[1]
    _assert(np.allclose(got, ref, rtol=1e-14, atol=1e-14), "elementwise projection equals Q @ ax",
            f"max diff {np.abs(got - ref).max():.2e}")


def test_disc_section_builds_clean():
    print("\n[DiscSplittingSection under warnings-as-errors]")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sec = es.DiscSplittingSection(levels=6, radius=26.0)
        ok, why = True, ""
    except Warning as e:
        ok, why, sec = False, f"{type(e).__name__}: {e}", None
    _assert(ok, "DiscSplittingSection(levels=6) builds without a warning", why)
    if sec is not None:
        _assert(np.isfinite(sec.deltas).all(), "its layout is finite")


def main() -> int:
    test_bisect_disc_no_warnings()
    test_projection_matches_matmul()
    test_disc_section_builds_clean()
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
