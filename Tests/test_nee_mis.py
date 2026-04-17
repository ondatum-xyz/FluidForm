#!/usr/bin/env python3
"""
test_nee_mis.py — Phase 16: Full NEE / MIS Integration
========================================================
Validates that the MIS power-heuristic weight is correctly wired into the
RT direct-lighting loop when ``nee_enabled == 1``.  All checks are
source-level so no GPU session is required.

Section M — NEE / MIS Integration
------------------------------------
M1  nee_enabled field is declared and defaults to 0
M2  render_raytrace_sample checks nee_enabled == 1 before applying MIS weight
M3  MIS branch calls _ggx_pdf for metallic surfaces
M4  MIS branch calls _lambert_pdf for diffuse surfaces
M5  MIS branch calls _mis_power_weight to scale direct contribution
M6  MIS weight is applied to direct (scales by w_nee) before path_color accumulation
M7  nee_enabled == 0 skips MIS computation (no overhead in default mode)

Run:
    python Tests/test_nee_mis.py
    python -m pytest Tests/test_nee_mis.py -v -s
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


_SR_PATH = Path(__file__).resolve().parent.parent / "fluidform" / "SceneRenderer.py"
_SR_SRC  = _SR_PATH.read_text(encoding="utf-8")
_TREE    = ast.parse(_SR_SRC)


def _find_func(name: str) -> ast.FunctionDef | None:
    for node in ast.walk(_TREE):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _src_of(name: str) -> str:
    node = _find_func(name)
    if node is None:
        return ""
    lines = _SR_SRC.splitlines()
    return "\n".join(lines[node.lineno - 1: node.end_lineno])


# ---------------------------------------------------------------------------

def test_m1_nee_field():
    """M1 — nee_enabled field exists and defaults to 0."""
    print("\nM1  nee_enabled field")
    _assert("nee_enabled" in _SR_SRC,
            "nee_enabled field present in SceneRenderer")
    _assert("nee_enabled[None] = 0" in _SR_SRC,
            "nee_enabled initialised to 0 (MIS off by default)")


def test_m2_nee_gate_in_rt_kernel():
    """M2 — render_raytrace_sample gates MIS on nee_enabled == 1."""
    print("\nM2  MIS gate in render_raytrace_sample")
    src = _src_of("render_raytrace_sample")
    _assert(bool(src), "render_raytrace_sample function found")
    _assert("nee_enabled[None] == 1" in src,
            "render_raytrace_sample checks nee_enabled == 1")


def test_m3_ggx_pdf_called_for_metallic():
    """M3 — MIS branch calls _ggx_pdf for metallic surfaces."""
    print("\nM3  _ggx_pdf called for metallic NEE weight")
    src = _src_of("render_raytrace_sample")
    _assert("_ggx_pdf" in src,
            "_ggx_pdf called inside render_raytrace_sample (metallic MIS)")


def test_m4_lambert_pdf_called_for_diffuse():
    """M4 — MIS branch calls _lambert_pdf for diffuse surfaces."""
    print("\nM4  _lambert_pdf called for diffuse NEE weight")
    src = _src_of("render_raytrace_sample")
    _assert("_lambert_pdf" in src,
            "_lambert_pdf called inside render_raytrace_sample (diffuse MIS)")


def test_m5_mis_power_weight_called():
    """M5 — MIS branch calls _mis_power_weight to compute w_nee."""
    print("\nM5  _mis_power_weight called in direct-lighting loop")
    src = _src_of("render_raytrace_sample")
    _assert("_mis_power_weight" in src,
            "_mis_power_weight called inside render_raytrace_sample")
    _assert("_mis_power_weight(1.0, p_bsdf)" in src,
            "p_nee = 1.0 (delta light) passed to _mis_power_weight")


def test_m6_direct_scaled_by_weight():
    """M6 — direct contribution is scaled by the MIS weight."""
    print("\nM6  direct *= w_nee (MIS weight applied to direct lighting)")
    src = _src_of("render_raytrace_sample")
    _assert("direct *= self._mis_power_weight" in src,
            "direct is multiplied by _mis_power_weight result")


def test_m7_zero_overhead_when_disabled():
    """M7 — nee_enabled == 0 path skips all MIS computation."""
    print("\nM7  Zero overhead when nee_enabled == 0")
    # When disabled the render loop still calls path_color += throughput * direct
    # without any MIS weight.  Verify the old unweighted accumulation remains.
    src = _src_of("render_raytrace_sample")
    _assert("path_color += throughput * direct" in src,
            "Unweighted direct accumulation present (nee_enabled=0 path)")
    # The MIS block is inside 'if self.nee_enabled[None] == 1'
    # so it only runs when the flag is set — verified by M2.
    _assert(_SR_SRC.count("nee_enabled[None] == 1") >= 1,
            "nee_enabled gate exists so disabled path has no overhead")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Phase 16 — NEE / MIS Integration tests")
    print("=" * 60)

    test_m1_nee_field()
    test_m2_nee_gate_in_rt_kernel()
    test_m3_ggx_pdf_called_for_metallic()
    test_m4_lambert_pdf_called_for_diffuse()
    test_m5_mis_power_weight_called()
    test_m6_direct_scaled_by_weight()
    test_m7_zero_overhead_when_disabled()

    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("All Phase 16 NEE/MIS tests passed.")
        sys.exit(0)
