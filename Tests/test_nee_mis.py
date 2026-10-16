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
import re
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


_SR_PATH = Path(__file__).resolve().parent.parent / "fluidform" / "scene_renderer.py"
_SR_SRC  = _SR_PATH.read_text(encoding="utf-8")

def _sets_default(src: str, field: str, value: str) -> bool:
    """True if *src* initialises `field` to `value`, in either the direct
    form (`field[None] = value`) or the deferred Scene.__init__ form
    (`self._init_set(self.field, value)`, see _flush_init in SceneRenderer.py)."""
    v = re.escape(value)
    return bool(re.search(rf"\b{field}\[None\]\s*=\s*{v}(?![\w.])", src)
                or re.search(rf"_init_set\(self\.{field},\s*{v}\)", src))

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


def _nee_gate_pos(src: str) -> int:
    """Index of the `== 1` gate on nee_enabled inside *src*, or -1.

    Accepts the direct form (`if self.nee_enabled[None] == 1:`) and the
    hoisted form render_raytrace_sample uses since issue #41, where the flag
    is read once per frame into a local (`nee_on = self.nee_enabled[None]`)
    and the loop tests that local (`if nee_on == 1:`).
    """
    direct = src.find("nee_enabled[None] == 1")
    if direct != -1:
        return direct
    m = re.search(r"(\w+)\s*=\s*self\.nee_enabled\[None\]", src)
    if m is None:
        return -1
    gate = re.search(rf"if\s+{re.escape(m.group(1))}\s*==\s*1\s*:", src[m.end():])
    return -1 if gate is None else m.end() + gate.start()


# ---------------------------------------------------------------------------

def test_m1_nee_field():
    """M1 — nee_enabled field exists and defaults to 0."""
    print("\nM1  nee_enabled field")
    _assert("nee_enabled" in _SR_SRC,
            "nee_enabled field present in SceneRenderer")
    _assert(_sets_default(_SR_SRC, "nee_enabled", "0"),
            "nee_enabled initialised to 0 (MIS off by default)")


def test_m2_nee_gate_in_rt_kernel():
    """M2 — render_raytrace_sample gates MIS on nee_enabled == 1."""
    print("\nM2  MIS gate in render_raytrace_sample")
    src = _src_of("render_raytrace_sample")
    _assert(bool(src), "render_raytrace_sample function found")
    _assert(_nee_gate_pos(src) != -1,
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
    # The MIS weight must sit behind the gate, so the disabled path never
    # computes it: the gate has to come before the _mis_power_weight call.
    gate = _nee_gate_pos(src)
    mis = src.find("_mis_power_weight(")
    _assert(gate != -1 and mis > gate,
            "nee_enabled gate exists so disabled path has no overhead",
            f"gate at {gate}, _mis_power_weight at {mis}")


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
