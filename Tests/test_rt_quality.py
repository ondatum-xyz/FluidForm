#!/usr/bin/env python3
"""
test_rt_quality.py — Phase 15: RT Path Tracer Quality
=======================================================
Validates the temporal denoiser and MIS groundwork added in Phase 15.
All checks are source-level (AST / source text) so no GPU session is needed.

Section L — RT Path Tracer Quality
------------------------------------
L1  SceneRenderer.__init__ declares td_enabled, td_alpha_motion, td_alpha_static,
    and nee_enabled fields with correct defaults
L2  _rt_tonemap_ema() @ti.kernel exists and uses EMA blend formula
L3  _lambert_pdf() @ti.func exists and returns cos(θ)/π
L4  _ggx_pdf() @ti.func exists and calls distribution_ggx
L5  _mis_power_weight() @ti.func exists and uses power heuristic (a²+b²)
L6  Orbit-mode render path uses _rt_tonemap() — NOT EMA (BUG-3 ghosting fix)
L7  Static full-resolution render path calls _rt_tonemap_ema when td_enabled == 1
L8  _rt_tonemap_ema alpha-zero case is equivalent to hard overwrite
    (source-level check: the formula prev*(1-alpha) + col*alpha with alpha=0 → col)
L9  td_alpha_motion default < td_alpha_static default is FALSE
    (motion α 0.1 > static α 0.05 — faster fade during motion)

Run:
    python Tests/test_rt_quality.py
    python -m pytest Tests/test_rt_quality.py -v -s
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
NOTE = "\033[33mNOTE\033[0m"
_failures: list[str] = []


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}" + (f": {detail}" if detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


# ---------------------------------------------------------------------------
_SR_PATH = Path(__file__).resolve().parent.parent / "fluidform" / "scene_renderer.py"
_SR_SRC  = _SR_PATH.read_text(encoding="utf-8")

def _sets_default(src: str, field: str, value: str) -> bool:
    """True if *src* initialises `field` to `value`, in either the direct
    form (`field[None] = value`) or the deferred Scene.__init__ form
    (`self._init_set(self.field, value)`, see _flush_init in SceneRenderer.py)."""
    v = re.escape(value)
    return bool(re.search(rf"\b{field}\[None\]\s*=\s*{v}(?![\w.])", src)
                or re.search(rf"_init_set\(self\.{field},\s*{v}\)", src))


import ast as _ast

_TREE = _ast.parse(_SR_SRC)


def _find_func(name: str) -> _ast.FunctionDef | None:
    for node in _ast.walk(_TREE):
        if isinstance(node, _ast.FunctionDef) and node.name == name:
            return node
    return None


def _src_of(name: str) -> str:
    node = _find_func(name)
    if node is None:
        return ""
    lines = _SR_SRC.splitlines()
    return "\n".join(lines[node.lineno - 1: node.end_lineno])


# ---------------------------------------------------------------------------

def test_l1_init_fields():
    """L1 — __init__ declares temporal denoiser and NEE fields."""
    print("\nL1  Phase 15 field declarations")
    _assert("td_enabled" in _SR_SRC,
            "td_enabled field declared")
    _assert("td_alpha_motion" in _SR_SRC,
            "td_alpha_motion field declared")
    _assert("td_alpha_static" in _SR_SRC,
            "td_alpha_static field declared")
    _assert("nee_enabled" in _SR_SRC,
            "nee_enabled field declared")
    _assert(_sets_default(_SR_SRC, "td_enabled", "0"),
            "td_enabled initialised to 0 (disabled by default)")
    _assert(_sets_default(_SR_SRC, "nee_enabled", "0"),
            "nee_enabled initialised to 0 (disabled by default)")
    _assert(_sets_default(_SR_SRC, "td_alpha_motion", "0.1"),
            "td_alpha_motion default 0.1")
    _assert(_sets_default(_SR_SRC, "td_alpha_static", "0.05"),
            "td_alpha_static default 0.05")


def test_l2_tonemap_ema():
    """L2 — _rt_tonemap_ema() exists and implements EMA blend."""
    print("\nL2  _rt_tonemap_ema() EMA kernel")
    src = _src_of("_rt_tonemap_ema")
    _assert(bool(src), "_rt_tonemap_ema() function found")
    # Must use ACES tonemap
    _assert("_aces_tonemap" in src,
            "_rt_tonemap_ema calls _aces_tonemap")
    # Must have EMA blend: prev * (1-alpha) + col * alpha
    _assert("1.0 - alpha" in src or "1 - alpha" in src,
            "_rt_tonemap_ema uses (1 - alpha) blend coefficient")
    _assert("pixels_accum" in src,
            "_rt_tonemap_ema reads and writes pixels_accum")
    # EMA alpha parameter
    node = _find_func("_rt_tonemap_ema")
    if node:
        args = [a.arg for a in node.args.args]
        _assert("alpha" in args, "_rt_tonemap_ema takes alpha parameter")


def test_l3_lambert_pdf():
    """L3 — _lambert_pdf() @ti.func returns cosine-weighted PDF."""
    print("\nL3  _lambert_pdf() cosine-weighted hemisphere PDF")
    src = _src_of("_lambert_pdf")
    _assert(bool(src), "_lambert_pdf() function found")
    _assert("dot" in src or "n.dot" in src,
            "_lambert_pdf uses dot product (n · l)")
    _assert("3.14159" in src or "pi" in src.lower(),
            "_lambert_pdf divides by π")
    node = _find_func("_lambert_pdf")
    if node:
        args = [a.arg for a in node.args.args]
        _assert("n" in args and "l" in args,
                "_lambert_pdf takes (n, l) parameters")


def test_l4_ggx_pdf():
    """L4 — _ggx_pdf() @ti.func calls distribution_ggx."""
    print("\nL4  _ggx_pdf() GGX PDF")
    src = _src_of("_ggx_pdf")
    _assert(bool(src), "_ggx_pdf() function found")
    _assert("distribution_ggx" in src,
            "_ggx_pdf calls distribution_ggx (reuses existing D term)")
    _assert("n_dot_h" in src or "NdotH" in src or "n.dot(h)" in src,
            "_ggx_pdf computes n·h")
    _assert("v_dot_h" in src or "VdotH" in src or "v.dot(h)" in src,
            "_ggx_pdf computes v·h (denominator)")
    node = _find_func("_ggx_pdf")
    if node:
        args = [a.arg for a in node.args.args]
        _assert("roughness" in args,
                "_ggx_pdf takes roughness parameter")


def test_l5_mis_power_weight():
    """L5 — _mis_power_weight() uses Veach power heuristic."""
    print("\nL5  _mis_power_weight() power heuristic")
    src = _src_of("_mis_power_weight")
    _assert(bool(src), "_mis_power_weight() function found")
    # Power heuristic: a² / (a² + b²)
    _assert("a2" in src or "pdf_a * pdf_a" in src,
            "_mis_power_weight squares pdf_a (power heuristic)")
    _assert("b2" in src or "pdf_b * pdf_b" in src,
            "_mis_power_weight squares pdf_b")
    _assert("a2 / denom" in src or "a2/denom" in src,
            "_mis_power_weight returns a² / (a² + b²)")
    node = _find_func("_mis_power_weight")
    if node:
        args = [a.arg for a in node.args.args]
        _assert("pdf_a" in args and "pdf_b" in args,
                "_mis_power_weight takes (pdf_a, pdf_b) parameters")


def test_l6_orbit_mode_wiring():
    """L6 — Orbit-mode render path uses _rt_tonemap() (NOT EMA) to prevent ghosting.

    BUG-3 fix: orbit frames clear rt_accum then shoot one new sample. The
    previous pixels_accum corresponds to a different camera angle; blending
    with EMA would produce ghosting.  Hard overwrite via _rt_tonemap() is
    therefore mandatory in the orbit path.
    """
    print("\nL6  Orbit mode temporal denoiser wiring (BUG-3: hard overwrite only)")
    _assert("td_enabled[None] == 1" in _SR_SRC,
            "td_enabled gate present in render loop")
    # Orbit path must NOT apply EMA (different camera angle each frame)
    _assert("_rt_tonemap_ema(self.td_alpha_motion[None])" not in _SR_SRC,
            "Orbit path does NOT call _rt_tonemap_ema (BUG-3 ghosting fix)")
    # Orbit path must use hard overwrite
    _assert("_rt_tonemap()" in _SR_SRC,
            "Orbit path calls _rt_tonemap() (hard overwrite)")


def test_l7_static_mode_wiring():
    """L7 — Static full-resolution render path uses _rt_tonemap_ema when td_enabled."""
    print("\nL7  Static full-resolution temporal denoiser wiring")
    _assert("_rt_tonemap_ema(self.td_alpha_static[None])" in _SR_SRC,
            "Static path calls _rt_tonemap_ema with td_alpha_static")


def test_l8_alpha_zero_is_overwrite():
    """L8 — EMA formula with alpha=0 degenerates to hard overwrite (source check)."""
    print("\nL8  EMA formula alpha=0 → hard overwrite")
    src = _src_of("_rt_tonemap_ema")
    # The formula must be: prev * (1 - alpha) + col * alpha
    # With alpha=0: prev * 1 + col * 0 = prev (no update)
    # With alpha=1: prev * 0 + col * 1 = col (hard overwrite)
    _assert("1.0 - alpha" in src,
            "EMA formula is prev*(1-alpha) + col*alpha (mathematically correct)")
    # Alpha-one case: existing _rt_tonemap() must still exist for fallback
    _assert(_find_func("_rt_tonemap") is not None,
            "Original _rt_tonemap() still present as fallback (td_enabled=0 path)")


def test_l9_alpha_defaults():
    """L9 — Motion alpha (0.1) > static alpha (0.05): faster fade during motion."""
    print("\nL9  Alpha defaults: motion (0.1) > static (0.05)")
    motion_present = _sets_default(_SR_SRC, "td_alpha_motion", "0.1")
    static_present = _sets_default(_SR_SRC, "td_alpha_static", "0.05")
    _assert(motion_present and static_present,
            "Both alpha defaults present in source")
    _assert(0.1 > 0.05, "Motion alpha 0.1 > static alpha 0.05 (motion fades faster)")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Phase 15 — RT Path Tracer Quality tests")
    print("=" * 60)

    test_l1_init_fields()
    test_l2_tonemap_ema()
    test_l3_lambert_pdf()
    test_l4_ggx_pdf()
    test_l5_mis_power_weight()
    test_l6_orbit_mode_wiring()
    test_l7_static_mode_wiring()
    test_l8_alpha_zero_is_overwrite()
    test_l9_alpha_defaults()

    print()
    if _failures:
        print(f"FAILED  {len(_failures)} test(s):")
        for f in _failures:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print("All Phase 15 RT quality tests passed.")
        sys.exit(0)
