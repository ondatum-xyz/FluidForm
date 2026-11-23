#!/usr/bin/env python3
"""
test_version_banner.py — FluidForm declares its version on start-up.

Every Scene logs ``[FluidForm] <version_banner()>`` (INFO, ``fluidform``
logger) once per process (a windowed one under the ASCII start-up banner), and the
loading card draws ``v<version>`` beside the wordmark. This pins the
banner's content, the console line, and that the card renders with the tag.

Usage
-----
    python Tests/test_version_banner.py
"""

import io
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import fluidform
from fluidform.scene_renderer import version_banner
from fluidform.controls import loading, text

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


def test_banner_names_versions_and_backend():
    print("\n[test_banner_names_versions_and_backend]")
    line = version_banner()
    _assert(line.startswith(f"FluidForm {fluidform.__version__} · "),
            "banner names the FluidForm version", line)
    try:
        from importlib.metadata import version
        want = f"wgpu {version('wgpu')}"
    except Exception:  # noqa: BLE001 (not installed)
        want = "wgpu not installed"
    _assert(line.endswith(want), "banner names the renderer (wgpu and its version)", line)
    _assert("Taichi" not in line, "banner no longer names Taichi", line)


def test_headless_scene_declares_version_once():
    print("\n[test_headless_scene_declares_version_once]")
    from fluidform.scene_renderer import Scene
    out = io.StringIO()
    handler = logging.StreamHandler(out)
    log = logging.getLogger("fluidform")
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        Scene(headless=True, res=(32, 32))
        Scene(headless=True, res=(32, 32))
    finally:
        log.removeHandler(handler)
    lines = [l for l in out.getvalue().splitlines() if l == f"[FluidForm] {version_banner()}"]
    _assert(len(lines) == 1, "headless Scenes log the version line once per process",
            f"printed {len(lines)} times")


def test_loading_card_renders_with_version():
    print("\n[test_loading_card_renders_with_version]")
    frame = loading.render((640, 360), text.Fonts(), [{"message": "Direct kernel"}], elapsed=1.0)
    _assert(frame.shape == (640, 360), "loading card renders", f"shape {frame.shape}")
    _assert(loading.__version__ == fluidform.__version__,
            "loading card uses fluidform.__version__")


def main() -> int:
    test_banner_names_versions_and_backend()
    test_headless_scene_declares_version_once()
    test_loading_card_renders_with_version()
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
