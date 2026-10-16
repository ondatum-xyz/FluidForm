#!/usr/bin/env python3
"""
test_issue176_scene_theme_roundtrip.py — Issue #176 regression: save_scene /
load_scene keep the theme, background and lights.

Background
----------
save_scene read the background from scene.uniforms, which hold zeros until
the first render syncs them. A scene saved straight after building wrote
background [0, 0, 0], use_gradient false and no theme, so load_scene rebuilt
it black and darker. It now saves the theme by name, use_gradient, and a
background only when one was set explicitly. Files written before the fix
(zeros, no theme) load with the default look.

Checks
------
1  Default (Classic) scene: theme, gradient, theme background and lights
   all come back
2  Non-default theme ("Golden Hour") comes back
3  An explicit background colour and use_gradient=False come back
4  A pre-#176 file (background zeros, no theme) loads with the Classic look

Usage
-----
    python Tests/test_issue176_scene_theme_roundtrip.py
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR)

from fluidform.primitives import Sphere
from fluidform.scene_io import load_scene, save_scene
from fluidform.scene_renderer import Scene

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

_failures: list[str] = []
_TMP = tempfile.mkdtemp()


def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _scene(**kw):
    return Scene(headless=True, res=(32, 32),
                 objects=[Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=1.0)], **kw)


def _look(s):
    """What the theme/background/lights settings resolve to."""
    lights = [(s.lights[i].pos.to_numpy(), s.lights[i].color.to_numpy(),
               float(s.lights[i].intensity), int(s.lights[i].type)) for i in range(s.num_lights)]
    return s.current_theme, np.asarray(list(s.active_theme_bg)), bool(s.use_gradient), lights


def _same(a, b):
    ta, bga, ga, la = a
    tb, bgb, gb, lb = b
    lights_ok = all(np.allclose(x[0], y[0]) and np.allclose(x[1], y[1]) and abs(x[2] - y[2]) < 1e-6
                    and x[3] == y[3] for x, y in zip(la, lb))
    return ta == tb and np.allclose(bga, bgb) and ga == gb and lights_ok


def _roundtrip(s, name):
    path = os.path.join(_TMP, name)
    save_scene(s, path)
    return load_scene(path, headless=True), json.load(open(path))


def test_default():
    print("\n[1 default (Classic) scene]")
    s = _scene()
    r, data = _roundtrip(s, "default.json")
    _assert(data["settings"].get("theme") == "Classic", "file records the theme", f"{data['settings']}")
    _assert("background_color" not in data["settings"], "no background override written",
            f"{data['settings']}")
    _assert(_same(_look(s), _look(r)), "theme, background, gradient and lights round-trip",
            f"{_look(s)[:3]} vs {_look(r)[:3]}")


def test_other_theme():
    print("\n[2 Golden Hour theme]")
    s = _scene(theme="Golden Hour")
    r, _ = _roundtrip(s, "golden.json")
    _assert(r.current_theme == "Golden Hour", "theme comes back", r.current_theme)
    _assert(_same(_look(s), _look(r)), "its background and lights come back")


def test_explicit_background():
    print("\n[3 explicit background, no gradient]")
    s = _scene(background_color=[0.1, 0.2, 0.3], use_gradient=False)
    r, data = _roundtrip(s, "bg.json")
    _assert(np.allclose(data["settings"]["background_color"], [0.1, 0.2, 0.3]),
            "background override written")
    _assert(np.allclose(list(r.active_theme_bg), [0.1, 0.2, 0.3]) and r.use_gradient is False,
            "background and use_gradient come back", f"{list(r.active_theme_bg)}, {r.use_gradient}")


def test_old_file():
    print("\n[4 file written before #176]")
    s = _scene()
    path = os.path.join(_TMP, "old.json")
    save_scene(s, path)
    data = json.load(open(path))
    data["settings"] = {"background_color": [0, 0, 0], "use_gradient": False}   # the old output
    json.dump(data, open(path, "w"))
    r = load_scene(path, headless=True)
    _assert(_same(_look(s), _look(r)), "loads with the default Classic look, not black",
            f"{_look(r)[:3]}")


def main() -> int:
    test_default()
    test_other_theme()
    test_explicit_background()
    test_old_file()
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
