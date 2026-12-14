#!/usr/bin/env python3
"""
test_advanced_renders.py — the advanced examples' renders read as a set
======================================================================
Every Examples/Advanced script's render() is called with Scene.save_image
stubbed out (nothing is path traced), its builders run once and its printed
report skipped, and its scene checked:

S1  The contact sheet (Renders/generate_advanced_gallery.py) lists every
    advanced example, once
S2  Each render() stages its scene alike: 1600 x 1000 (800 x 500 with
    quick), the path tracer in full mode, a dark backdrop, no bounding box,
    floor or build volume

Run:
    python Tests/run_tests.py advanced_renders
    python Tests/test_advanced_renders.py
"""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "Examples" / "Basic"))
sys.path.insert(0, str(ROOT / "Examples" / "Advanced"))
sys.path.insert(0, str(ROOT / "Renders"))

from fluidform.scene_renderer import Scene  # noqa: E402

PASS, FAIL = "PASS", "FAIL"
_failures = []


def _assert(cond, label, detail=""):
    if cond:
        print(f"  {PASS}  {label}" + (f"  ({detail})" if detail else ""))
    else:
        _failures.append(label)
        print(f"  {FAIL}  {label}" + (f": {detail}" if detail else ""))


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ADVANCED = sorted(p.stem[len("example_"):] for p in (ROOT / "Examples" / "Advanced").glob("example_*.py"))


def test_sheet_lists_every_example():
    print("\nS1  The contact sheet")
    import generate_advanced_gallery as g
    names = [n for n, _ in g.EXAMPLES]
    _assert(sorted(names) == ADVANCED and len(set(names)) == len(names),
            "the sheet lists every advanced example once", f"{len(names)} of {len(ADVANCED)}")


def _cheapen(mod):
    """What render() spends its time on is not what this suite checks: each of the module's ``build*``
    functions runs once for both resolutions (the same arguments give the objects built the first
    time), and ``print_report`` prints nothing. The examples' own suites check the geometry and the
    report. (The manifold's render() alone took 76 s a call for its routing and fatigue report.)"""
    import inspect

    def once(fn):
        made = {}

        def cached(*a, **kw):
            key = repr((a, sorted(kw.items())))
            if key not in made:
                made[key] = fn(*a, **kw)
            return made[key]
        return cached

    for name, fn in list(vars(mod).items()):
        if inspect.isfunction(fn) and fn.__module__ == mod.__name__:
            if name.startswith("build"):
                setattr(mod, name, once(fn))
            elif name == "print_report":
                setattr(mod, name, lambda *a, **kw: None)


def _staging(mod, quick):
    seen = {}

    def fake_save(self, path, **kw):
        seen.update(res=tuple(self.res), mode=self.render_mode, bbox=self.show_bbox, floor=self.show_floor,
                    bv=self.build_volume, bg=tuple(self.background_color))

    orig = Scene.save_image
    Scene.save_image = fake_save
    try:
        mod.render("unused.png", quick=quick)
    finally:
        Scene.save_image = orig
    return seen


def test_render_staging():
    print("\nS2  Each render() stages its scene alike")
    for name in ADVANCED:
        mod = _load(ROOT / "Examples" / "Advanced" / f"example_{name}.py")
        if not hasattr(mod, "render"):
            _assert(False, f"{name}: has render(path, quick=False)")
            continue
        _cheapen(mod)
        for quick, res in ((False, (1600, 1000)), (True, (800, 500))):
            s = _staging(mod, quick)
            ok = (s.get("res") == res and s.get("mode") == "full" and not s.get("bbox", True)
                  and not s.get("floor", True) and s.get("bv") is None and max(s.get("bg", (1,))) < 0.1)
            _assert(ok, f"{name}{' --quick' if quick else ''}: {res[0]} x {res[1]}, full mode, dark, no box or floor",
                    "" if ok else str({k: v for k, v in s.items() if k != "bv"} | {"bv": s.get("bv") is not None}))


if __name__ == "__main__":
    for t in (test_sheet_lists_every_example, test_render_staging):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
