"""Smoke-run every user example headlessly.

Each example runs in its own subprocess with `Scene` patched so that no
window opens: the Scene is forced headless at a small resolution, a stub
window reports `running` for a few frames, and `start()` / `show()` /
camera input become precompile + render. An example passes if it builds its
scene, compiles, and renders those frames without raising.

    python Tests/run_examples_headless.py                 # all examples
    python Tests/run_examples_headless.py Examples/Basic/example_noise.py
"""

import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
TIERS = ("Basic", "Advanced", "Features")
FRAMES = 3

_CHILD = r"""
import os, runpy, sys
sys.path.insert(0, os.getcwd())
import fluidform.scene_renderer as SR

FRAMES = int(os.environ["FF_SMOKE_FRAMES"])

class _StubWindow:
    def __init__(self):
        self._n = 0
    @property
    def running(self):
        self._n += 1
        return self._n <= FRAMES + 1
    @running.setter
    def running(self, value):
        if not value:
            self._n = FRAMES + 1
    def get_events(self, *a, **k):
        return []
    def get_event(self, *a, **k):
        return False
    def is_pressed(self, *a, **k):
        return False
    def get_cursor_pos(self):
        return (0.5, 0.5)
    def __getattr__(self, name):
        # Taichi's data_oriented probes dunder/underscore attrs to spot kernels.
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: None

_orig_init = SR.Scene.__init__
def _init(self, *a, **k):
    k["headless"] = True
    k["show_controls"] = False
    k["res"] = (160, 90)
    _orig_init(self, *a, **k)
    self.window = _StubWindow()
SR.Scene.__init__ = _init

def _start(self):
    self.precompile()
    for _ in range(FRAMES):
        self.render()
SR.Scene.start = _start
SR.Scene.show = lambda self, *a, **k: None
SR.Camera.update = lambda self, *a, **k: None
import fluidform.voxelizer as VX
VX.SceneVoxelizer.show = lambda self, *a, **k: None    # its own window, open until closed

sys.argv = [sys.argv[1]]
runpy.run_path(sys.argv[0], run_name="__main__")
print("SMOKE_OK")
"""


def discover():
    files = []
    for tier in TIERS:
        d = REPO / "Examples" / tier
        if d.is_dir():
            files += sorted(d.glob("*.py"))
    return files


def run(path, timeout):
    env = dict(os.environ, FF_SMOKE_FRAMES=str(FRAMES), MPLBACKEND="Agg")
    t0 = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, "-c", _CHILD, str(path)], cwd=REPO,
                           env=env, capture_output=True, text=True, timeout=timeout)
        ok = p.returncode == 0 and "SMOKE_OK" in p.stdout
        tail = (p.stdout + p.stderr).strip().splitlines()[-15:]
    except subprocess.TimeoutExpired:
        ok, tail = False, [f"timed out after {timeout}s"]
    return ok, time.perf_counter() - t0, tail


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    timeout = 900
    paths = [Path(a).resolve() for a in args] or discover()
    failed = 0
    for path in paths:
        ok, dt, tail = run(path, timeout)
        print(f"{'PASS' if ok else 'FAIL'}  {dt:7.1f}s  {path.relative_to(REPO)}", flush=True)
        if not ok:
            failed += 1
            print("      " + "\n      ".join(tail), flush=True)
    print(f"\n{len(paths) - failed}/{len(paths)} examples passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
