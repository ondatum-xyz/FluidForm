"""Supersonic flow: air through a converging-diverging nozzle and out into still air.

Air at 12 bar and 600 K speeds up to the speed of sound at the throat and to about twice that at the
exit. It leaves a little above the pressure outside, so the jet swells and pinches in turn.
The half in front is cut away. It needs the flow solver, Streamwise:
https://github.com/ondatum-xyz/Streamwise

    python Examples/Features/example_nozzle_flow.py                    # the viewer
    python Examples/Features/example_nozzle_flow.py --render out.png   # a picture

The window's Flow tab changes what is drawn: Mach number, pressure or temperature. The solve comes first and takes under a minute on an Apple M4.
"""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from fluidform import Camera, RevolutionSolid, Scene  # noqa: E402
from fluidform.physics import flow  # noqa: E402

AIR = dict(Pc=12e5, Tc=600.0, W=28.97, gamma=1.4, Pa=101325.0, Tw=500.0)      # chamber, gas, outside, walls


def contour(rt=10.0, re=13.5, rc=22.0, bell=35.0, chamber=20.0, slope=30.0, lip=2.0):
    """The bore's wall from the chamber to the exit, mm: stations, throat at 0, and the radius at each."""
    a = np.radians(slope)
    t, s, q = np.linspace(-a, 0, 24), np.linspace(0, a, 16), np.linspace(0, 1, 60)[1:]
    x, r = 1.5 * rt * np.sin(t), rt + 1.5 * rt * (1 - np.cos(t))               # into the throat
    start = x[0] - (rc - 1.2 * rt * (1 - np.cos(a)) - r[0]) / np.tan(a) - 1.2 * rt * np.sin(a)
    end = np.tan(np.radians(lip)) * bell
    out = rt + (3 * (re - rt) - end) * q ** 2 + (end - 2 * (re - rt)) * q ** 3   # a bell, nearly straight at the lip
    return (np.r_[start - chamber, start + 1.2 * rt * np.sin(s), x, bell * q],
            np.r_[rc, rc - 1.2 * rt * (1 - np.cos(s)), r, out])


def solve(x, r):
    from streamwise import fitted
    with tempfile.TemporaryDirectory() as out:
        mesh = fitted.solve(out, x * 1e-3, r * 1e-3, across=20, yplus=40, refine=2, plume=5, **AIR)
        return fitted.Field(out, mesh, along="x")


def body(x, r, wall=5.0):
    """The metal round the bore, its axis along x."""
    outer = [(max(b + wall, 17.0), a) for a, b in zip(x[::-1], r[::-1])]
    part = RevolutionSolid([*zip(r, x), *outer], grid_res=224, orientation=(0, 0, -np.sqrt(0.5), np.sqrt(0.5)))
    part.color, part.material.roughness = (0.62, 0.65, 0.70), 0.4
    return part


def build_scene(**kw):
    x, r = contour()
    result = solve(x, r)
    print(result)
    mid, far = (42, 185) if kw.get("headless") else (-8, 300)         # in the window, clear of the panel
    scene = Scene(name="Nozzle", objects=[body(x, r)], camera=Camera(pos=(mid + 30, 40, far), target=(mid, 0, 0)), build_volume=None,
                  enable_slicing=True, **kw)
    scene.show_bbox = False
    cut = scene.slices[0]                                    # keep z <= 0: half the nozzle
    cut.data, cut.state, cut.visuals = (0.0, 0.0, 1.0, 0.0), 1, 0
    if kw.get("headless"):
        print(flow.show_slice(scene, result, "mach", at=0.0))
    else:
        view = flow.show_panel(scene, result, lines=False, slices=True, quantity="mach")
        view.at[2], view.cut = 0.0, True
        view.apply(scene)
    return scene


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--render" in args:
        path = args[args.index("--render") + 1]
        build_scene(headless=True, res=(1600, 900)).save_image(path, samples=96)
        print(f"  wrote {path}")
    else:
        build_scene(show_controls=True).start()
