#!/usr/bin/env python3
"""
test_issue150_rocket_engine.py — Issue #150: one rocket engine example
==========================================================================
advanced_rocket_engine.py and example_injector_head.py were two halves of
one engine, shown apart. They are now one example: an injector head bolted
to a regeneratively cooled chamber, quarter-sectioned. These probe the
geometry at points whose answer is known from the dimensions.

1  The chamber: the liner is solid at the throat, the bore is open, the
   gyroid jacket is part solid, part open, and denser at the throat
2  The injector head: the fuel plenum and oxidiser dome are open, each of
   the 19 elements has a post with a bore and a fuel annulus around it
3  The cutaway removes the x > 0, z > 0 quadrant and keeps the rest; the
   exploded view lifts the head
4  The assembly: one object per part, and Renders/generate_rocket_engine_render.py
   builds its scene from build_engine() and renders a frame

Run:
    python Tests/run_tests.py issue150_rocket_engine
    python Tests/test_issue150_rocket_engine.py
"""

import math
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "Examples", "Advanced"))
sys.path.insert(0, os.path.join(ROOT, "Renders"))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

import advanced_rocket_engine as eng

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def sdf(obj, pts):
    """obj.SDF at each of pts (a list of xyz)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    out = ti.ndarray(ti.f32, shape=pts.shape[0])
    inp = ti.ndarray(ti.math.vec3, shape=pts.shape[0])
    inp.from_numpy(pts)

    @ti.kernel
    def k(a: ti.types.ndarray(dtype=ti.math.vec3, ndim=1), b: ti.types.ndarray(dtype=ti.f32, ndim=1)):
        for i in range(a.shape[0]):
            b[i] = obj.SDF(a[i])

    k(inp, out)
    return out.to_numpy()


def _by_name(objs):
    return {o.name: o for o in objs}


def _keep(x, y, z):
    """Move a point (x, y, z) given in the kept half to the side (-x)."""
    return (-abs(x), y, z)


OBJS, BV = eng.build_engine()
P = _by_name(OBJS)
CH, CL, HEAD = P["Thrust chamber"], P["Closeout and manifolds"], P["Injector head"]
TABLE, Y_THROAT = eng.wall_table()


def test_chamber():
    print("\n1  Chamber: liner, bore, graded jacket")
    r_t = eng.R_THROAT
    on_liner = (-(r_t + 0.5 * eng.LINER_T), Y_THROAT, 0.0)
    d = sdf(CH, [on_liner, (0.0, Y_THROAT, 0.0), (-(eng.R_CHAMBER - 3.0), -10.0, 0.0)])
    _assert(d[0] < 0.0, "liner solid at the throat", f"{d[0]:.3f}")
    _assert(d[1] > r_t - 0.5, "bore open on the axis at the throat", f"{d[1]:.3f}")
    _assert(d[2] > 0.0, "chamber bore open", f"{d[2]:.3f}")

    def jacket_fill(y, n=720):
        w = np.interp(-y, [-t[0] for t in TABLE], [t[1] for t in TABLE])
        r = w + eng.LINER_T + 0.5 * eng.JACKET_T
        pts = []
        for k in range(n):
            a = math.pi + 0.5 * math.pi * k / n      # in the kept quadrant (x<0, z<0)
            for dy in (-0.8, 0.0, 0.8):
                pts.append((r * math.cos(a), y + dy, r * math.sin(a)))
        return float(np.mean(sdf(CH, pts) < 0.0))

    at_throat = jacket_fill(Y_THROAT)
    far = jacket_fill(TABLE[-1][0] + 8.0)
    _assert(0.2 < at_throat < 0.95, "jacket at the throat is part lattice, part open", f"{at_throat:.2f}")
    _assert(0.05 < far < at_throat, "jacket is denser at the throat than near the exit",
            f"throat {at_throat:.2f}, exit {far:.2f}")
    skin = sdf(CL, [(-(eng.R_THROAT + eng.LINER_T + eng.JACKET_T + 0.5 * eng.CLOSEOUT_T), Y_THROAT, 0.0)])
    _assert(skin[0] < 0.0, "closeout solid over the jacket", f"{skin[0]:.3f}")


def test_head():
    print("\n2  Injector head: plenums and 19 elements")
    fuel_y = 0.5 * sum(eng.FUEL_PLENUM)
    ox_y = 0.5 * sum(eng.OX_DOME)
    # A point in each plenum, clear of the posts (between the rings).
    r_gap = 12.0
    a = math.radians(200.0)
    d = sdf(HEAD, [(r_gap * math.cos(a), fuel_y, r_gap * math.sin(a)),
                   (r_gap * math.cos(a), ox_y, r_gap * math.sin(a)),
                   (-(eng.HEAD_R - 1.5), fuel_y, -8.0)])  # wall point clear of the fuel inlet bore
    _assert(d[0] > 0.0, "fuel plenum open", f"{d[0]:.3f}")
    _assert(d[1] > 0.0, "oxidiser dome open", f"{d[1]:.3f}")
    _assert(d[2] < 0.0, "body wall solid", f"{d[2]:.3f}")

    centres = [(0.0, 0.0)]
    for n, rr in eng.ELEMENT_RINGS:
        centres += [(rr * math.cos(2 * math.pi * k / n), rr * math.sin(2 * math.pi * k / n)) for k in range(n)]
    _assert(len(centres) == 19, "19 elements", f"{len(centres)}")
    # Elements clear of both cut planes (the cut leaves the rest open by design).
    kept = [(x, z) for x, z in centres if x < -2.5 or z < -2.5]
    post = 0.5 * (eng.POST_R_IN + eng.POST_R_OUT)
    ann = eng.POST_R_OUT + 0.5 * eng.FUEL_GAP
    pts = []
    for x, z in kept:                                     # probes offset to -x: the kept side
        pts += [(x - post, 2.0, z),                       # post wall in the face plate
                (x, 2.0, z),                              # its bore
                (x - ann, 2.0, z),                        # the fuel annulus
                (x, 0.5 * sum(eng.MID_PLATE), z)]         # bore through the mid plate
    d = sdf(HEAD, pts).reshape(-1, 4)
    _assert(np.all(d[:, 0] < 0.0), "every kept post is solid", f"{d[:, 0].max():.3f}")
    _assert(np.all(d[:, 1] > 0.0), "every post has a bore", f"{d[:, 1].min():.3f}")
    _assert(np.all(d[:, 2] > 0.0), "every element has a fuel annulus", f"{d[:, 2].min():.3f}")
    _assert(np.all(d[:, 3] > 0.0), "every bore runs through the mid plate", f"{d[:, 3].min():.3f}")


def test_cut_and_exploded():
    print("\n3  Cutaway and exploded view")
    y = eng.FLANGE_T * 0.5
    r = 0.5 * (eng.HEAD_R + eng.FLANGE_R)
    removed = (r * math.cos(math.radians(45)), y, r * math.sin(math.radians(45)))
    kept = (r * math.cos(math.radians(225)), y, r * math.sin(math.radians(225)))
    d = sdf(HEAD, [removed, kept])
    _assert(d[0] > 0.0 and d[1] < 0.0, "head flange cut in the +x+z quadrant only",
            f"{d[0]:.3f} / {d[1]:.3f}")
    d = sdf(CH, [(-(eng.R_THROAT + 0.6), Y_THROAT, 0.0), (eng.R_THROAT + 0.6, Y_THROAT, 0.1)])
    _assert(d[0] < 0.0 and d[1] > 0.0, "liner cut in the same quadrant", f"{d[0]:.3f} / {d[1]:.3f}")
    uncut, _ = eng.build_engine(cut=False)
    d = sdf(_by_name(uncut)["Injector head"], [removed])
    _assert(d[0] < 0.0, "cut=False keeps the quadrant", f"{d[0]:.3f}")

    ex, bv_ex = eng.build_engine(exploded=True)
    h = _by_name(ex)["Injector head"]
    d = sdf(h, [kept, (kept[0], kept[1] + eng.EXPLODE, kept[2])])
    _assert(d[0] > 0.0 and d[1] < 0.0, "exploded head is lifted by EXPLODE", f"{d[0]:.3f} / {d[1]:.3f}")
    _assert(float(bv_ex.size_val[1]) > float(BV.size_val[1]), "build volume grows to fit it")


def test_assembly_and_render():
    print("\n4  Assembly and render script")
    names = [o.name for o in OBJS]
    _assert(len(OBJS) <= 12, "a dozen objects or fewer", f"{len(OBJS)}: {names}")
    _assert(sum(1 for o in OBJS if type(o).__name__ == "Thread") == 4, "four Thread fittings")
    import generate_rocket_engine_render as gr
    scene, cam_pos, cam_target = gr.build_scene((96, 64))
    px = gr.render_frame(scene, cam_pos, cam_target, samples=4)
    bg = px[0, 0]
    frac = float(np.mean(np.abs(px - bg).sum(axis=-1) > 0.05))
    _assert(px.shape == (64, 96, 3), "render script produces a frame", f"{px.shape}")
    _assert(0.1 < frac < 0.9, "the engine fills a sensible part of it", f"{frac:.2f}")


if __name__ == "__main__":
    test_chamber()
    test_head()
    test_cut_and_exploded()
    test_assembly_and_render()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failure(s)'}")
    sys.exit(1 if _failures else 0)
