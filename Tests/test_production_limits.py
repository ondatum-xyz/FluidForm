"""
Tests/test_production_limits.py
===============================
Production limits (issue #221, ``fluidform.production``): each finish's
method limits, ``obj.check_production()`` and the part as made.

  L1  each method flags what it should on a part built to break the limits
      (overhang, thin fin, narrow slot, closed void, undercut) and nothing on a
      clean part; turning a limit off drops it
  L2  overhangs follow the angle and the build direction: a sphere on the
      plate is flagged below 45 degrees only; flipped upside down, the other
      faces are
  L3  a mill: the part as made keeps the design and adds only what the tool
      can't remove (undercut, slot, a pocket past ``max_depth``); the leftover
      grid reads positive at its box (no solid box in the render)
  L4  in a Scene: after a check the renderer's tree carries the as-made shape
      and the material the tints; a changed part, ``show=False`` and
      ``clear_production_check`` drop them; the design is unchanged
  L5  limits survive ``to_dict`` / ``finish_from_dict`` (a limit turned off
      stays off); bad limits are refused
  L6  ``optimise_for_production``: for each method the new part passes its
      check; the original is unchanged; a mill's part only adds material; a
      clean part comes back unchanged; ``orient=False`` keeps the direction;
      the repairs are what they say (thicker fin, open slot, drain holes)

Run standalone:
    python Tests/test_production_limits.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform import Box, Cylinder, FDMFinish, MachinedFinish, PowderBedFinish, ResinFinish, Scene, Sphere
from fluidform.finishes import finish_from_dict
from fluidform.ir import analysis, numpy_eval

_results = []
RNG = np.random.default_rng(2210)


def check(name, ok, detail=""):
    _results.append(bool(ok))
    detail = str(detail)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def bad_part(x=0.0):
    """A base, a capped pillar, a 0.3 fin, a 0.2 slot open at the top and a closed void."""
    p = Box(center=(x, 2, 0), bounds=(8, 2, 8))
    p.union(Box(center=(x, 6, 0), bounds=(1.5, 2, 1.5)))
    p.union(Box(center=(x, 9, 0), bounds=(5, 1, 5)))
    p.union(Box(center=(x + 6.5, 6, 0), bounds=(0.15, 2, 3)))
    p.subtraction(Sphere(center=(x - 5, 2, -5), radius=1.2))
    p.subtraction(Box(center=(x, 3, 6), bounds=(5, 1.5, 0.1)))
    return p


def clean_part():
    """A dome on a plinth (no overhang, nothing thin, open voids only)."""
    p = Box(center=(0, 2.5, 0), bounds=(10, 2.5, 10))
    p.union(Sphere(center=(0, 5, 0), radius=8), k=1.5)
    p.intersection(Box(center=(0, 6, 0), bounds=(10, 6, 10)))
    return p


MILL = dict(tool_radius=1.5, stepover=0.5)


def test_kinds():
    print("\nL1  each method's violations")
    expect = {
        "fdm": (FDMFinish(), {"overhang", "thin_wall", "narrow_gap"}),
        "powder": (PowderBedFinish(), {"thin_wall", "narrow_gap", "trapped"}),
        "resin": (ResinFinish(), {"thin_wall", "narrow_gap", "trapped"}),
        "cnc": (MachinedFinish(**MILL), {"thin_wall", "undercut", "tool_radius"}),
    }
    for name, (fin, kinds) in expect.items():
        r = bad_part().set_finish(fin).check_production()
        check(f"{name}: flags {sorted(kinds)}", set(r.kinds()) == kinds, r.kinds())
        if name == "powder":
            t = r.violations[r.kinds().index("trapped")]
            check("powder: the trapped void is the sphere", np.allclose(t.where, (-5, 2, -5), atol=0.3), t.where)
    for name, fin in (("fdm", FDMFinish()), ("powder", PowderBedFinish()), ("resin", ResinFinish()),
                      ("cnc, a 2 mm ball", MachinedFinish(tool_radius=1.0, stepover=0.3))):
        r = clean_part().set_finish(fin).check_production()
        check(f"{name}: a clean part passes", r.ok, r.kinds())
    r = bad_part().set_finish(FDMFinish(max_overhang=None, min_gap=0)).check_production()
    check("limits turned off drop out", set(r.kinds()) == {"thin_wall"}, r.kinds())
    r = bad_part().set_finish(PowderBedFinish(check_trapped=False, max_overhang=45)).check_production()
    check("powder for metal: overhang on, trapped off", "overhang" in r.kinds() and "trapped" not in r.kinds(),
          r.kinds())


def test_overhang_angle():
    print("\nL2  overhang angle and build direction")
    s = Sphere(center=(0, 10, 0), radius=10).set_finish(FDMFinish(min_wall=0, min_gap=0))
    r = s.check_production()
    y = r.points()[r.masks.get("overhang", np.zeros((r.n,) * 3, bool))][:, 1]
    # flagged where the face is more than 45 degrees past vertical: below y = 10 - 10 cos(45)
    check("a sphere on the plate: flagged below 45 degrees only",
          len(y) > 0 and y.max() < 10 - 7.07 + 2 * r.cell and y.min() > 0.2 - 1e-6,
          f"{y.min():.2f}..{y.max():.2f}" if len(y) else "nothing")
    s.set_finish(FDMFinish(min_wall=0, min_gap=0, max_overhang=60))
    r2 = s.check_production()
    y2 = r2.points()[r2.masks["overhang"]][:, 1]
    check("a looser limit flags less", y2.max() < y.max() - 1.0, f"top {y2.max():.2f} vs {y.max():.2f}")
    # upside down: the cap's top on the plate, the base's top face now hangs down
    flipped = bad_part().set_finish(FDMFinish(build_direction=(0, -1, 0), origin=-10, min_wall=0, min_gap=0))
    r = flipped.check_production()
    y = r.points()[r.masks["overhang"]][:, 1]
    check("upside down: the base's top overhangs, the cap's underside doesn't",
          abs(np.median(y) - 4.0) < 0.3 and not np.any(np.abs(y - 8.0) < 0.3), f"median y {np.median(y):.2f}")


def test_mill():
    print("\nL3  the part as a mill makes it")
    part = bad_part().set_finish(MachinedFinish(**MILL))
    r = part.check_production()
    made = part.as_made(surface=False)
    pts = np.array([[3, 6, 0],        # under the cap: an undercut
                    [0, 3.5, 6],      # in the slot
                    [-5, 2, -5],      # the closed void
                    [0, 10.5, 0],     # above the cap: air
                    [-7.9, 4.5, 7.9]])  # above the base's corner: air
    d, m = part.evaluate(pts), made.evaluate(pts)
    check("undercut, slot and void are solid as made", (d[:3] > 0).all() and (m[:3] < 0).all(),
          f"design {d.round(2)}, made {m.round(2)}")
    check("the open air above stays air", (m[3:] > 0).all(), m.round(2))
    lo, hi = analysis.bounds(part.to_ir())
    q = RNG.uniform(np.asarray(lo) - 2, np.asarray(hi) + 2, (20000, 3))
    dq, mq = part.evaluate(q), made.evaluate(q)
    check("as made only adds material", np.all(mq <= dq + 1e-6), f"max excess {np.max(mq - dq):.2e}")
    solid_d, solid_m = dq < 0, mq < 0
    check("the design's solid stays solid", np.all(solid_m[solid_d]))
    node = r.leftover_node()
    g = node.child
    face = np.array(g.gmin) + 0.5 * (np.array(g.gmax) - np.array(g.gmin))
    face[0] = g.gmin[0]
    around = np.array([face + (dx, 0, 0) for dx in (-0.2, 0.0, 0.2)])
    v = numpy_eval.evaluate(g, around)
    check("the leftover grid reads positive at its box (no solid box drawn)", np.all(v > 0.5), v.round(2))

    # a deep pocket: past max_depth the floor stays solid
    block = Box(center=(0, 10, 0), bounds=(10, 10, 10))
    block.subtraction(Cylinder(center=(0, 15, 0), radius=6, height=10.0))
    block.set_finish(MachinedFinish(tool_radius=1.5, stepover=0.5, max_depth=6))
    r = block.check_production()
    check("a pocket deeper than max_depth: too_deep", "too_deep" in r.kinds(), r.kinds())
    block.set_finish(MachinedFinish(tool_radius=1.5, stepover=0.5, max_depth=0))
    r = block.check_production()
    check("with no depth limit: only the floor's corner radius", r.kinds() == ["tool_radius"], r.kinds())
    floor = block.as_made(surface=False).evaluate(np.array([[0, 10.5, 0], [5.9, 10.2, 0]]))
    check("the floor's centre is cut, its edge keeps the tool's radius", floor[0] > 0 and floor[1] < 0,
          floor.round(2))


def test_scene():
    print("\nL4  in a Scene")
    from fluidform.ir import from_scene, nodes as n
    from fluidform.ir.wgsl_scene import VolumePaint
    part = bad_part().set_finish(MachinedFinish(**MILL))
    design = part.to_ir()
    sc = Scene(objects=[part], headless=True)

    def has_grid():
        return any(isinstance(nd, n.GridSDF) for nd in n.walk(from_scene.trees(sc)[0]))

    def paint():
        return from_scene.materials(sc)[0].paint

    check("before a check: the designed shape, no tint", not has_grid() and paint() is None)
    part.check_production(show=False)
    check("show=False changes nothing", not has_grid() and paint() is None)
    part.check_production()
    check("after a check: as made in the renderer's tree", has_grid())
    check("after a check: the violations tinted", isinstance(paint(), VolumePaint))
    check("the design is unchanged", part.to_ir() == design)
    part.clear_production_check()
    check("clear_production_check restores the plain render", not has_grid() and paint() is None)
    part.check_production()
    part.union(Sphere(center=(0, 20, 0), radius=0.5))
    check("a changed part drops the stale check", not has_grid() and paint() is None)
    part2 = bad_part().set_finish(FDMFinish())
    sc2 = Scene(objects=[part2], headless=True)
    part2.check_production()
    t = from_scene.trees(sc2)[0]
    check("a printer: the tint, no extra shape", isinstance(from_scene.materials(sc2)[0].paint, VolumePaint)
          and not any(isinstance(nd, n.GridSDF) for nd in n.walk(t)))
    part2.finish = FDMFinish(layer_height=0.3)
    check("a changed finish drops the stale check", from_scene.materials(sc2)[0].paint is None)


def test_records():
    print("\nL5  records and refusals")
    for fin in (FDMFinish(min_gap=0, max_overhang=None), PowderBedFinish(max_overhang=45, check_trapped=False),
                ResinFinish(min_wall=0.5), MachinedFinish(max_depth=0, min_wall=0.8)):
        back = finish_from_dict(fin.to_dict())
        check(f"{type(fin).__name__} limits survive a record", back == fin, fin.to_dict())
    check("FDM's defaults follow the line width", FDMFinish(line_width=0.6).min_wall == 1.2
          and FDMFinish(line_width=0.6).min_gap == 0.6)
    check("a mill's default depth is four diameters", MachinedFinish(tool_radius=2).max_depth == 16)
    for make, why in ((lambda: FDMFinish(max_overhang=120), "an overhang past 90 degrees"),
                      (lambda: PowderBedFinish(min_wall=-1), "a negative wall"),
                      (lambda: MachinedFinish(max_depth=-2), "a negative depth")):
        try:
            make()
            check(f"refuses {why}", False)
        except ValueError:
            check(f"refuses {why}", True)
    try:
        Box(center=(0, 0, 0), bounds=(1, 1, 1)).check_production()
        check("check_production without a finish is refused", False)
    except ValueError:
        check("check_production without a finish is refused", True)


def test_optimise():
    print("\nL6  optimise_for_production")
    for fin in (FDMFinish(), PowderBedFinish(), ResinFinish(), MachinedFinish(**MILL)):
        part = bad_part().set_finish(fin)
        design = part.to_ir()
        o = part.optimise_for_production()
        check(f"{fin.METHOD}: the optimised part passes ({o.finish.build_direction})", o.ok,
              [str(v) for v in o.after.violations])
        check(f"{fin.METHOD}: a new object, the original unchanged",
              o.part is not part and part.to_ir() == design and part.finish is fin)
        if fin.METHOD == "cnc":
            lo, hi = analysis.bounds(design)
            q = RNG.uniform(np.asarray(lo), np.asarray(hi), (20000, 3))
            dq, mq = part.evaluate(q), o.part.evaluate(q)
            check("cnc: only adds material", np.all(mq[dq < -0.05] < 0), f"{np.sum((dq < -0.05) & (mq >= 0))} lost")
        if fin.METHOD == "powder":
            xs = np.linspace(5.9, 7.1, 49)
            fin_x = xs[o.part.evaluate(np.stack([xs, xs * 0 + 6, xs * 0], 1)) < 0]
            slot = o.part.evaluate(np.array([[0.0, 3.5, 6.0 + dz] for dz in (-0.2, 0.0, 0.2)]))
            void = o.part.evaluate(np.array([[-5.0, 2.0, -5.0]]))
            check("powder: the fin is at least min_wall thick", np.ptp(fin_x) >= 0.7 - 0.05, f"{np.ptp(fin_x):.2f}")
            check("powder: the slot is open to min_gap", np.all(slot > 0), slot.round(2))
            check("powder: the void stays, drained", void[0] > 0 and any(c.kind == "trapped" for c in o.changes))
    o = clean_part().set_finish(FDMFinish()).optimise_for_production(orient=False)
    check("a clean part: no changes, the direction kept", o.ok and not o.changes
          and o.finish.build_direction == (0.0, 1.0, 0.0), [str(c) for c in o.changes])
    o = clean_part().set_finish(FDMFinish(build_direction=(0, 0, 1), origin=-10)).optimise_for_production(orient=False)
    check("orient=False keeps the finish's direction and origin",
          o.finish.build_direction == (0.0, 0.0, 1.0) and o.finish.origin == -10.0)
    try:
        bad_part().set_finish(FDMFinish()).optimise_for_production(gaps="shrink")
        check("a bad option is refused", False)
    except ValueError:
        check("a bad option is refused", True)


if __name__ == "__main__":
    test_kinds()
    test_overhang_angle()
    test_mill()
    test_scene()
    test_records()
    test_optimise()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
