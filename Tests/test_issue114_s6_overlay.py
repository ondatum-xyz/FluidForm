#!/usr/bin/env python3
"""
test_issue114_s6_overlay.py — Issue #114 S6: the stress overlay and the Build tab's Structure section
====================================================================================================

1  The colour ramp: blue at no stress, red at vmax, clamped past both
2  field_at: a cantilever's stress read at world points, on its surface too
   (a surface point reads the solid voxel, not the empty one beside it);
   highest at the root's top and bottom fibres, low at the free end
3  show_stress: a VolumePaint over the part, red at the root fibres and blue
   at the tip; the scene's materials carry it (the overlay wins over the
   part's own colour) and clear_stress takes it away
4  The Build tab: no load case gives a hint; with one, Analyse solves on a
   worker thread with a progress readout and its results fill the readouts
   (the safety factor labelled as the 1st percentile, with the worst voxel);
   Show Stress paints the part and unpainting restores it; editing the part
   drops its analysis; a part with no material shows the failure instead of
   raising
5  Drawn: a headless render of the painted cantilever has red at the root and
   blue at the tip (skipped without a GPU)

Run:
    python Tests/run_tests.py issue114_s6_overlay
    python Tests/test_issue114_s6_overlay.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fluidform.controls import build_tab
from fluidform.ir import from_scene
from fluidform.physics import PLA, FixedSupport, Force, LoadCase, analyse, clear_stress, field_at, show_stress, stress_ramp
from fluidform.primitives import Box
from fluidform.scene_renderer import Scene

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    detail = str(detail)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def cantilever():
    beam = Box(center=(0, 0, 0), bounds=(20, 3, 3), color=(0.7, 0.7, 0.7))
    beam.mechanical = PLA
    case = LoadCase().add(FixedSupport(lambda p: p[:, 0] + 19.9), Force(lambda p: 19.9 - p[:, 0], (0, -50, 0)))
    return beam, case


BEAM, CASE = cantilever()
RESULT = analyse(BEAM, CASE, cell=1.0)


def test_ramp():
    print("\n1  the colour ramp")
    c = stress_ramp([0.0, 1.0, -1.0, 2.0, 0.5])
    check("blue at 0, red at 1", c[0][2] > 0.6 and c[0][0] < 0.2 and c[1][0] > 0.8 and c[1][2] < 0.2)
    check("clamped past both ends", np.allclose(c[2], c[0]) and np.allclose(c[3], c[1]))
    check("green in the middle", c[4][1] > c[4][0] and c[4][1] > c[4][2])


def test_field():
    print("\n2  field_at")
    root_top = field_at(RESULT, [[-18.5, 2.9, 0.0]])[0]
    root_mid = field_at(RESULT, [[-18.5, 0.0, 0.0]])[0]
    tip = field_at(RESULT, [[18.5, 2.9, 0.0]])[0]
    check("highest at the root's top fibre", root_top > 3 * root_mid and root_top > 5 * tip,
          f"root top {root_top:.2f}, root axis {root_mid:.2f}, tip {tip:.2f} MPa")
    on_surface = field_at(RESULT, [[-10.0, 3.0, 0.0]])[0]
    inside = field_at(RESULT, [[-10.0, 2.5, 0.0]])[0]
    check("a point on the surface reads the solid", np.isfinite(on_surface) and on_surface > 0.5 * inside,
          f"{on_surface:.2f} vs {inside:.2f} just inside")
    d_tip = field_at(RESULT, [[19.9, 0.0, 0.0]], "displacement")[0]
    check("displacement: the tip's deflection", abs(d_tip / RESULT.max_displacement - 1) < 0.1,
          f"{d_tip:.4f} vs max {RESULT.max_displacement:.4f} mm")


def _paint_colour(paint, p):
    """The paint's colour at world point p (nearest sample)."""
    img = np.asarray(paint.image)
    lo, hi = np.asarray(paint.lo), np.asarray(paint.hi)
    n = np.array(img.shape[:3])
    i = np.clip(np.round((np.asarray(p) - lo) / (hi - lo) * (n - 1)).astype(int), 0, n - 1)
    return img[i[0], i[1], i[2], 0, :3]


def test_show():
    print("\n3  show_stress")
    rng = show_stress(BEAM, RESULT)
    paint = BEAM.overlay_paint
    check("a VolumePaint over the part", paint is not None and np.asarray(paint.image).shape[3:] == (3, 4),
          f"range {rng[0]:g}..{rng[1]:.3g} MPa")
    red, blue = _paint_colour(paint, (-19.0, 2.9, 0.0)), _paint_colour(paint, (19.0, 0.0, 0.0))
    check("red at the root fibres, blue at the tip", red[0] > 0.7 and red[2] < 0.3 and blue[2] > 0.6,
          f"root {np.round(red, 2)}, tip {np.round(blue, 2)}")
    scene = Scene(headless=True, res=(32, 32), objects=[BEAM], build_volume=None)
    mats = from_scene.materials(scene)
    check("the scene's materials carry the overlay", mats[0].paint is paint)
    show_stress(BEAM, RESULT, vmax="yield")
    check("vmax='yield' spans up to the yield stress", BEAM.overlay_range[1] == PLA.yield_strength)
    clear_stress(BEAM)
    check("clear_stress takes it away", BEAM.overlay_paint is None and from_scene.materials(scene)[0].paint is None)


class FakeGui:
    def __init__(self):
        self.texts, self.labels, self._presses, self._over = [], set(), set(), {}

    def press(self, label): self._presses.add(label)
    def override(self, label, v): self._over[label] = v
    def text(self, msg, *a, **k): self.texts.append(msg)
    def button(self, label): self.labels.add(label); return label in self._presses
    def checkbox(self, label, v): self.labels.add(label); return self._over.get(label, v)
    def slider_int(self, label, v, lo, hi): self.labels.add(label); return self._over.get(label, v)
    def slider_float(self, label, v, lo, hi): self.labels.add(label); return self._over.get(label, v)
    def color_edit_3(self, label, v): self.labels.add(label); return self._over.get(label, v)


def test_build_tab():
    print("\n4  the Build tab's Structure section")
    beam, case = cantilever()
    scene = Scene(headless=True, res=(32, 32), objects=[beam], build_volume=None)
    state = {"structure": True}     # the section starts closed when no part has a load case
    g = FakeGui()
    build_tab._structure(g, scene, state)
    check("no load case: a hint says how to add one", any("load_case" in t for t in g.texts) and "Analyse" not in g.labels)
    beam.load_case = case
    g = FakeGui()
    g.press("Analyse")
    build_tab._structure(g, scene, state)
    job = state.get("structure_job")
    check("Analyse solves on a worker thread", job is not None and job.thread is not None
          and job.thread.name == "fluidform-fea")
    job.thread.join(60)
    check("with a progress readout", job.status().startswith("Analysing: iteration"), job.status())
    g = FakeGui()
    build_tab._structure(g, scene, state)
    check("its results fill the readouts",
          any(t.startswith("Peak Stress") for t in g.texts) and any(t.startswith("Safety Factor") for t in g.texts)
          and any(t.startswith("Max Deflection") for t in g.texts), [t for t in g.texts if ":" in t][:3])
    res = scene.structure_results[id(beam)]
    sf = next(t for t in g.texts if t.startswith("Safety Factor"))
    check("the panel's safety factor is the result's 1st percentile, labelled so, with the strict minimum",
          f"{res.percentile_safety(1.0):.2g} (1st pct" in sf and f"worst voxel {res.safety_factor:.2g}" in sf, sf)
    g = FakeGui()
    g.override("Show Stress", True)
    build_tab._structure(g, scene, state)
    check("Show Stress paints the part", getattr(beam, "overlay_paint", None) is not None and scene._scene_dirty)
    g = FakeGui()
    g.override("Show Stress", False)
    build_tab._structure(g, scene, state)
    check("and turning it off restores the part", beam.overlay_paint is None)
    g = FakeGui()
    g.override("Show Stress", True)
    build_tab._structure(g, scene, state)
    g = FakeGui()
    build_tab._structure(g, scene, state)
    check("painting doesn't count as an edit", id(beam) in scene.structure_results and beam.overlay_paint is not None)
    beam.bounds = (20.0, 3.5, 3.0)                  # the part is edited
    g = FakeGui()
    build_tab._structure(g, scene, state)
    check("an edited part loses its analysis and its paint",
          id(beam) not in scene.structure_results and beam.overlay_paint is None
          and not any(t.startswith("Peak Stress") for t in g.texts)
          and any("changed since its analysis" in t for t in g.texts))
    beam.bounds = (20, 3, 3)
    state["structure_overlay"] = False
    bare = Box(center=(0, 0, 30), bounds=(5, 1, 1))
    bare.load_case = case
    scene2 = Scene(headless=True, res=(32, 32), objects=[bare], build_volume=None)
    st2 = {"structure": True}
    g = FakeGui()
    g.press("Analyse")
    build_tab._structure(g, scene2, st2)
    check("a part with no material shows the failure", any("Analysis failed" in t for t in g.texts),
          [t for t in g.texts if "fail" in t.lower()][:1])


def test_render():
    print("\n5  drawn")
    from fluidform.ir import wgsl_run
    if not wgsl_run.available():
        print("  [SKIP] no GPU (wgpu)")
        return
    from fluidform import Camera
    from PIL import Image
    beam, case = cantilever()
    show_stress(beam, RESULT)
    scene = Scene(headless=True, res=(320, 120), objects=[beam], build_volume=None,
                  camera=Camera(pos=(0.0, 0.0, 60.0), target=(0.0, 0.0, 0.0)),
                  background_color=(1.0, 1.0, 1.0), use_gradient=False)
    scene.show_bbox = False
    scene.show_floor = False
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "stress.png")
        scene.save_image(path, samples=4)
        img = np.asarray(Image.open(path).convert("RGB"), float) / 255.0
    bg = img[2, 2]
    on = np.abs(img - bg).sum(axis=2) > 0.08                 # the beam's pixels
    ys, xs = np.nonzero(on)
    check("the beam is drawn", len(xs) > 500, f"{len(xs)} px")
    if len(xs) <= 500:
        return
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    span, yc = x1 - x0, (y0 + y1) // 2
    left = img[y0 + 1:y0 + 4, x0 + 2:x0 + 2 + span // 12].reshape(-1, 3).mean(0)   # root, top fibre
    right = img[yc - 2:yc + 3, x1 - span // 8:x1 - 2].reshape(-1, 3).mean(0)        # tip, mid-height
    check("red at the root, blue at the tip", left[0] > left[2] + 0.15 and right[2] > right[0] + 0.15,
          f"root {np.round(left, 2)}, tip {np.round(right, 2)}")


if __name__ == "__main__":
    test_ramp()
    test_field()
    test_show()
    test_build_tab()
    test_render()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
