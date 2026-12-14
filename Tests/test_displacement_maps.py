#!/usr/bin/env python3
"""
test_displacement_maps.py — Height-map surface displacement (GeometryObject.displace, fluidform.textures)
=======================================================================================================

1  Patterns: heights in [0, 1]; the tiled ones wrap seamlessly; hexagons' tile
   is sqrt(3) tall; text and pictures are zero at their border; a picture keeps
   its orientation (its top row is high v); from_spec rebuilds a map
2  The surface moves by depth x height: a flat map raises a box's facing face by
   exactly depth (and a negative depth sinks it); planar textures only the faces
   turned toward the axis; u runs along +x on a face toward +y
3  A true lower bound: on four shapes (triplanar, cylindrical, planar text,
   engraved) the field never exceeds the distance to its own surface (brute
   force over a marching-cubes mesh), and it is 1-Lipschitz everywhere
4  Cylindrical: whole tiles of a pattern round the circumference, so it is
   continuous across the atan2 seam; text and pictures keep their width, and
   one wider than the circumference fades out at the seam (no jump; the slope
   stays within analysis.lipschitz)
5  Bounds, scene files (patterns save and reload exactly; chained blurred() /
   inverted() maps reload to the bit; the default font is saved by name, not
   path; an array map can't be saved) and export (the knob's mesh reaches
   radius + depth)
6  The GPU (WGSL) agrees with NumPy, and a render shows the texture (skipped
   without wgpu)

Run:
    python Tests/run_tests.py displacement_maps
    python Tests/test_displacement_maps.py
"""

import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from fluidform import Box, Cylinder, Sphere
from fluidform import textures as tx
from fluidform.ir import analysis, numpy_eval
from fluidform.scene_renderer import Scene

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    detail = str(detail)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def f(obj, pts):
    return numpy_eval.evaluate(obj.to_ir(), np.asarray(pts, np.float64).reshape(-1, 3))


def surface_along(obj, start, direction, lo=-3.0, hi=3.0):
    """Where the field crosses zero along start + t direction (bisection)."""
    s, dvec = np.asarray(start, float), np.asarray(direction, float)
    a, b = lo, hi
    fa = f(obj, s + a * dvec)[0]
    for _ in range(60):
        m = 0.5 * (a + b)
        fm = f(obj, s + m * dvec)[0]
        if (fm > 0) == (fa > 0):
            a, fa = m, fm
        else:
            b = m
    return 0.5 * (a + b)


def test_patterns():
    print("\n1  patterns")
    maps = {"knurl": tx.knurl(), "ribs": tx.ribs(), "ribs square": tx.ribs("square"), "hexagons": tx.hexagons(),
            "dimples": tx.dimples(), "voronoi": tx.voronoi(), "text": tx.text("Ab")}
    ok = all(0.0 <= m.data.min() and m.data.max() <= 1.0 and m.data.max() > 0.9 for m in maps.values())
    check("heights span [0, 1]", ok, ", ".join(f"{k} {m.data.min():.2f}-{m.data.max():.2f}" for k, m in maps.items()))
    seams = []
    for k in ("knurl", "ribs", "hexagons", "voronoi"):
        m = maps[k]
        a = m.data.astype(float)
        inner = max(np.abs(np.diff(a, axis=0)).max(), np.abs(np.diff(a, axis=1)).max())
        across = max(np.abs(a[0] - a[-1]).max(), np.abs(a[:, 0] - a[:, -1]).max())
        seams.append((k, across, inner))
    check("the tiled patterns wrap seamlessly", all(c <= 1.5 * i + 1e-6 for _, c, i in seams),
          ", ".join(f"{k} {c:.3f} vs {i:.3f}" for k, c, i in seams))
    check("hexagons tile sqrt(3) tall", abs(maps["hexagons"].aspect - math.sqrt(3)) < 1e-9)
    t = maps["text"].data
    check("text is zero at its border, once", not maps["text"].repeat
          and max(t[0].max(), t[-1].max(), t[:, 0].max(), t[:, -1].max()) < 0.02)
    pic = np.zeros((20, 10))
    pic[:5] = 1.0                       # the top rows of a picture are white
    m = tx.image(pic, blur=0)
    check("a picture keeps its orientation", m.data[:, -5:].min() > 0.99 and m.data[:, :10].max() < 0.01
          and abs(m.aspect - 2.0) < 1e-9, f"shape {m.shape}")
    again = tx.from_spec(maps["voronoi"].spec)
    check("from_spec rebuilds a map", np.array_equal(again.data, maps["voronoi"].data))


def test_displacement():
    print("\n2  the surface moves by depth x height")
    flat = tx.HeightMap(np.ones((4, 4)))
    top = surface_along(Box(center=(0, 0, 0), bounds=(5, 2, 5)).displace(flat, depth=0.5, size=3.0,
                        mapping="planar", axis="y"), (1.0, 2.0, -1.0), (0, 1, 0))
    sunk = surface_along(Box(center=(0, 0, 0), bounds=(5, 2, 5)).displace(flat, depth=-0.4, size=3.0,
                         mapping="planar", axis="y"), (1.0, 2.0, -1.0), (0, 1, 0))
    check("a flat map raises the facing face by depth", abs(top - 0.5) < 1e-4, f"{top:.5f}")
    check("a negative depth sinks it", abs(sunk + 0.4) < 1e-4, f"{sunk:.5f}")
    side = surface_along(Box(center=(0, 0, 0), bounds=(5, 2, 5)).displace(flat, depth=0.5, size=3.0,
                         mapping="planar", axis="y"), (5.0, 0.0, 0.0), (1, 0, 0))
    bottom = surface_along(Box(center=(0, 0, 0), bounds=(5, 2, 5)).displace(flat, depth=0.5, size=3.0,
                           mapping="planar", axis="y"), (0.0, -2.0, 0.0), (0, -1, 0))
    check("planar leaves the other faces alone", abs(side) < 1e-4 and abs(bottom) < 1e-4,
          f"side {side:.5f}, bottom {bottom:.5f}")
    ramp = tx.HeightMap(np.repeat(np.linspace(0, 1, 32)[:, None], 4, axis=1), repeat=False)
    plate = Box(center=(0, 0, 0), bounds=(5, 2, 5)).displace(ramp, depth=1.0, size=8.0, mapping="planar", axis="y")
    left = surface_along(plate, (-3.0, 2.0, 0.0), (0, 1, 0))
    right = surface_along(plate, (3.0, 2.0, 0.0), (0, 1, 0))
    check("u runs along +x on a face toward +y", right > left + 0.5, f"x=-3: {left:.3f}, x=+3: {right:.3f}")
    tri = surface_along(Box(center=(0, 0, 0), bounds=(5, 5, 5)).displace(flat, depth=0.3, size=2.0),
                        (5.0, 0.5, -0.5), (1, 0, 0))
    check("triplanar raises every face", abs(tri - 0.3) < 1e-3, f"{tri:.5f}")


def _shapes():
    return {
        "box, triplanar knurl": (Box(center=(0, 0, 0), bounds=(8, 6, 5)).displace(tx.knurl(), depth=0.6, size=3.0),
                                 12.0),
        "cylinder, cylindrical knurl": (Cylinder(center=(0, 0, 0), radius=8, height=10).displace(
            tx.knurl(), depth=0.6, size=3.0, mapping="cylindrical", axis="y"), 12.0),
        "plate, planar text": (Box(center=(0, 0, 0), bounds=(10, 3, 6)).displace(
            tx.text("FF"), depth=0.8, size=14.0, mapping="planar", axis="y"), 12.0),
        "sphere, engraved hexagons": (Sphere(center=(0, 0, 0), radius=9).displace(
            tx.hexagons(), depth=-0.5, size=3.0), 11.0),
    }


def test_lower_bound():
    print("\n3  a true lower bound")
    from scipy.spatial import cKDTree
    from skimage import measure
    rng = np.random.default_rng(0)
    for name, (obj, half) in _shapes().items():
        n = 110
        ax = np.linspace(-half, half, n)
        h = ax[1] - ax[0]
        grid = f(obj, np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1)).reshape(n, n, n)
        verts = measure.marching_cubes(grid, 0.0, spacing=(h, h, h))[0] - half
        q = rng.uniform(-half, half, (8000, 3))
        val = f(obj, q)
        dist = cKDTree(verts).query(q)[0]
        over = int((np.abs(val) > dist + 0.75 * h).sum())       # past the mesh's own error
        far = dist > 3 * h
        check(f"{name}: never past the distance", over == 0,
              f"{over} of {len(q)}; largest |f| / distance {float((np.abs(val[far]) / dist[far]).max()):.3f}")
    steep = []
    for name, (obj, half) in _shapes().items():
        p = rng.uniform(-half, half, (20000, 3))
        dirs = rng.normal(size=p.shape)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        step = 0.05
        steep.append(float((np.abs(f(obj, p + step * dirs) - f(obj, p)) / step).max()))
    check("1-Lipschitz everywhere (continuous across the band's edge)", max(steep) <= 1.0 + 1e-6,
          "steepest " + ", ".join(f"{s:.3f}" for s in steep))


def test_cylindrical():
    print("\n4  cylindrical")
    R, size = 8.0, 3.0
    obj = Cylinder(center=(0, 0, 0), radius=R, height=10).displace(tx.knurl(), depth=0.6, size=size,
                                                                 mapping="cylindrical", axis="y")
    node = obj.to_ir()
    count = round(2 * math.pi * R / size)
    check("whole tiles round the circumference", node.radius > 0 and abs(node.radius - R) < 0.05,
          f"radius {node.radius:.3f}, {count} tiles of {2 * math.pi * R / count:.3f} mm")
    # the frame for axis y: u along x, so the atan2 seam is at -x
    eps = 1e-4
    ys = np.linspace(-4, 4, 9)
    a = f(obj, np.stack([-(R + 0.3) * np.cos(eps) * np.ones(9), ys, (R + 0.3) * np.sin(eps) * np.ones(9)], 1))
    b = f(obj, np.stack([-(R + 0.3) * np.cos(eps) * np.ones(9), ys, -(R + 0.3) * np.sin(eps) * np.ones(9)], 1))
    check("continuous across the seam", np.abs(a - b).max() < 1e-3, f"{np.abs(a - b).max():.2e}")

    # Text and pictures, placed once, keep their width: 40 mm of text round a
    # 50 mm circumference is not stretched to one whole tile.
    lettering = tx.text("FluidForm")
    obj = Cylinder(center=(0, 0, 0), radius=R, height=30).displace(lettering, depth=0.8, size=40.0,
                                                                 mapping="cylindrical", axis="y")
    ink = np.flatnonzero(lettering.data.max(axis=1) > 0.5)
    want = (ink.max() - ink.min() + 1) / lettering.shape[0] * 40.0      # the letters' width in the 40 mm tile
    ang = np.linspace(-math.pi, math.pi, 20001)
    span = 0.0
    for y in np.linspace(-3.0, 3.0, 25):
        pts = np.stack([(R + 0.4) * np.cos(ang), np.full_like(ang, y), (R + 0.4) * np.sin(ang)], 1)
        hit = np.flatnonzero(f(obj, pts) < 0)
        if len(hit):
            span = max(span, (ang[hit].max() - ang[hit].min()) * R)
    check("text keeps its width round a cylinder", abs(span - want) < 0.06 * want,
          f"letters span {span:.2f} mm of arc, {want:.2f} mm in the map")

    # A picture wider than the circumference, with bright edges: no jump at the
    # seam behind it, and the slope near the seam within the node's bound.
    rng = np.random.default_rng(7)
    pic = tx.image(rng.random((40, 20)) * 0.5 + 0.5, blur=0.5)
    for width in (49.0, 60.0):
        obj = Cylinder(center=(0, 0, 0), radius=R, height=30).displace(pic, depth=0.8, size=width,
                                                                     mapping="cylindrical", axis="y")
        a = f(obj, np.stack([-(R + 0.2) * np.cos(eps) * np.ones(9), ys, (R + 0.2) * np.sin(eps) * np.ones(9)], 1))
        b = f(obj, np.stack([-(R + 0.2) * np.cos(eps) * np.ones(9), ys, -(R + 0.2) * np.sin(eps) * np.ones(9)], 1))
        q = np.stack([-(R + rng.uniform(-0.8, 0.8, 20000)), rng.uniform(-6, 6, 20000), rng.uniform(-2, 2, 20000)], 1)
        dirs = rng.normal(size=q.shape)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        step = 0.002
        steep = float((np.abs(f(obj, q + step * dirs) - f(obj, q)) / step).max())
        lip = analysis.lipschitz(obj.to_ir(), native=1.0)
        check(f"a {width:.0f} mm picture round a {2 * math.pi * R:.1f} mm circumference: no seam jump",
              np.abs(a - b).max() < 1e-3 and steep <= lip + 1e-6,
              f"jump {np.abs(a - b).max():.1e}, slope {steep:.3f} vs bound {lip:.3f}")


def test_bounds_io_export():
    print("\n5  bounds, scene files, export")
    obj = Box(center=(0, 0, 0), bounds=(5, 2, 5)).displace(tx.knurl(), depth=0.5, size=2.0)
    lo, hi = analysis.bounds(obj.to_ir())
    check("the box grows by depth", np.allclose(hi, [5.5, 2.5, 5.5]) and np.allclose(lo, [-5.5, -2.5, -5.5]),
          f"{np.round(lo, 3)} .. {np.round(hi, 3)}")
    from fluidform import scene_io
    objs = [Box(center=(0, 0, 0), bounds=(5, 2, 5)).displace(tx.hexagons(), depth=0.4, size=2.5),
            Sphere(center=(12, 0, 0), radius=4).displace(tx.text("A"), depth=-0.3, size=5.0, mapping="planar",
                                                          axis="z", angle=30, offset=(0.5, 0.0))]
    scene = Scene(headless=True, res=(32, 32), objects=objs, build_volume=None)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s.json")
        scene_io.save_scene(scene, path)
        back = scene_io.load_scene(path, headless=True)
    pts = np.random.default_rng(3).uniform(-8, 18, (3000, 3))
    err = max(float(np.abs(f(a, pts) - f(b, pts)).max()) for a, b in zip(objs, back.objects))
    check("patterns and text save and reload exactly", len(back.objects) == 2 and err == 0.0, f"{err:.2e}")
    # Chained steps replay in the order they were made: blurs and inversions
    # don't commute on a picture (its blur pads with zero) and two blurs aren't
    # one blur of the summed width.
    chained = [tx.text("A").inverted(), tx.knurl().blurred(2.0).blurred(3.0),
               tx.text("Hi").blurred(2.0).inverted().blurred(1.0), tx.hexagons().inverted().blurred(1.5),
               tx.ribs("square", invert=True).blurred(0.5).inverted()]
    objs = [Box(center=(12.0 * i, 0, 0), bounds=(4, 2, 4)).displace(m, depth=0.3, size=3.0)
            for i, m in enumerate(chained)]
    scene = Scene(headless=True, res=(32, 32), objects=objs, build_volume=None)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "s.json")
        scene_io.save_scene(scene, path)
        with open(path) as fh:
            saved = fh.read()
        back = scene_io.load_scene(path, headless=True)
    same = [np.array_equal(np.asarray(a.to_ir().height.array()), np.asarray(b.to_ir().height.array()))
            for a, b in zip(objs, back.objects)]
    check("chained blurred() / inverted() maps reload to the bit", len(back.objects) == len(objs) and all(same),
          f"{sum(same)} of {len(objs)} identical")
    check("the default font is saved by name, not path", tx.text("A").spec["font"] is None
          and "Fonts" not in saved and "IBMPlex" not in saved)
    arr = Box(center=(0, 0, 0), bounds=(2, 2, 2)).displace(tx.HeightMap(np.eye(8)), depth=0.2, size=1.0)
    check("an array map can't be saved (and says why)", not scene_io.can_save(arr)
          and "array" in scene_io._unsavable_reason(arr))
    from fluidform import MarchingCubes
    knob = Cylinder(center=(0, 0, 0), radius=6, height=8).displace(tx.knurl(), depth=0.5, size=2.5,
                                                                  mapping="cylindrical", axis="y")
    mesh = MarchingCubes.mesh_scene(Scene(headless=True, res=(32, 32), objects=[knob], build_volume=None), 140)
    r = np.hypot(mesh.vertices[:, 0], mesh.vertices[:, 2])
    check("the exported knob reaches radius + depth", abs(r.max() - 6.5) < 0.1 and mesh.is_watertight,
          f"max radius {r.max():.3f}, watertight {mesh.is_watertight}")


def test_gpu():
    print("\n6  on the GPU")
    from fluidform.ir import wgsl_run
    if not wgsl_run.available():
        print("  [SKIP] no GPU (wgpu)")
        return
    rng = np.random.default_rng(1)
    worst = 0.0
    for name, (obj, half) in _shapes().items():
        t = obj.to_ir()
        p = rng.uniform(-half, half, (20000, 3))
        worst = max(worst, float(np.abs(numpy_eval.evaluate(t, p) - wgsl_run.compile(t).evaluate(p)).max()))
    check("WGSL agrees with NumPy", worst < 1e-4, f"{worst:.2e}")
    from fluidform import Camera
    from PIL import Image

    def shot(obj):
        scene = Scene(headless=True, res=(200, 200), objects=[obj], build_volume=None,
                      camera=Camera(pos=(0.0, 30.0, 0.01), target=(0.0, 0.0, 0.0)))
        scene.show_bbox = False
        scene.show_floor = False
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.png")
            scene.save_image(path, samples=1)
            return np.asarray(Image.open(path).convert("L"), float)[70:130, 70:130]

    plain = shot(Box(center=(0, 0, 0), bounds=(8, 2, 8)))
    ribbed = shot(Box(center=(0, 0, 0), bounds=(8, 2, 8)).displace(tx.ribs("round"), depth=0.5, size=2.0,
                                                                   mapping="planar", axis="y"))
    check("a render shows the texture", ribbed.std() > 4 * plain.std() + 1.0,
          f"brightness spread {ribbed.std():.1f} vs plain {plain.std():.1f}")


if __name__ == "__main__":
    test_patterns()
    test_displacement()
    test_lower_bound()
    test_cylindrical()
    test_bounds_io_export()
    test_gpu()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
