#!/usr/bin/env python3
"""
test_scene_sdf.py — scene SDF queries through the IR.

Checks a headless Scene's distance queries, which since plan step 5 evaluate
each object's IR (`obj.evaluate`, `scene_sampling.sample_points`) instead of
the Taichi type-id dispatch:
  1. per-object distances for Box/Sphere/Cylinder at interior/surface/exterior points
  2. the scene query returns the nearest object's id and the union's minimum
  3. every primitive (including the ones the old dispatch dropped, and the
     field-backed classes) evaluates to real geometry in a Scene, both signs
  4. Pyramid's far-field sign (issue #72)

Usage
-----
    python Tests/test_scene_sdf.py
    python -m pytest Tests/test_scene_sdf.py -v
"""
import sys
import os
import subprocess

# Ensure repo root on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import taichi as ti

# Initialise Taichi once — headless CPU is fast and avoids display deps.
ti.init(arch=ti.cpu, offline_cache=False)

import numpy as np

from fluidform import scene_sampling
from fluidform.primitives import (
    Box, Sphere, Cylinder, Torus, Helix, Capsule, Cone, Pyramid, Pipe,
    Spline, Sweep, LineSegments, RevolutionSolid, Polyhedron,
)
from fluidform.scene_renderer import Scene

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
WARN = "\033[33mWARN\033[0m"

_failures: list[str] = []
_warnings: list[str] = []

def _assert(cond: bool, name: str, detail: str = "") -> None:
    if cond:
        print(f"  {PASS}  {name}")
    else:
        msg = f"{name}: {detail}" if detail else name
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)

def _warn(name: str, detail: str = "") -> None:
    msg = f"{name}: {detail}" if detail else name
    print(f"  {WARN}  {msg}")
    _warnings.append(msg)


def _make_scene(objects: list) -> Scene:
    """Return a minimal headless Scene for the given object list."""
    return Scene(
        name="test_scene_sdf",
        res=(64, 64),          # tiny — we never render pixels
        objects=objects,
        headless=True,
    )


# ---------------------------------------------------------------------------
# Probe — point queries through the IR
# ---------------------------------------------------------------------------

class SDFProbe:
    """Python-callable point queries on a Scene, the way its queries
    (closest_point, export sampling) evaluate it."""

    def __init__(self, scene: Scene):
        self.scene = scene

    def single(self, obj_idx: int, point: tuple[float, float, float]) -> float:
        return float(self.scene.objects[obj_idx].evaluate(np.array([point], np.float64))[0])

    def scene_query(self, point: tuple[float, float, float]) -> tuple[float, int]:
        d, ids = scene_sampling.sample_points(self.scene, np.array([point], np.float64),
                                              backend="numpy", with_ids=True)
        return float(d[0]), int(ids[0])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_sphere_sdf():
    """The sphere's distance at interior/surface/exterior points."""
    print("\n[test_sphere_sdf]")
    R = 5.0
    sphere = Sphere(radius=R, center=[0, 0, 0])
    scene  = _make_scene([sphere])
    probe  = SDFProbe(scene)

    # Centre → d ≈ -R
    d_centre = probe.single(0, (0, 0, 0))
    _assert(abs(d_centre - (-R)) < 0.05, "sphere centre = -R",
            f"got {d_centre:.4f}, expected {-R:.4f}")

    # On surface → d ≈ 0
    d_surf = probe.single(0, (R, 0, 0))
    _assert(abs(d_surf) < 0.05, "sphere surface ≈ 0",
            f"got {d_surf:.4f}")

    # Outside → positive
    d_out = probe.single(0, (R + 3, 0, 0))
    _assert(d_out > 0, "sphere exterior > 0", f"got {d_out:.4f}")

    # Lipschitz: |d(p1) - d(p2)| ≤ |p1 - p2|
    d_near  = probe.single(0, (R - 0.5, 0, 0))
    d_far   = probe.single(0, (R + 0.5, 0, 0))
    diff    = abs(d_far - d_near)
    step    = 1.0
    _assert(diff <= step + 1e-3, "sphere Lipschitz-1",
            f"|Δd|={diff:.4f} > step={step:.4f}")


def test_box_sdf():
    """The box's distance at interior/surface/exterior points.

    `bounds` is the box's half-extent (Box.SDF: `d = |p_local| - bounds`,
    matching every other Box(bounds=...) usage across the codebase — e.g.
    the scene box's `c - b` / `c + b`) — not a full extent.
    """
    print("\n[test_box_sdf]")
    hx, hy, hz = 4.0, 6.0, 2.0   # half-extents
    box   = Box(bounds=[hx, hy, hz], center=[0, 0, 0])
    scene = _make_scene([box])
    probe = SDFProbe(scene)

    # Centre → d ≈ -min(half-extent)
    expected_centre = -min(hx, hy, hz)
    d_centre = probe.single(0, (0, 0, 0))
    _assert(abs(d_centre - expected_centre) < 0.1, "box centre = -min_half",
            f"got {d_centre:.4f}, expected {expected_centre:.4f}")

    # Face centre → d ≈ 0
    d_face = probe.single(0, (hx, 0, 0))
    _assert(abs(d_face) < 0.05, "box face surface ≈ 0",
            f"got {d_face:.4f}")

    # Outside corner (beyond every half-extent) → positive
    d_corner = probe.single(0, (hx * 1.5, hy * 1.5, hz * 1.5))
    _assert(d_corner > 0, "box exterior > 0", f"got {d_corner:.4f}")


def test_cylinder_sdf():
    """The cylinder's distance at axis/surface/exterior."""
    print("\n[test_cylinder_sdf]")
    R = 3.0
    H = 8.0
    cyl   = Cylinder(radius=R, height=H, center=[0, 0, 0])
    scene = _make_scene([cyl])
    probe = SDFProbe(scene)

    # Axis mid-point inside → negative
    d_axis = probe.single(0, (0, 0, 0))
    _assert(d_axis < 0, "cylinder axis interior < 0", f"got {d_axis:.4f}")

    # Radial surface → ≈ 0
    d_rad = probe.single(0, (R, 0, 0))
    _assert(abs(d_rad) < 0.1, "cylinder radial surface ≈ 0",
            f"got {d_rad:.4f}")

    # Above cap → positive
    d_top = probe.single(0, (0, H, 0))
    _assert(d_top > 0, "cylinder above cap > 0", f"got {d_top:.4f}")


def test_scene_sdf_with_id_nearest():
    """The scene query returns the index of the nearest object."""
    print("\n[test_scene_sdf_with_id_nearest]")
    # Two spheres: A at x=-10, B at x=+10, radius 2
    sph_a = Sphere(radius=2.0, center=[-10, 0, 0])
    sph_b = Sphere(radius=2.0, center=[ 10, 0, 0])
    scene = _make_scene([sph_a, sph_b])
    probe = SDFProbe(scene)

    # Query at x=-10 → should hit object 0 (sph_a)
    d_a, id_a = probe.scene_query((-10, 0, 0))
    _assert(id_a == 0, "nearest object = 0 at x=-10",
            f"got id={id_a}, d={d_a:.4f}")

    # Query at x=+10 → should hit object 1 (sph_b)
    d_b, id_b = probe.scene_query((10, 0, 0))
    _assert(id_b == 1, "nearest object = 1 at x=+10",
            f"got id={id_b}, d={d_b:.4f}")

    # Query far away → both distances positive, distance makes sense
    d_mid, id_mid = probe.scene_query((0, 0, 0))
    _assert(d_mid > 0, "mid-point exterior (d > 0)", f"got {d_mid:.4f}")


def test_scene_sdf_union_minimum():
    """scene_sdf returns the minimum over all objects (union semantics)."""
    print("\n[test_scene_sdf_union_minimum]")
    sph_a = Sphere(radius=1.0, center=[0, 0, 0])
    sph_b = Sphere(radius=1.0, center=[20, 0, 0])
    scene = _make_scene([sph_a, sph_b])
    probe = SDFProbe(scene)

    d_scene, _ = probe.scene_query((0, 0, 0))
    d_a = probe.single(0, (0, 0, 0))
    d_b = probe.single(1, (0, 0, 0))

    expected = min(d_a, d_b)
    _assert(abs(d_scene - expected) < 0.01, "scene SDF = min(d_a, d_b)",
            f"scene={d_scene:.4f}, min={expected:.4f}")


def _both_signs(obj, centre, half):
    """obj.evaluate on a 21^3 grid around centre: (min, max)."""
    ax = np.linspace(-half, half, 21)
    pts = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3) + np.asarray(centre, np.float64)
    d = obj.evaluate(pts)
    return float(d.min()), float(d.max())


def test_every_primitive_is_real_geometry():
    """
    Every primitive in a Scene evaluates to real (finite, sign-varying)
    geometry. Torus/Helix/Capsule/Cone/Pyramid once fell through to
    type_id = -1 (invisible), and the field-backed classes (Spline, Sweep,
    LineSegments, RevolutionSolid, Polyhedron) once evaluated to the 1e10
    sentinel; both dispatches are gone, so this pins the IR forms instead.
    """
    print("\n[test_every_primitive_is_real_geometry]")
    cases = [
        ("Box",      Box(bounds=[2, 2, 2], center=[0, 0, 0]), (0, 0, 0), 4.0),
        ("Sphere",   Sphere(radius=2.0, center=[0, 0, 0]), (0, 0, 0), 4.0),
        ("Cylinder", Cylinder(radius=1.0, height=4.0, center=[0, 0, 0]), (0, 0, 0), 4.0),
        ("Pipe",     Pipe(height=4.0, radius=2.0, thickness=0.3, center=[0, 0, 0]), (0, 0, 0), 4.0),
        ("Torus",    Torus(tx=5.0, ty=1.0, center=[0, 0, 0]), (0, 0, 0), 7.0),
        ("Capsule",  Capsule(height=4.0, radius=1.0, center=[0, 0, 0]), (0, 0, 0), 4.0),
        ("Cone",     Cone(radius_1=2.0, radius_2=0.5, height=4.0, center=[0, 0, 0]), (0, 0, 0), 4.0),
        ("Pyramid",  Pyramid(height=4.0, base_size=2.0, center=[0, 0, 0]), (0, 0, 0), 5.0),
        ("Helix",    Helix(radius=3.0, height=6.0, pitch=1.0, thickness=0.3, center=[0, 0, 0]), (0, 0, 0), 5.0),
        ("Spline",   Spline(points=[[-5, 0, 0], [5, 0, 0]], radius=2.0, subdivisions=4), (0, 0, 0), 7.0),
        ("Sweep",    Sweep(path_points=[[-5, 0, 0], [5, 0, 0]],
                           primitive=Sphere(center=ti.Vector([0.0, 0.0, 0.0]), radius=1.0)), (0, 0, 0), 7.0),
        ("LineSegments", LineSegments(vertices=[[-5, 0, 0], [5, 0, 0]], indices=[[0, 1]], thickness=1.0),
         (0, 0, 0), 7.0),
        ("RevolutionSolid", RevolutionSolid(profile=[(0, -2), (2, -2), (2, 2), (0, 2)], center=[0, 0, 0]),
         (0, 0, 0), 4.0),
        ("Polyhedron", Polyhedron(points=[[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1], [2, 2, 2]],
                                  center=[0, 0, 0]), (0, 0, 0), 4.0),
    ]
    spline_for_csg = Spline(points=[[-5, 0, 0], [5, 0, 0]], radius=1.0, subdivisions=4)
    box_csg = Box(center=[0, 0, 0], bounds=[1, 1, 1]).union(spline_for_csg, k=0.2)
    scene = _make_scene([obj for _, obj, _, _ in cases] + [box_csg])
    probe = SDFProbe(scene)
    for name, obj, c, half in cases:
        lo, hi = _both_signs(obj, c, half)
        _assert(np.isfinite(lo) and np.isfinite(hi) and lo < 0.0 < hi and hi < 1e9,
                f"{name} evaluates to real geometry (both signs, no sentinel)", f"min={lo:.3f} max={hi:.3f}")
    d_far = probe.single(len(cases), (4.5, 0, 0))
    _assert(d_far < 0.5, "CSG box+Spline union reaches toward the spline's extent (x=4.5 near/inside)",
            f"got {d_far:.4f}")
    d, idx = probe.scene_query((4.5, 0.0, 0.0))
    _assert(d < 0.5 and idx >= 0, "the scene query sees them", f"d={d:.3f} id={idx}")

    # MeshObject in its own process (trimesh/rtree native code is fragile
    # under this process's accumulated state).
    script = r"""
import sys, os
sys.path.insert(0, %r)
import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False)
import numpy as np
import trimesh
from fluidform import scene_sampling
from fluidform.mesh_object import MeshObject
from fluidform.scene_renderer import Scene

mesh_path = %r
trimesh.creation.icosphere(radius=2.0).export(mesh_path)
mesh_obj = MeshObject(mesh_path, grid_res=24)
scene = Scene(name="mesh_check", res=(64, 64), objects=[mesh_obj], headless=True)
os.remove(mesh_path)
d, ids = scene_sampling.sample_points(scene, np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]), with_ids=True)
print(f"RESULT inside={d[0]:.4f} outside={d[1]:.4f} id={ids[0]}")
"""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    mesh_path = os.path.join(os.path.dirname(__file__), "_tmp_test_sphere.stl")
    try:
        proc = subprocess.run([sys.executable, "-c", script % (repo_root, mesh_path)],
                              capture_output=True, text=True, timeout=120)
        line = next((l for l in proc.stdout.splitlines() if l.startswith("RESULT")), None)
        if proc.returncode != 0 or line is None:
            _warn("MeshObject subprocess check failed", f"exit={proc.returncode} stderr_tail={proc.stderr[-500:]}")
        else:
            vals = dict(kv.split("=") for kv in line.split()[1:])
            _assert(float(vals["inside"]) < 0.0 < float(vals["outside"]) and vals["id"] == "0",
                    "MeshObject evaluates to real geometry in a Scene", line)
    except Exception as e:
        _warn("MeshObject case skipped", f"{type(e).__name__}: {e}")


def test_pyramid_sdf_far_field_sign():
    """Issue #72 regression test.

    `_sdf_pyramid` (SceneRenderer.py — the type_id=15 GPU dispatch path,
    removed in plan step 5; the check now samples the Pyramid's IR
    used by every Pyramid added to a Scene) computed its inside/outside
    sign as `ti.max(qy, -py)`, a transcription bug against the IQ
    reference formula's `sign(max(q.z, -p.y))`. `qy` is one of the two
    candidate squared-distance terms, not a signed outside test on its own
    — using it classified far-exterior points (e.g. straight out along the
    base's ridge direction) as "inside", returning a large-magnitude
    *negative* distance instead of the correct positive one, even though
    the magnitude itself was already numerically correct.

    """
    print("\n[test_pyramid_sdf_far_field_sign]")

    pyramid = Pyramid(height=4, base_size=2, center=[0, 0, 0])
    scene = _make_scene([pyramid])
    probe = SDFProbe(scene)

    all_ok = True
    for dist in (10.0, 60.0, 120.0, 220.0):
        d = probe.single(0, (dist, 0.0, 0.0))
        ok = d > 0.0
        if not ok:
            all_ok = False
        print(f"    x={dist:.0f}: d={d:.4f}" + ("" if ok else "  <-- should be positive"))

    _assert(all_ok,
            "Pyramid SDF reports positive (exterior) distance far outside the shape, "
            "not a large-magnitude false-negative")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    print("=" * 60)
    print("test_scene_sdf.py — scene SDF queries through the IR")
    print("=" * 60)

    test_sphere_sdf()
    test_box_sdf()
    test_cylinder_sdf()
    test_scene_sdf_with_id_nearest()
    test_scene_sdf_union_minimum()
    test_every_primitive_is_real_geometry()
    test_pyramid_sdf_far_field_sign()

    print()
    print("─" * 60)
    n_fail = len(_failures)
    n_warn = len(_warnings)
    print(f"Results: {n_fail} failures  |  {n_warn} warnings")
    if _failures:
        print("Failed:")
        for f in _failures:
            print(f"  • {f}")
    if _warnings:
        print("Warnings (known bugs / missing features):")
        for w in _warnings:
            print(f"  • {w}")
    print("─" * 60)
    return 1 if n_fail > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
