#!/usr/bin/env python3
"""
test_ray_bvh.py — regression tests for scene_sdf_ray_bvh, the ray-aware BVH
query used by every primary / bounce / shadow sphere trace.

scene_sdf_ray_bvh returns a bound on the distance to the first surface *along
one ray* rather than an isotropic SDF: BVH boxes the ray never enters are
dropped, boxes still ahead contribute only their entry distance. That is only
sound if every leaf box really bounds its object's surface, so these tests
check both halves:

  1. Leaf boxes / flags: CSG unions grow to cover the aux operand (the old
     base-only box made the renderer drop a far union operand entirely),
     Gyroid.intersection(Box) is bounded by the box, bare TPMS lattices are
     flagged unbounded (never ray-culled).
  2. Marching: for a fan of rays over several scenes, a march driven by the
     ray query hits the same object at the same depth as a march driven by
     the brute-force linear scan (every object, every step).

Usage
-----
    python Tests/test_ray_bvh.py
    python -m pytest Tests/test_ray_bvh.py -q
"""

# No `from __future__ import annotations`: Taichi reads live annotation
# objects (ti.template()) off kernel signatures.
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import taichi as ti

ti.init(arch=ti.cpu, offline_cache=False)

from fluidform.Infills import Gyroid
from fluidform.Primitives import Box, Capsule, Cylinder, Sphere, Torus
from fluidform.SceneRenderer import BVH_FLAG_UNBOUNDED, Scene

N_RAYS = 24 * 24
MAX_STEPS = 400

_hit_t = ti.field(ti.f32, shape=(2, N_RAYS))
_hit_id = ti.field(ti.i32, shape=(2, N_RAYS))
_ro = ti.Vector.field(3, ti.f32, shape=())
_rd = ti.Vector.field(3, ti.f32, shape=N_RAYS)


@ti.kernel
def _march_kernel(scene: ti.template()):
    ro = _ro[None]
    for r in range(N_RAYS):
        rd = _rd[r]
        inv_rd = scene._ray_inv_dir(rd)
        for mode in ti.static(range(2)):
            t = 0.005
            hit = -1
            for _ in range(MAX_STEPS):
                p = ro + rd * t
                d = 1e10
                oid = -1
                if ti.static(mode == 0):
                    d, oid = scene.scene_sdf_with_id(p, 1, 0.0)
                else:
                    d, oid = scene.scene_sdf_ray_bvh(p, ro, inv_rd, t, 1, 0.0)
                if ti.abs(d) < 0.001:
                    hit = oid
                    break
                t += ti.max(ti.abs(d), 0.001)
                if t > 500.0:
                    break
            _hit_t[mode, r] = t
            _hit_id[mode, r] = hit


def _march(scene, cam, target, fov=0.9):
    cam = np.asarray(cam, dtype=np.float32)
    fwd = np.asarray(target, dtype=np.float32) - cam
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 1.0, 0.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    n = int(math.isqrt(N_RAYS))
    dirs = np.zeros((N_RAYS, 3), dtype=np.float32)
    for k in range(N_RAYS):
        u = ((k % n) + 0.5) / n * 2 - 1
        v = ((k // n) + 0.5) / n * 2 - 1
        d = fwd + fov * (u * right + v * up)
        dirs[k] = d / np.linalg.norm(d)
    _ro[None] = cam.tolist()
    _rd.from_numpy(dirs)
    scene._build_bvh()
    _march_kernel(scene)
    return _hit_t.to_numpy(), _hit_id.to_numpy()


def _check_agreement(scene, cam, target, label, fov=0.9):
    t, ids = _march(scene, cam, target, fov)
    hits_ref = ids[0] >= 0
    hits_ray = ids[1] >= 0
    print(f"  {label}: {hits_ref.sum()} / {N_RAYS} rays hit")
    assert hits_ref.sum() > N_RAYS // 10, f"{label}: fan barely hits anything ({hits_ref.sum()})"
    # A ray grazing a silhouette can land either side of the 0.001 hit band
    # under two different (both valid) step sequences — allow a sliver of
    # disagreement, but nothing like a missing object.
    mismatched = (hits_ref != hits_ray) | (hits_ref & (ids[0] != ids[1]))
    assert mismatched.sum() <= max(2, N_RAYS // 200), \
        f"{label}: {mismatched.sum()} rays disagree on hit/object"
    both = hits_ref & hits_ray & (ids[0] == ids[1])
    dt = np.abs(t[0][both] - t[1][both])
    # Both marches stop anywhere inside the |d| < 0.001 band; for a ray
    # nearly tangent to the surface that band is 0.001/sin(angle) long along
    # the ray, so a few grazing rays legitimately differ by a centimetre-ish.
    # A skipped surface would show up as a whole-object depth jump instead.
    assert np.percentile(dt, 95) < 0.005 and dt.max() < 0.05, \
        f"{label}: hit depth differs by p95={np.percentile(dt, 95):.4f} max={dt.max():.4f}"


def _leaf_nodes(scene):
    return {n['id']: n for n in scene.temp_nodes if n['id'] >= 0}


def test_ray_query_matches_linear_scan():
    objs = []
    i = 0
    for x in range(3):
        for y in range(3):
            for z in range(3):
                c = [(x - 1) * 9.0, (y - 1) * 9.0, (z - 1) * 9.0]
                kind = i % 5
                if kind == 0:
                    objs.append(Sphere(center=c, radius=2.5))
                elif kind == 1:
                    objs.append(Box(center=c, bounds=[2, 2, 2]))
                elif kind == 2:
                    objs.append(Torus(center=c, tx=2.0, ty=0.7))
                elif kind == 3:
                    objs.append(Cylinder(radius=1.5, height=4.0, center=c))
                else:
                    objs.append(Capsule(center=c, radius=1.2, height=3.5))
                i += 1
    # CSG: a union whose aux operand sits well outside the base box, and a
    # TPMS lattice composed from the unbounded side.
    objs.append(Box(center=[-20, 0, 0], bounds=[1.5, 1.5, 1.5])
                .union(Sphere(center=[-20, 7, 0], radius=2.0), k=0.5))
    objs.append(Gyroid(period=3.0, thickness=0.4, center=[20, 0, 0], lattice_type='sheet')
                .intersection(Box(center=[20, 0, 0], bounds=[4, 4, 4])))
    scene = Scene(name="test_ray_bvh", res=(32, 32), objects=objs, headless=True)

    _check_agreement(scene, [25, 18, -45], [0, 0, 0], "scatter/front", fov=0.35)
    _check_agreement(scene, [-35, 10, 5], [-20, 3, 0], "csg-union")
    _check_agreement(scene, [35, 12, -20], [20, 0, 0], "gyroid-intersection")
    # Camera inside the object cloud: rays start inside several boxes.
    _check_agreement(scene, [4.5, 4.5, 4.5], [0, 0, 0], "inside-cloud")

    leaves = _leaf_nodes(scene)
    union = leaves[27]
    assert union['min'][1] < 7.0 - 2.0 + 1e-3 and union['max'][1] >= 7.0 + 2.0 - 1e-3, \
        "union leaf box must cover the aux sphere"
    assert not union['unbounded']
    gy = leaves[28]
    assert not gy['unbounded'], "Gyroid∩Box should be bounded by the box operand"
    assert gy['max'][0] <= 24.0 + 1e-3 and gy['min'][0] >= 16.0 - 1e-3
    for oid in range(27):
        assert not leaves[oid]['unbounded'], f"primitive {oid} unexpectedly unbounded"


def test_unbounded_lattice_never_ray_culled():
    g = Gyroid(period=4.0, thickness=0.5, center=[0, 0, 0], lattice_type='sheet')
    s = Sphere(center=[0, 0, 0], radius=3.0)
    scene = Scene(name="test_ray_bvh_unb", res=(32, 32), objects=[g, s], headless=True)
    scene._build_bvh()
    leaves = _leaf_nodes(scene)
    assert leaves[0]['unbounded'], "bare TPMS lattice must be flagged unbounded"
    root = scene.temp_nodes[scene.root_idx[None]]
    assert root['unbounded'], "an unbounded leaf must taint its ancestors"
    flags = scene.bvh_nodes.flags.to_numpy()[:scene.num_bvh_nodes]
    assert flags[scene.root_idx[None]] & BVH_FLAG_UNBOUNDED
    _check_agreement(scene, [15, 9, -30], [0, 0, 0], "unbounded-gyroid")


def main():
    failures = 0
    for fn in (test_ray_query_matches_linear_scan, test_unbounded_lattice_never_ray_culled):
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {fn.__name__}: {e}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
