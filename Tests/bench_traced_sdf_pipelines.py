"""Traced SDF formulas (Docs/plans/traced_sdf_spike.md): share groups, pipelines and shader modules
for a scene of the converted nodes, and its preview and path-traced images (needs wgpu).

    python Tests/bench_traced_sdf_pipelines.py <repo root> <out.npy>
"""
import sys, json, hashlib
sys.path.insert(0, sys.argv[1])
import numpy as np
from fluidform.ir import nodes as n, wgsl_run
from fluidform.ir.wgsl_scene import Light, Material, Environment

Q = (0.0, float(np.sin(0.4)), 0.0, float(np.cos(0.4)))
T = lambda node, c: n.Transform(node, c, Q)
trees = [
    T(n.Torus(1.0, 0.3), (0, 0, 0)), T(n.Torus(0.8, 0.2), (3, 0, 0)),          # one share group
    T(n.Cylinder(0.5, 1.0), (-3, 0, 0)), T(n.RoundedBox((0.5, 0.4, 0.3), 0.05), (0, 0, 3)),
    T(n.Ellipsoid((0.6, 0.4, 0.5)), (0, 0, -3)), T(n.Helix(0.6, 1.5, 0.4, 0.08), (3, 0, 3)),
    T(n.Union(n.Link(0.3, 0.4, 0.1), n.Vesica(0.6, 0.3), 0.1), (-3, 0, 3)),
    T(n.Subtract(n.Pipe(1.0, 0.6, 0.15), n.DeathStar(0.6, 0.5, 0.6), 0.0), (3, 0, -3)),
    T(n.Intersect(n.SolidAngle(0.8, 0.6), n.CutHollowSphere(0.8, 0.2, 0.05), 0.05), (-3, 0, -3)),
    T(n.Union(n.TriangularPrism(0.5, 0.8), n.RoundedCylinder(0.4, 0.05, 0.8), 0.0), (0, 2, 0)),
    T(n.Union(n.Thread(0.5, 0.8, 0.2, 0.02, 0.08, True), n.Thread(0.4, 0.8, 0.2, 0.0, 0.08, False), 0.0), (0, 2, 3)),
    n.Box((10.0, 0.2, 10.0)),
    # E2.2
    T(n.Sphere(0.5), (6, 0, 0)), T(n.Sphere(0.4), (6, 0, 3)),
    T(n.Intersect(n.Slab(0.2), n.Box((0.6, 1.0, 0.6)), 0.0), (6, 0, -3)),
    T(n.Union(n.RoundCone(0.5, 0.2, 1.0), n.Cone(0.5, 0.2, 1.0), 0.1), (-6, 0, 0)),
    T(n.Subtract(n.Pyramid(1.0, 1.0), n.HexPrism(0.3, 2.0), 0.0), (-6, 0, 3)),
    T(n.Union(n.Octahedron(0.6), n.CutSphere(0.6, 0.2), 0.0), (-6, 0, -3)),
    # E2.3: lattices cut to a sphere (two Gyroids differing only in parameters share a group)
    T(n.Intersect(n.Sphere(0.9), n.Gyroid(0.6, 0.2), 0.0), (0, 0, 6)),
    T(n.Intersect(n.Sphere(0.8), n.Gyroid(0.5, 0.15), 0.0), (3, 0, 6)),
    T(n.Intersect(n.Sphere(0.9), n.SchwarzD(0.7, 0.2, True, False, 1), 0.0), (-3, 0, 6)),
    T(n.Intersect(n.Sphere(0.9), n.GridLattice(0.5, 0.05, 2, 0), 0.0), (6, 0, 6)),
    T(n.Intersect(n.Sphere(0.9), n.CurvilinearGyroid(0.6, 0.2, 6.0, 5.0, 0.3, 0.3, 0.45, 0.25, 7), 0.0), (-6, 0, 6)),
    # E2.4: domain operators
    T(n.Twist(n.Box((0.3, 0.8, 0.3)), 1.5, (0.0, 0.0, 0.0), 1), (0, 0, -6)),
    T(n.Bend(n.Shear(n.Box((0.9, 0.15, 0.3)), (0.0, 0.0, 0.3, 0.0, 0.0, 0.0)), 0.6), (3, 0, -6)),
    T(n.Shell(n.PatternCircular(n.Transform(n.Sphere(0.2), (0.6, 0.0, 0.0)), 6.0), 0.02), (-3, 0, -6)),
    T(n.PatternGrid(n.PatternLinear(n.Tile(n.Sphere(0.08), (0.0, 0.25, 0.0), (0.0, 1.0, 0.0)),
                                    (1.0, 0.0, 0.0), 0.25, 3.0), (1.0, 1.0, 0.25), (1.0, 1.0, 3.0)), (6, 0, -6)),
]
dev = wgsl_run._get_device()
sources = []
orig = type(dev).create_shader_module


def counting(self, *a, **kw):
    sources.append(kw.get("code", a[0] if a else ""))
    return orig(self, *a, **kw)


type(dev).create_shader_module = counting
ws = wgsl_run.WgslScene(trees)
mats = [Material((0.7, 0.4, 0.3)) for _ in trees]
L = [Light(pos=(1, 2, -1), type=1)]
env = Environment()
cam, tgt = np.array([0.0, 6.0, -9.0]), np.array([0.0, 0.0, 0.0])
img_r = ws.render(cam, tgt, mats, L, env, res=(64, 48))
img_p = ws.path_trace(cam, tgt, mats, L, env, res=(64, 48), samples=4)
res = {
    "share_groups": ws.n_groups,
    "scene_pipelines": len(ws._pipelines),
    "shader_modules_created": len(sources),
    "distinct_shader_sources": len(set(sources)),
    "render_mean": float(img_r.mean()), "path_mean": float(img_p.mean()),
    "render_sha": hashlib.sha1(np.round(img_r, 4).tobytes()).hexdigest()[:10],
}
np.save(sys.argv[2], np.stack([img_r, img_p]))
print(json.dumps(res))
