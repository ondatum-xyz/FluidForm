"""Vertices off the surface, or triangles cutting across it? Put each output vertex back on the
grid's zero surface (Newton along the gradient), keep the triangles, and measure the area again."""
from scenes import *  # noqa: F403
from fluidform import mesh_simplify
import fluidform_core as ff
def area(v, f):
    t = v[f]; return np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2
ev = lambda: Box(center=(0, 0, 0), bounds=(20, 20, 20)).intersection(Gyroid(period=6.0, thickness=0.8))  # noqa: E731
for label, obj, voxel in (("wall 1.2 voxels", ev(), 0.6557), ("wall 2.4 voxels", ev(), 0.3278), ("sphere", Sphere(center=(0, 0, 0), radius=10), 0.3)):
    sc = Scene(headless=True, objects=[obj])
    origin, step, shape = mc._sampling_grid(sc, 128, voxel)
    o = np.asarray(origin, np.float64); h = float(step[0])
    g = np.asarray(mc.scene_sampling.sample_grid(sc, o, np.full(3, h, np.float32), shape, rendered=True), np.float32)
    m = mc._to_mesh(g, o.astype(np.float32), np.full(3, h, np.float32))
    V, F = np.asarray(m.vertices, np.float64).view(np.ndarray), np.asarray(m.faces, np.int64).view(np.ndarray)
    tri, A0 = mc._trilinear(g, o, h), area(V, F)
    for who, run in (("rust", lambda tol: ff.simplify_mesh(V, F, tol, g, tuple(o), h)), ("py", lambda tol: mesh_simplify.simplify(V, F, tol, distance=tri))):
        for fr in (0.25, 0.5):
            v, f, _ = run(fr * h); d = tri(v)
            w = v.copy()
            for _ in range(8):
                e = np.eye(3) * 0.25 * h
                gr = np.stack([(tri(w + e[k]) - tri(w - e[k])) / (0.5 * h) for k in range(3)], 1)
                s = -(tri(w) / np.maximum((gr ** 2).sum(1), 0.05))[:, None] * gr
                w += s * np.minimum(1, 0.25 * h / np.maximum(np.linalg.norm(s, axis=1), 1e-12))[:, None]
            t = v[f]; L = np.linalg.norm(t - np.roll(t, 1, 1), axis=2)
            both = lambda x: (np.sign(x[f]).min(1) < 0) & (np.sign(x[f]).max(1) > 0)  # noqa: E731
            print(f"{label:16s} {who:4s} tol {fr}h: area {100 * (area(v, f) / A0 - 1):+6.2f}% -> vertices put back {100 * (area(w, f) / A0 - 1):+6.2f}%"
                  f" | |d|/tol rms {np.sqrt((d ** 2).mean()) / (fr * h):.2f}, after {np.abs(tri(w)).max() / (fr * h):.2f} max"
                  f" | triangles with corners on both sides {100 * both(d).mean():.0f}% | median edge {np.median(L) / h:.1f}h", flush=True)
