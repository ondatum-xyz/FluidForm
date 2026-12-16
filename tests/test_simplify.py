"""Part 1's promises, checked without any of the kernel's own code.

`replay` takes the kernel's list of collapses and makes them again on plain Python sets,
checking each promise at each step: distances to the original planes are computed one
plane at a time (no quadrics), the grid is read by SciPy's RegularGridInterpolator (not
the kernel's lookup or FluidForm's), and the topology comes from the triangle sets.
The end state is then checked on the whole mesh, and against the kernel's output."""
import numpy as np
import pytest
import trimesh
from scipy.interpolate import RegularGridInterpolator

from scenes import SCENES, gridded, mc, MarchingCubes, scene
from fluidform import mesh_simplify
import fluidform_core as ff

SLACK = 1e-9          # relative, for rounding: the kernel's arithmetic and the test's differ in order


def lookup(grid, origin, step):
    ax = [origin[a] + step * np.arange(grid.shape[a]) for a in range(3)]
    f = RegularGridInterpolator(ax, grid.astype(np.float64), method="linear")
    lo, hi = [a[0] for a in ax], [a[-1] for a in ax]
    return lambda p: f(np.clip(p, lo, hi))


def edge_counts(f):
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0, return_counts=True)


def locked(f, n):
    e, c = edge_counts(f)
    out = np.zeros(n, bool)
    out[e[c != 2].ravel()] = True
    return out


def fans_are_single(f, n):
    """Every vertex's triangles form one fan (closed, or open at a border): a manifold vertex.
    Returns the vertices where they don't."""
    e = {}
    for t in f.tolist():
        for i in range(3):
            e.setdefault(t[i], []).append((t[(i + 1) % 3], t[(i + 2) % 3]))
    bad = []
    for v, links in e.items():
        parent = {}
        def find(x):
            while parent.setdefault(x, x) != x:
                x = parent[x]
            return x
        for a, b in links:
            parent[find(a)] = find(b)
        if len({find(x) for x in list(parent)}) != 1:
            bad.append(v)
    return bad


def replay(v0, f0, tol, read, collapses, positions, max_turn=60.0):
    """Returns the worst value of each promise over every collapse, and the mesh it ends with."""
    v = [np.array(p) for p in v0]
    tris = {k: list(t) for k, t in enumerate(f0.tolist())}
    at = [set() for _ in v]
    n = np.cross(v0[f0[:, 1]] - v0[f0[:, 0]], v0[f0[:, 2]] - v0[f0[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    unit = np.where(ln[:, None] > 1e-300, n / np.maximum(ln, 1e-300)[:, None], 0.0)
    point = v0[f0[:, 0]]
    planes = [[] for _ in v]                 # original triangles each vertex stands for, with repeats
    for k, t in tris.items():
        for i in t:
            at[i].add(k)
            planes[i].append(k)
    fixed = locked(f0, len(v0))
    worst = dict(rms=0.0, turn=0.0, sliver=np.inf, link=0, locked=0, caps=0)
    probes, changed = [], set()
    for (u, w), p in zip(collapses.tolist(), positions):
        nu = {x for k in at[u] for x in tris[k]} - {u}
        nw = {x for k in at[w] for x in tris[k]} - {w}
        worst["link"] += len((nu & nw)) != 2
        gone = at[u] & at[w]
        worst["link"] += len(gone) != 2
        both = nu & nw                        # no triangle pair left back to back
        worst["caps"] += any(both <= set(tris[k]) for k in at[u] - gone) and any(both <= set(tris[k]) for k in at[w] - gone)
        worst["locked"] += bool(fixed[w]) or (bool(fixed[u]) and not np.array_equal(p, v0[u]))
        ids = planes[u] + planes[w]
        worst["rms"] = max(worst["rms"], float(np.sqrt(np.mean(np.einsum("ij,ij->i", unit[ids], p - point[ids]) ** 2))))
        probes.append(p)
        for k in (at[u] | at[w]) - gone:
            old = np.array([v[i] for i in tris[k]])
            new = np.array([p if i in (u, w) else v[i] for i in tris[k]])
            a, b = np.cross(old[1] - old[0], old[2] - old[0]), np.cross(new[1] - new[0], new[2] - new[0])
            la, lb = np.sqrt(a @ a), np.sqrt(b @ b)
            worst["sliver"] = min(worst["sliver"], lb / max(la, 1e-300))
            worst["turn"] = max(worst["turn"], float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b))))
            probes += [new.mean(0), (new[0] + new[1]) / 2, (new[1] + new[2]) / 2, (new[2] + new[0]) / 2]
            changed.add(k)
        for k in gone:
            for i in tris[k]:
                at[i].discard(k)
            del tris[k]
            changed.discard(k)
        for k in at[w]:
            tris[k] = [u if i == w else i for i in tris[k]]
        at[u] |= at[w]
        at[w] = set()
        planes[u] = ids
        planes[w] = []
        v[u] = np.array(p)
    worst["probe"] = float(np.abs(read(np.array(probes))).max()) if probes else 0.0
    return worst, v, tris, changed


def check_promises(v0, f0, tol, grid, origin, step):
    rep = {}
    v, f, kept = ff.simplify_mesh(v0, f0, tol, grid, tuple(origin), step, report=rep)
    read = lookup(grid, origin, step)
    worst, rv, rt, _ = replay(v0, f0, tol, read, rep["collapses"], rep["positions"])
    assert rep["collapsed"] == len(rep["collapses"]) > 0
    assert worst["rms"] <= tol * (1 + SLACK) + 1e-12, worst
    assert worst["probe"] <= tol * (1 + SLACK) + 1e-9, worst
    assert worst["turn"] <= 60.0 + 1e-6, worst
    assert worst["sliver"] >= 1e-6 * (1 - 1e-6), worst
    assert worst["link"] == worst["caps"] == worst["locked"] == 0, worst
    # The replay ends with the kernel's mesh, and `kept` names each vertex's input vertex.
    assert len(v) == len(kept) == len(v0) - len(rep["collapses"])
    assert np.array_equal(np.array([rv[i] for i in kept]), v)
    canon = lambda t: np.array(sorted(np.roll(x, -int(np.argmin(x))).tolist() for x in np.asarray(t)))  # noqa: E731
    assert np.array_equal(canon(kept[f]), canon(list(rt.values())))
    return v, f, kept, worst


def check_shape(v0, f0, v, f, kept):
    """Manifold and genus as before; border vertices exactly where they were."""
    (e0, c0), (e, c) = edge_counts(f0), edge_counts(f)
    assert sorted(c0[c0 != 2]) == sorted(c[c != 2])                                  # the same border, edge for edge
    assert np.array_equal(np.unique(e0[c0 != 2], axis=0), np.unique(np.sort(kept[e[c != 2]], axis=1), axis=0))
    d = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    assert len(np.unique(d, axis=0)) == len(d) or (c0 > 2).any()                     # consistently wound
    assert len(v0) - len(e0) + len(f0) == len(v) - len(e) + len(f)                   # Euler number
    parts = lambda a, b: len(trimesh.graph.connected_components(a, nodes=np.unique(b)))  # noqa: E731
    assert parts(e0, f0) == parts(e, f)
    assert len(fans_are_single(f, len(v))) == len(fans_are_single(f0, len(v0)))
    fixed = locked(f0, len(v0))
    back = np.full(len(v0), -1)
    back[kept] = np.arange(len(kept))
    assert (back[fixed] >= 0).all() and np.array_equal(v[back[fixed]], v0[fixed])


def arrays(name, res):
    m, g, o, h = gridded(name, res)
    return (np.asarray(m.vertices, np.float64).view(np.ndarray), np.asarray(m.faces, np.int64).view(np.ndarray), g, o, h)


@pytest.mark.parametrize("frac", [0.1, 0.5])
@pytest.mark.parametrize("name,res", [("simple", 64), ("lattice", 56)])
def test_promises(name, res, frac):
    v0, f0, g, o, h = arrays(name, res)
    v, f, kept, worst = check_promises(v0, f0, frac * h, g, o, h)
    check_shape(v0, f0, v, f, kept)
    print(name, frac, len(f0), "->", len(f), {k: round(float(x), 6) for k, x in worst.items()}, "tol", round(frac * h, 6))


def test_the_test_can_fail():
    """The replay finds violations when it is given limits tighter than the kernel kept."""
    v0, f0, g, o, h = arrays("simple", 48)
    rep = {}
    ff.simplify_mesh(v0, f0, 0.5 * h, g, tuple(o), h, report=rep)
    worst, *_ = replay(v0, f0, 0, lookup(g, o, h), rep["collapses"], rep["positions"])
    assert worst["rms"] > 0.4 * h and worst["probe"] > 0.4 * h and worst["turn"] > 50   # the limits are really reached
    bad = rep["positions"].copy()
    bad[len(bad) // 2] += 2 * h
    worst, *_ = replay(v0, f0, 0, lookup(g, o, h), rep["collapses"], bad)
    assert worst["probe"] > 0.5 * h or worst["rms"] > 0.5 * h
    ff.simplify_mesh(v0, f0, 0.5 * h, g, tuple(o), h, max_turn_deg=180.0, report=rep)
    worst, *_ = replay(v0, f0, 0, lookup(g, o, h), rep["collapses"], rep["positions"])
    assert worst["turn"] > 60


def test_blocks(monkeypatch):
    """A lattice meshed in blocks: each block's promises, its seam untouched, and the welded whole watertight."""
    calls = []
    real = mesh_simplify.simplify_grid

    def spy(v, f, tol, grid, origin, step):
        out = real(v, f, tol, grid, origin, step)
        calls.append((np.array(v), np.array(f, np.int64), tol, np.ascontiguousarray(grid, np.float32), np.array(origin), step))
        return out
    monkeypatch.setattr(mesh_simplify, "simplify_grid", spy)
    monkeypatch.setattr(mc, "SINGLE_MAX", 32)
    monkeypatch.setattr(mc, "BLOCK", 32)
    sc = scene("lattice")
    whole = MarchingCubes.mesh_scene(sc, 80)
    assert not calls
    simple = MarchingCubes.mesh_scene(sc, 80, tolerance=0.1)
    assert len(calls) >= 8 and mesh_simplify.grid_simplifier().startswith("fluidform-core")
    assert simple.is_watertight and simple.is_winding_consistent and simple.euler_number == whole.euler_number
    assert len(simple.faces) < 0.5 * len(whole.faces)
    assert abs(simple.volume - whole.volume) <= 0.1 * whole.area
    for v0, f0, tol, g, o, h in calls[:6]:
        v, f, kept, _ = check_promises(v0, f0, tol, g, o, h)
        check_shape(v0, f0, v, f, kept)
        assert locked(f0, len(v0)).any()


@pytest.mark.parametrize("name,res", [("simple", 128), ("lattice", 96)])
@pytest.mark.parametrize("frac", [0.1, 0.25, 0.5])
def test_count_against_python(name, res, frac):
    """At most 5% more triangles than Python at the same tolerance; also with Python run to the end."""
    v0, f0, g, o, h = arrays(name, res)
    n = len(ff.simplify_mesh(v0, f0, frac * h, g, tuple(o), h)[1])
    for stop in (None, 0.0) if name == "simple" else (None,):
        p = len(mesh_simplify.simplify(v0, f0, frac * h, distance=mc._trilinear(g, o, h), min_fraction=stop)[1])
        print(name, frac, "rust", n, "python", p, "stop", stop)
        assert n <= 1.05 * p


@pytest.mark.parametrize("name,res", [("simple", 128), ("lattice", 128)])
def test_end_state(name, res):
    """On a full-size mesh: every triangle that is not an input triangle probes within the tolerance."""
    v0, f0, g, o, h = arrays(name, res)
    tol = 0.25 * h
    v, f, kept = ff.simplify_mesh(v0, f0, tol, g, tuple(o), h)
    check_shape(v0, f0, v, f, kept)
    key = lambda t: {tuple(x) for x in np.sort(t, axis=1).tolist()}  # noqa: E731
    moved = (v != v0[kept]).any(1)
    before = key(f0)
    new = np.array([moved[a].any() or tuple(sorted(kept[a].tolist())) not in before for a in f])
    t = v[f[new]]
    p = np.concatenate([v[moved], t.mean(1), (t[:, 0] + t[:, 1]) / 2, (t[:, 1] + t[:, 2]) / 2, (t[:, 2] + t[:, 0]) / 2])
    assert new.mean() > 0.5 and np.abs(lookup(g, o, h)(p)).max() <= tol * (1 + SLACK) + 1e-9


def test_deterministic_and_far_from_the_origin():
    v0, f0, g, o, h = arrays("simple", 64)
    a = ff.simplify_mesh(v0, f0, 0.1, g, tuple(o), h)
    b = ff.simplify_mesh(v0, f0, 0.1, g, tuple(o), h)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    off = np.array([4096.0, -8192.0, 2048.0])
    v, f, kept, _ = check_promises(v0 + off, f0, 0.1, g, o + off, h)
    assert abs(len(f) - len(a[1])) < 0.1 * len(a[1])


def test_odd_input():
    g = np.ones((4, 4, 4), np.float32)
    tet = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    ft = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    zero = np.zeros((4, 4, 4), np.float32)
    v, f, k = ff.simplify_mesh(tet, ft, 10.0, zero, (0, 0, 0), 1.0, max_turn_deg=180.0)
    assert len(f) == 4                                             # never folds flat, even with no turn limit
    for tol in (0.0, -1.0):
        assert len(ff.simplify_mesh(tet, ft, tol, g, (0, 0, 0), 1.0)[1]) == 4
    assert len(ff.simplify_mesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64), 1.0, g, (0, 0, 0), 1.0)[1]) == 0
    for bad in (dict(faces=np.array([[0, 1, 9]])), dict(faces=np.array([[0, 1, -1]])), dict(tolerance=np.nan),
                dict(step=0.0), dict(grid=np.ones((1, 4, 4), np.float32)), dict(vertices=tet * np.nan)):
        args = dict(vertices=tet, faces=ft, tolerance=1.0, grid=g, origin=(0, 0, 0), step=1.0) | bad
        with pytest.raises(ValueError):
            ff.simplify_mesh(**args)
    # A grid of NaN accepts nothing.
    v0, f0, gr, o, h = arrays("simple", 32)
    assert len(ff.simplify_mesh(v0, f0, 1.0, np.full_like(gr, np.nan), tuple(o), h)[1]) == len(f0)


def test_which_simplifier_runs(monkeypatch):
    assert mesh_simplify.grid_simplifier() == f"fluidform-core {ff.__version__}"
    with mesh_simplify.stopping(0.01):
        assert mesh_simplify.grid_simplifier() is None
    monkeypatch.setenv("FLUIDFORM_CORE", "0")
    assert mesh_simplify.grid_simplifier() is None
    monkeypatch.delenv("FLUIDFORM_CORE")
    called = []
    v0, f0, g, o, h = arrays("simple", 32)
    mesh_simplify.simplify(v0, f0, 0.1, distance=lambda p: (called.append(1), mc._trilinear(g, o, h)(p))[1])
    assert called                                                  # a caller's own function: Python
    monkeypatch.setattr(mesh_simplify, "_core", None)
    a = mesh_simplify.simplify_grid(v0, f0, 0.1, g, o, h)
    b = mesh_simplify.simplify(v0, f0, 0.1, distance=mc._trilinear(g, o, h))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_records_name_the_simplifier(tmp_path, monkeypatch):
    import json
    from fluidform import build_record as br
    p = tmp_path / "a.stl"
    MarchingCubes.export_sdf_to_stl(scene("simple"), str(p), 48, tolerance=0.1, record=True)
    rec = json.loads((tmp_path / "a.stl.build.json").read_text())
    assert rec["export"]["simplifier"] == f"fluidform-core {ff.__version__}" and br.rebuild(rec).ok
    monkeypatch.setenv("FLUIDFORM_CORE", "0")
    with pytest.raises(ValueError, match="fluidform-core"):
        br.rebuild(rec)
    MarchingCubes.export_sdf_to_stl(scene("simple"), str(p), 48, tolerance=0.1, record=True)
    old = json.loads((tmp_path / "a.stl.build.json").read_text())
    monkeypatch.delenv("FLUIDFORM_CORE")
    assert "simplifier" not in old["export"] and br.rebuild(old).ok   # made by Python: rebuilt by Python
