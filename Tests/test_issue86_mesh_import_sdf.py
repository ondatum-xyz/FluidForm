"""
Tests/test_issue86_mesh_import_sdf.py
=====================================
Regression gate for issue #86 — importing .stl/.3mf produced a broken SDF.

Ground truth is an icosphere of known radius: its exact SDF is ``|p| - R``,
so every claim below is checked numerically rather than structurally. The
mesh is the authority, not the analytic sphere — an icosphere is inscribed
in its circumsphere, so a small positive bias outside the surface is
correct, not drift. Tolerances are sized accordingly (a voxel of slack).

The three defects this pins down, all in `MeshObject`:

1. **Sign inversion.** `trimesh.proximity.signed_distance` is *positive
   inside*; `_compute_sdf_batch` passed it through unnegated while its own
   comment asserted the opposite convention. Every imported mesh was
   therefore inside-out — the single most damaging of the three, and
   invisible to the pre-existing check in `Tests/test_scene_sdf.py`, which
   only asserted that *some* voxel was negative (an inverted grid satisfies
   that trivially, via its exterior).

2. **Narrow-band fill was neither signed nor conservative.** Non-band
   voxels were set to +100.0, so interiors read as "far outside" and a ray
   a single unit from the surface would advance 100 units and step clean
   through the mesh. Replaced by a signed distance-to-band: the band
   encloses the surface, so distance-to-band never exceeds
   distance-to-surface, which is exactly the under-estimate sphere tracing
   requires. `test_band_never_overestimates` is the load-bearing
   one here — an over-estimate anywhere is a tunneling bug.

3. **Index convention mismatch.** The narrow band wrote voxel-*centre*
   samples (``(i + 0.5) / res``) into a grid that the SDF and
   `_voxelize_dense` both read with a *node* convention (``i / (res - 1)``),
   shearing the band by up to half a voxel against the geometry it
   describes. All three now agree, which is what
   `test_dense_and_gpu_agree_near_surface` measures.

Note on backends: the production path is now a band voxelisation (on the
GPU through WGSL when there is an adapter) with angle-weighted pseudonormal
signs, not the original CPU
`trimesh.proximity.signed_distance` loop. The `dense` fixture still forces
that CPU path (by hiding scipy), which makes
`test_dense_and_gpu_agree_near_surface` a genuine cross-check of the GPU
backend against an independent exact implementation rather than a
self-consistency test.

Also covers the issue's open question about .3mf: it is **not** missing.
`trimesh.load` handles 3MF (returning a `Scene`, which `__init__` already
concatenates), so .3mf and .stl share the one voxelisation path and shared
all three bugs. `test_3mf_import_matches_stl_import` pins that equivalence
so the format can't silently diverge later.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_RADIUS = 2.0
_RES = 48


@pytest.fixture(scope="module")
def sphere_paths(tmp_path_factory):
    """The same icosphere written out as .stl and as .3mf."""
    import trimesh
    d = tmp_path_factory.mktemp("issue86")
    mesh = trimesh.creation.icosphere(radius=_RADIUS, subdivisions=4)
    paths = {}
    for ext in ("stl", "3mf"):
        p = d / f"sphere.{ext}"
        mesh.export(str(p))
        paths[ext] = str(p)
    return paths


@pytest.fixture(scope="module")
def gpu(sphere_paths):
    """The production path: band voxelisation (WGSL when there's an adapter) + pseudonormal signs."""
    from fluidform.mesh_object import MeshObject
    return MeshObject(sphere_paths["stl"], grid_res=_RES)


@pytest.fixture(scope="module")
def dense(sphere_paths, monkeypatch_module):
    """Same mesh, forced down the no-scipy dense path."""
    from fluidform.mesh_object import MeshObject
    import builtins
    real_import = builtins.__import__

    def _no_scipy(name, *a, **kw):
        if name.startswith("scipy"):
            raise ImportError("forced for test")
        return real_import(name, *a, **kw)

    builtins.__import__ = _no_scipy
    try:
        return MeshObject(sphere_paths["stl"], grid_res=_RES)
    finally:
        builtins.__import__ = real_import


@pytest.fixture(scope="module")
def monkeypatch_module():
    """`monkeypatch` is function-scoped; these fixtures are module-scoped."""
    from _pytest.monkeypatch import MonkeyPatch
    mp = MonkeyPatch()
    yield mp
    mp.undo()


def _probe(obj, points):
    """Sample `obj`'s SDF (its IR, the field the renderer marches) at `points`."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return np.asarray(obj.evaluate(pts), np.float32)


def _sample_points(n, radius, seed=0):
    """Uniform points in the cube enclosing the sphere, plus the exact centre."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(-radius * 1.05, radius * 1.05, size=(n, 3))
    return np.vstack([np.zeros((1, 3)), pts]).astype(np.float32)


# ── 1. Sign convention ────────────────────────────────────────────────────────

@pytest.mark.parametrize("path_key", ["gpu", "dense"])
def test_interior_is_negative(request, path_key):
    """Negative inside, positive outside — the convention the engine expects.

    Pre-fix this was exactly inverted on both voxelisation paths.
    """
    obj = request.getfixturevalue(path_key)
    pts = _sample_points(400, _RADIUS)
    got = _probe(obj, pts)
    truth = np.linalg.norm(pts, axis=1) - _RADIUS

    # Skip the shell within one voxel of the surface, where discretisation
    # legitimately flips the sign of near-zero values.
    voxel = float(np.max(obj.spacing))
    clear = np.abs(truth) > voxel
    assert clear.sum() > 50, "sample gave too few points clear of the surface"

    agree = np.sign(got[clear]) == np.sign(truth[clear])
    assert agree.all(), (
        f"{(~agree).sum()}/{clear.sum()} points have the wrong sign — "
        f"e.g. p={pts[clear][~agree][0].tolist()} truth={truth[clear][~agree][0]:.3f} "
        f"got={got[clear][~agree][0]:.3f}. trimesh.signed_distance is "
        f"positive-inside and must be negated."
    )

    centre = got[0]
    assert centre < 0.0, f"centre of a solid sphere reads {centre:.3f}, not negative"


# ── 2. The band stays conservative ────────────────────────────────────────────

def test_band_never_overestimates(gpu):
    """|SDF| must never exceed the true distance, anywhere in the grid.

    This is the property sphere tracing depends on: a step of `d` is only
    safe if nothing lies within `d`. The old +100.0 fill violated it by two
    orders of magnitude and let rays pass straight through the mesh.
    """
    pts = _sample_points(600, _RADIUS, seed=1)
    got = _probe(gpu, pts)
    truth = np.linalg.norm(pts, axis=1) - _RADIUS

    # An icosphere is inscribed in its circumsphere, so the real mesh sits
    # slightly inside |p| = R and true distances outside it are marginally
    # larger than the analytic sphere's. Allow a voxel of headroom.
    slack = float(np.max(gpu.spacing))
    over = np.abs(got) > np.abs(truth) + slack
    assert not over.any(), (
        f"{over.sum()} points over-estimate the distance (tunneling risk); "
        f"worst: got={np.abs(got[over]).max():.3f} vs "
        f"truth={np.abs(truth[over][np.argmax(np.abs(got[over]))]):.3f}"
    )


def test_deep_interior_is_not_a_sentinel(gpu):
    """The sphere's core reads as solid interior, not as a fill constant.

    The old code filled everything off-band with +100.0, so the centre of
    any imported mesh reported "100 units outside".
    """
    centre = float(_probe(gpu, [[0.0, 0.0, 0.0]])[0])
    assert centre < 0.0, f"centre reads {centre:.3f}; expected solid interior"
    assert abs(centre) < 100.0, f"centre reads {centre:.3f}; looks like a fill sentinel"


# ── 3. The two voxelisation paths agree ───────────────────────────────────────

def test_dense_and_gpu_agree_near_surface(dense, gpu):
    """Both paths resolve the surface to within a voxel of each other.

    Away from the surface they legitimately differ — the narrow band stores
    a conservative distance-to-band rather than the exact distance — so the
    comparison is restricted to the shell where both are exact. A half-voxel
    shear here was the signature of the index-convention mismatch.
    """
    rng = np.random.default_rng(2)
    dirs = rng.normal(size=(300, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = rng.uniform(_RADIUS * 0.9, _RADIUS * 1.1, size=(300, 1))
    pts = (dirs * radii).astype(np.float32)

    a = _probe(dense, pts)
    b = _probe(gpu, pts)
    voxel = float(np.max(gpu.spacing))

    assert np.abs(a - b).max() < voxel, (
        f"paths disagree by {np.abs(a - b).max():.4f} > one voxel ({voxel:.4f}) "
        f"near the surface — check the index convention in _voxelize_gpu"
    )


def test_near_surface_accuracy(dense):
    """The dense path reproduces the analytic sphere to sub-voxel accuracy."""
    rng = np.random.default_rng(3)
    dirs = rng.normal(size=(200, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    radii = rng.uniform(_RADIUS * 0.9, _RADIUS * 1.1, size=(200, 1))
    pts = (dirs * radii).astype(np.float32)

    got = _probe(dense, pts)
    truth = np.linalg.norm(pts, axis=1) - _RADIUS
    voxel = float(np.max(dense.spacing))

    assert np.abs(got - truth).max() < voxel, (
        f"max error {np.abs(got - truth).max():.4f} exceeds one voxel ({voxel:.4f})"
    )


# ── 4. .3mf is a supported format, not a missing one ──────────────────────────

def test_3mf_import_matches_stl_import(sphere_paths):
    """The same geometry imported as .3mf and .stl produces the same SDF.

    Issue #86 flagged .3mf as possibly unimplemented. It isn't — trimesh
    loads it as a `Scene`, which `MeshObject.__init__` concatenates — so
    both formats share one voxelisation path and shared all of its bugs.
    """
    from fluidform.mesh_object import MeshObject

    obj_3mf = MeshObject(sphere_paths["3mf"], grid_res=_RES)
    obj_stl = MeshObject(sphere_paths["stl"], grid_res=_RES)

    np.testing.assert_allclose(
        np.asarray(obj_3mf.bounds_min.to_numpy()),
        np.asarray(obj_stl.bounds_min.to_numpy()),
        rtol=0, atol=1e-4,
        err_msg=".3mf and .stl imports disagree on bounds",
    )

    pts = _sample_points(200, _RADIUS, seed=4)
    a = _probe(obj_3mf, pts)
    b = _probe(obj_stl, pts)
    assert np.abs(a - b).max() < 1e-3, (
        f".3mf and .stl SDFs differ by {np.abs(a - b).max():.5f}"
    )


# ── 5. Beyond the band the field still tracks the distance ───────────────────

def _deep_points(obj, n, seed):
    """Points inside the sphere, deeper than the exact band reaches."""
    import fluidform.mesh_object as mo
    band = float(np.max(obj.spacing)) * mo._BAND_VOXELS
    rng = np.random.default_rng(seed)
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return (dirs * rng.uniform(0.05, _RADIUS - band - 0.05, size=(n, 1))).astype(np.float32)


def test_deep_inward_offset_matches_brute_force(gpu, sphere_paths):
    """An inward offset deeper than the band is where it should be.

    Beyond the exact band the fill used to store only the distance to the
    band, so every deep value came out about a band radius (`_BAND_VOXELS`
    voxels) too shallow, and an inward offset or shell of an imported mesh
    landed that much too deep. It now adds the band radius less one voxel
    diagonal, which provably keeps it a lower bound. Checked against
    trimesh's brute-force distance to the triangles.
    """
    import trimesh
    mesh = trimesh.load(sphere_paths["stl"])
    pts = _deep_points(gpu, 1500, seed=5)
    got = _probe(gpu, pts).astype(np.float64)
    truth = -trimesh.proximity.signed_distance(mesh, pts)    # trimesh is positive inside
    short = got - truth                                      # > 0: shallower than the truth
    diag = float(np.linalg.norm(gpu.spacing))

    assert short.min() > -1e-3, (
        f"a deep value over-estimates the distance by {-short.min():.4f} (tunneling risk)")
    assert short.max() < 1.25 * diag, (
        f"deep values are up to {short.max():.4f} too shallow (more than 1.25 voxel diagonals, "
        f"{1.25 * diag:.4f}): an inward offset of the mesh lands too deep")


def test_deep_interior_deepens_monotonically(gpu):
    """Walking inwards from the surface to the centre, the field never rises
    by more than float noise: the old fill stepped back up by most of a band
    radius where it took over from the band."""
    t = np.linspace(_RADIUS * 0.98, 0.0, 300)
    d = np.array([0.3, 0.9, 0.2]) / np.linalg.norm([0.3, 0.9, 0.2])
    got = _probe(gpu, (t[:, None] * d).astype(np.float32))
    rise = (got - np.minimum.accumulate(got)).max()
    assert rise < 0.25 * float(np.linalg.norm(gpu.spacing)), f"the field rises by {rise:.4f} going inwards"


def test_flat_mesh_has_a_grid_along_its_thin_axis(tmp_path):
    """A mesh with zero extent on one axis (a plane) used to get zero padding
    there, so grid_size was 0 and evaluating it raised ZeroDivisionError."""
    import trimesh
    from fluidform.mesh_object import MeshObject

    path = tmp_path / "plane.stl"
    trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 1]],
                    faces=[[0, 1, 2], [1, 3, 2]]).export(path)
    plane = MeshObject(str(path), grid_res=16)
    assert np.all(np.asarray(plane.spacing) > 0), f"spacing {plane.spacing}"
    d = plane.evaluate(np.array([[0.5, 0.0, 0.5], [0.5, 0.3, 0.5], [0.5, -0.2, 0.5]]))
    assert np.allclose(np.abs(d), [0.0, 0.3, 0.2], atol=0.02), f"distances {d}"


def test_single_point_mesh_raises(tmp_path):
    """A mesh whose vertices are all at one point has no size to grid."""
    import trimesh
    from fluidform.mesh_object import MeshObject

    path = tmp_path / "point.stl"
    trimesh.Trimesh(vertices=[[1, 1, 1]] * 3, faces=[[0, 1, 2]], process=False).export(path)
    with pytest.raises(ValueError, match="no extent"):
        MeshObject(str(path), grid_res=8)
