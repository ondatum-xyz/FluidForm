"""SampledDomain (step 4 of Docs/plans/next_steps.md): one sampling of a scene
that several exports read, and the CPU grid sampler's chunked points.

  D1  the domain's grid is the exporters' own; ``sdf`` is ``sample_grid(rendered=True)``
      bit for bit and read-only; ``value`` interpolates it
  D2  STL, 3MF and tessellated STEP through one domain sample the scene once, and write
      the bytes they write without a domain
  D3  two materials: multi-material STL then 3MF sample each group once
  D4  a grid meshed in blocks: the second export reuses every block
  D5  a domain is a snapshot: a moved object, a grid edit, another scene or a different
      ``printed_only`` raises
  D6  NumPy ``sample_grid`` builds its points chunk by chunk: the values (and ids) are
      those of the whole point array evaluated at once
"""
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fluidform as ff
from fluidform import MarchingCubes, SampledDomain, marching_cubes, scene_sampling

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _scene(two_colours=False):
    body = ff.Sphere((0, 0, 0), 8.0, color=(0.8, 0.2, 0.2)).subtraction(ff.Box((3, 0, 0), (6, 6, 6)), k=0.5)
    ring = ff.Torus((0, 6, 0), 5.0, 1.2, color=(0.2, 0.3, 0.8) if two_colours else (0.8, 0.2, 0.2))
    return ff.Scene(name="domain", headless=True, objects=[body, ring])


class _Count:
    """Counts the samples ``scene_sampling.sample_grid`` is asked for (outermost calls only)."""

    def __enter__(self):
        self.samples, self.calls, self._depth = 0, 0, 0
        self._orig = scene_sampling.sample_grid

        def counting(scene, origin, step, shape, *a, **kw):
            if self._depth == 0:
                self.samples += int(np.prod(shape))
                self.calls += 1
            self._depth += 1
            try:
                return self._orig(scene, origin, step, shape, *a, **kw)
            finally:
                self._depth -= 1
        scene_sampling.sample_grid = counting
        return self

    def __exit__(self, *exc):
        scene_sampling.sample_grid = self._orig


def _sha(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def test_grid():
    print("D1 the grid and its samples")
    sc = _scene()
    dom = SampledDomain(sc, resolution=48)
    origin, step, shape = marching_cubes._sampling_grid(sc, 48)
    check("the grid is the exporters' own", np.array_equal(dom.origin, origin.astype(np.float64))
          and dom.step == float(step[0]) and dom.shape == shape and max(shape) == 48, f"{dom!r}")
    want = scene_sampling.sample_grid(sc, origin, step, shape, rendered=True)
    check("sdf is sample_grid(rendered=True), bit for bit", np.array_equal(dom.sdf, want) and dom.sdf.dtype == np.float32)
    check("the kept array is read-only and returned again", not dom.sdf.flags.writeable and dom.sdf is dom.sdf)
    lo, hi = dom.bounds
    check("bounds are the first and last samples; points() has the same corners",
          np.allclose(dom.points()[0, 0, 0], lo) and np.allclose(dom.points()[-1, -1, -1], hi))
    at = np.array([[-6.0, 0.0, 0.0], [0.0, 6.0, 6.2], [-7.5, 2.0, 1.0]])       # inside the grid
    exact = scene_sampling.sample_points(sc, at)
    check("value() interpolates the samples (within a step of the field itself)",
          np.abs(dom.value(at) - exact).max() < dom.step, f"max diff {np.abs(dom.value(at) - exact).max():.3f} mm")
    d2 = SampledDomain(sc, voxel=0.5)
    check("voxel= sets the spacing", abs(d2.step - 0.5) < 1e-6 and d2.voxel == 0.5)


def test_exports():
    print("D2 three exports, one sampling")
    sc = _scene()
    with tempfile.TemporaryDirectory() as d:
        with _Count() as plain:
            MarchingCubes.export_sdf_to_stl(sc, f"{d}/a.stl", resolution=56)
            MarchingCubes.export_3mf(sc, f"{d}/a.3mf", resolution=56)
            sc.export_step(f"{d}/a.step", resolution=56, analytic=False)
        with _Count() as shared:
            dom = SampledDomain(sc, resolution=56)
            MarchingCubes.export_sdf_to_stl(sc, f"{d}/b.stl", domain=dom)
            MarchingCubes.export_3mf(sc, f"{d}/b.3mf", domain=dom)
            sc.export_step(f"{d}/b.step", domain=dom, analytic=False)
        n = int(np.prod(dom.shape))
        check("without a domain each export samples the grid", plain.samples == 3 * n, f"{plain.samples:,} samples")
        check("with one the scene is sampled once", shared.samples == n and dom.samples_taken == n
              and dom.samples_reused == 2 * n, f"{shared.samples:,} samples; {dom.samples_reused:,} reused")
        check("STL bytes are the same", _sha(f"{d}/a.stl") == _sha(f"{d}/b.stl"))
        check("3MF bytes are the same", _sha(f"{d}/a.3mf") == _sha(f"{d}/b.3mf"))
        step_a, step_b = (Path(f"{d}/{x}.step").read_text().split("ENDSEC;", 1)[1] for x in "ab")
        check("STEP data is the same (the header holds the file's own name)", step_a == step_b)
        with _Count() as again:
            m = MarchingCubes.mesh_scene(sc, domain=dom, tolerance=0.1)
        check("a simplified mesh reads the same samples", again.samples == 0 and m is not None and m.is_watertight)
        check("nbytes is the one grid kept", dom.nbytes == 4 * n, f"{dom.nbytes / 2**20:.1f} MB")
        dom.clear()
        check("clear() drops the samples", dom.nbytes == 0)


def test_groups():
    print("D3 two materials")
    sc = _scene(two_colours=True)
    with tempfile.TemporaryDirectory() as d:
        ref = MarchingCubes.export_multi_material_stl(sc, f"{d}/a", resolution=48)
        MarchingCubes.export_3mf(sc, f"{d}/a.3mf", resolution=48)
        dom = SampledDomain(sc, resolution=48)
        with _Count() as first:
            got = MarchingCubes.export_multi_material_stl(sc, f"{d}/b", domain=dom)
        with _Count() as second:
            MarchingCubes.export_3mf(sc, f"{d}/b.3mf", domain=dom)
        n = int(np.prod(dom.shape))
        check("the first export samples each group", first.samples == 2 * n and len(got) == len(ref) == 2)
        check("the second samples nothing", second.samples == 0, f"{second.samples:,}")
        check("the files are the same", all(_sha(a) == _sha(b) for a, b in zip(ref, got))
              and _sha(f"{d}/a.3mf") == _sha(f"{d}/b.3mf"))


def test_blocks():
    print("D4 a grid meshed in blocks")
    sc = _scene()
    old = marching_cubes.SINGLE_MAX, marching_cubes.BLOCK
    marching_cubes.SINGLE_MAX, marching_cubes.BLOCK = 32, 16
    try:
        ref = MarchingCubes.mesh_scene(sc, resolution=72)
        dom = SampledDomain(sc, resolution=72)
        with _Count() as first:
            a = MarchingCubes.mesh_scene(sc, domain=dom)
        with _Count() as second:
            b = MarchingCubes.mesh_scene(sc, domain=dom)
        check("the first mesh samples a coarse pass and the blocks near the surface",
              first.calls > 2 and first.samples == dom.samples_taken, f"{first.calls} requests")
        check("the second mesh reuses every one", second.samples == 0 and dom.samples_reused == dom.samples_taken)
        check("both are the mesh made without a domain", np.array_equal(a.vertices, ref.vertices)
              and np.array_equal(a.faces, ref.faces) and np.array_equal(b.vertices, ref.vertices))
    finally:
        marching_cubes.SINGLE_MAX, marching_cubes.BLOCK = old


def _raises(fn, *needles):
    try:
        fn()
    except ValueError as e:
        return all(x in str(e) for x in needles), str(e)[:70]
    return False, "no error"


def test_snapshot():
    print("D5 a snapshot")
    sc = _scene()
    dom = SampledDomain(sc, resolution=32)
    MarchingCubes.mesh_scene(sc, domain=dom)
    check("an unchanged scene matches", dom.matches(sc))
    check("printed_only must agree with the domain's",
          *_raises(lambda: MarchingCubes.mesh_scene(sc, printed_only=True, domain=dom), "printed_only"))
    check("another scene's domain is refused", *_raises(lambda: MarchingCubes.mesh_scene(_scene(), domain=dom), "another scene"))
    sc.objects[1].center = (0.0, 7.0, 0.0)
    check("after an object moves the domain no longer matches", not dom.matches(sc))
    check("and reading it raises, saying to make a new one",
          *_raises(lambda: MarchingCubes.mesh_scene(sc, domain=dom), "changed", "new SampledDomain"))
    sc.objects[1].center = (0.0, 6.0, 0.0)
    check("moved back, it matches again", dom.matches(sc) and MarchingCubes.mesh_scene(sc, domain=dom) is not None)
    sc.objects[1].enabled = False
    check("an object switched off is a change", *_raises(lambda: dom.sdf, "changed"))
    sc.objects[1].enabled = True
    sc2 = _scene()
    sc2.use_sdf_cache = 1
    dom2 = SampledDomain(sc2, resolution=32)
    _ = dom2.sdf
    sc2.shell(0.8)
    check("a grid edit is a change", *_raises(lambda: dom2.sdf, "changed"))
    dom3 = SampledDomain(sc2, resolution=32)
    deep = [[-5.0, 0.0, 0.0]]              # 2 mm inside the solid: hollow once shelled
    check("a new domain reads the edited grid (the solid's inside is now outside the wall)",
          dom3.value(deep)[0] > 1.0 and scene_sampling.sample_points(sc, deep)[0] < -1.5
          and MarchingCubes.mesh_scene(sc2, domain=dom3) is not None, f"{dom3.value(deep)[0]:+.2f} mm at {deep[0]}")


def test_chunks():
    print("D6 NumPy sample_grid, points made chunk by chunk")
    sc = _scene(two_colours=True)
    origin, step, shape = np.array([-11.0, -10.0, -9.5]), np.full(3, 0.37), (61, 58, 55)
    ijk = np.stack(np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), -1).reshape(-1, 3)
    pts = origin + ijk * step
    trees, idx = scene_sampling._trees(sc)
    want_d, want_i = scene_sampling._evaluate_points(sc, trees, idx, pts, "numpy", True)
    old = scene_sampling._CHUNK
    scene_sampling._CHUNK = 7919            # many uneven chunks on the serial path
    try:
        d, ids = scene_sampling.sample_grid(sc, origin, step, shape, backend="numpy", with_ids=True)
        d_only = scene_sampling.sample_grid(sc, origin, step, shape, backend="numpy")
    finally:
        scene_sampling._CHUNK = old
    check("distances equal the whole array's, bit for bit", np.array_equal(d.reshape(-1), want_d)
          and np.array_equal(d_only, d))
    check("ids equal too", np.array_equal(ids.reshape(-1), want_i) and set(np.unique(ids)) <= {-1, 0, 1})


if __name__ == "__main__":
    test_grid()
    test_exports()
    test_groups()
    test_blocks()
    test_snapshot()
    test_chunks()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
