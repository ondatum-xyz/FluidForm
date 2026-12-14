"""
Tests/test_cpu_parallel.py
==========================
`fluidform.cpu_parallel`: SDFs evaluated on the CPU in chunks on a thread pool.

  P1  map_rows: threaded equals one call bitwise (arrays and tuples, odd chunk
      sizes); small inputs, one worker or threaded=False run in the calling thread
  P2  an exception in a chunk is raised to the caller; the pool still works after
  P3  a call from one of the pool's own threads runs inline (no deadlock)
  P4  workers: the default min(4, cpu_count), FLUIDFORM_CPU_THREADS, set_workers
  P5  thread_safe: a Custom node (CustomSDF.sdf_numpy) is not threaded unless its
      function or object sets THREAD_SAFE
  P6  sample_grid / sample_points (ids, reach) / GeometryObject.evaluate on NumPy:
      threaded results bitwise equal to one worker's, with library shapes, a lattice
      and CustomSDFs; user code that hasn't opted in runs on the calling thread only

Run standalone:
    python Tests/test_cpu_parallel.py
"""
import os
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fluidform import cpu_parallel as cp, scene_sampling
from fluidform.custom_sdf import CustomSDF
from fluidform.infills import Gyroid
from fluidform.ir import nodes as n
from fluidform.primitives import Box, Sphere, Torus
from fluidform.references import RefPlane
from fluidform.scene_renderer import Scene
from fluidform.vec import Vec

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


V = lambda *a: Vec([float(x) for x in a])


class small_chunks:
    """Thread inputs of a few thousand points (the defaults need 512k)."""

    def __init__(self, chunk=997, workers=4):
        self.chunk, self.workers = chunk, workers

    def __enter__(self):
        self.keep = cp.CHUNK, cp.MIN_POINTS
        cp.CHUNK, cp.MIN_POINTS = self.chunk, 2 * self.chunk
        cp.set_workers(self.workers)

    def __exit__(self, *exc):
        cp.CHUNK, cp.MIN_POINTS = self.keep
        cp.set_workers(None)


def bitwise(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def f(q):
    return np.sin(q[:, 0] * 3.1) * np.exp(-q[:, 1] ** 2) + np.hypot(q[:, 2], q[:, 0])


def test_map_rows():
    print("P1 map_rows")
    p = np.random.default_rng(0).normal(size=(20_011, 3))
    p[:4] = [[0, 0, 0], [np.inf, 0, 0], [np.nan, 1, 1], [1e-300, 0, 0]]
    with np.errstate(all="ignore"):
        one = f(p)
        with small_chunks():
            got = cp.map_rows(f, p)
            pair = cp.map_rows(lambda q: (f(q).astype(np.float32), np.arange(len(q), dtype=np.int32)), p)
            rows = cp.map_rows(lambda q: q * 2.0, p)
    check("threaded equals one call, bitwise (inf, NaN, denormal)", bitwise(got, one))
    check("tuples joined in order", bitwise(pair[0], one.astype(np.float32))
          and pair[1].dtype == np.int32 and pair[1][997] == 0 and pair[1][996] == 996)
    check("(n, 3) results joined", bitwise(rows, p * 2.0))
    with small_chunks(), np.errstate(invalid="raise"):
        try:
            cp.map_rows(lambda q: np.sqrt(q[:, 0] - 10.0), p)
            raised = False
        except FloatingPointError:
            raised = True
    check("the caller's np.errstate applies on the pool threads", raised)
    seen = set()

    def where(q):
        seen.add(threading.get_ident())
        return q[:, 0].copy()

    with small_chunks():
        cp.map_rows(where, p)
    check("big inputs run on pool threads", threading.get_ident() not in seen and len(seen) >= 1, f"{len(seen)} threads")
    for label, kw, ctx in (("small input", {}, small_chunks(chunk=50_000)),
                           ("threaded=False", {"threaded": False}, small_chunks()),
                           ("one worker", {}, small_chunks(workers=1))):
        seen.clear()
        with ctx:
            r = cp.map_rows(where, p, **kw)
        check(f"{label}: the calling thread only", seen == {threading.get_ident()} and bitwise(r, p[:, 0]))
    calls = []
    r = cp.map_rows(lambda q: calls.append(len(q)) or q[:, 0].copy(), p, threaded=False, serial_chunk=7000)
    check("unthreaded: serial_chunk-point pieces", calls == [7000, 7000, 6011] and bitwise(r, p[:, 0]))
    check("empty input", cp.map_rows(f, np.zeros((0, 3))).shape == (0,))


def test_exceptions():
    print("P2 exceptions")
    p = np.zeros((10_000, 3))

    def boom(q):
        if q is not None and len(q) and threading.current_thread().name.startswith("fluidform-cpu"):
            raise RuntimeError("chunk failed")
        return q[:, 0]

    with small_chunks():
        try:
            cp.map_rows(boom, p)
            raised = False
        except RuntimeError as e:
            raised = str(e) == "chunk failed"
        check("a chunk's exception reaches the caller", raised)
        check("the pool works after it", bitwise(cp.map_rows(lambda q: q[:, 1].copy(), p), p[:, 1]))


def test_nested():
    print("P3 nested calls")
    p = np.random.default_rng(1).normal(size=(10_000, 3))
    out = {}

    def outer(q):
        return cp.map_rows(f, q)        # from a pool thread: must run inline

    def run():
        with small_chunks(chunk=500, workers=2):
            out["r"] = cp.map_rows(outer, p)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(60)
    check("a nested map_rows finishes (no deadlock)", not t.is_alive())
    check("and gives the same result", "r" in out and bitwise(out["r"], f(p)))


def test_workers():
    print("P4 workers")
    keep = os.environ.pop("FLUIDFORM_CPU_THREADS", None)
    try:
        cp.set_workers(None)
        check("default min(4, cpu_count)", cp.workers() == max(1, min(4, os.cpu_count() or 1)), str(cp.workers()))
        os.environ["FLUIDFORM_CPU_THREADS"] = "3"
        check("FLUIDFORM_CPU_THREADS", cp.workers() == 3)
        cp.set_workers(2)
        check("set_workers wins over the environment", cp.workers() == 2)
        try:
            cp.set_workers(0)
            check("set_workers(0) raises", False)
        except ValueError:
            check("set_workers(0) raises", True)
    finally:
        os.environ.pop("FLUIDFORM_CPU_THREADS", None)
        if keep is not None:
            os.environ["FLUIDFORM_CPU_THREADS"] = keep
        cp.set_workers(None)


class Blob(CustomSDF):
    WGSL = "return length(p) - k[0] + 0.1 * sin(5.0 * p.x);"
    threads = set()

    def __init__(self, r, **kw):
        super().__init__(**kw)
        self.r = r

    def sdf_params(self):
        return (self.r,)

    def sdf_numpy(self, p, k):
        type(self).threads.add(threading.get_ident())
        return np.linalg.norm(p, axis=1) - k[0] + 0.1 * np.sin(5.0 * p[:, 0])

    def sdf_bounds(self):
        return (-1.5, -1.5, -1.5), (1.5, 1.5, 1.5)


class SafeBlob(Blob):
    THREAD_SAFE = True
    threads = set()


def test_thread_safe():
    print("P5 thread_safe")
    lib = Sphere(center=V(0, 0, 0), radius=1.0).union(Torus(center=V(1, 0, 0), tx=.5, ty=.1), 0.1).to_ir()
    check("library shapes are threaded", cp.thread_safe([lib]))
    check("a CustomSDF is not, by default", not cp.thread_safe([lib, Blob(1.0).to_ir()]))
    check("a CustomSDF under a boolean is found", not cp.thread_safe([n.Union(lib, Blob(1.0).to_ir(), 0.1)]))
    check("THREAD_SAFE = True on the class opts in", cp.thread_safe([SafeBlob(1.0).to_ir()]))

    def fn(p, k):
        return p[:, 0]

    raw = n.Custom("return p.x;", fn)
    check("a bare Custom function is not threaded", not cp.thread_safe([raw]))
    fn.THREAD_SAFE = True
    check("unless the function sets THREAD_SAFE", cp.thread_safe([raw]))


def _scene(objs):
    return Scene(objects=objs, res=(64, 48), headless=True, build_volume=None, sdf_cache=False)


def test_sampling():
    print("P6 sampling")
    lattice = Gyroid(period=0.5, thickness=0.3).intersection(Box(center=V(0, 0, 0), bounds=V(1.2, 1.2, 1.2)), 0.0)
    shapes = [Sphere(center=V(-.5, 0, 0), radius=.7).union(Torus(center=V(.6, 0, 0), tx=.5, ty=.12), 0.1),
              Box(center=V(0, .8, 0), bounds=V(.4, .3, .5)).subtraction(Sphere(center=V(0, 1, 0), radius=.3), .05),
              lattice, RefPlane()]
    scenes = {"library": _scene(shapes),
              "custom": _scene(shapes[:2] + [Blob(.8, center=V(.3, 0, 0))]),
              "custom_safe": _scene(shapes[:2] + [SafeBlob(.8, center=V(.3, 0, 0))])}
    args = ((-2.0, -2.0, -2.0), (0.11, 0.1, 0.12), (37, 41, 33))
    pts = np.random.default_rng(2).uniform(-2, 2, (30_000, 3))

    def run(sc):
        return (scene_sampling.sample_grid(sc, *args, backend="numpy", with_ids=True)
                + scene_sampling.sample_points(sc, pts, backend="numpy", with_ids=True)
                + (scene_sampling.sample_points(sc, pts, backend="numpy", reach=0.3),
                   sc.objects[0].evaluate(pts), sc.objects[-1].evaluate(pts)))

    me = threading.get_ident()
    for name, sc in scenes.items():
        cp.set_workers(1)
        try:
            want = run(sc)
        finally:
            cp.set_workers(None)
        Blob.threads.clear()
        SafeBlob.threads.clear()
        with small_chunks():
            got = run(sc)
        check(f"{name}: grid, ids, points, reach and evaluate bitwise equal to one worker",
              all(bitwise(a, b) for a, b in zip(got, want)))
        if name == "custom":
            check("user code that hasn't opted in ran on the calling thread only", Blob.threads == {me},
                  str(len(Blob.threads)))
        if name == "custom_safe":
            check("THREAD_SAFE user code ran on pool threads", len(SafeBlob.threads - {me}) >= 1)


if __name__ == "__main__":
    test_map_rows()
    test_exceptions()
    test_nested()
    test_workers()
    test_thread_safe()
    test_sampling()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
