"""Peak memory of NumPy vs Rust-tape evaluation, one measurement per subprocess.

usage: python mem.py            (driver: runs every case in fresh subprocesses)
       python mem.py CASE SCENE POINTS ENGINE   (worker)
POINTS: rand2M | gridN (N^3 grid). ENGINE: numpy | numpy_tm (tracemalloc) | rust1 | rustall
Reports maxrss growth over the post-points baseline (bytes; macOS ru_maxrss is bytes).
"""
import os, sys, json, resource, subprocess, time
import numpy as np


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def worker(scene, pts, engine):
    from fluidform.ir import numpy_eval
    from scenes import SCENES
    from rs import compile
    import fluidform
    assert os.path.dirname(os.path.dirname(fluidform.__file__)) == os.environ["WT"], fluidform.__file__
    node = SCENES[scene]()
    t, tp = compile(node)
    if pts == "rand2M":
        p = np.random.default_rng(0).uniform(-2, 2, (2_000_000, 3))
    else:
        N = int(pts[4:]); g = np.linspace(-2, 2, N)
        p = np.empty((N, N, N, 3)); p[..., 0] = g[:, None, None]; p[..., 1] = g[None, :, None]; p[..., 2] = g[None, None, :]
        p = p.reshape(-1, 3)
    # warm (small) so imports / code paths are paged in before the baseline
    numpy_eval.evaluate(node, p[:1000]); t.eval(p[:1000], threads=1)
    base = rss()
    r0 = resource.getrusage(resource.RUSAGE_SELF); t0 = time.perf_counter()
    if engine == "numpy_tm":
        import tracemalloc
        tracemalloc.start(); out = numpy_eval.evaluate(node, p); _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
    elif engine == "numpy":
        out = numpy_eval.evaluate(node, p); peak = None
    else:
        out = t.eval(p, threads=1 if engine == "rust1" else 0); peak = None
    wall = time.perf_counter() - t0; r1 = resource.getrusage(resource.RUSAGE_SELF)
    print(json.dumps(dict(scene=scene, pts=pts, engine=engine, n=len(p), points_bytes=p.nbytes, out_bytes=out.nbytes,
                          base_rss=base, rss_growth=rss() - base, tm_peak=peak, wall=wall,
                          cpu=(r1.ru_utime + r1.ru_stime) - (r0.ru_utime + r0.ru_stime))))


def driver():
    py = sys.executable
    print("load:", subprocess.check_output(["uptime"]).decode().strip(), flush=True)
    cases = [(s, p) for s in ("union50", "mix120") for p in ("rand2M", "grid256")]
    if len(sys.argv) > 1 and sys.argv[1] == "--grid":
        cases = [(s, f"grid{N}") for s in ("union50", "mix120") for N in sys.argv[2:]]
    for s, p in cases:
        for e in ("numpy_tm", "numpy", "rust1", "rustall"):
            o = subprocess.run([py, __file__, "w", s, p, e], capture_output=True, text=True)
            if o.returncode:
                print("FAIL", s, p, e, o.stderr[-500:]); continue
            d = json.loads(o.stdout.strip().splitlines()[-1]); M = 2**20
            tm = f"{d['tm_peak']/M:8.0f}" if d["tm_peak"] else "       -"
            print(f"{s:8s} {p:8s} {e:9s} N={d['n']:>9d} pts={d['points_bytes']/M:6.0f}MB out={d['out_bytes']/M:5.0f}MB "
                  f"base_rss={d['base_rss']/M:6.0f}MB rss_growth={d['rss_growth']/M:7.0f}MB tm_peak={tm}MB "
                  f"wall={d['wall']:7.3f}s cpu={d['cpu']:7.2f}s", flush=True)
    print("load:", subprocess.check_output(["uptime"]).decode().strip())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "w":
        worker(*sys.argv[2:5])
    else:
        driver()
