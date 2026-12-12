import os, sys, time, resource, cProfile, pstats, io, subprocess, json, re
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)

def load():
    return os.getloadavg()[0]

def force_cpu():
    """No GPU anywhere: wgsl_run.available() -> False (there's no env switch)."""
    from fluidform.ir import wgsl_run
    wgsl_run.available = lambda: False
    def nodev():
        raise RuntimeError("GPU disabled for profiling")
    wgsl_run._get_device = nodev

RESULTS = []
def timed(label, fn, reps=1):
    out = None
    rows = []
    for r in range(reps):
        l0 = load()
        w0, c0 = time.perf_counter(), time.process_time()
        out = fn()
        w, c = time.perf_counter() - w0, time.process_time() - c0
        rows.append((w, c))
        print(f"  [{label}] rep{r} wall {w:8.3f}s  cpu {c:8.3f}s  load {l0:.1f}", flush=True)
    RESULTS.append(dict(label=label, wall=[x[0] for x in rows], cpu=[x[1] for x in rows], load=load()))
    return out

# classification of cProfile tottime by where the function lives
def klass(fn):
    f, line, name = fn
    s = f + " " + name
    if "fluidform" in f or "Examples" in f:
        return "b:fluidform-py (incl. inline numpy operators)"
    if "numpy" in s or "ufunc" in s or "ndarray" in s or "method 'reduce'" in s or "'numpy." in s:
        return "a:numpy"
    if "skimage" in s:
        return "c:skimage"
    if "scipy" in s or "_sparsetools" in s or "superlu" in s or "ckdtree" in s.lower():
        return "c:scipy"
    if "trimesh" in s:
        return "c/b:trimesh"
    if "wgpu" in s:
        return "d:wgpu"
    if "built-in method io" in s or "write" in name or "_io" in s:
        return "e:io"
    if f == "~":
        return "builtin:" + name[:40]
    return "other-py:" + os.path.basename(f)

def profile(label, fn, top=25):
    pr = cProfile.Profile()
    l0 = load(); w0, c0 = time.perf_counter(), time.process_time()
    pr.enable(); out = fn(); pr.disable()
    w, c = time.perf_counter() - w0, time.process_time() - c0
    st = pstats.Stats(pr)
    st.dump_stats(os.path.join(OUT, re.sub(r"\W+", "_", label) + ".prof"))
    agg = {}
    for fnk, (cc, nc, tt, ct, callers) in st.stats.items():
        k = klass(fnk); agg[k] = agg.get(k, 0) + tt
    tot = sum(agg.values())
    print(f"=== PROFILE {label}: wall {w:.3f}s cpu {c:.3f}s (profiled) load {l0:.1f}")
    for k, v in sorted(agg.items(), key=lambda kv: -kv[1])[:12]:
        print(f"    {v:8.3f}s {100*v/tot:5.1f}%  {k}")
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(top)
    txt = s.getvalue(); i = txt.find("ncalls")
    print("\n".join(l[:200] for l in txt[i:].splitlines()[:top+1]))
    s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(top)
    txt = s.getvalue(); i = txt.find("ncalls")
    print("  -- cumulative --")
    print("\n".join(l[:200] for l in txt[i:].splitlines()[:top+1]))
    return out
