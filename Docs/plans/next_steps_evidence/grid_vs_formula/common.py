"""Shared helpers for the grid-vs-formula measurements (question: where is a baked
grid faster or slower than the formula, and what does it cost in accuracy)."""
import json, os, sys, threading, time
import numpy as np
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
RSS_CAP = 14 * (1 << 30)
_proc = psutil.Process()
_peak = [0]


def rss():
    return _proc.memory_info().rss


def _watch():
    while True:
        r = rss()
        _peak[0] = max(_peak[0], r)
        if r > RSS_CAP:
            sys.stderr.write(f"RSS CAP: {r / 2**30:.1f} GiB > 14 GiB, killing\n")
            emit("rss_cap", dict(rss_gib=r / 2**30, note="killed at cap: lower bound only"))
            os._exit(77)
        time.sleep(0.2)


threading.Thread(target=_watch, daemon=True).start()
_out = [None]


def open_results(name):
    _out[0] = os.path.join(HERE, "results", name + ".jsonl")
    os.makedirs(os.path.dirname(_out[0]), exist_ok=True)


def emit(kind, rec):
    rec = dict(kind=kind, gpu=gpu_on(), **rec)
    rec["peak_rss_gib"] = round(max(_peak[0], rss()) / 2**30, 2)
    line = json.dumps(rec, default=float)
    print(line, flush=True)
    if _out[0]:
        with open(_out[0], "a") as f:
            f.write(line + "\n")


def gpu_on():
    try:
        from fluidform.ir import wgsl_run
        return bool(wgsl_run.available())
    except Exception:
        return False


class T:
    def __enter__(self):
        self.t = time.perf_counter(); return self
    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t


def timed(fn, repeat=1):
    """(best seconds, all seconds, last result)."""
    ts, out = [], None
    for _ in range(repeat):
        t = time.perf_counter(); out = fn(); ts.append(time.perf_counter() - t)
    return min(ts), ts, out


# ---- scenes -------------------------------------------------------------------------
def objects(name):
    from fluidform.primitives import Box, Sphere, Cylinder, RoundedBox
    from fluidform.infills import Gyroid
    if name == "prims":       # the typical few-object scene
        return [Box(center=(-26, 0, 0), bounds=(10, 10, 10)), Sphere(center=(0, 0, 0), radius=12),
                Cylinder(radius=8, height=24, center=(26, 0, 0))]
    if name == "csg":         # one part, a deep CSG tree: plate, 24 holes, 4 bosses
        part = Box(center=(0, 0, 0), bounds=(30, 4, 20))
        for i in range(4):
            part.union(Cylinder(radius=5, height=16, center=(-21 + 14 * i, 4, 12 if i % 2 else -12)), k=1.0)
        for i in range(6):
            for j in range(4):
                part.subtraction(Cylinder(radius=1.6, height=30, center=(-25 + 10 * i, 0, -15 + 10 * j)), k=0.0)
        return [part]
    if name == "lattice":     # a bakeable lattice (period 8 mm) in a 60 mm cube
        b = Box(center=(0, 0, 0), bounds=(30, 30, 30))
        b.intersection(Gyroid(period=8.0, thickness=0.35), k=0.0)
        return [b]
    if name == "lattice_fine":  # period 2 mm in the same cube: under the bakeable limit of 4 mm
        b = Box(center=(0, 0, 0), bounds=(30, 30, 30))
        b.intersection(Gyroid(period=2.0, thickness=0.35), k=0.0)
        return [b]
    if name == "lattice_fine_rev":  # the same solid written the other way round: Gyroid.intersection(Box)
        g = Gyroid(period=2.0, thickness=0.35)
        g.intersection(Box(center=(0, 0, 0), bounds=(30, 30, 30)), k=0.0)
        return [g]
    if name == "many":        # 216 small primitives
        out = []
        rng = np.random.default_rng(1)
        for i in range(6):
            for j in range(6):
                for k in range(6):
                    c = (-25 + 10 * i, -25 + 10 * j, -25 + 10 * k)
                    r = float(rng.uniform(2.5, 4.5))
                    out.append(Sphere(center=c, radius=r) if (i + j + k) % 2 else Box(center=c, bounds=(r * .8,) * 3))
        return out
    if name == "sphere":
        return [Sphere(center=(0, 0, 0), radius=20)]
    if name == "box":
        return [Box(center=(0, 0, 0), bounds=(20, 12, 8))]
    raise KeyError(name)


CAM = dict(prims=((30, 35, 70), (0, 0, 0)), csg=((35, 45, 60), (0, 0, 0)), lattice=((55, 50, 75), (0, 0, 0)),
           lattice_fine=((55, 50, 75), (0, 0, 0)), lattice_fine_rev=((55, 50, 75), (0, 0, 0)), many=((60, 55, 80), (0, 0, 0)),
           sphere=((30, 30, 50), (0, 0, 0)), box=((35, 30, 45), (0, 0, 0)))


def make_scene(name, sdf_cache=False, grid_detail=1, res=(640, 360), render_mode="low", objs=None, grid_n=None):
    from fluidform.scene_renderer import Scene, Camera
    pos, tgt = CAM.get(name, ((60, 55, 80), (0, 0, 0)))
    sc = Scene(headless=True, res=res, objects=objs if objs is not None else objects(name),
               camera=Camera(pos=pos, target=tgt), sdf_cache=sdf_cache, grid_detail=grid_detail,
               render_mode=render_mode)
    if grid_n is not None and grid_n != 256:
        set_grid_res(sc, grid_n)
    return sc


def set_grid_res(sc, n):
    """UNSUPPORTED CONFIGURATION: Scene hard-codes 256^3; swap the store for the benchmark."""
    from fluidform.grid_store import GridStore
    sc.grid_res = (n, n, n)
    sc.grid_store = GridStore(sc.grid_res)
    sc._grid_dirty = True
    sc._scene_dirty = True


def save_png(path, img, max_kb=300):
    from PIL import Image
    a = (np.clip(np.asarray(img)[..., :3], 0, 1) * 255 + 0.5).astype(np.uint8)
    im = Image.fromarray(a)
    while True:
        im.save(path, optimize=True)
        if os.path.getsize(path) <= max_kb * 1024 or min(im.size) < 200:
            break
        im = im.resize((im.size[0] * 3 // 4, im.size[1] * 3 // 4), Image.LANCZOS)
    return os.path.getsize(path)
