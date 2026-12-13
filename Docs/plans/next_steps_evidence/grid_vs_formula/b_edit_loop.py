"""B. Interactive edit loop on the headless viewer (Scene.render -> Viewer -> SceneSync -> PathSession):
edit-to-first-frame latency for a parameter edit, a structural edit (object added), a camera move and a
grid edit, with the SDF cache off (formula) and on (256^3 grid, rebaked on every object change).
usage: b_edit_loop.py <scene> [grid_n]"""
import sys, time
import numpy as np
import common as C

name = sys.argv[1]
grid_n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
C.open_results("b_edit_loop")
RES = (960, 540)
from fluidform.primitives import Sphere


def wait(sc):
    v = sc._viewer
    v.device.queue.read_buffer(v.session.display, 0, 16)


def frame(sc):
    t = time.perf_counter(); sc.render(); wait(sc); return time.perf_counter() - t


def med(x):
    return round(float(np.median(x)) * 1000, 2)


def tweak(sc, i):
    o = sc.objects[0] if name != "prims" else sc.objects[1]
    if hasattr(o, "radius") and not hasattr(o, "bounds"):
        o.radius = float(o.radius) + (0.25 if i % 2 == 0 else -0.25)
    else:
        b = tuple(float(x) for x in o.bounds)
        o.bounds = tuple(x + (0.25 if i % 2 == 0 else -0.25) for x in b)


for mode, cache in (("formula", False), ("grid", True)):
    if grid_n != 256 and not cache:
        continue
    sc = C.make_scene(name, sdf_cache=cache, res=RES, grid_n=grid_n)
    rec = dict(scene=name, mode=mode, res=RES, n_objects=len(sc.objects), grid_n=grid_n if cache else None,
               supported=(grid_n == 256))
    try:
        rec["first_frame_s"] = round(frame(sc), 3)             # compile + (bake) + one frame
        print("  first frame done", f"rss {C.rss() / 2**30:.1f} GiB", flush=True)
        rec["still_frame_ms"] = med([frame(sc) for _ in range(12)])
        # parameter edit: no recompile expected
        tot, bake, rebuilt = [], [], 0
        for i in range(8):
            sid = id(sc._viewer.session)
            tweak(sc, i)
            t0 = time.perf_counter()
            sc.sync_objects_to_gpu()
            tb = time.perf_counter()
            sc._ensure_grid_clean()                            # the rebake (no-op with the cache off)
            bake.append(time.perf_counter() - tb)
            sc.render(); wait(sc)
            tot.append(time.perf_counter() - t0)
            rebuilt += id(sc._viewer.session) != sid
        print("  param edits done", f"rss {C.rss() / 2**30:.1f} GiB", flush=True)
        rec["param_edit_ms"] = med(tot[1:]); rec["param_edit_bake_ms"] = med(bake[1:])
        rec["param_edit_all_ms"] = [round(x * 1000, 1) for x in tot]
        rec["param_edit_session_rebuilds"] = int(rebuilt)
        # structural edit: one more object, then removed
        st = []
        for i in range(3):
            t0 = time.perf_counter()
            sc.add_object(Sphere(center=(0, 30 + i, 0), radius=3.0 + i))
            sc.sync_objects_to_gpu(); sc.render(); wait(sc)
            st.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            sc.remove_object(len(sc.objects) - 1)
            sc.sync_objects_to_gpu(); sc.render(); wait(sc)
            st.append(time.perf_counter() - t0)
        rec["struct_edit_all_ms"] = [round(x * 1000, 1) for x in st]
        rec["struct_edit_ms"] = med(st)
        # camera orbit
        pos = np.array(C.CAM[name][0], float)
        cm = []
        for i in range(24):
            a = 0.03 * (i + 1)
            sc.camera.pos = (pos[0] * np.cos(a) - pos[2] * np.sin(a), pos[1], pos[0] * np.sin(a) + pos[2] * np.cos(a))
            cm.append(frame(sc))
        rec["camera_move_ms"] = med(cm[4:])
        rec["motion_stride"] = int(sc._viewer.session.governor.stride)
        # grid edits (they pin the cache on, so run last)
        ge = {}
        if grid_n > 256:
            rec["grid_edit_note"] = "smoothen and fillet left out: at 512^3 they fall back to SciPy and pass 14 GiB (see c_grid_edits 512)"
        for label, fn in (("offset", lambda: sc.offset(0.3)), ("shell", lambda: sc.shell(0.8)),
                          ("smoothen", lambda: sc.smoothen(0.5)), ("fillet", lambda: sc.fillet(0.5)))[:2 if grid_n > 256 else 4]:
            sc.sync_objects_to_gpu(); sc._ensure_grid_clean()   # start each from a fresh bake
            if not cache and label == "offset":
                pass
            print("  grid edit", label, f"rss {C.rss() / 2**30:.1f} GiB", flush=True)
            t0 = time.perf_counter(); fn(); t1 = time.perf_counter()
            sc.render(); wait(sc)
            ge[label] = dict(op_ms=round((t1 - t0) * 1000, 1), to_frame_ms=round((time.perf_counter() - t0) * 1000, 1))
        rec["grid_edit"] = ge
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    C.emit("b_edit_loop", rec)
    del sc
