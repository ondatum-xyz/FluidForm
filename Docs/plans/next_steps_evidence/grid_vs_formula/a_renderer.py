"""A. Renderer: formula (analytic BVH march) vs baked grid (sdf_cache) vs grid + detail bricks.
usage: a_renderer.py <scene> [grid_n] [--png]
Per mode: bake time, WgslScene build, primary-ray trace ms and steps, path-trace ms/sample
(low and full), depth error against the formula, image difference against the formula."""
import sys, time
import numpy as np
import common as C

name = sys.argv[1]
grid_n = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 256
png = "--png" in sys.argv
C.open_results("a_renderer")
RES = (640, 360)
from fluidform.ir.from_scene import wgsl_inputs
from fluidform.ir import wgsl_run

modes = [("formula", False, 1), ("grid", True, 1), ("grid_detail4", True, 4)]
if grid_n != 256:
    modes = [("formula", False, 1), ("grid", True, 1)]
ref = {}
imgs = {}
for mode, cache, detail in modes:
    sc = C.make_scene(name, sdf_cache=cache, grid_detail=detail, res=RES, grid_n=grid_n)
    pos, tgt = C.CAM[name]
    rec = dict(scene=name, mode=mode, grid_n=grid_n if cache else None, n_objects=len(sc.objects), res=RES,
               supported=(grid_n == 256),
               bakeable=[bool(getattr(o, 'bakeable', True)) for o in sc.objects][:4])
    try:
        sc.sync_objects_to_gpu(_keep_grid_edits=True)
        with C.T() as t:
            sc._ensure_grid_clean()
        rec["bake_s"] = round(t.s, 3) if cache else 0.0
        if cache:
            st = sc.grid_store
            rec["grid_mib"] = round(st.array.nbytes / 2**20, 1)
            d = st.detail
            if d is not None:
                rec["detail_mib"] = round(sum(getattr(d, a).nbytes for a in ("index", "bricks") if hasattr(d, a)) / 2**20, 1)
                rec["detail_bricks"] = int(len(d.bricks)) if hasattr(d, "bricks") else None
            else:
                rec["detail_mib"] = 0.0
            rec["voxel_mm"] = [round(float(x), 4) for x in (np.asarray(sc.grid_size, float) / (np.array(sc.grid_res) - 1))]
            rec["has_analytic_layer"] = int(sc.has_analytic_layer)
        with C.T() as t:
            ws, mats, lights, env = wgsl_inputs(sc)
        rec["wgsl_scene_build_s"] = round(t.s, 3)
        # primary rays
        with C.T() as t:
            depth, ids, steps = ws.trace(pos, tgt, RES, t_max=400.0)
        rec["trace_first_s"] = round(t.s, 3)        # includes the shader compile
        best1, _, _ = C.timed(lambda: ws.trace(pos, tgt, RES, t_max=400.0), 3)
        best11, _, _ = C.timed(lambda: ws.trace(pos, tgt, RES, t_max=400.0, repeat=11), 3)
        rec["trace_ms"] = round((best11 - best1) / 10 * 1000, 3)
        hit = depth > 0
        rec["hit_frac"] = round(float(hit.mean()), 4)
        rec["mean_steps"] = round(float(steps.mean()), 1)
        rec["mean_steps_hit"] = round(float(steps[hit].mean()), 1) if hit.any() else None
        if mode == "formula":
            ref["depth"], ref["hit"] = depth, hit
        elif "depth" in ref:
            both = hit & ref["hit"]
            e = np.abs(depth[both] - ref["depth"][both])
            rec["depth_err_mm"] = dict(mean=float(e.mean()), p50=float(np.median(e)), p99=float(np.percentile(e, 99)),
                                       max=float(e.max()))
            rec["hit_mismatch_px"] = int((hit != ref["hit"]).sum())
            rec["hit_px"] = int(ref["hit"].sum())
        # path tracer
        for low in (True, False):
            key = "low" if low else "full"
            sess = ws.session(RES, mats, lights, env, max_bounces=3, low=low)
            sess.set_camera(pos, tgt)
            sess._build_tiles()
            with C.T() as t:
                sess.sample(0); sess._show(1); sess.device.queue.read_buffer(sess.display, 0, 16)
            rec[f"pt_{key}_first_s"] = round(t.s, 3)
            for k in range(1, 4):
                sess.sample(k)
            sess.device.queue.read_buffer(sess.display, 0, 16)
            N = 24
            with C.T() as t:
                for k in range(4, 4 + N):
                    sess.sample(k)
                sess._show(1); sess.device.queue.read_buffer(sess.display, 0, 16)
            rec[f"pt_{key}_ms_per_sample"] = round(t.s / N * 1000, 3)
            if low:
                for k in range(4 + N, 64):
                    sess.sample(k)
                img = np.asarray(sess.image(), np.float32).transpose(1, 0, 2)[::-1]
                imgs[mode] = img
                if mode != "formula" and "formula" in imgs:
                    d = img - imgs["formula"]
                    rec["img_rmse_vs_formula"] = float(np.sqrt((d ** 2).mean()))
                    rec["img_px_over_0p1"] = float((np.abs(d).max(-1) > 0.1).mean())
            del sess
    except Exception as e:
        import traceback; traceback.print_exc()
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    C.emit("a_renderer", rec)
    del sc
    wgsl_run.release_buffers()

if png and len(imgs) >= 2:
    # one strip: formula | grid | grid+detail, centre crop at full resolution
    keys = [k for k in ("formula", "grid", "grid_detail4") if k in imgs]
    h, w = imgs[keys[0]].shape[:2]
    crop = [imgs[k][h // 2 - 110:h // 2 + 110, w // 2 - 150:w // 2 + 150] for k in keys]
    strip = np.concatenate(crop, axis=1)
    import os
    os.makedirs(os.path.join(C.HERE, "png"), exist_ok=True)
    p = os.path.join(C.HERE, "png", f"a_{name}_formula_grid_detail.png")
    print("png", p, C.save_png(p, strip), "bytes; panels:", keys)
