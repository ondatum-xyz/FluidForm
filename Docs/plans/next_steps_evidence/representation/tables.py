"""Print the study's tables from the JSON-lines results."""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__))
def rows(n):
    p = os.path.join(H, n + ".jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def tab(title, head, body):
    print("\n## " + title); print("| " + " | ".join(head) + " |"); print("|" + "---|" * len(head))
    for r in body: print("| " + " | ".join(str(x) for x in r) + " |")
f3 = lambda x: f"{x:.3g}"
print("# A surface error (mm; voxels)")
tab("A. grid surface vs formula surface", ["case", "N", "h mm", "lookup", "direction", "mean mm", "p95 mm", "p99 mm", "max mm", "mean vox", "p95 vox", "max vox", ">0.5 vox", ">1 vox"],
    [[r["case"], r["N"], f3(r["h"]), r["mode"], r["direction"], f3(r["mean_mm"]), f3(r["p95_mm"]), f3(r["p99_mm"]), f3(r["max_mm"]), f3(r["mean_vox"]), f3(r["p95_vox"]), f3(r["max_vox"]),
      f"{100*r['frac_gt_half_vox']:.2f}%", f"{100*r['frac_gt_1_vox']:.2f}%"] for r in rows("a_surface")])
tab("A-shoot. grid surface vs formula surface, by search along the normal (HEADLINE)", ["case", "N", "h mm", "lookup", "direction", "mean mm", "p95 mm", "p99 mm", "max mm", "mean vox", "p95 vox", "p99 vox", "max vox", ">0.5 vox", ">1 vox", "none in 2 vox"],
    [[r["case"], r["N"], f3(r["h"]), r["mode"], r["direction"], f3(r["mean_mm"]), f3(r["p95_mm"]), f3(r["p99_mm"]), f3(r["max_mm"]), f3(r["mean_vox"]), f3(r["p95_vox"]), f3(r["p99_vox"]), f3(r["max_vox"]),
      f"{100*r['frac_gt_half_vox']:.2f}%", f"{100*r['frac_gt_1_vox']:.2f}%", f"{100*r['frac_no_surface_within_2_vox']:.2f}%"] for r in rows("a_shoot")])
tab("C-shoot. detail layer surface error by search along the normal", ["case", "N", "factor", "direction", "mean mm", "p95 mm", "p99 mm", "max mm", "mean vox", "p99 vox", "max vox", ">0.5 vox", "none in 2 vox"],
    [[r["case"], r["N"], r["factor"], r["direction"], f3(r["mean_mm"]), f3(r["p95_mm"]), f3(r["p99_mm"]), f3(r["max_mm"]), f3(r["mean_vox"]), f3(r["p99_vox"]), f3(r["max_vox"]), f"{100*r['frac_gt_half_vox']:.2f}%", f"{100*r['frac_no_surface_within_2_vox']:.2f}%"] for r in rows("c_shoot")])
tab("A2. value error within 2 voxels of the surface", ["case", "N", "lookup", "mean mm", "p95 mm", "max mm", "mean vox", "max vox"],
    [[r["case"], r["N"], r["mode"], f3(r["mean_mm"]), f3(r["p95_mm"]), f3(r["max_mm"]), f3(r["mean_vox"]), f3(r["max_vox"])] for r in rows("a_value")])
tab("G. normal error (degrees)", ["case", "N", "source", "tap", "at", "mean", "p50", "p95", "p99", "max"],
    [[r["case"], r["N"], r["mode"], r["tap"], r["at"], f3(r["mean_deg"]), f3(r["p50_deg"]), f3(r["p95_deg"]), f3(r["p99_deg"]), f3(r["max_deg"])] for r in rows("g_normals")])
tab("B1. synthetic thin features, N=128", ["shape", "orient", "t/h", "mid inside (tri)", "worst trial", "mid inside (smooth)", "width ratio tri", "width ratio smooth", "components per trial"],
    [[r["shape"], r["orient"], r["t_over_h"], f"{100*r['mid_inside_tri']:.1f}%", f"{100*r['mid_inside_tri_min']:.1f}%", f"{100*r['mid_inside_smooth']:.1f}%", f3(r["width_ratio_tri"]), f3(r["width_ratio_smooth"]), r["components"]] for r in rows("b_synthetic")])
tab("B2. topology by resolution", ["case", "N", "h", "solid comps", "largest frac", "small solid comps", "void comps", "euler chi", "mesh faces", "solid vol mm3", "s"],
    [[r["case"], r["N"], f3(r["h"]), r["solid_components"], f"{r['solid_largest_frac']:.5f}", r["solid_small_components"], r["void_components"], r["euler_characteristic"], r["mesh_faces"], f3(r["solid_volume_mm3"]), f3(r["seconds"])] for r in rows("b_topology")])
mb = lambda b: f"{b/2**20:.1f}"
tab("C1. detail layer memory and bake", ["case", "N", "factor", "fine h", "bricks", "crossing cells", "bricks/crossing", "grid MB", "index MB", "bricks MB", "total MB", "dense at N*f MB", "bake s", "note"],
    [[r["case"], r["N"], r["factor"], f3(r.get("fine_h", 0)), r.get("kept_bricks"), r["crossing_cells"], f3(r.get("bricks_per_crossing_cell", 0)), mb(r["grid_bytes"]), mb(r.get("index_bytes", 0)), mb(r.get("brick_bytes", 0)), mb(r.get("total_bytes", 0)), mb(r.get("dense_fine_bytes", 0)), f3(r["bake_s"]),
      ("over 2 GiB default cap" if r.get("over_default_2GiB") else "") + r.get("note", "")] for r in rows("c_detail")])
tab("C2. detail layer surface error", ["case", "N", "factor", "direction", "mean mm", "p95 mm", "p99 mm", "max mm", "max vox(coarse)"],
    [[r["case"], r["N"], r["factor"], r["direction"], f3(r["mean_mm"]), f3(r["p95_mm"]), f3(r["p99_mm"]), f3(r["max_mm"]), f3(r["max_vox"])] for r in rows("c_surface")])
tab("C3. detail normals / cover", ["case", "N", "factor", "mean deg", "p95", "p99", "max"],
    [[r["case"], r["N"], r["factor"], f3(r["mean_deg"]), f3(r["p95_deg"]), f3(r["p99_deg"]), f3(r["max_deg"])] for r in rows("c_normals")])
tab("C4. cover", ["case", "N", "factor", "true surface in a brick"], [[r["case"], r["N"], r["factor"], f"{100*r['true_surface_in_brick']:.2f}%"] for r in rows("c_cover")])
body = []
for r in rows("d_occupancy"):
    V = r["vertices"]; dense = 4 * V
    cubeN = 4 * r["N"] ** 3
    sp8 = r["blocks8_band3h"] * 9 ** 3 * 4 + r["blocks8_total"] * 4        # 8^3-cell leaves stored as 9^3 vertices + a flat index
    sp8h = r["blocks8_band3h"] * 9 ** 3 * 2 + r["blocks8_total"] * 4
    nb = r["band_3h_vertices"] * 8 * 2                                       # hashed narrow band: 4 B value + 4 B key, load 0.5
    mesh = r["crossing_cells"] * (12 + 2 * 12)                               # ~1 vertex (12 B) and ~2 triangles (12 B each) per crossing cell
    body.append([r["case"], r["N"], f3(r["h"]), "x".join(map(str, r["shape"])), f"{100*r['crossing_cells']/r['cells']:.2f}%", f"{100*r['band_3h_vertices']/V:.2f}%",
                 f"{100*r['blocks8_band3h']/r['blocks8_total']:.1f}%", mb(cubeN), mb(dense), mb(dense / 2), mb(sp8), mb(sp8h), mb(nb), mb(mesh), f3(r["seconds"])])
tab("D. occupancy and memory by representation (MB)", ["case", "N", "h", "shape", "crossing cells", "verts within 3h", "8^3 blocks within 3h", "dense f32 N^3", "dense f32 box", "dense f16 box", "sparse 8^3 f32", "sparse 8^3 f16", "hashed band", "mesh", "s"], body)
tab("E. speed", ["case", "what", "points", "ns/point", "Mpts/s", "best s"], [[r["case"], r["what"], r["points"], f3(r["ns_per_point"]), f3(r["mpts_per_s"]), f3(r["best_s"])] for r in {(r["case"], r["what"]): r for r in rows("e_speed")}.values()])
tab("E2. GPU kernels with no per-point upload (result read back)", ["case", "grid", "lattice filled", "points", "lookup ns/pt", "formula ns/pt", "formula/lookup", "kernel check"],
    [[r["case"], r["grid_N"], "x".join(map(str, r["filled_lattice"])), r["points"], f3(r["lookup_ns"]), f3(r.get("formula_ns", float("nan"))), f3(r.get("formula_over_lookup", float("nan"))), f3(r.get("kernel_check_max_abs", float("nan")))] for r in rows("e2_kernel")])
