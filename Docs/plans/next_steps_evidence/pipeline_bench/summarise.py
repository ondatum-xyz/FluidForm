"""Print compact tables from results.jsonl (latest record per task/stage/res/backend)."""
import json, sys
from pathlib import Path
rows = {}
for line in (Path(__file__).parent / "results.jsonl").read_text().splitlines():
    r = json.loads(line)
    rows[(r["task"], r["stage"], r["res"], r["backend"])] = r
f = lambda v: "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
print("== A sampling ==")
for k, r in sorted(rows.items()):
    if k[0] == "sample":
        print(k[2], k[3], r["status"], r.get("shape"), f(r.get("points")), "plain", f(r.get("t_plain_best")), "ns/pt", f(r.get("plain_ns_per_point")),
              "ids", f(r.get("t_with_ids_best")), "rss", r.get("with_ids_peak_rss_gb"), "load", f(r["load_start"]), r.get("phase", ""), r.get("lower_bound_s", ""))
print("== B stages ==")
for k, r in sorted(rows.items()):
    if k[0] == "stage":
        keys = ["t_total", "t_sample", "t_mc", "t_simplify", "t_stl_write", "t_other", "sample_calls", "sample_points", "point_object_evals",
                "grid_lookups", "faces", "stl_bytes", "threemf_bytes", "volume", "area", "solid_volume", "overhang_fraction", "porosity",
                "surface_area", "strut_median", "n_thin_solid", "n_thin_gap", "tolerance_mm", "peak_rss_gb", "lower_bound_s", "phase", "rss_gb", "error"]
        print(k[1], k[2], k[3], r["status"], "load", f(r["load_start"]), " ".join(f"{x}={f(r[x])}" for x in keys if x in r))
        if "acct" in r: print("    acct", r["acct"])
print("== C shared ==")
for k, r in sorted(rows.items()):
    if k[0] == "shared":
        print(k[2], k[3], r["status"], "load", f(r["load_start"]), {x: (f(v) if not isinstance(v, dict) else {a: f(b) for a, b in v.items()}) for x, v in r.items()
              if x not in ("task", "stage", "res", "backend", "trace")})
for k, r in sorted(rows.items()):
    if k[0] == "bug_print": print(k, r.get("by_requested_resolution"))
