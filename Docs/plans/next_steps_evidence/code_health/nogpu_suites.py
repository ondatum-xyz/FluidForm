"""Run registered suites one at a time with every wgpu adapter hidden (nogpu/sitecustomize.py on
PYTHONPATH), stopping before the time budget so one lock hold stays short. Resumable: suites already
in the results TSV are skipped. Usage: python nogpu_suites.py <worktree> <results.tsv> <budget_s> <per_suite_timeout_s> <names_file>"""
import os, sys, time
wt, res, budget, tmo, names = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
sys.path.insert(0, wt + "/Tests")
import run_tests
from pathlib import Path
done = {l.split("\t")[0] for l in open(res)} if os.path.exists(res) else set()
todo = [n for n in open(names).read().split() if n not in done]
by = {s["name"]: s for s in run_tests.SUITES}
t_start = time.time()
for n in todo:
    if time.time() - t_start > budget: break
    print(f"\n[{n}]", flush=True)
    t0 = time.perf_counter()
    st = run_tests.run_suite(by[n], Path(wt) / "Tests", Path(wt), False, tmo)
    dt = time.perf_counter() - t0
    print(f"  -> {st} {dt:.1f}s", flush=True)
    with open(res, "a") as fh: fh.write(f"{n}\t{st}\t{dt:.1f}\n")
left = len([n for n in todo if n not in {l.split(chr(9))[0] for l in open(res)}]) if os.path.exists(res) else len(todo)
print(f"@@ remaining={left}")
sys.exit(0 if left == 0 else 3)
