"""How many checks does each suite actually make with and without a GPU adapter?
Runs each suite's file (script suites only) and counts PASS / FAIL / SKIP lines in its output.
Usage: python count_checks.py <worktree> <mode: gpu|nogpu> <out.tsv> <budget_s> <names_file>   (resumable)"""
import os, re, subprocess, sys, time, tempfile, shutil
wt, mode, out, budget, names = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
sys.path.insert(0, wt + "/Tests"); import run_tests
by = {s["name"]: s for s in run_tests.SUITES}
done = {l.split("\t")[0] for l in open(out)} if os.path.exists(out) else set()
here = os.path.dirname(os.path.abspath(__file__))
env = dict(os.environ, PYTHONPATH=(here + "/nogpu:" if mode == "nogpu" else "") + wt, MPLBACKEND="Agg")
ansi = re.compile(r"\x1b\[[0-9;]*m"); t_start = time.time(); left = 0
for n in open(names).read().split():
    if n in done or by[n].get("runner") == "pytest": continue
    if time.time() - t_start > budget: left += 1; continue
    tmp = tempfile.mkdtemp(prefix="cc-"); env["TMPDIR"] = tmp; t0 = time.time()
    try:
        r = subprocess.run([sys.executable, wt + "/Tests/" + by[n]["file"]], cwd=wt, env=env, capture_output=True, timeout=240)
        txt = ansi.sub("", r.stdout.decode(errors="replace")); rc = r.returncode
    except subprocess.TimeoutExpired: txt, rc = "", "timeout"
    finally: shutil.rmtree(tmp, ignore_errors=True)
    p = len(re.findall(r"^\s*(?:\[?PASS\]?|✓|ok\b)", txt, re.M)); f = len(re.findall(r"^\s*\[?FAIL\]?", txt, re.M)); s = len(re.findall(r"SKIP", txt))
    open(out, "a").write(f"{n}\t{mode}\t{rc}\t{p}\t{f}\t{s}\t{time.time()-t0:.1f}\n")
print("@@ remaining", left); sys.exit(3 if left else 0)
