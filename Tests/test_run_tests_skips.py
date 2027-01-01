"""
The suite runner's skip reporting (Tests/run_tests.py).

  K1  a suite that exits 0 with no "[SKIP]" line passes with 0 skipped checks
  K2  a suite that exits 0 after printing "[SKIP]" lines passes, and they are counted
  K3  a suite that exits SKIP_EXIT (77) is a skip, not a pass
  K4  any other exit code fails
  K5  --no-skips turns a skipped suite, or a skipped check, into a failing run;
      --allow-skip exempts a suite by name
  K6  every tag a suite carries is a known one, and every needs_gpu suite exits
      SKIP_EXIT where it finds no adapter

Run standalone:

    python Tests/test_run_tests_skips.py
"""
import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_tests  # noqa: E402
from Tests._checks import check, finish


def _suite(tmp, name, body):
    (tmp / f"test_{name}.py").write_text(body)
    return {"name": name, "file": f"test_{name}.py", "desc": name, "timeout": 30}


def test_statuses():
    print("\nK1-K4 exit codes and skip lines")
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        cases = {
            "clean":   ("print('  [PASS] a')", ("pass", 0)),
            "partial": ("print('  [PASS] a')\nprint('  [SKIP] b: no adapter')\nprint('  [SKIP] c')", ("pass", 2)),
            "whole":   ("import sys\nprint('  [SKIP] wgpu unavailable')\nsys.exit(77)", ("skip", 1)),
            "broken":  ("import sys\nsys.exit(3)", ("fail", 0)),
        }
        labels = {"clean": "K1 exit 0, no skip line: pass, 0 skipped",
                  "partial": "K2 exit 0 with two skip lines: pass, 2 skipped",
                  "whole": "K3 exit 77: skip",
                  "broken": "K4 exit 3: fail"}
        for name, (body, want) in cases.items():
            # The runner echoes a skipped suite's "[SKIP]" line; kept off this suite's own
            # output, where it would count as a skipped check here.
            with contextlib.redirect_stdout(io.StringIO()):
                got = run_tests.run_suite(_suite(tmp, name, body), tmp, HERE.parent, False, None)
            check(labels[name], got == want, f"got {got}")
    check("K3 SKIP_EXIT is 77", run_tests.SKIP_EXIT == 77)


def _run(*args, no_gpu=True):
    env = os.environ.copy()
    if no_gpu:
        env["FLUIDFORM_NO_GPU"] = "1"
    return subprocess.run([sys.executable, str(HERE / "run_tests.py"), *args],
                          capture_output=True, text=True, env=env, cwd=str(HERE.parent))


def test_no_skips():
    print("\nK5 --no-skips and --allow-skip")
    # With the adapter hidden wgsl_thin_wall skips itself and grid_store skips its WGSL checks.
    r = _run("wgsl_thin_wall")
    check("K5 a skipped suite alone does not fail the run", r.returncode == 0 and "1 skipped" in r.stdout,
          r.stdout[-300:])
    r = _run("wgsl_thin_wall", "--no-skips")
    check("K5 --no-skips fails on a skipped suite", r.returncode == 1 and "--no-skips: skipped here" in r.stdout)
    r = _run("wgsl_thin_wall", "--no-skips", "--allow-skip", "wgsl_thin_wall")
    check("K5 --allow-skip exempts it", r.returncode == 0, r.stdout[-300:])
    r = _run("grid_store", "--no-skips")
    check("K5 --no-skips fails on skipped checks inside a passing suite",
          r.returncode == 1 and "checks skipped" in r.stdout, r.stdout[-300:])
    r = _run("wgsl_thin_wall", "--no-skips", "--allow-skip", "no_such_suite")
    check("K5 an unknown --allow-skip name fails", r.returncode == 1 and "no such suite" in r.stdout)


def test_registry():
    print("\nK6 tags")
    bad = {s["name"]: sorted(set(s.get("tags", ())) - run_tests.SUITE_TAGS) for s in run_tests.SUITES
           if set(s.get("tags", ())) - run_tests.SUITE_TAGS}
    check("K6 every tag is a known one", not bad, str(bad))
    needs = [s for s in run_tests.SUITES if "needs_gpu" in s.get("tags", ())]
    check("K6 some suites are tagged needs_gpu", len(needs) >= 10, str(len(needs)))
    silent = [s["name"] for s in needs
              if not re.search(r"sys\.exit\(77\)", (HERE / s["file"]).read_text())]
    check("K6 each needs_gpu suite exits 77 without an adapter", not silent, str(silent))
    # And the other way: a suite that exits 77 over a missing adapter is tagged.
    untagged = [s["name"] for s in run_tests.SUITES
                if "needs_gpu" not in s.get("tags", ()) and s["file"] != Path(__file__).name
                and re.search(r"wgpu unavailable[^\n]*\n\s+sys\.exit\(77\)", (HERE / s["file"]).read_text())]
    check("K6 each suite that exits 77 for want of an adapter is tagged needs_gpu", not untagged, str(untagged))


def test_shards():
    print("\nK7 --shard")
    names = [s["name"] for s in run_tests.SUITES]
    for n in (1, 2, 4):
        parts = [[s["name"] for s in run_tests._shard(run_tests.SUITES, k, n)] for k in range(1, n + 1)]
        check(f"K7 {n} part(s) hold every suite once", sorted(sum(parts, [])) == sorted(names))
        check(f"K7 each of {n} keeps the suites' order", all(p == [x for x in names if x in set(p)] for p in parts))
    limits = {s["name"]: s.get("timeout", 300) for s in run_tests.SUITES}
    a, b = (sum(limits[x] for x in [s["name"] for s in run_tests._shard(run_tests.SUITES, k, 2)]) for k in (1, 2))
    check("K7 halves are even by time limit", abs(a - b) <= max(limits.values()), f"{a} s and {b} s")


if __name__ == "__main__":
    test_statuses()
    test_no_skips()
    test_registry()
    test_shards()
    sys.exit(finish())
