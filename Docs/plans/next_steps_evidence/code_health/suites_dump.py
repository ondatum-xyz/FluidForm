"""Dump the suite registry: name, file, timeout, tags, runner. Usage: python suites_dump.py <worktree>"""
import sys, json, collections
sys.path.insert(0, sys.argv[1] + "/Tests")
import run_tests
c = collections.Counter()
for s in run_tests.SUITES:
    tags = tuple(sorted(s.get("tags", ())))
    c[tags] += 1
    print(f"{s['name']}\t{s['file']}\t{s['timeout']}\t{','.join(tags)}\t{s.get('runner','script')}")
print("TOTAL", len(run_tests.SUITES), file=sys.stderr)
for k, v in sorted(c.items(), key=lambda kv: -kv[1]): print(v, k, file=sys.stderr)
t = collections.Counter(t for s in run_tests.SUITES for t in s.get("tags", ()))
print(dict(t), file=sys.stderr)
print("default CI set (no slow/needs_gpu/macos/timing):", sum(1 for s in run_tests.SUITES if not {"slow","needs_gpu","macos","timing"} & set(s.get("tags",()))), file=sys.stderr)
