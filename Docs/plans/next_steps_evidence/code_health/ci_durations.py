"""Suite durations from a GitHub Actions run log.
Usage: gh run view <id> --log | python ci_durations.py <label> >> ci_durations.tsv
TSV rows: label, job, suite, status, seconds. Per-job totals and the runner's Results line go to stderr.
The runner prints "[suite]  description" then "  PASS  12.0s"."""
import sys, re, collections
label = sys.argv[1]
ansi = re.compile(r"\x1b\[[0-9;]*m")
head = re.compile(r"^\[([A-Za-z0-9_]+)\]\s")
row = re.compile(r"^\s+(PASS|FAIL|TIMEOUT|SKIP\w*)\s+([\d.]+)s")
tot = collections.defaultdict(float); n = collections.Counter(); res = {}; cur = {}
for line in sys.stdin:
    parts = line.rstrip("\n").split("\t", 2)
    if len(parts) < 3: continue
    job, _, text = parts
    text = re.sub(r"^\S+Z ", "", ansi.sub("", text.lstrip("﻿")))
    m = head.match(text)
    if m: cur[job] = m.group(1); continue
    m = row.match(text)
    if m and job in cur:
        print(f"{label}\t{job}\t{cur.pop(job)}\t{m.group(1)}\t{m.group(2)}")
        tot[job] += float(m.group(2)); n[job] += 1
    if text.startswith("Results:"): res[job] = text.strip()
for j in tot: print(f"{label}\t{j}\tsuites={n[j]}\tsuite_seconds={tot[j]:.0f}\t{res.get(j,'')}", file=sys.stderr)
