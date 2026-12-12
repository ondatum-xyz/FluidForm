"""Best-of across rounds from run_all.sh output: RESULT <scene> <path> <name> best_ms= med_ms="""
import sys, re, collections
best = collections.defaultdict(list); med = collections.defaultdict(list)
for line in open(sys.argv[1]):
    m = re.match(r"RESULT (\S+) (\S+) (\S+) best_ms=([\d.]+) med_ms=([\d.]+)", line)
    if m:
        k = (m[1], m[3], m[2]); best[k].append(float(m[4])); med[k].append(float(m[5]))
for k in sorted(best):
    print(f"{k[0]:9s} {k[1]:42s} {k[2]:7s} best {min(best[k]):9.3f}  med-of-meds {sorted(med[k])[len(med[k])//2]:9.3f}  (n={len(best[k])})")
