"""Per test file: registered suite name, lines, assertion count, skip sites, weak-assert patterns.
TSV: file, suite, tags, lines, asserts, skip_sites, weak (assert True / only-truthy / bare except pass), ci_seconds.
Usage: python test_stats.py <worktree>"""
import re, sys, csv, pathlib
wt = pathlib.Path(sys.argv[1]); here = pathlib.Path(__file__).parent
reg = {r[1]: r for r in csv.reader(open(here / "suites.tsv"), delimiter="\t")}
dur = {r[2]: r[4] for r in csv.reader(open(here / "ci_durations.tsv"), delimiter="\t") if r[0] == "ci_push_main"}
for f in sorted((wt / "Tests").glob("*.py")):
    s = f.read_text(errors="replace"); L = s.splitlines()
    asserts = len(re.findall(r"^\s*(?:_assert|check|_check|ok|expect)\(|^\s*assert\s|np\.testing\.|pytest\.raises|assert_allclose", s, re.M))
    skips = len(re.findall(r"skip|SKIP|available\(\)|ImportError|importorskip", s))
    weak = len(re.findall(r"assert True\b|_assert\(True\b|except[^\n]*:\s*\n\s*pass\b|is not None\)\s*$", s, re.M))
    r = reg.get(f.name)
    print(f"{f.name}\t{r[0] if r else '-'}\t{r[3] if r else ''}\t{len(L)}\t{asserts}\t{skips}\t{weak}\t{dur.get(r[0], '') if r else ''}")
