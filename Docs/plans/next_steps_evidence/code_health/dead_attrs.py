"""Instance attributes assigned in the library (self.x = ...) whose name is never read anywhere:
the name appears in the library only at its assignments, and nowhere in Tests/Examples/Docs/wiki.
Also attributes read only by tests. Usage: python dead_attrs.py <worktree>"""
import re, sys, pathlib, collections
wt = pathlib.Path(sys.argv[1])
def text(sub, pat):
    return {f: f.read_text(errors="replace") for f in sorted((wt / sub).rglob(pat))}
lib = text("fluidform", "*.py"); other = {**text("Tests", "*.py"), **text("Examples", "*.py"), **text("Renders", "*.py"), **text("wiki", "*.md"), **text("Docs", "*.md")}
word = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
libc = collections.Counter(w for s in lib.values() for w in word.findall(s))
testc = collections.Counter(w for f, s in other.items() if "Tests" in f.parts for w in word.findall(s))
othc = collections.Counter(w for f, s in other.items() if "Tests" not in f.parts for w in word.findall(s))
assign = re.compile(r"^\s*self\.([A-Za-z_][A-Za-z0-9_]*)\s*(?::[^=\n]+)?=(?!=)", re.M)
seen = set()
for f, s in lib.items():
    sites = collections.defaultdict(list)
    for m in assign.finditer(s): sites[m.group(1)].append(s.count("\n", 0, m.start()) + 1)
    for name, lines in sites.items():
        if name in seen: continue
        n_assign = sum(len(assign.findall(t)) and sum(1 for m in assign.finditer(t) if m.group(1) == name) for t in lib.values())
        if libc[name] - n_assign <= 0 and othc[name] == 0:
            seen.add(name)
            print(f"{'WRITE_ONLY' if testc[name] == 0 else 'TESTS_ONLY'}\t{f.relative_to(wt)}:{lines[0]}\tself.{name}\tassigned {n_assign}x\ttest mentions {testc[name]}")
