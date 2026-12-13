"""Find names defined in fluidform/ that nothing else mentions.
For every module-level function/class/constant and every method, count whole-word occurrences of the
name across the library, Tests, Examples, Library, CaseStudies, main.py (code) and Docs/wiki (text).
Prints TSV: verdict, file:line, kind, name, lines, lib_refs, test_refs, example_refs, doc_refs.
Verdicts: UNUSED (no mention besides its own definition), TESTS_ONLY (library never uses it and it is
private or not exported; only tests do), DOCS_ONLY. A word match is a lower bound on "used" (getattr,
strings and WGSL count as mentions), so UNUSED is reliable and the other verdicts need a read.
Usage: python dead_code.py <worktree>"""
import ast, re, sys, collections, pathlib
wt = pathlib.Path(sys.argv[1])
def files(sub, pat="*.py"):
    p = wt / sub
    return [p] if p.is_file() else sorted(p.rglob(pat)) if p.exists() else []
groups = {"lib": files("fluidform"), "test": files("Tests"),
          "ex": files("Examples") + files("Library") + files("CaseStudies") + files("main.py"),
          "doc": files("Docs", "*.md") + files("wiki", "*.md") + files("README.md")}
word = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
counts = {g: collections.Counter() for g in groups}
for g, fs in groups.items():
    for f in fs:
        try: counts[g].update(word.findall(f.read_text(errors="replace")))
        except OSError: pass
skip = {"main", "setup", "teardown"}
rows = []
for f in groups["lib"]:
    src = f.read_text(); tree = ast.parse(src)
    def visit(body, cls=None):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                kind = "class" if isinstance(node, ast.ClassDef) else ("method" if cls else "func")
                decos = [ast.unparse(d) for d in node.decorator_list]
                name = node.name
                if not (name.startswith("__") and name.endswith("__")) and name not in skip:
                    rows.append((f, node.lineno, kind + ("@" + decos[0].split("(")[0] if decos else ""),
                                 (cls + "." if cls else "") + name, name, node.end_lineno - node.lineno + 1))
                if isinstance(node, ast.ClassDef): visit(node.body, node.name)
            elif isinstance(node, ast.Assign) and cls is None:
                for t in node.targets:
                    if isinstance(t, ast.Name) and not t.id.startswith("__"):
                        rows.append((f, node.lineno, "const", t.id, t.id, node.end_lineno - node.lineno + 1))
    visit(tree.body)
defs = collections.Counter(r[4] for r in rows)
for f, line, kind, qual, name, n in rows:
    lib, test, ex, doc = (counts[g][name] for g in ("lib", "test", "ex", "doc"))
    lib_other = lib - defs[name]          # mentions beyond the definition line(s)
    if lib_other <= 0 and test == 0 and ex == 0 and doc == 0: v = "UNUSED"
    elif lib_other <= 0 and ex == 0 and doc == 0: v = "TESTS_ONLY"
    elif lib_other <= 0 and test == 0 and ex == 0: v = "DOCS_ONLY"
    else: continue
    print(f"{v}\t{f.relative_to(wt)}:{line}\t{kind}\t{qual}\t{n}\t{lib_other}\t{test}\t{ex}\t{doc}")
