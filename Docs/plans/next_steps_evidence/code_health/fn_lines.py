"""Line spans of named functions/classes. Usage: python fn_lines.py <worktree> <glob> <name-regex>
Prints: path:start-end  lines  qualified name"""
import ast, re, sys, pathlib
wt, glob, rx = pathlib.Path(sys.argv[1]), sys.argv[2], re.compile(sys.argv[3])
for f in sorted(wt.glob(glob)):
    try: tree = ast.parse(f.read_text())
    except SyntaxError: continue
    def walk(body, pre=""):
        for n in body:
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
                q = pre + n.name
                if rx.search(n.name): print(f"{f.relative_to(wt)}:{n.lineno}-{n.end_lineno}\t{n.end_lineno-n.lineno+1}\t{q}")
                walk(n.body, q + ".")
    walk(tree.body)
