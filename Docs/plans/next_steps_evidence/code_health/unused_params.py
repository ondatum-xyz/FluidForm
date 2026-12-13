"""Parameters of public library functions/methods that the body never reads.
Skips self/cls, *args/**kwargs, stubs (body is only a docstring / pass / raise / ...), abstract-looking
methods overridden elsewhere are NOT filtered, so read before acting. Usage: python unused_params.py <worktree>"""
import ast, sys, pathlib
wt = pathlib.Path(sys.argv[1])
for f in sorted((wt / "fluidform").rglob("*.py")):
    tree = ast.parse(f.read_text())
    for cls, fn in [(None, n) for n in tree.body if isinstance(n, ast.FunctionDef)] + \
                   [(c.name, n) for c in tree.body if isinstance(c, ast.ClassDef) for n in c.body if isinstance(n, ast.FunctionDef)]:
        body = [b for b in fn.body if not (isinstance(b, ast.Expr) and isinstance(getattr(b, "value", None), ast.Constant))]
        if not body or all(isinstance(b, (ast.Pass, ast.Raise)) for b in body): continue
        if len(body) == 1 and isinstance(body[0], ast.Return) and (body[0].value is None or isinstance(body[0].value, ast.Constant)): continue
        used = {n.id for b in fn.body for n in ast.walk(b) if isinstance(n, ast.Name)}
        if "locals" in used or "kwargs" in used and False: continue
        args = [a.arg for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs if a.arg not in ("self", "cls")]
        dead = [a for a in args if a not in used and not a.startswith("_")]
        if dead and (fn.name == "__init__" or not fn.name.startswith("__")):
            q = (cls + "." if cls else "") + fn.name
            print(f"{f.relative_to(wt)}:{fn.lineno}\t{'public' if not fn.name.startswith('_') and not (cls or '').startswith('_') else 'private'}\t{q}\t{','.join(dead)}")
