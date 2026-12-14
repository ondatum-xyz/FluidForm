#!/usr/bin/env python3
"""
test_docs_site.py — the documentation site covers the manual and the public API
=================================================================================
mkdocs.yml builds the manual in wiki/ and an API reference (wiki/api/) from
the docstrings. These checks need neither MkDocs nor a GPU:

D1  Every page in wiki/ is in the site's nav, and every nav entry exists
D2  The API reference documents every public name (fluidform.__all__) once,
    from the module that defines it, and every public class and function of
    the modules imported on their own (fluidform.physics, textures, denoise,
    build_record)
D3  Every public class and function has a docstring
D4  Links between manual pages point at pages that exist, as .md links

With MkDocs installed (pip install -r requirements-docs.txt), D5 also builds
the site with --strict; without it D5 is skipped.

Run:
    python Tests/run_tests.py docs_site
    python Tests/test_docs_site.py
"""

import importlib
import inspect
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import fluidform  # noqa: E402

WIKI = ROOT / "wiki"
PASS, FAIL = "PASS", "FAIL"
_failures = []


def _assert(cond, label, detail=""):
    if cond:
        print(f"  {PASS}  {label}" + (f"  ({detail})" if detail else ""))
    else:
        _failures.append(label)
        print(f"  {FAIL}  {label}" + (f": {detail}" if detail else ""))


def _nav_pages():
    text = (ROOT / "mkdocs.yml").read_text()
    nav = text[text.index("\nnav:"):]
    return re.findall(r"^\s*-\s*(?:[^:\n]+:\s*)?([\w./-]+\.md)\s*$", nav, re.M)


def test_nav():
    print("\nD1  The nav lists every page")
    nav = _nav_pages()
    pages = sorted(str(p.relative_to(WIKI)) for p in WIKI.rglob("*.md"))
    missing = sorted(set(pages) - set(nav))
    dangling = sorted(set(nav) - set(pages))
    _assert(not missing, "every page in wiki/ is in the nav", f"{len(pages)} pages" if not missing else str(missing))
    _assert(not dangling, "every nav entry is a page", str(dangling) if dangling else "")
    _assert(len(nav) == len(set(nav)), "no page is listed twice")


def _api_targets():
    found = []
    for p in sorted((WIKI / "api").glob("*.md")):
        found += re.findall(r"^::: (fluidform\.[\w.]+)$", p.read_text(), re.M)
    return found


# Modules whose API is imported from the module, not from ``fluidform``.
SUBMODULES = ("fluidform.physics", "fluidform.textures", "fluidform.studio", "fluidform.denoise", "fluidform.build_record")


def _submodule_of(target):
    return next((m for m in SUBMODULES if target.startswith(m + ".")), None)


def test_api_covers_all():
    print("\nD2  The API reference covers the public API")
    every = _api_targets()
    targets = [t for t in every if _submodule_of(t) is None]
    names = [t.rsplit(".", 1)[1] for t in targets]
    public = sorted(n for n in fluidform.__all__ if n != "__version__")
    _assert(sorted(names) == public, "every name in fluidform.__all__ has an entry",
            f"{len(public)} names" if sorted(names) == public else
            f"missing {sorted(set(public) - set(names))}, extra {sorted(set(names) - set(public))}")
    _assert(len(names) == len(set(names)), "no name is documented twice")
    wrong = [t for t in targets
             if t.rsplit(".", 1)[1] in fluidform._EXPORTS
             and t != f"fluidform.{fluidform._EXPORTS[t.rsplit('.', 1)[1]]}.{t.rsplit('.', 1)[1]}"]
    _assert(not wrong, "each entry points at the module that defines it", str(wrong) if wrong else "")

    for mod_name in SUBMODULES:
        mod = importlib.import_module(mod_name)
        documented = {}
        for t in every:
            if _submodule_of(t) == mod_name:
                documented.setdefault(t.rsplit(".", 1)[1], []).append(t)
        # Constants (the physics materials) are described in prose; classes and functions get entries.
        public = sorted(n for n in mod.__all__
                        if inspect.isclass(getattr(mod, n)) or inspect.isfunction(getattr(mod, n)))
        bare = [n for n in public if not (getattr(mod, n).__doc__ or "").strip()]
        _assert(not bare, f"{mod_name}: every public class and function has a docstring", str(bare) if bare else "")
        missing = sorted(set(public) - set(documented))
        extra = sorted(set(documented) - set(mod.__all__))
        twice = sorted(n for n, ts in documented.items() if len(ts) > 1)
        unresolved = [t for ts in documented.values() for t in ts
                      if getattr(importlib.import_module(t.rsplit(".", 1)[0]), t.rsplit(".", 1)[1], None)
                      is not getattr(mod, t.rsplit(".", 1)[1])]
        ok = not (missing or extra or twice or unresolved)
        _assert(ok, f"{mod_name}: every public class and function has one entry",
                f"{len(public)} names" if ok else
                f"missing {missing}, extra {extra}, twice {twice}, wrong module {unresolved}")


def test_docstrings():
    print("\nD3  Every public name has a docstring")
    bare = [n for n in fluidform.__all__ if n != "__version__"
            and not (getattr(fluidform, n).__doc__ or "").strip()]
    _assert(not bare, "every public class and function has a docstring", str(bare) if bare else "")


def test_links():
    print("\nD4  Links between manual pages resolve")
    broken = []
    for p in WIKI.rglob("*.md"):
        for target in re.findall(r"\]\(([^)#\s]+\.md)(?:#[^)]*)?\)", p.read_text()):
            if "://" in target:
                continue
            if not (p.parent / target).resolve().exists():
                broken.append(f"{p.relative_to(WIKI)} -> {target}")
    _assert(not broken, "every relative .md link points at a page", str(broken[:10]) if broken else "")
    # GitHub-wiki links ([Installation](Installation)) only resolve on a GitHub wiki.
    stems = {p.stem for p in WIKI.rglob("*.md")} | {"Home"}
    wiki_style = [f"{p.relative_to(WIKI)} -> {t}" for p in WIKI.rglob("*.md")
                  for t in re.findall(r"\]\(([\w-]+)(?:#[^)]*)?\)", p.read_text()) if t in stems]
    _assert(not wiki_style, "no GitHub-wiki-style links (Page instead of Page.md)",
            str(wiki_style[:10]) if wiki_style else "")


def test_strict_build():
    print("\nD5  mkdocs build --strict")
    mkdocs = shutil.which("mkdocs")
    if mkdocs is None:
        print("  [SKIP] MkDocs is not installed (pip install -r requirements-docs.txt)")
        return
    with tempfile.TemporaryDirectory() as out:
        r = subprocess.run([mkdocs, "build", "--strict", "-q", "-d", out], cwd=ROOT,
                           capture_output=True, text=True, env={**os.environ, "NO_MKDOCS_2_WARNING": "1"})
    _assert(r.returncode == 0, "the site builds with no warnings",
            "" if r.returncode == 0 else (r.stderr or r.stdout)[-1500:])


if __name__ == "__main__":
    for t in (test_nav, test_api_covers_all, test_docstrings, test_links, test_strict_build):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
