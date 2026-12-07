"""Release helpers for .github/workflows/release.yml (no third-party imports).

    python Tests/ci_release.py version          the package version (fluidform/__init__.py)
    python Tests/ci_release.py check-tag v0.5.0  exits 1 unless the tag is "v" + that version
                                                 and Docs/CHANGELOG.md has a section for it
    python Tests/ci_release.py notes 0.5.0      prints that version's changelog section
    python Tests/ci_release.py set-dev 1201      rewrites fluidform/__init__.py to "X.Y.Z.dev1201"
                                                 and prints it (a dry run's version: TestPyPI never
                                                 sees X.Y.Z itself before the tag uploads it)
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def version() -> str:
    text = (ROOT / "fluidform" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(r'^__version__ = "([^"]+)"', text, re.M)
    if not m:
        raise SystemExit("no __version__ in fluidform/__init__.py")
    return m.group(1)


def dev_version(ver: str, n: int) -> str:
    """``ver`` as a PEP 440 development release: "0.5.0" -> "0.5.0.dev<n>"."""
    n = int(n)
    if n < 0:
        raise ValueError(f"dev number must be >= 0, got {n}")
    if ".dev" in ver:
        raise ValueError(f"{ver!r} is already a development release")
    return f"{ver}.dev{n}"


def set_dev(n: int) -> str:
    """Rewrite fluidform/__init__.py's version to the dev release ``n``; return it."""
    path = ROOT / "fluidform" / "__init__.py"
    new = dev_version(version(), n)
    text = path.read_text(encoding="utf-8")
    path.write_text(re.sub(r'^__version__ = "[^"]+"', f'__version__ = "{new}"', text, count=1, flags=re.M),
                    encoding="utf-8")
    return version()


def notes(ver: str, changelog: str = None) -> str:
    """The body of the changelog's "## <ver> (...)" section, without its heading."""
    text = changelog if changelog is not None else (ROOT / "Docs" / "CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(rf"^## {re.escape(ver)}(?:\s.*)?$", text, re.M)
    if not m:
        return ""
    rest = text[m.end():]
    end = re.search(r"^## ", rest, re.M)
    body = rest[:end.start()] if end else rest
    return body.strip().rstrip("-").strip()


def check_tag(tag: str) -> list:
    """Why ``tag`` can't be released (empty: it can)."""
    ver = version()
    problems = []
    if tag != f"v{ver}":
        problems.append(f"tag {tag!r} doesn't match the package version {ver!r} (want 'v{ver}')")
    if not re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?", ver):
        problems.append(f"version {ver!r} isn't X.Y.Z (optionally aN, bN or rcN)")
    if not notes(ver):
        problems.append(f"Docs/CHANGELOG.md has no '## {ver}' section")
    return problems


def main(argv):
    if len(argv) == 2 and argv[1] == "version":
        print(version())
    elif len(argv) == 3 and argv[1] == "check-tag":
        problems = check_tag(argv[2])
        for p in problems:
            print(f"::error::{p}")
        return 1 if problems else 0
    elif len(argv) == 3 and argv[1] == "set-dev":
        print(set_dev(int(argv[2])))
    elif len(argv) == 3 and argv[1] == "notes":
        body = notes(argv[2])
        if not body:
            print(f"no changelog section for {argv[2]}", file=sys.stderr)
            return 1
        print(body)
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
