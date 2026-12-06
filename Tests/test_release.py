"""
Tests/test_release.py
=====================
The PyPI release (.github/workflows/release.yml, Tests/ci_release.py, the package metadata).
Nothing is built or uploaded: these read the files.

  R1  ci_release: the version, the changelog section of a version (to the next
      heading, without the "---" rule), and the tag check (tag = "v" + version,
      X.Y.Z, a changelog section)
  R2  the workflow: runs on "v*" tags and by hand; trusted publishing (id-token:
      write only on the two upload jobs, no API token or password); TestPyPI and
      its install come before PyPI, PyPI only from a tag, behind the `pypi`
      environment; the wheel is smoke-tested on Linux, macOS and Windows
  R3  the long description: README.md (PyPI's project page) has no relative links
      or images, which PyPI can't resolve
  R4  setup.cfg: project URLs (documentation, source, issues, changelog), the
      version read from the package, the library alone in the wheel

Run standalone:
    python Tests/test_release.py
"""
import configparser
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tests"))

import ci_release  # noqa: E402

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def _jobs(text):
    """{job id: its block of release.yml}, split on two-space-indented keys under jobs:."""
    body = text[text.index("\njobs:\n") + 7:]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.M)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def test_ci_release():
    print("R1 ci_release")
    ver = ci_release.version()
    init = (ROOT / "fluidform" / "__init__.py").read_text()
    check("the version is fluidform.__version__", f'__version__ = "{ver}"' in init, ver)
    log = "# Log\n\n## Unreleased\n\n- next\n\n## 1.2.0 (1 May)\n\nBody one.\n\n- item\n\n---\n\n## 1.1.0\n\nOld.\n"
    check("a section runs to the next heading, without its rule",
          ci_release.notes("1.2.0", log) == "Body one.\n\n- item", repr(ci_release.notes("1.2.0", log)))
    check("the last section runs to the end", ci_release.notes("1.1.0", log) == "Old.")
    check("a missing version has no notes", ci_release.notes("1.3.0", log) == "")
    check("1.2.0 doesn't match 1.2.0rc1's heading", ci_release.notes("1.2", log) == "")
    check("the current tag passes", ci_release.check_tag(f"v{ver}") == [], str(ci_release.check_tag(f"v{ver}")))
    check("another tag fails", len(ci_release.check_tag("v99.0.0")) >= 1)
    check("a tag without the v fails", len(ci_release.check_tag(ver)) >= 1)
    check("the CLI exits 1 on a bad tag", ci_release.main(["x", "check-tag", "v99.0.0"]) == 1)


def test_workflow():
    print("R2 release workflow")
    text = (ROOT / ".github" / "workflows" / "release.yml").read_text()
    jobs = _jobs(text)
    check("jobs", set(jobs) == {"build", "smoke", "testpypi", "testpypi-install", "pypi", "github-release"},
          ", ".join(jobs))
    on = text[text.index("\non:\n"):text.index("\npermissions:")]
    check("runs on v* tags and by hand", 'tags: ["v*"]' in on and "workflow_dispatch" in on
          and "pull_request" not in on and "branches" not in on)
    top = text[text.index("\npermissions:"):text.index("\njobs:")]
    check("read-only by default", "contents: read" in top and "write" not in top)
    oidc = sorted(j for j, b in jobs.items() if "id-token: write" in b)
    check("id-token: write only on the uploads", oidc == ["pypi", "testpypi"], str(oidc))
    check("no API token or password", not re.search(r"secrets\.|password:|api[-_]token", text, re.I))
    uses = re.findall(r"uses: (pypa/gh-action-pypi-publish@\S+)", text)
    check("both uploads use pypa/gh-action-pypi-publish", len(uses) == 2, str(uses))
    check("TestPyPI's upload names its repository",
          "repository-url: https://test.pypi.org/legacy/" in jobs["testpypi"]
          and "repository-url" not in jobs["pypi"])
    check("the environments", "name: testpypi" in jobs["testpypi"] and "name: pypi" in jobs["pypi"])
    check("TestPyPI waits for the smoke tests", "smoke" in jobs["testpypi"].split("needs:")[1].splitlines()[0])
    check("PyPI waits for the TestPyPI install", "testpypi-install" in jobs["pypi"].split("needs:")[1].splitlines()[0])
    check("PyPI only from a v tag", "if: startsWith(github.ref, 'refs/tags/v')" in jobs["pypi"])
    check("the release follows PyPI", "pypi" in jobs["github-release"].split("needs:")[1].splitlines()[0]
          and "contents: write" in jobs["github-release"])
    check("the tag is checked against the version", "ci_release.py check-tag" in jobs["build"])
    check("built once, twine --strict", "python -m build" in jobs["build"] and "twine check --strict" in jobs["build"]
          and "python -m build" not in "".join(b for j, b in jobs.items() if j != "build"))
    smoke = jobs["smoke"]
    check("the wheel on Linux, macOS and Windows, oldest and newest Python",
          all(o in smoke for o in ("ubuntu-latest", "macos-latest", "windows-latest"))
          and '"3.11"' in smoke and '"3.14"' in smoke)
    check("smoke-tested outside the checkout", smoke.count('cd "$RUNNER_TEMP" && python ci_smoke.py') == 1
          and 'cd "$RUNNER_TEMP" && python ci_smoke.py' in jobs["testpypi-install"])
    runners = set(re.findall(r"runs-on: (.+)", text))
    check("only GitHub-hosted runners", runners <= {"ubuntu-latest", "${{ matrix.os }}"}, str(runners))
    cfg = (ROOT / "setup.cfg").read_text()
    check("its python versions are the package's", "Programming Language :: Python :: 3.11" in cfg
          and "Programming Language :: Python :: 3.14" in cfg)


def test_readme():
    print("R3 README links")
    text = (ROOT / "README.md").read_text()
    rel_md = re.findall(r"\]\((?!https?:|#|mailto:)([^)]+)\)", text)
    rel_html = re.findall(r'(?:src|href)="(?!https?:|#)([^"]+)"', text)
    check("no relative links or images", not rel_md and not rel_html, str(rel_md + rel_html)[:200])
    check("pip install fluidform", "pip install fluidform\n" in text)
    check("images from raw.githubusercontent.com", all(
        s.startswith("https://raw.githubusercontent.com/ondatum-xyz/FluidForm/")
        for s in re.findall(r'src="([^"]+)"', text)))


def test_setup_cfg():
    print("R4 setup.cfg")
    cp = configparser.ConfigParser()
    cp.read(ROOT / "setup.cfg")
    meta = cp["metadata"]
    urls = dict(line.split(" = ", 1) for line in meta["project_urls"].strip().splitlines())
    check("project URLs", set(urls) == {"Documentation", "Source", "Issues", "Changelog"}
          and urls["Documentation"] == "https://fluidform.xyz", str(urls))
    check("the version from the package", meta["version"].strip() == "attr: fluidform.__version__")
    check("the README as the long description", meta["long_description"].strip() == "file: README.md"
          and meta["long_description_content_type"].strip() == "text/markdown")
    check("only the library is packaged",
          cp["options.packages.find"]["include"].replace(" ", "") == "fluidform,fluidform.*")


if __name__ == "__main__":
    test_ci_release()
    test_workflow()
    test_readme()
    test_setup_cfg()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
