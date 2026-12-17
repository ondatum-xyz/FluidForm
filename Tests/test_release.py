"""
Tests/test_release.py
=====================
The PyPI release (.github/workflows/release.yml, Tests/ci_release.py, the package metadata).
Nothing is built or uploaded: these read the files.

  R1  ci_release: the version, the changelog section of a version (to the next
      heading, without the "---" rule), and the tag check (tag = "v" + version,
      X.Y.Z, a changelog section), a dry run's X.Y.Z.devN version
  R2  the workflow: runs on "v*" tags and by hand; trusted publishing (id-token:
      write only on the two upload jobs, no API token or password); TestPyPI and
      its install come before PyPI, PyPI only from a tag, behind the `pypi`
      environment; the wheel is smoke-tested on Linux, macOS and Windows;
      a manual run uploads X.Y.Z.devN, never X.Y.Z, so the tag's upload of X.Y.Z
      isn't refused; PyPI and the GitHub Release only from a tag push (not a
      manual run on a tag ref); the TestPyPI install checks the SHA-256 of the
      wheel it got against the one built, and outwaits TestPyPI's 10-minute index
      cache; every action pinned to a commit SHA
  R3  the long description: README.md (PyPI's project page) has no relative links
      or images, which PyPI can't resolve
  R4  setup.cfg: project URLs (documentation, source, issues, changelog), the
      version read from the package, the library alone in the wheel, the licence
      as a PEP 639 expression (no deprecated "License ::" classifier) with a
      setuptools floor (77) that writes it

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
from Tests._checks import check, finish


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
    check("a dry run's version is X.Y.Z.devN", ci_release.dev_version("0.5.0", 1201) == "0.5.0.dev1201")
    check("of a release candidate too", ci_release.dev_version("0.5.0rc1", 3) == "0.5.0rc1.dev3")
    try:
        ci_release.dev_version("0.5.0.dev1", 2)
        twice = False
    except ValueError:
        twice = True
    check("never a dev release of a dev release", twice)
    try:
        from packaging.version import Version
        v = Version(ci_release.dev_version(ver, 101))
        check("the dev version is PEP 440, before X.Y.Z", v.is_devrelease and v < Version(ver), str(v))
    except ImportError:
        pass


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
    tag_push = "if: github.event_name == 'push' && startsWith(github.ref, 'refs/tags/v')"
    check("PyPI only from a pushed v tag", tag_push in jobs["pypi"])
    check("the GitHub Release only from a pushed v tag", tag_push in jobs["github-release"])
    build = jobs["build"]
    check("the tag check runs on every tag push", "if: github.event_name == 'push'\n        run: python Tests/ci_release.py check-tag" in build)
    check("a manual run builds X.Y.Z.devN, before the version is read",
          "if: github.event_name != 'push'" in build and "ci_release.py set-dev" in build
          and build.index("set-dev") < build.index("ci_release.py version")
          and "GITHUB_RUN_NUMBER" in build and "GITHUB_RUN_ATTEMPT" in build)
    inst = jobs["testpypi-install"]
    check("the TestPyPI install checks the wheel's SHA-256 against the one built",
          "download-artifact" in inst and "--index-url https://test.pypi.org/simple/" in inst
          and "sha256sum dist/*.whl" in inst and "sha256sum testpypi/*.whl" in inst
          and inst.index("sha256sum") < inst.index("pip install testpypi/*.whl"))
    tries = re.search(r"for i in \$\(seq (\d+)\); do", inst)
    last = re.search(r'test "\$i" -lt (\d+) \|\| exit 1', inst)
    pause = re.search(r"sleep (\d+)", inst)
    found = bool(tries and last and pause)
    wait = (int(tries[1]) - 1) * int(pause[1]) if found else 0
    check("it waits longer than TestPyPI caches its index (600 s), then fails",
          found and tries[1] == last[1] and wait > 600, f"{wait} s")
    check("TestPyPI doesn't silently skip an existing version", "skip-existing" not in text)
    uses = re.findall(r"uses: (\S+)(.*)", text)
    unpinned = [u for u, c in uses if not u.startswith("./")
                and not (re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) and re.fullmatch(r"\s+# v\d+(\.\d+)*", c))]
    check("every action pinned to a commit SHA, its version in a comment", uses and not unpinned, str(unpinned))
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
    check("the licence is a PEP 639 expression", meta.get("license_expression", "").strip() == "Apache-2.0"
          and "license" not in meta and "License ::" not in meta["classifiers"])
    req = re.search(r'"setuptools>=(\d+)', (ROOT / "pyproject.toml").read_text())
    check("setuptools 77 or newer builds it", bool(req) and int(req.group(1)) >= 77, req and req.group(0))
    check("only the library is packaged",
          cp["options.packages.find"]["include"].replace(" ", "") == "fluidform,fluidform.*")


if __name__ == "__main__":
    test_ci_release()
    test_workflow()
    test_readme()
    test_setup_cfg()
    sys.exit(finish())
