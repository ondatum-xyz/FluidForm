"""
tests/conftest.py
=================
Pytest configuration shared across the test suite.

Adds the `--regen-goldens` flag for the golden-image harness. Running pytest
with this flag overwrites the committed goldens with fresh renders — use it
only when a phase is intentionally changing pixel output.

Also warns (see `pytest_collection_modifyitems`) when a single invocation
spans multiple Taichi-touching test modules — see issue #83.

Also makes plain `pytest` tell the truth about the ~30 test files that
predate this project's pytest adoption and still use a hand-rolled
`_assert(cond, name, detail)` helper (prints PASS/FAIL, appends failures to
a module-level `_failures` list) instead of raising — see
`pytest_runtest_setup`/`pytest_runtest_makereport` below, and issue #93.
"""

from __future__ import annotations

import sys

import pytest


def pytest_addoption(parser):
    group = parser.getgroup("goldens", "Golden-image regression harness")
    group.addoption(
        "--regen-goldens",
        action="store_true",
        default=False,
        help="Overwrite committed goldens with fresh renders instead of "
             "comparing. Use sparingly and review the diff before committing.",
    )


def pytest_collection_modifyitems(config, items):
    """Warn when a run spans multiple Taichi-touching modules (issue #83).

    Taichi 1.7.4 has no field-destruction API, so every `Scene()` built in
    this process leaves its GPU allocations (obj_buffer, bvh_nodes,
    sdf_grid, per-res pixel/G-buffer fields, ...) live until the process
    exits. Run enough `Scene()`s in one process -- which happens the moment
    a pytest invocation spans more than one module that constructs scenes,
    since each of those modules calls `ti.init()` at import time and
    typically builds several `Scene()`s per test -- and the accumulated GPU
    memory pressure eventually segfaults inside a kernel launch (confirmed:
    Tests/Renderer/test_mode_switching.py + test_regression_fixes.py (both since retired)
    together reliably crash around the 17th test; each alone is fine).
    `pytest-forked` was tried as a fix and made things worse: os.fork()
    after a Metal GPU context is initialised deadlocks silently (Metal's
    driver threads don't survive fork(), so a mutex they held is never
    released in the child) rather than crashing loudly.
    `Tests/run_tests.py` already isolates each suite in its own real
    subprocess (`subprocess.run`, not fork) and is unaffected -- it's the
    correct entry point for a full-suite run. This hook can't safely
    prevent the crash from here (collection has already imported every
    module's `ti.init()` call by the time this hook runs), so it only
    warns, loudly, rather than fail collection outright -- a narrow
    `pytest Tests/some_file.py` invocation is safe and common, and this
    hook has no reliable way to tell that case apart from a large sweep
    other than counting modules.
    """
    taichi_modules = {
        item.module.__file__
        for item in items
        if getattr(getattr(item, "module", None), "ti", None) is not None
        and getattr(item.module.ti, "__name__", "") == "taichi"
    }
    if len(taichi_modules) > 1:
        names = ", ".join(sorted(m.rsplit("/", 1)[-1] for m in taichi_modules))
        print(
            f"\n[Tests/conftest.py] WARNING: this run spans "
            f"{len(taichi_modules)} Taichi-touching test modules in one "
            f"process ({names}). Taichi can't release GPU field "
            f"allocations between them, so a long enough run WILL "
            f"eventually segfault (see issue #83) -- results from a run "
            f"like this aren't reliable. Use `python Tests/run_tests.py` "
            f"instead, which isolates each suite in its own subprocess.\n",
            file=sys.stderr,
        )


def pytest_runtest_setup(item):
    """Stash this item's module's `_failures` length before its body runs.

    `pytest_runtest_makereport` below diffs against this to find only the
    failures THIS test recorded — `_failures` is one list shared by every
    `test_*` function in the module (that's how these files' own `main()`
    accumulates a whole-file summary for `python Tests/test_x.py`), so
    without this a test that runs after an already-failing one in the same
    module would inherit its predecessor's stale failures and be wrongly
    marked FAILED, or (worse) a genuinely-failing test could be masked if
    pytest's collection order ever changed.
    """
    mod_failures = getattr(item.module, "_failures", None)
    item._assert_failures_before = len(mod_failures) if mod_failures is not None else None


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Fail a test if its module's custom `_assert()` recorded a failure.

    Issue #93: ~30 test files predate this project's pytest adoption and
    share a hand-rolled `_assert(cond, name, detail)` that PRINTS "FAIL" and
    appends to a module-level `_failures` list, but never raises — only
    each file's own `main()` (invoked by `python Tests/test_x.py`, which is
    what `Tests/run_tests.py` actually uses) checks `_failures` at the end
    and returns a non-zero exit code. Plain `pytest` collects and calls the
    `test_*` functions directly, never touches `main()` or `_failures`, and
    sees every one of them return `None` without raising — so it reports
    PASSED for tests whose assertions are actively failing. Demonstrated
    live during issue #87: three suites were believed passing under `pytest
    -q` and were not.

    This hook makes plain `pytest` tell the truth without changing any of
    those 30 files: if `_failures` grew during a test's own call phase (per
    the setup-phase stash above), force that test's report to FAILED and
    surface the recorded messages, rather than requiring every file to be
    rewritten to raise. `wrapper=True` (not the legacy `hookwrapper=True`)
    is pytest 8+'s current hook-wrapping API.
    """
    report = yield
    if report.when != "call" or not report.passed:
        # Only override a report that pytest would otherwise call PASSED —
        # a genuine exception during the test already fails it correctly,
        # and setup/teardown-phase reports aren't what _assert() covers.
        return report
    before = getattr(item, "_assert_failures_before", None)
    if before is None:
        return report  # module has no `_failures` list -- not one of these files
    mod_failures = getattr(item.module, "_failures", None) or []
    new_failures = mod_failures[before:]
    if new_failures:
        report.outcome = "failed"
        report.longrepr = (
            f"{len(new_failures)} assertion(s) recorded via this module's "
            f"custom _assert() helper but not raised (issue #93):\n"
            + "\n".join(f"  - {f}" for f in new_failures)
        )
    return report
