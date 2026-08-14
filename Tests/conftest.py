"""
tests/conftest.py
=================
Pytest configuration shared across the test suite.

Adds the `--regen-goldens` flag for the golden-image harness. Running pytest
with this flag overwrites the committed goldens with fresh renders — use it
only when a phase is intentionally changing pixel output.

Also warns (see `pytest_collection_modifyitems`) when a single invocation
spans multiple Taichi-touching test modules — see issue #83.
"""

from __future__ import annotations

import sys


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
    Tests/Renderer/test_mode_switching.py + test_regression_fixes.py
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
