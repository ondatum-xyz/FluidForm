"""
tests/conftest.py
=================
Pytest configuration shared across the test suite.

Adds the `--regen-goldens` flag for the golden-image harness. Running pytest
with this flag overwrites the committed goldens with fresh renders — use it
only when a phase is intentionally changing pixel output.

Also makes plain `pytest` tell the truth about the script suites, whose checks
(`Tests/_checks.py`) print PASS/FAIL and carry on instead of raising: a test
that recorded a failed check is reported as FAILED (issue #93).
"""

from __future__ import annotations

import pytest

from Tests._checks import failures


def pytest_addoption(parser):
    group = parser.getgroup("goldens", "Golden-image regression harness")
    group.addoption(
        "--regen-goldens",
        action="store_true",
        default=False,
        help="Overwrite committed goldens with fresh renders instead of "
             "comparing. Use sparingly and review the diff before committing.",
    )


def pytest_runtest_setup(item):
    item._checks_before = len(failures)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    report = yield
    new = failures[getattr(item, "_checks_before", len(failures)):]
    if report.when == "call" and report.passed and new:
        report.outcome = "failed"
        report.longrepr = f"{len(new)} check(s) failed:\n" + "\n".join(f"  - {f}" for f in new)
    return report
