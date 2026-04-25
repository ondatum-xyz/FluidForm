"""
tests/conftest.py
=================
Pytest configuration shared across the test suite.

Adds the `--regen-goldens` flag for the golden-image harness. Running pytest
with this flag overwrites the committed goldens with fresh renders — use it
only when a phase is intentionally changing pixel output.
"""

from __future__ import annotations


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
    # No filtering right now — hook retained for future per-phase selection.
    return
