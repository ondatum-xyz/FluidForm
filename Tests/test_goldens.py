"""
Tests/test_goldens.py
=====================
Golden-image regression suite driver.

Each test builds its scene (on a headless Scene, which also runs the grid edits),
path-traces it with the WGSL renderer at 256x256 (128 samples, seed 0), and
compares against the committed PNG under Tests/goldens/images/.

Usage
-----
    # Compare against committed goldens (requires existing goldens)
    pytest Tests/test_goldens.py -v

    # Regenerate goldens (destructive — review diff before committing)
    pytest Tests/test_goldens.py --regen-goldens

    # Single scene (comparing or regenerating: a render is seeded per scene,
    # so it doesn't depend on what ran before it)
    pytest Tests/test_goldens.py -k sphere

Notes
-----
* Needs wgpu with a GPU adapter (the scenes skip without one).
* Goldens are GPU-specific (the WGSL shaders' floating point): regenerate when
  moving machines.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from Tests.goldens.harness import (       # noqa: E402 — after sys.path munge
    compare,
    load_golden,
    render_scene,
    save_golden,
)
from Tests.goldens.scenes import SCENES   # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def _taichi_init():
    """Initialise Taichi once for the session: the scenes are still built as
    Scenes (and their grid edits run) on it. The render itself is WGSL."""
    import taichi as ti
    ti.init(arch=ti.gpu, offline_cache=True)
    yield


@pytest.mark.parametrize("spec", SCENES, ids=[s.name for s in SCENES])
def test_golden(spec, request):
    if spec.skip:
        pytest.skip(spec.skip)

    from fluidform.ir import wgsl_run
    if not wgsl_run.available():
        pytest.skip("a golden needs wgpu")
    pixels = render_scene(spec)

    if request.config.getoption("--regen-goldens"):
        if spec.known_regression:
            pytest.skip(f"golden kept (known regression): {spec.known_regression}")
        path = save_golden(spec.name, pixels)
        assert path.exists() and path.stat().st_size > 0, (
            f"regen wrote empty file for {spec.name}"
        )
        return

    try:
        golden = load_golden(spec.name)
    except FileNotFoundError as e:
        pytest.fail(str(e))

    result = compare(pixels, golden, tol_mae=spec.tol_mae, tol_max=spec.tol_max)
    if spec.known_regression:
        if result.ok:
            pytest.fail(f"'{spec.name}' now matches its golden: the known "
                        f"regression looks fixed ({spec.known_regression}); "
                        "remove known_regression from its SceneSpec.")
        pytest.xfail(f"{spec.known_regression}: {result.detail}")
    assert result.ok, f"golden mismatch for '{spec.name}': {result.detail}"
