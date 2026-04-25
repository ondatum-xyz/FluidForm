"""
Tests/test_goldens.py
=====================
Golden-image regression suite driver.

All scenes render in one Taichi runtime (session-scoped fixture). Each test
builds its scene, renders at 256x256, and compares against the committed
PNG under Tests/goldens/images/.

Usage
-----
    # Compare against committed goldens (requires existing goldens)
    pytest Tests/test_goldens.py -v

    # Regenerate goldens (destructive — review diff before committing)
    pytest Tests/test_goldens.py --regen-goldens

    # Single scene
    pytest Tests/test_goldens.py -k sphere

Notes
-----
* First invocation compiles the SceneRenderer JIT cold — expect ~5–10 min.
  offline_cache=True makes subsequent runs fast (cache in ~/.taichi/).
* Goldens are environment-specific (Taichi/LLVM version + CPU arch). Regen
  when moving machines.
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
    """Initialise Taichi once for the entire golden-test session.

    arch=gpu matches the project's default (Metal on Mac, CUDA on Linux);
    CPU backend has an extremely slow cold JIT for SceneRenderer (~15 min+)
    whereas GPU compiles in tens of seconds. Goldens are environment-specific
    either way — regen when moving between machines / Taichi versions.
    """
    import taichi as ti
    ti.init(arch=ti.gpu, offline_cache=True, random_seed=0)
    yield


@pytest.mark.parametrize("spec", SCENES, ids=[s.name for s in SCENES])
def test_golden(spec, request):
    if spec.skip:
        pytest.skip(spec.skip)

    pixels = render_scene(spec)

    if request.config.getoption("--regen-goldens"):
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
    assert result.ok, f"golden mismatch for '{spec.name}': {result.detail}"
