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

    # Single scene — safe to COMPARE in isolation; some scenes are not safe
    # to REGENERATE this way (see order_sensitive below).
    pytest Tests/test_goldens.py -k sphere

Notes
-----
* First invocation compiles the SceneRenderer JIT cold — expect ~5–10 min.
  offline_cache=True makes subsequent runs fast (cache in ~/.taichi/).
* Goldens are environment-specific (Taichi/LLVM version + CPU arch). Regen
  when moving machines.
* Comparing a single scene with `-k` is always safe. Regenerating one with
  `-k ... --regen-goldens` is only safe for scenes where
  SceneSpec.order_sensitive is False. order_sensitive scenes (mesh_bunny)
  render pixels that depend on Taichi's shared ti.random() stream position,
  which drifts with how many random draws every earlier scene in SCENES
  made this session — `-k` deselects those earlier scenes, so an isolated
  regen captures a stream position the real suite never reaches it at. A
  guard in test_golden() refuses such a regen outside the full, unfiltered
  suite; see scenes.py's order_sensitive comment for the full story.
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
        # Isolation trap: order_sensitive scenes (mesh_bunny) render pixels
        # that depend on Taichi's ti.random() stream position, which depends
        # on how many random draws every earlier scene in SCENES made this
        # session (see the order_sensitive comment on SceneSpec and the note
        # above mesh_bunny's registration in scenes.py). A `--regen-goldens
        # -k mesh_bunny` run captures the pixels at *zero* prior draws — a
        # state the real suite never runs it at — silently baking in exactly
        # the bug this guard exists to catch. Only allow regenerating such a
        # scene when the full, unfiltered suite is running, so it's captured
        # at the same stream position every comparison run will reach it at.
        if spec.order_sensitive and len(request.session.items) < len(SCENES):
            pytest.fail(
                f"'{spec.name}' is order_sensitive — its pixels depend on "
                "prior scenes' ti.random() draws. Regenerate it with the "
                "full, unfiltered suite (no -k / -m filter), not in "
                "isolation, or its golden will silently mismatch full-suite "
                "runs. See scenes.py's order_sensitive comment."
            )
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
