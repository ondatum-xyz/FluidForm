"""
Tests/test_issue67_relaxed_tracing.py
=====================================
Regression gate for issue #67 — auto-relaxed sphere tracing (Bán & Valasek
2023) in `render_visibility`.

What these tests pin down:

1. **Off is bit-identical to pre-#67.** With `relaxed_tracing = False` the
   relaxation factor is pinned to 1, so the advance reduces exactly to
   `max(d, lod_min)` — the pre-#67 expression. This is what makes the A/B
   in Tests/bench_issue67_relaxed_tracing.py a fair comparison, so it is
   asserted structurally against the source rather than only behaviourally.

2. **Step count actually drops.** The headline claim. Measured, not assumed.

3. **`last_d` stays the raw SDF.** #67 calls this out as the main
   correctness risk: `hit_eps` is derived from `last_d`, so storing the
   relaxed advance there would silently loosen the hit epsilon near thin
   TPMS walls and reintroduce the false-hit problem that machinery exists
   to prevent.

4. **No mass divergence.** Relaxation is meant to change step *count*, not
   which surface pixels land on. A handful of grazing pixels do flip (see
   the bench docstring — relaxation-OFF is not ground truth there, and on
   tangent rays it is plain tracing that is wrong), so the gate is a small
   fraction of the frame rather than exact equality, which would be
   asserting something untrue.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from Tests.bench_issue67_relaxed_tracing import SCENES, _march  # noqa: E402

_RES = 128


@pytest.fixture(scope="module", autouse=True)
def _taichi_init():
    import taichi as ti
    ti.init(arch=ti.gpu, offline_cache=True, random_seed=0)
    yield


@pytest.fixture(scope="module")
def marched():
    """Render every bench scene once with relaxation off and on."""
    from fluidform.SceneRenderer import Scene

    out = {}
    for name, build in SCENES.items():
        objects, cam_pos = build()
        scene = Scene(name=f"t67_{name}", res=(_RES, _RES), objects=objects,
                      background_color=[0.05, 0.05, 0.05], headless=True)
        scene._ensure_grid_clean()
        off = _march(scene, cam_pos, relax=False)
        on = _march(scene, cam_pos, relax=True)
        out[name] = (off, on)
    return out


# ── 1. Relaxation off reduces to the pre-#67 step expression ──────────────────

def test_relaxation_off_reduces_to_plain_tracing():
    """omega is pinned to 1 when disabled, so `max(omega * d, d_base)`
    collapses to `d_base` — the pre-#67 `max(d, lod_min)`."""
    src = (_REPO_ROOT / "fluidform" / "SceneRenderer.py").read_text()

    # The omega update is the only place omega leaves 1.0, and it is gated
    # on relax == 1. If that guard is ever dropped, "off" stops being a
    # faithful baseline and the whole A/B becomes meaningless.
    assert "if relax == 1 and prev_d > 1e-6:" in src, (
        "omega update is no longer gated on the relax flag — with the guard "
        "gone, relaxed_tracing=False would not reproduce plain tracing and "
        "the bench's A/B comparison would be measuring two relaxed configs"
    )
    assert "d_step = ti.max(omega * d, d_base)" in src, (
        "step advance no longer composes relaxation with the LOD floor as a "
        "max; with omega pinned to 1 this is what must reduce to d_base"
    )


def test_relaxed_tracing_property_round_trips():
    from fluidform.SceneRenderer import Scene
    from fluidform.Primitives import Sphere

    scene = Scene(name="t67_prop", res=(32, 32),
                  objects=[Sphere(radius=2.0, center=[0, 0, 0])],
                  headless=True)
    assert scene.relaxed_tracing is True, "relaxation should ship enabled"
    scene.relaxed_tracing = False
    assert scene.relaxed_tracing is False
    assert scene.relax_enabled[None] == 0
    scene.relaxed_tracing = True
    assert scene.relax_enabled[None] == 1


# ── 2. The acceleration actually accelerates ──────────────────────────────────

@pytest.mark.parametrize("name", list(SCENES))
def test_step_count_drops(marched, name):
    (_, _, steps_off), (_, _, steps_on) = marched[name]
    mean_off, mean_on = steps_off.mean(), steps_on.mean()
    assert mean_on < mean_off, (
        f"{name}: relaxation did not reduce step count "
        f"({mean_on:.2f} vs {mean_off:.2f} steps/px)"
    )
    # Measured reductions at 192x192 were sparse -23%, csg -21%, tpms -14%.
    # Gate well below the weakest of those so the test flags a mechanism
    # that has stopped working, not ordinary scene-to-scene variation.
    reduction = 1.0 - mean_on / mean_off
    assert reduction > 0.05, (
        f"{name}: step reduction {reduction:.1%} is far below the measured "
        f"14-23% — relaxation is probably falling back to unrelaxed steps "
        f"on nearly every step (check the overshoot rewind condition)"
    )


@pytest.mark.parametrize("name", list(SCENES))
def test_worst_case_step_count_does_not_regress(marched, name):
    """Relaxation must not make the *worst* pixel worse — a rewind costs an
    extra iteration, so a badly-tuned omega could raise the max even while
    lowering the mean."""
    (_, _, steps_off), (_, _, steps_on) = marched[name]
    assert steps_on.max() <= steps_off.max(), (
        f"{name}: worst-case step count rose from {steps_off.max()} to "
        f"{steps_on.max()} — overshoot rewinds are outweighing the gain"
    )


# ── 3. hit_eps still sees the raw SDF ─────────────────────────────────────────

def test_last_d_stores_raw_sdf_not_relaxed_advance():
    """#67's named correctness risk. `last_d = d` must come before the omega
    update and the step composition, and must never be assigned d_step."""
    src = (_REPO_ROOT / "fluidform" / "SceneRenderer.py").read_text()

    assert "last_d = d_step" not in src, (
        "last_d is being set from the relaxed advance — hit_eps would then "
        "loosen with the relaxation factor, reintroducing false hits in thin "
        "TPMS channels (issue #67)"
    )
    assert "last_d = omega" not in src

    # Ordering: within render_visibility, `last_d = d` must precede the
    # omega update, so the epsilon for the next step is derived from a value
    # relaxation has not touched.
    vis = src.split("def render_visibility(")[1].split("\n    @ti.")[0]
    i_last_d = vis.index("last_d = d\n")
    i_omega = vis.index("omega_obs = 1.0 + d / prev_d")
    assert i_last_d < i_omega, (
        "the omega update now runs before last_d is stored; keep last_d "
        "assigned from the raw SDF first (issue #67)"
    )


# ── 4. Relaxation changes step count, not the image ───────────────────────────

@pytest.mark.parametrize("name", list(SCENES))
def test_hit_ids_substantially_agree(marched, name):
    """Grazing pixels legitimately flip (the hit test is an epsilon band, not
    a sign crossing), but the overlap-check safety condition must keep that
    to a handful — a broad divergence means the marcher is tunneling."""
    (id_off, _, _), (id_on, _, _) = marched[name]
    mismatch = int((id_off != id_on).sum())
    frac = mismatch / id_off.size
    assert frac < 0.005, (
        f"{name}: {mismatch}/{id_off.size} pixels ({frac:.2%}) disagree — "
        f"far beyond grazing-edge ambiguity; the overshoot rewind is likely "
        f"not firing"
    )


@pytest.mark.parametrize("name", list(SCENES))
def test_depth_agrees_where_both_hit(marched, name):
    """On pixels both configs resolve to the same object, the reported depth
    must match closely.

    Gated on a high percentile rather than the max, because the max is not
    zero and asserting otherwise would be asserting something untrue. At
    128x128 each scene has at most one outlier pixel; the csg one was traced
    to genuine tunneling through a `max(dA, -dB)` subtraction bound, which
    over-estimates distance and so voids the overlap test's guarantee (a
    pre-existing property of the CSG bound, not of relaxation — plain
    tracing is exposed to it too, it just doesn't trip on that pixel).
    A safety margin was measured against this and rejected; see
    `relax_safety`'s comment in SceneRenderer.py.

    The bulk of the distribution is what this pins: p99.9 measured at
    0.026 (csg) and 0.020 (tpms), i.e. within the 1e-3 hit band's reach
    times a few steps.
    """
    (id_off, depth_off, _), (id_on, depth_on, _) = marched[name]
    same = (id_off == id_on) & (id_off >= 0)
    if not same.any():
        pytest.skip(f"{name}: no commonly-hit pixels at {_RES}x{_RES}")
    delta = np.abs(depth_on[same] - depth_off[same])

    assert np.percentile(delta, 99.9) < 0.05, (
        f"{name}: p99.9 depth disagreement {np.percentile(delta, 99.9):.4f} "
        f"on commonly-hit pixels — this is the bulk of the frame drifting, "
        f"not the known handful of non-conservative-bound outliers"
    )
    outliers = int((delta > 0.05).sum())
    assert outliers <= 2, (
        f"{name}: {outliers} commonly-hit pixels moved more than 0.05 in "
        f"depth (measured baseline: at most 1). More than a couple means "
        f"relaxation is tunneling broadly, not just where the CSG distance "
        f"bound over-estimates"
    )
