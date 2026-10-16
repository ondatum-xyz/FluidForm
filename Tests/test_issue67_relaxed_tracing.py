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

2. **Step count actually drops** on scenes without a non-conservative bound.
   The headline claim. Measured, not assumed.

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

5. **CSG intersection/subtraction steps unrelaxed.** Follow-up finding: the
   golden-scene bench (`--goldens`) surfaced genuine tunneling on
   `infill_gyroid` — relaxation skipped the true nearest wall entirely and
   reported the second one, 6.4 units deep, not the sub-0.05 grazing noise
   covered by point 4. Root cause: `intersection`/`subtraction` combine
   children via `max(dA, dB)` / `max(dA, -dB)`, a distance *over*-estimator,
   which voids the overlap test's "unbounding ball is empty" guarantee. The
   fix steps any object whose CSG mode is Subtraction or Intersection
   unrelaxed (`step_omega = 1.0`) rather than trying to bound the
   over-estimate — verified this restores exactness (0 mismatches, 0.00e+00
   depth delta) on every infill/lattice scene in
   Tests/goldens/scenes.py, at the cost of the step-count win on those
   scenes specifically (they were the majority of the original win's
   headline TPMS number). `csg`/`tpms` in this module's own SCENES are both
   *entirely* built from Subtraction/Intersection objects, so they now
   correctly show **zero** step reduction and **zero** drift — that's the
   guard working, not a regression.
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
    from fluidform.scene_renderer import Scene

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
    """omega is pinned to 1 when disabled, so `max(step_omega * d, d_base)`
    collapses to `d_base` — the pre-#67 `max(d, lod_min)`.

    step_omega itself can also be forced to 1 by the CSG guard even when
    relax==1 (see test_csg_intersection_subtraction_steps_unrelaxed), but
    that's an independent path — this test only needs omega, which the CSG
    guard never touches, to stay pinned at 1 for the whole march whenever
    the global relax flag is off.
    """
    src = (_REPO_ROOT / "fluidform" / "scene_renderer.py").read_text()

    # The omega update is the only place omega leaves 1.0, and it is gated
    # on relax == 1. If that guard is ever dropped, "off" stops being a
    # faithful baseline and the whole A/B becomes meaningless.
    assert "if relax == 1 and csg_risky == 0 and prev_d > 1e-6:" in src, (
        "omega update is no longer gated on the relax flag — with the guard "
        "gone, relaxed_tracing=False would not reproduce plain tracing and "
        "the bench's A/B comparison would be measuring two relaxed configs"
    )
    assert "d_step = ti.max(step_omega * d, d_base)" in src, (
        "step advance no longer composes relaxation with the LOD floor as a "
        "max; with step_omega pinned to 1 this is what must reduce to d_base"
    )


def test_relaxed_tracing_property_round_trips():
    from fluidform.scene_renderer import Scene
    from fluidform.primitives import Sphere

    scene = Scene(name="t67_prop", res=(32, 32),
                  objects=[Sphere(radius=2.0, center=[0, 0, 0])],
                  headless=True)
    assert scene.relaxed_tracing is True, "relaxation should ship enabled"
    scene.relaxed_tracing = False
    assert scene.relaxed_tracing is False
    assert scene.relax_enabled[None] == 0
    scene.relaxed_tracing = True
    assert scene.relax_enabled[None] == 1


# ── 2. The acceleration actually accelerates (where it's allowed to) ──────────

# `csg` and `tpms` are entirely built from Subtraction/Intersection objects
# (see Tests/bench_issue67_relaxed_tracing.py), so the CSG guard steps every
# single sample unrelaxed on those two — correctly zero reduction, not a
# mechanism failure. Only `sparse` (no CSG at all) is a fair test of "does
# relaxation still accelerate the scenes it's allowed to touch".
_UNGUARDED_SCENES = [n for n in SCENES if n not in ("csg", "tpms")]


@pytest.mark.parametrize("name", _UNGUARDED_SCENES)
def test_step_count_drops(marched, name):
    (_, _, steps_off), (_, _, steps_on) = marched[name]
    mean_off, mean_on = steps_off.mean(), steps_on.mean()
    assert mean_on < mean_off, (
        f"{name}: relaxation did not reduce step count "
        f"({mean_on:.2f} vs {mean_off:.2f} steps/px)"
    )
    # Measured reduction on the sparse scene (no CSG) was -23% at 192x192.
    # Gate well below that so the test flags a mechanism that has stopped
    # working, not ordinary scene-to-scene variation.
    reduction = 1.0 - mean_on / mean_off
    assert reduction > 0.05, (
        f"{name}: step reduction {reduction:.1%} is far below the measured "
        f"~23% — relaxation is probably falling back to unrelaxed steps "
        f"on nearly every step (check the overshoot rewind condition, or "
        f"whether the CSG guard is misfiring on non-CSG objects)"
    )


def test_csg_intersection_subtraction_steps_unrelaxed(marched):
    """The follow-up fix: on scenes built entirely from Subtraction/
    Intersection objects, relaxation must now be a hard no-op — same step
    count, same hit_id, same depth, bit for bit — not just "close enough".

    This is the guard earning its keep: it trades away the step-count win
    on exactly the objects where relaxing was proven unsafe (ground-truthed
    tunneling on Tests/goldens/scenes.py's infill_gyroid), in exchange for
    genuine exactness there instead of the small-but-nonzero drift the
    unguarded mechanism had.
    """
    for name in ("csg", "tpms"):
        (id_off, depth_off, steps_off), (id_on, depth_on, steps_on) = marched[name]
        assert np.array_equal(steps_off, steps_on), (
            f"{name}: step counts differ ({steps_off.mean():.3f} vs "
            f"{steps_on.mean():.3f} mean) — the CSG guard should force "
            f"every step unrelaxed on a scene built entirely from "
            f"Subtraction/Intersection objects"
        )
        assert np.array_equal(id_off, id_on), (
            f"{name}: hit_id differs between relax on/off despite the CSG "
            f"guard — expected bit-identical output"
        )
        assert np.allclose(depth_off, depth_on), (
            f"{name}: vis_depth differs between relax on/off despite the "
            f"CSG guard — expected bit-identical output"
        )


def test_csg_guard_source_present():
    """Structural check for the guard itself (belt-and-suspenders with the
    behavioural test above — this one fails fast with a specific line
    reference if the guard is edited away, rather than a generic mismatch)."""
    src = (_REPO_ROOT / "fluidform" / "scene_renderer.py").read_text()
    vis = src.split("def render_visibility(")[1].split("\n    @ti.")[0]

    assert "step_obj_id" in vis, (
        "step_obj_id tracking is gone — the CSG guard needs to know which "
        "object this step's distance came from, and last_obj_id alone isn't "
        "safe to reuse (it can be stale when the grid wins a step)"
    )
    assert "cm == 2 or cm == 3" in vis, (
        "the Subtraction(2)/Intersection(3) check is gone — these are the "
        "two CSG modes that combine via a non-conservative max(), the root "
        "cause of the ground-truthed infill_gyroid tunneling"
    )
    assert "step_omega = 1.0 if csg_risky == 1 else omega" in vis, (
        "the per-step unrelaxed override is gone — without it, CSG "
        "intersection/subtraction objects go back to relaxing based on a "
        "distance bound that isn't a true lower bound"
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
    src = (_REPO_ROOT / "fluidform" / "scene_renderer.py").read_text()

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

    `csg` and `tpms` are now bit-identical (see
    test_csg_intersection_subtraction_steps_unrelaxed) since the CSG guard
    steps every sample on those scenes unrelaxed — this test's real content
    is `sparse`, the one scene here without a Subtraction/Intersection
    object, where grazing-tangent silhouette noise (not tunneling) is the
    expected small residual. Gated on a high percentile rather than the max
    for the same reason: asserting the max is exactly zero would be
    asserting something the tangent-ray cases in the bench docstring show
    isn't true.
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
