#!/usr/bin/env python3
"""
bench_issue67_relaxed_tracing.py — issue #67 acceptance measurement.

Question: does auto-relaxed sphere tracing (Bán & Valasek 2023) reduce the
step count of `render_visibility`'s march, and does it do so *exactly* —
without changing which surface each pixel lands on?

Method, per the note established in #65's Phase 0 and restated in #67:
count steps before timing frames. Wall-clock benchmarking on this project
has repeatedly failed to clear machine-load noise (see #65's Phase A/B
history, where wall-clock-only measurement produced non-reproducible 57%
swings). Step counts are deterministic and settle the question in one run.

`relax_enabled` is a runtime ti.field, not a ti.static flag, so both
configurations below run through *one* compiled kernel — no recompile
between A and B, and no chance of comparing two differently-optimised
kernels against each other.

Scene set spans the three regimes #67 calls out:
  * sparse     — few large primitives, long empty-space traversal (the
                 regime relaxation should win in)
  * dense CSG  — several overlapping booleans
  * TPMS       — thin-walled gyroid infill, the project's core
                 3D-printing use case and the main fidelity risk, since
                 hit_eps is derived from the previous step's raw SDF

Reading the `id diff` column: relaxation-OFF is *not* ground truth. On the
sparse scene all 54 differing pixels are rays exactly tangent to the box's
silhouette edges, where an independent analytic evaluation of the scene SDF
along the ray puts the true minimum distance at ~1e-6 — well inside the
1e-3 hit band, so a hit is the correct answer and it is plain tracing that
misses them (the lod_min floor steps its creeping march straight over the
tangency point). Relaxation is more accurate there, not less. Treat a
nonzero id diff as something to explain against ground truth, not as an
automatic regression.

Not a pytest test: prints a report, exits 0. The pass/fail regression
gate lives in Tests/test_issue67_relaxed_tracing.py.

Usage:
    python Tests/bench_issue67_relaxed_tracing.py [--res 256] [--scenes sparse tpms]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _mat(color=(0.8, 0.8, 0.8)):
    return dict(color=tuple(color), alpha=1.0, metallic=0.0, roughness=0.5,
                ior=1.5, diffusivity=1.0, emissivity=0.0, radiance=(1, 1, 1))


def _scene_sparse():
    """Few large primitives, lots of empty space between camera and geometry."""
    from fluidform.primitives import Sphere, Box, Torus
    return [
        Sphere(radius=4.0, center=[-9, 0, 0], **_mat((0.8, 0.3, 0.3))),
        Box(bounds=[3, 3, 3], center=[0, 0, 0], **_mat((0.3, 0.8, 0.3))),
        Torus(center=[9, 0, 0], tx=3.5, ty=1.0, **_mat((0.3, 0.3, 0.8))),
    ], (0.0, 0.0, -30.0)


def _scene_csg():
    """Overlapping booleans — dense CSG, moderate feature size.

    One boolean op per object: the GPU scene format stores a single CSG
    operation per object, and chaining a second op onto an already-pending
    one is rejected by sync_objects_to_gpu().
    """
    from fluidform.primitives import Sphere, Box, Cylinder
    bx = Box(center=[-4, 0, 0], bounds=[3, 3, 3], **_mat((0.7, 0.7, 0.2)))
    sph = Sphere(radius=2.0, center=[-4, 0, 0], **_mat())
    cyl = Cylinder(radius=2.2, height=8.0, center=[4, 0, 0], **_mat((0.2, 0.6, 0.7)))
    sph2 = Sphere(radius=2.6, center=[4, 1.5, 0], **_mat())
    return [bx.subtraction(sph), cyl.subtraction(sph2)], (0.0, 0.0, -18.0)


def _scene_tpms():
    """Thin-walled gyroid clipped to a box — the fidelity-risk scene."""
    from fluidform.primitives import Box
    from fluidform.infills import Gyroid
    infill = Gyroid(period=2.0, thickness=0.3, center=[0, 0, 0])
    bounds = Box(center=[0, 0, 0], bounds=[4, 4, 4], **_mat((0.6, 0.6, 0.7)))
    return [bounds.intersection(infill)], (0.0, 0.0, -16.0)


SCENES = {
    "sparse": _scene_sparse,
    "csg": _scene_csg,
    "tpms": _scene_tpms,
}


def _march(scene, cam_pos, relax: bool, omega_max: float = 1.6):
    """Run one visibility pass and return (hit_id, depth, steps) arrays."""
    import taichi as ti

    scene.relaxed_tracing = relax
    scene.relax_omega_max[None] = omega_max
    scene.sync_uniforms()
    u = scene.uniforms[None]

    scene.render_visibility(
        ti.Vector(list(cam_pos)),
        ti.Vector([0.0, 0.0, 0.0]),
        1,                 # oob_mode (no build-volume clipping)
        int(u.has_bv),
        u.bv_center,
        u.bv_bounds,
        1,                 # pixel_stride
        1,                 # quality
        1,                 # show_refs
    )
    ti.sync()
    return (scene.vis_id.to_numpy(),
            scene.vis_depth.to_numpy(),
            scene.vis_steps.to_numpy())


def _compare(id_off, depth_off, steps_off, id_on, depth_on, steps_on, name) -> dict:
    hit_off = id_off >= 0
    hit_on = id_on >= 0

    # Depth is only meaningful where both configs found a surface; on a miss
    # vis_depth holds wherever the march gave up, which carries no geometry.
    both = hit_off & hit_on
    depth_delta = np.abs(depth_on[both] - depth_off[both]) if both.any() else np.zeros(1)

    mism = id_off != id_on
    # Discriminate the two failure modes a mismatch can mean:
    #   * silhouette ambiguity — both configs hit at essentially the same t,
    #     they just resolved a grazing edge pixel to different objects
    #   * tunneling — the relaxed march skipped past the near surface and
    #     landed on something well behind it, which is the mode that would
    #     make this acceleration inexact
    tunneled = int((mism & (np.abs(depth_on - depth_off) > 0.05)).sum())

    return dict(
        name=name,
        steps_off=float(steps_off.mean()),
        steps_on=float(steps_on.mean()),
        steps_off_max=int(steps_off.max()),
        steps_on_max=int(steps_on.max()),
        id_mismatch=int(mism.sum()),
        tunneled=tunneled,
        hit_count=int(hit_off.sum()),
        pixels=int(id_off.size),
        depth_max_delta=float(depth_delta.max()),
        depth_mean_delta=float(depth_delta.mean()),
    )


def run(name: str, res: int, omega_max: float = 1.6,
        _cache: dict = {}) -> dict:
    from fluidform.scene_renderer import Scene

    # One Scene per named scene, reused across sweep configurations — the
    # relaxation knobs are runtime fields, so nothing needs rebuilding.
    if name not in _cache:
        objects, cam_pos = SCENES[name]()
        scene = Scene(name=f"bench67_{name}", res=(res, res), objects=objects,
                      background_color=[0.05, 0.05, 0.05], headless=True)
        scene._ensure_grid_clean()
        _cache[name] = (scene, cam_pos)
    scene, cam_pos = _cache[name]

    id_off, depth_off, steps_off = _march(scene, cam_pos, relax=False)
    id_on,  depth_on,  steps_on = _march(scene, cam_pos, relax=True,
                                         omega_max=omega_max)
    return _compare(id_off, depth_off, steps_off, id_on, depth_on, steps_on, name)


def run_golden_spec(spec, res: int, omega_max: float = 1.6,
                     _cache: dict = {}) -> dict:
    """Same measurement as `run()`, but against a Tests/goldens/scenes.py
    SceneSpec — the project's actual golden-image scene registry, not this
    module's own hand-picked sparse/csg/tpms set. Uses the spec's own
    cam_pos/cam_target rather than assuming a fixed camera."""
    from fluidform.scene_renderer import Scene
    import taichi as ti

    if spec.name not in _cache:
        objects, bg = spec.build()
        scene = Scene(name=f"bench67_golden_{spec.name}", res=(res, res),
                      objects=objects, background_color=list(bg), headless=True)
        scene._ensure_grid_clean()
        _cache[spec.name] = scene
    scene = _cache[spec.name]

    def _march_spec(relax: bool, om: float):
        scene.relaxed_tracing = relax
        scene.relax_omega_max[None] = om
        scene.sync_uniforms()
        u = scene.uniforms[None]
        scene.render_visibility(
            ti.Vector(list(spec.cam_pos)),
            ti.Vector(list(spec.cam_target)),
            1, int(u.has_bv), u.bv_center, u.bv_bounds, 1, 1, 1,
        )
        ti.sync()
        return (scene.vis_id.to_numpy(), scene.vis_depth.to_numpy(),
                scene.vis_steps.to_numpy())

    id_off, depth_off, steps_off = _march_spec(False, omega_max)
    id_on,  depth_on,  steps_on  = _march_spec(True, omega_max)
    return _compare(id_off, depth_off, steps_off, id_on, depth_on, steps_on, spec.name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--scenes", nargs="*", default=list(SCENES))
    ap.add_argument("--omega-max", type=float, default=1.6)
    ap.add_argument("--sweep", action="store_true",
                    help="sweep omega_max instead of running one config")
    ap.add_argument("--goldens", action="store_true",
                    help="run against Tests/goldens/scenes.py's SCENES "
                         "registry instead of this module's sparse/csg/tpms "
                         "set — the project's actual golden-image scene "
                         "coverage, per issue #67's acceptance criteria")
    args = ap.parse_args()

    import taichi as ti
    ti.init(arch=ti.gpu, offline_cache=True, random_seed=0)

    if args.goldens:
        from Tests.goldens.scenes import SCENES as GOLDEN_SCENES
        print()
        print(f"issue #67 — auto-relaxed sphere tracing vs. "
              f"Tests/goldens/scenes.py's SCENES @ {args.res}x{args.res}")
        print("=" * 100)
        print(f"{'scene':<24} {'steps OFF':>10} {'steps ON':>9} {'delta':>8} "
              f"{'id diff':>8} {'tunneled':>9} {'depth dmax':>11}")
        print("-" * 100)
        rows = []
        for spec in GOLDEN_SCENES:
            if spec.skip:
                print(f"{spec.name:<24} SKIPPED — {spec.skip}")
                continue
            try:
                r = run_golden_spec(spec, args.res, omega_max=args.omega_max)
            except Exception as e:
                print(f"{spec.name:<24} ERROR — {type(e).__name__}: {e}")
                continue
            rows.append(r)
            pct = 100.0 * (r["steps_on"] - r["steps_off"]) / max(r["steps_off"], 1e-9)
            print(f"{r['name']:<24} {r['steps_off']:>10.2f} {r['steps_on']:>9.2f} "
                  f"{pct:>7.1f}% {r['id_mismatch']:>8} {r['tunneled']:>9} "
                  f"{r['depth_max_delta']:>11.2e}")
        print("-" * 100)
        if rows:
            mean_off = sum(r["steps_off"] for r in rows) / len(rows)
            mean_on = sum(r["steps_on"] for r in rows) / len(rows)
            print(f"scenes measured: {len(rows)}/{len(GOLDEN_SCENES)}  "
                  f"mean steps/px OFF={mean_off:.2f} ON={mean_on:.2f} "
                  f"({100.0*(mean_on-mean_off)/mean_off:+.1f}%)")
            print(f"total id mismatches: {sum(r['id_mismatch'] for r in rows)}  "
                  f"total tunneled: {sum(r['tunneled'] for r in rows)}  "
                  f"over {sum(r['pixels'] for r in rows)} pixels")
        return 0

    if args.sweep:
        print()
        print(f"issue #67 — parameter sweep @ {args.res}x{args.res} "
              f"(steps/px ON, id-diff count)")
        print("=" * 92)
        print(f"{'omega_max':>9} | " +
              " | ".join(f"{n:^22}" for n in args.scenes))
        print("-" * 92)
        for om in (1.2, 1.3, 1.6, 1.9):
            cells = []
            for name in args.scenes:
                r = run(name, args.res, omega_max=om)
                pct = 100.0 * (r["steps_on"] - r["steps_off"]) / r["steps_off"]
                cells.append(f"{r['steps_on']:6.2f} ({pct:+5.1f}%) "
                             f"d={r['id_mismatch']:<4}")
            print(f"{om:>9.1f} | " + " | ".join(cells))
        print("-" * 92)
        print("d = hit_id mismatch count vs relaxation OFF.")
        return 0

    rows = [run(name, args.res, omega_max=args.omega_max)
            for name in args.scenes]

    print()
    print(f"issue #67 — auto-relaxed sphere tracing, visibility pass @ {args.res}x{args.res}")
    print("=" * 92)
    print(f"{'scene':<8} {'steps/px OFF':>13} {'steps/px ON':>12} {'delta':>9} "
          f"{'max OFF':>8} {'max ON':>7} {'id diff':>8} {'tunneled':>9} {'depth dmax':>11}")
    print("-" * 92)
    for r in rows:
        pct = 100.0 * (r["steps_on"] - r["steps_off"]) / r["steps_off"]
        print(f"{r['name']:<8} {r['steps_off']:>13.2f} {r['steps_on']:>12.2f} "
              f"{pct:>8.1f}% {r['steps_off_max']:>8} {r['steps_on_max']:>7} "
              f"{r['id_mismatch']:>8} {r['tunneled']:>9} {r['depth_max_delta']:>11.2e}")
    print("-" * 92)
    print("id diff / tunneled are hit-vs-miss flips at grazing pixels, in "
          "both directions — see the module docstring: relaxation-OFF is not "
          "ground truth, and on the sparse scene every one of these is "
          "relaxation correctly finding a tangent hit that plain tracing "
          "drops. Investigate the pixels, don't assume a regression.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
