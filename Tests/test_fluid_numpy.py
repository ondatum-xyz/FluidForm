"""
Tests/test_fluid_numpy.py
=========================
FluidSystem's simulation on NumPy (``FluidSystem.update``; the Taichi kernel
``step_physics`` it replaced is gone), and the state's Taichi copy.

  N1  gravity, the floor bounce and the box walls: a step matches the rules
      written out per particle, and 40 steps keep everything in the box
  N2  an obstacle (a box and a sphere, through the IR) pushes particles out
  N2b a plain-Python obstacle with only ``evaluate`` (example_fluid_gyroid's rig)
      steps on NumPy
  N3  an obstacle with no IR form (a class with only a Taichi ``SDF``) raises
      the direct_sdf TypeError
  N4  ``spawn_cube`` with a seed repeats; it stops at ``max_particles``;
      ``set_particles`` and ``reset``; ``version`` counts changes
  N5  ``taichi_mirror``: on, the fields and cell lists follow every change; off,
      they are left alone and the IR (FluidSet) still sees the particles
  N6  the WGSL window steps a fluid each frame and re-reads it (the scene's
      field moves with the particles); paused, nothing restarts

Run standalone:
    python Tests/test_fluid_numpy.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import taichi as ti

ti.init(arch=ti.gpu, offline_cache=True, log_level=ti.ERROR, random_seed=0)

from fluidform.fluid_system import FluidSystem
from fluidform.primitives import Box, Sphere

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


V = lambda *a: ti.Vector([float(x) for x in a])


def _start(n=400, seed=1):
    rng = np.random.default_rng(seed)
    p = np.column_stack([rng.uniform(-22, 22, n), rng.uniform(0.0, 8.0, n), rng.uniform(-22, 22, n)])
    v = rng.normal(0.0, 4.0, (n, 3))
    return p.astype(np.float32), v.astype(np.float32)


def _reference_step(p, v, dt):
    """One step of gravity, the floor and the walls, per particle (no obstacle)."""
    p, v = p.copy(), v.copy()
    for i in range(len(p)):
        v[i, 1] -= np.float32(9.8) * np.float32(dt)
        p[i] += v[i] * np.float32(dt)
        if p[i, 1] < 0.0:
            p[i, 1] = 0.0
            v[i, 1] *= np.float32(-0.4)
            v[i, 0] *= np.float32(0.9)
            v[i, 2] *= np.float32(0.9)
        for ax in (0, 2):
            if abs(p[i, ax]) > 20.0:
                p[i, ax] = np.clip(p[i, ax], -20.0, 20.0)
                v[i, ax] *= np.float32(-0.5)
    return p, v


def _numpy_run(p, v, steps, dt, obstacle=None):
    f = FluidSystem(max_particles=len(p) + 16)
    f.set_particles(p, v)
    for _ in range(steps):
        f.update(dt, obstacle)
    return f.positions[:len(p)].copy(), f.velocities[:len(p)].copy()


def test_free():
    print("N1 gravity, floor and walls")
    p, v = _start()
    a = _reference_step(p, v, 1 / 60)
    b = _numpy_run(p, v, 1, 1 / 60)
    dp, dv = np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max()
    check("a step matches the rules per particle", dp < 1e-5 and dv < 1e-5, f"max {dp:.1e}, {dv:.1e}")
    b = _numpy_run(p, v, 40, 1 / 60)
    check("the walls held", np.abs(b[0][:, [0, 2]]).max() <= 20.0 and b[0][:, 1].min() >= 0.0)


def test_obstacle():
    print("N2 an obstacle through the IR")
    for name, obs in [("box", Box(center=V(0, 1.5, 0), bounds=V(6, 1.5, 6))),
                      ("sphere", Sphere(center=V(2, 2.0, -1), radius=3.0))]:
        rng = np.random.default_rng(3)
        n = 300
        p = np.column_stack([rng.uniform(-5, 5, n), rng.uniform(3.0, 7.0, n), rng.uniform(-5, 5, n)]).astype(np.float32)
        v = np.zeros((n, 3), np.float32)
        b = _numpy_run(p, v, 30, 1 / 60, obs)
        inside = obs.evaluate(b[0].astype(np.float64)) < 0.15 - 1e-3
        check(f"{name}: some particles reached it", (np.abs(b[0] - p).max(axis=1) > 0).all()
              and (obs.evaluate(b[0].astype(np.float64)) < 0.5).any())
        check(f"{name}: nothing ends inside", not inside.any(), f"{int(inside.sum())} inside")


@ti.data_oriented
class _TaichiOnly:
    """An obstacle with only a Taichi SDF (a slab under y = 2)."""

    @ti.func
    def SDF(self, p):
        return p.y - 2.0


class _Rig:
    """A plain-Python obstacle (as example_fluid_gyroid's FilterRig): ``evaluate`` only."""

    def __init__(self, *parts):
        self.parts = parts

    def evaluate(self, p, backend="numpy"):
        return np.min([o.evaluate(p, backend) for o in self.parts], axis=0)


def test_rig():
    print("N2b a plain-Python obstacle with its own evaluate")
    box = Box(center=V(0, 1.5, 0), bounds=V(6, 1.5, 6))
    sph = Sphere(center=V(2, 4.0, -1), radius=1.5)
    rng = np.random.default_rng(4)
    p = np.column_stack([rng.uniform(-5, 5, 200), rng.uniform(4.0, 8.0, 200), rng.uniform(-5, 5, 200)]).astype(np.float32)
    v = np.zeros((200, 3), np.float32)
    a = _numpy_run(p, v, 30, 1 / 60, _Rig(box, sph))
    inside = np.minimum(box.evaluate(a[0].astype(np.float64)), sph.evaluate(a[0].astype(np.float64))) < 0.15 - 1e-3
    check("it steps on NumPy, nothing ends inside", not inside.any(), f"{int(inside.sum())} inside")


def test_taichi_obstacle():
    print("N3 an obstacle only Taichi can evaluate")
    p, v = _start(200, 5)
    try:
        _numpy_run(p, v, 1, 1 / 60, _TaichiOnly())
        msg = ""
    except TypeError as e:
        msg = str(e)
    check("it raises the direct_sdf TypeError", "CustomSDF" in msg, msg[:80])


def test_spawn():
    print("N4 spawn, set, reset")
    a, b = FluidSystem(max_particles=100, seed=7), FluidSystem(max_particles=100, seed=7)
    a.spawn_cube(60, V(1, 5, 1), 2.0)
    b.spawn_cube(60, V(1, 5, 1), 2.0)
    check("a seed repeats", np.array_equal(a.positions, b.positions))
    lo, hi = a.positions[:60].min(axis=0), a.positions[:60].max(axis=0)
    check("in the cube, falling", (lo >= (0, 4, 0)).all() and (hi <= (2, 6, 2)).all()
          and np.allclose(a.velocities[:60], (0, -5, 0)))
    v0 = a.version
    a.spawn_cube(60, V(1, 5, 1), 2.0)
    check("stops at max_particles", a.count == 100 and a.version == v0 + 1)
    a.set_particles([[0, 1, 0], [1, 1, 1]])
    check("set_particles", a.count == 2 and np.allclose(a.positions[1], 1) and int(a.num_particles[None]) == 2)
    a.reset()
    check("reset", a.count == 0 and int(a.num_particles[None]) == 0)


def test_mirror():
    print("N5 the Taichi copy")
    f = FluidSystem(max_particles=64, domain_size=(8, 8, 8), radius=0.3, seed=2)
    f.spawn_cube(30, V(4, 4, 4), 2.0)
    f.update(1 / 60)
    check("on: the fields follow", np.allclose(f.pos.to_numpy()[:30], f.positions[:30])
          and int(f.num_particles[None]) == 30)
    pts = f.positions[:30].astype(np.float64)
    from fluidform.ir import numpy_eval
    ir = numpy_eval.evaluate(f.to_ir(), pts)
    check("the IR sees them", (ir < 0).all())
    f.taichi_mirror = False
    before = f.pos.to_numpy()[:30].copy()
    f.update(1 / 60)
    check("off: the fields are left alone", np.array_equal(f.pos.to_numpy()[:30], before)
          and not np.array_equal(f.positions[:30], before))
    ir = numpy_eval.evaluate(f.to_ir(), f.positions[:30].astype(np.float64))
    check("and the IR still sees the moved particles", (ir < 0).all())


def test_window():
    print("N6 a fluid in the WGSL window")
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError
        import test_wgsl_viewer as TV
    except Exception:
        print("  [SKIP] wgpu unavailable")
        return
    fluid = FluidSystem(max_particles=500, radius=0.3, seed=4)
    fluid.spawn_cube(200, V(0, 6, 0), 2.0)
    sc, win, vw = TV._scene([Box(center=V(0, -0.5, 0), bounds=V(4, 0.5, 4)), fluid])
    TV._frame(sc, win)
    check("the window takes it", sc.backend != "taichi" or vw is not None)
    check("the Taichi copy is off", fluid.taichi_mirror is False)
    probe = np.array([fluid.positions[:200].mean(axis=0)], np.float32)
    y0 = float(probe[0, 1])
    for _ in range(8):
        TV._frame(sc, win)
    probe2 = np.array([fluid.positions[:200].mean(axis=0)], np.float32)
    # the window steps by wall time (dt clamped to 1/30 s), so fast frames fall less
    check("it falls", float(probe2[0, 1]) < y0 - 0.02, f"{y0:.2f} -> {probe2[0, 1]:.2f}")
    d = vw.sync.ws.evaluate(probe2)[0][0]
    check("the scene's field follows it", d < 0.0, f"{d:.3f}")
    sc.fluid_paused = True
    TV._frame(sc, win, 2)
    spp = vw.session.samples_per_pixel
    TV._frame(sc, win, 4)
    check("paused: the accumulation goes on", vw.session.samples_per_pixel > spp,
          f"{spp} -> {vw.session.samples_per_pixel}")


if __name__ == "__main__":
    test_free()
    test_obstacle()
    test_rig()
    test_taichi_obstacle()
    test_spawn()
    test_mirror()
    test_window()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
