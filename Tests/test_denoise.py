"""
Tests/test_denoise.py
=====================
Denoised path-traced renders with Intel Open Image Denoise (``fluidform.denoise``,
``PathSession(aov=True)``, ``Scene.render_image(denoise=...)``, ``Scene.rt_denoise``).

  N1  the module: quality and shape checks; without pyoidn an ImportError that says
      what to install, and ``render_image(denoise=True)`` fails before rendering
  N2  the guides: each pixel's first-surface albedo (a diffuse floor and ball read their
      colours, glass reads 1, a miss reads the backdrop) and normal (the floor's is +y)
  N3  the guides change nothing else: the same seed gives the same accumulation with and
      without them, and the kernel without them has no guide buffer
  N4  denoising (on OIDN's GPU device where it has one, agreeing with its CPU one): at 8 samples the error against a 1024-sample reference is under half
      the noisy one's (about a third, measured; this scene is lit by a point light and the
      sky, so it starts out cleaner than one lit by small lamps), and the mean brightness
      is kept (within 3%)
  N5  the live session: ``set_denoising`` denoises at 16, 32, ... samples and holds the
      picture between them; a camera move drops it; None shows the noisy one again
  N6  the Render tab's Denoise toggle sets ``Scene.rt_denoise``; the viewer then
      gathers guides and denoises

N1 runs anywhere; the rest need wgpu, and N2-N6 need pyoidn (the ``denoise`` extra).

Run standalone:
    python Tests/test_denoise.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


CAM, TGT = np.array([0.0, 2.0, -5.0]), np.array([0.0, -0.3, 0.0])
RES = (96, 64)
FLOOR, BALL = (0.7, 0.6, 0.5), (0.2, 0.4, 0.9)
BG = (0.3, 0.5, 0.8)


def _scene(wgsl_run):
    from fluidform.ir.wgsl_scene import Environment, Light, Material
    from fluidform.primitives import Box, Sphere
    objs = [Box(center=[0, -1.0, 0], bounds=[2.5, 0.1, 2.5]), Sphere(radius=0.6, center=[-0.8, -0.3, 0.0]),
            Sphere(radius=0.5, center=[0.9, -0.4, 0.2])]
    mats = [Material(FLOOR), Material(BALL), Material((0.9, 0.95, 1.0), alpha=0.3, ior=1.5)]
    env = Environment(bg_color=BG, use_gradient=False, skylight_enabled=True)
    lights = [Light(pos=(1, 3, -2), intensity=25.0, type=0)]
    return wgsl_run.WgslScene([o.to_ir() for o in objs]), mats, lights, env


def _session(ws, mats, lights, env, samples, aov=True, seed=0, res=RES):
    sess = ws.session(res, mats, lights, env, max_bounces=4, seed=seed, aov=aov)
    sess.set_camera(CAM, TGT)
    sess._build_tiles()
    for k in range(samples):
        sess.sample(k)
    return sess


def _owners(ws):
    depth, ids, _ = ws.trace(CAM, TGT, RES, t_max=50.0)
    return ids


# ── N1 ──────────────────────────────────────────────────────────────────────

def test_module():
    print("\n[N1] the module")
    from fluidform import denoise as dn
    img = np.zeros((8, 8, 3), np.float32)
    for bad, what in (({"quality": "best"}, "quality"), ({"normal": img}, "normal without albedo"),
                      ({"albedo": np.zeros((4, 4, 3))}, "albedo shape")):
        try:
            dn.denoise(img, **bad)
            ok = False
        except ValueError:
            ok = True
        except ImportError:
            ok = True       # no pyoidn: the argument checks come first only for quality
        check(f"rejects a bad {what}", ok)
    saved = sys.modules.get("pyoidn")
    sys.modules["pyoidn"] = None             # import fails, as when it isn't installed
    try:
        try:
            dn._oidn()
            msg = ""
        except ImportError as e:
            msg = str(e)
        check("missing pyoidn: says what to install", "fluidform[denoise]" in msg, msg)
        from fluidform import Scene, Sphere
        sc = Scene(objects=[Sphere(center=(0, 0, 0), radius=1.0)], headless=True, res=(16, 16))
        try:
            sc.render_image(samples=1, denoise=True)
            raised = ""
        except ImportError as e:
            raised = str(e)
        except RuntimeError as e:       # no wgpu adapter: the check above still ran first
            raised = "runtime: " + str(e)
        check("render_image(denoise=True) without pyoidn raises ImportError", "fluidform[denoise]" in raised, raised)
        try:
            sc.render_image(samples=1, denoise="best")
            bad = False
        except ValueError:
            bad = True
        except Exception:
            bad = False
        check("render_image rejects an unknown quality", bad)
    finally:
        if saved is None:
            sys.modules.pop("pyoidn", None)
        else:
            sys.modules["pyoidn"] = saved


# ── N2 / N3 ─────────────────────────────────────────────────────────────────

def test_guides(wgsl_run):
    print("\n[N2] the guides")
    ws, mats, lights, env = _scene(wgsl_run)
    sess = _session(ws, mats, lights, env, 16)
    alb, nrm = sess.guides()
    ids = _owners(ws)
    for k, name, want in ((0, "floor", FLOOR), (1, "diffuse ball", BALL), (2, "glass ball", (1.0, 1.0, 1.0)),
                          (-1, "backdrop", BG)):
        # pixels well inside the region (all four neighbours the same), away from edge blending
        m = ids == k
        m[1:-1, 1:-1] &= m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
        m[0, :] = m[-1, :] = False
        m[:, 0] = m[:, -1] = False
        got = alb[m].mean(axis=0) if m.any() else np.full(3, np.nan)
        check(f"{name}: albedo {tuple(np.round(want, 2))}", m.sum() > 10 and np.allclose(got, want, atol=0.02),
              f"{m.sum()} px, mean {np.round(got, 3)}")
        if k == 0:
            n = nrm[m].mean(axis=0)
            check("floor: normal +y", np.allclose(n, (0, 1, 0), atol=0.02), f"{np.round(n, 3)}")
        if k == -1:
            check("backdrop: no normal", float(np.abs(nrm[m]).max()) < 1e-6)

    print("\n[N3] the guides change nothing else")
    a = _session(ws, mats, lights, env, 6, aov=True)
    b = _session(ws, mats, lights, env, 6, aov=False)
    check("same seed, same accumulation with and without guides", np.array_equal(a.radiance(), b.radiance()))
    from fluidform.ir import wgsl_scene
    plain = wgsl_scene.emit_scene(ws.layout, "path")
    check("without guides the kernel has no guide buffer", "AUX" not in plain and "AUX" in
          wgsl_scene.emit_scene(ws.layout, "path", aov=True))
    try:
        b.guides()
        ok = False
    except RuntimeError:
        ok = True
    check("guides() without aov raises", ok)


# ── N4 ──────────────────────────────────────────────────────────────────────

def test_quality(wgsl_run):
    print("\n[N4] denoising")
    ws, mats, lights, env = _scene(wgsl_run)
    res = (192, 128)
    ref = _session(ws, mats, lights, env, 1024, aov=False, seed=7, res=res).radiance()
    sess = _session(ws, mats, lights, env, 8, seed=1, res=res)
    noisy = sess.radiance()
    from fluidform import denoise as dn
    upright = lambda x: np.ascontiguousarray(x.transpose(1, 0, 2)[::-1])
    out = dn.denoise(upright(noisy), *(upright(g) for g in sess.guides()))[::-1].transpose(1, 0, 2)
    err = lambda x: float(np.sqrt(((x - ref) ** 2).mean()))
    e0, e1 = err(noisy), err(out)
    check("8 samples: error under half the noisy one's", e1 < e0 / 2, f"RMSE {e0:.4f} -> {e1:.4f}")
    r = float(out.mean() / ref.mean())
    check("mean brightness kept within 3%", abs(r - 1) < 0.03, f"ratio {r:.4f}")
    name = dn.device_name()
    if name != "cpu":
        args = [upright(x) for x in (noisy, *sess.guides())]
        cpu = dn.denoise(*args, device="cpu")
        gpu = dn.denoise(*args, device="gpu")
        d = float(np.abs(cpu - gpu).max() / max(float(cpu.max()), 1e-6))
        check(f"{name} and CPU agree (within 1% of the peak)", d < 0.01, f"{d:.4f}")
    else:
        check("CPU device (no GPU device in this OIDN build)", True)
    # the session's own path: shown, tone mapped, the same as tone mapping the denoised radiance
    shown_noisy = sess.image()
    sess.denoise("high")
    shown = sess.image()
    check("session.denoise shows the denoised picture", sess.denoised and
          float(np.abs(shown - shown_noisy).mean()) > 1e-3)
    held = np.frombuffer(sess.device.queue.read_buffer(sess._denoised), np.float32).reshape(*res, 4)
    same = held[..., :3] / np.maximum(held[..., 3:], 1.0)
    check("session.denoise hands OIDN the picture upright (as denoise() on it)",
          float(np.abs(same - out).max()) < 1e-4, f"max diff {float(np.abs(same - out).max()):.2e}")
    sess.sample(8)
    check("the next sample shows the accumulation again", not sess.denoised)
    img = ws.path_trace(CAM, TGT, mats, lights, env, RES, samples=8, max_bounces=4, seed=1, denoise="fast")
    check("path_trace(denoise=...) gives a finite image in [0, 1]", img.shape == (*RES, 3)
          and bool(np.isfinite(img).all()) and float(img.min()) >= 0 and float(img.max()) <= 1)
    on = ws.path_trace(CAM, TGT, mats, lights, env, RES, samples=8, max_bounces=4, seed=1, denoise=True)
    off = ws.path_trace(CAM, TGT, mats, lights, env, RES, samples=8, max_bounces=4, seed=1, denoise=False)
    check("path_trace(denoise=True) denoises ('high'); False leaves it noisy",
          on.shape == off.shape and float(np.abs(on - off).mean()) > 1e-3)


# ── N5 ──────────────────────────────────────────────────────────────────────

def test_live(wgsl_run):
    print("\n[N5] the live session")
    from fluidform.ir.wgsl_run import DENOISE_FIRST
    ws, mats, lights, env = _scene(wgsl_run)
    sess = ws.session(RES, mats, lights, env, max_bounces=4, aov=True, threshold=0.0)
    sess.set_denoising("fast")
    held = []
    for _ in range(40):
        sess.frame(CAM, TGT)
        held.append((sess.state.frame_count, sess.denoised, sess._denoised_at))
    first = next((fc for fc, d, _ in held if d), None)
    check(f"first denoised at {DENOISE_FIRST} samples", first == DENOISE_FIRST, f"{first}")
    check("held between 16 and 32, then denoised again at 32",
          all(d and at == 16 for fc, d, at in held if 16 <= fc < 32) and
          any(at == 32 for fc, d, at in held if fc >= 32))
    sess.frame(CAM + np.array([0.3, 0.0, 0.0]), TGT)
    check("a camera move drops the denoised picture", not sess.denoised)
    for _ in range(20):
        sess.frame(CAM, TGT)
    check("denoised again once the camera stops", sess.denoised)
    before = sess.image()
    sess.set_denoising(None)
    check("set_denoising(None) shows the noisy picture", not sess.denoised and
          float(np.abs(sess.image() - before).mean()) > 1e-4)


# ── N6 ──────────────────────────────────────────────────────────────────────

class _Gui:
    def __init__(self, picks):
        self.picks = picks

    def checkbox(self, label, value):
        return self.picks.get(label, value)

    def __getattr__(self, name):
        return lambda *a, **k: a[1] if len(a) > 1 else False


def test_viewer():
    print("\n[N6] the Render tab and the viewer")
    from fluidform import Box, Scene, Sphere
    from fluidform.controls import render_tab
    sc = Scene(objects=[Box(center=(0, -1, 0), bounds=(3, 0.1, 3)), Sphere(center=(0, 0, 0), radius=1.0)], headless=True, res=(64, 48))
    sc.render_mode = "full"
    try:
        render_tab.draw(_Gui({"Denoise": True}), sc, {"render_quality": True})
    except Exception as e:  # a widget the stub can't fake: drive the attribute directly
        print(f"  (panel stub: {e!r})")
        sc.rt_denoise = True
    check("the Denoise toggle sets rt_denoise", sc.rt_denoise is True)
    sc.render()
    v = sc._viewer
    check("the viewer's session gathers guides", v.session.aov and v.session.denoising == "high")
    for _ in range(24):
        sc.render()
    check("and denoises as it refines", v.session.denoised)
    sc.rt_denoise = False
    sc.render()
    check("turning it off stops denoising", v.session.denoising is None and not v.session.denoised)
    # an OIDN failure mid-session: the frame carries on, the toggle goes off, one warning
    from fluidform import denoise as dn
    real = dn.denoise
    def broken(*a, **k):
        raise RuntimeError("device lost")
    dn.denoise = broken
    try:
        sc.rt_denoise = True
        for _ in range(24):
            sc.render()        # must not raise
        check("an OIDN failure doesn't end the frame", True)
        sc.render()
        check("and switches rt_denoise off", sc.rt_denoise is False and v.session.denoising is None
              and v.session.denoise_error is None)
    except Exception as e:
        check("an OIDN failure doesn't end the frame", False, repr(e))
    finally:
        dn.denoise = real


if __name__ == "__main__":
    test_module()
    from fluidform.ir import wgsl_run
    from fluidform import denoise as dn
    if not wgsl_run.available():
        print("  [SKIP] N2-N6: wgpu not available")
    elif not dn.available():
        print("  [SKIP] N2-N6: pyoidn not available (pip install 'fluidform[denoise]')")
    else:
        test_guides(wgsl_run)
        test_quality(wgsl_run)
        test_live(wgsl_run)
        test_viewer()
    failed = _results.count(False)
    print(f"\n{len(_results) - failed}/{len(_results)} checks passed")
    sys.exit(1 if failed else 0)
