"""
Tests/test_wgsl_viewer.py
=========================
The Scene's wgpu window (``fluidform.viewer``) with a stand-in for the OS window: the
same ``InputState`` the glfw window feeds, and frames drawn off screen.

  V1  SceneSync: an object edit rewrites its tree (same session, no rebuild); a
      material edit and a light edit reach the session; a new object rebuilds
  V2  a frame: the presented picture is the session's display, truncated to 8 bits as
      Taichi's set_image does, wherever the controls panel isn't; the panel shows
  V3  input: a drag orbits, the wheel zooms, the wheel over the panel scrolls it and
      leaves the camera alone; O orbits, and held with the wheel sets the speed; Escape
      stops the loop
  V4  Ctrl+click picks the object under the cursor (WGSL trace) and the background
      clears it
  V4b a pick on a baked grid (sdf_cache=True) names the object whose surface is there, not
      the grid's pseudo-id past the last object
  V5  a window resize: once it settles, the render, the overlay and the scene's res follow
  V6  the backend: always WGSL (``backend="taichi"`` raises, ``FLUIDFORM_BACKEND=taichi`` is
      ignored); fluids, point clouds and fields are drawn
  V7  Scene.render_image on a headless scene: the objects are where a brute-force march
      puts them (top row first), a seed repeats, another resolution, save_image
  V8  a point cloud: loaded points reach the WGSL scene; unchanged, nothing restarts
  V9  the Render tab's bounces: a new depth reaches the session and restarts the accumulation
  V10 the reference image: a box at the bottom-left, drawn upright over the picture and
      nowhere else; opacity, offset and show_ref_image move or remove it; clearing it

Needs wgpu (skips without it). Run standalone:
    python Tests/test_wgsl_viewer.py
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fluidform.vec import Vec
from fluidform.primitives import Box, Sphere
from fluidform.scene_renderer import Scene
from Tests._checks import check, finish

V = lambda *a: Vec([float(x) for x in a])
RES = (160, 120)


class FakeWindow:
    """``viewer.Window``'s surface without an OS window."""
    format = "rgba8unorm"

    def __init__(self, res):
        from fluidform.viewer import InputState
        self.input = InputState(res)
        self.size = tuple(float(x) for x in res)
        self.running = True
        self.presents = 0

    def poll(self):
        self.input.size = self.size

    def get_events(self, kind=None):
        self.poll()
        return self.input.take_events(kind)

    def is_pressed(self, *keys):
        return self.input.is_pressed(*keys)

    def get_cursor_pos(self):
        return self.input.cursor()

    def show(self):
        pass

    def logical_size(self):
        return self.size

    def physical_size(self):
        return tuple(int(x) for x in self.size)

    def present(self, draw):
        self.presents += 1


def _scene(objs=None, controls=False, picking=False, res=RES, **scene_kw):
    from fluidform import viewer
    objs = objs or [Sphere(center=V(-1.0, 0.8, 0), radius=1.0), Box(center=V(1.4, 0.6, 0), bounds=V(0.8, 0.8, 0.8))]
    sc = Scene(name="v", res=res, objects=objs, headless=True, material_selection=picking, **scene_kw)
    win = FakeWindow(res)
    vw = viewer.attach(sc, win)
    sc.headless = False                # windowed from here: the panel and HUD draw
    sc.camera.cam.position(4.0, 3.0, -8.0)
    sc.camera.cam.lookat(0.0, 0.5, 0.0)
    if controls:
        sc.set_control_window(True)
    return sc, win, vw


def _frame(sc, win, n=1):
    for _ in range(n):
        sc.camera.update(win, sc.handle_input)
        sc.render()
        sc.show()


def test_sync():
    print("V1 SceneSync")
    sc, win, vw = _scene()
    _frame(sc, win)
    sync = vw.sync
    session = vw.session
    calls = []
    orig = sync.ws.set_tree
    sync.ws.set_tree = lambda i, t: (calls.append(i), orig(i, t))
    sc.objects[1].center = V(1.6, 0.6, 0.2)
    sc.sync_objects_to_gpu()
    _frame(sc, win)
    check("an object edit rewrites that tree only, in the same session",
          calls == [1] and vw.session is session, f"set_tree {calls}")
    probe = np.array([[1.6, 0.6, 0.2]], np.float32)
    check("the field moved with it", sync.ws.evaluate(probe)[0][0] < -0.7, f"{sync.ws.evaluate(probe)[0][0]:.3f}")
    ups = []
    orig_up = session.update
    session.update = lambda *a, **k: (ups.append(a), orig_up(*a, **k))
    sc.objects[0].material.color = V(0.1, 0.9, 0.2)
    sc.sync_materials() if hasattr(sc, "sync_materials") else sc.sync_objects_to_gpu()
    _frame(sc, win)
    check("a material edit reaches the session", len(ups) == 1 and abs(ups[0][0][0].color[1] - 0.9) < 1e-6)
    sc.lights[0].intensity = 7.0
    _frame(sc, win)
    check("a script's light edit waits for the poll", len(ups) == 1)
    vw._view_t -= vw.VIEW_POLL_S      # as if the poll's interval had passed with the camera still
    _frame(sc, win)
    check("then reaches the session", len(ups) == 2 and abs(ups[1][1][0].intensity - 7.0) < 1e-6)
    sc.set_skylight(intensity=0.9)
    _frame(sc, win)
    check("set_skylight reaches it at once", len(ups) == 3 and abs(ups[2][2].skylight_intensity - 0.9) < 1e-6)
    sc.add_object(Sphere(center=V(0, 2.5, 0), radius=0.4)) if hasattr(sc, "add_object") else (
        sc.objects.append(Sphere(center=V(0, 2.5, 0), radius=0.4)), sc.sync_objects_to_gpu())
    sc._scene_dirty = True
    _frame(sc, win)
    check("a new object rebuilds the scene", vw.session is not session and len(vw.sync.ws.layout.trees) == 3)


def test_frame():
    print("V2 a frame")
    sc, win, vw = _scene(controls=True, res=(640, 400))
    _frame(sc, win, 6)
    snap = vw.snapshot()
    img = vw.session.image()                                   # (W, H, 3), j up
    want = np.floor(np.clip(img, 0, 1) * 255.0).astype(np.uint8).transpose(1, 0, 2)[::-1]
    ov = sc._ui_ctx.overlay
    x0, y0, x1, y1 = ov.bbox
    mask = np.ones(snap.shape[:2], bool)
    mask[y0:y1, x0:x1] = False
    d = np.abs(snap.astype(int) - want.astype(int))
    check("outside the panel: the display, truncated to 8 bits", d[mask].max() == 0, f"max {d[mask].max()}")
    lay = ov.read_region(x0, y0, x1, y1)
    covered = (lay >> 24) > 0
    inside = d[y0:y1, x0:x1].max(axis=-1)
    check("the panel shows over it", covered.mean() > 0.2 and (inside[covered] > 0).mean() > 0.5,
          f"{covered.mean():.2f} covered")
    check("a present per frame", win.presents >= 6, f"{win.presents}")


def test_input():
    print("V3 input")
    sc, win, vw = _scene(controls=True, res=(640, 400))
    _frame(sc, win, 2)
    inp = win.input
    pos0 = np.array(sc.camera.pos)
    inp.feed({"event_type": "pointer_move", "x": 520.0, "y": 60.0})
    _frame(sc, win)
    inp.feed({"event_type": "pointer_down", "x": 520.0, "y": 60.0, "button": 1})
    for k in range(4):
        inp.feed({"event_type": "pointer_move", "x": 520.0 + 6 * (k + 1), "y": 60.0})
        _frame(sc, win)
    inp.feed({"event_type": "pointer_up", "x": 544.0, "y": 60.0, "button": 1})
    pos1 = np.array(sc.camera.pos)
    d0 = np.linalg.norm(pos0 - np.array(sc.camera.target))
    d1 = np.linalg.norm(pos1 - np.array(sc.camera.target))
    check("a drag orbits", np.linalg.norm(pos1 - pos0) > 0.1 and abs(d1 - d0) < 1e-3, f"moved {np.linalg.norm(pos1 - pos0):.3f}")
    _frame(sc, win)
    inp.feed({"event_type": "wheel", "x": 540.0, "y": 60.0, "dy": 200.0, "dx": 0.0})
    _frame(sc, win)
    d2 = np.linalg.norm(np.array(sc.camera.pos) - np.array(sc.camera.target))
    check("the wheel zooms out", d2 > d1 * 1.1, f"{d1:.2f} -> {d2:.2f}")
    from fluidform.controls import style
    before = vw.snapshot()
    win.follow_theme = lambda: style.set_mode("light")      # the system switches while the window is open
    try:
        _frame(sc, win)
        px0, py0 = (int(v) for v in sc._controls_window.panel.rect[:2])
        after = vw.snapshot()
        check("the panel follows the system's light mode", int(after[py0 + 12, px0 + 100].min()) > 200
              and int(before[py0 + 12, px0 + 100].max()) < 80, f"{before[py0 + 12, px0 + 100]} -> {after[py0 + 12, px0 + 100]}")
    finally:
        del win.follow_theme
        style.set_mode("dark")
    p = sc._controls_window.panel
    px, py = p.rect[0] + 10, p.rect[1] + 40
    pos2 = np.array(sc.camera.pos)
    inp.feed({"event_type": "pointer_move", "x": px, "y": py})
    _frame(sc, win)
    inp.feed({"event_type": "wheel", "x": px, "y": py, "dy": 120.0, "dx": 0.0})
    _frame(sc, win)
    check("the wheel over the panel leaves the camera", np.allclose(np.array(sc.camera.pos), pos2))
    inp.feed({"event_type": "pointer_move", "x": 540.0, "y": 60.0})
    cam = sc.camera

    def turn():
        """The angle one frame turns the camera about its target."""
        a = np.array(cam.pos) - np.array(cam.target)
        _frame(sc, win)
        b = np.array(cam.pos) - np.array(cam.target)
        return float(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))

    def o(kind):
        inp.feed({"event_type": f"key_{kind}", "key": "o", "modifiers": ()})

    def dist():
        return np.linalg.norm(np.array(cam.pos) - np.array(cam.target))

    _frame(sc, win)
    o("down"); o("up")
    slow, d3 = turn(), dist()
    check("a tap on O starts the orbit", cam.orbit_mode and slow > 0)
    o("down")
    held = turn()
    inp.feed({"event_type": "wheel", "x": 540.0, "y": 60.0, "dy": -400.0, "dx": 0.0})
    _frame(sc, win)
    fast = turn()
    o("up")
    _frame(sc, win)
    check("O held and the wheel up: faster, without a stop or a zoom, and it goes on after",
          held > 0 and fast > slow * 1.5 and cam.orbit_mode and abs(dist() - d3) < 1e-3,
          f"{slow:.5f} -> {fast:.5f} rad, speed {cam.orbit_speed:.2f}")
    o("down")
    for dy in (1e5, -1e5):
        inp.feed({"event_type": "wheel", "x": 540.0, "y": 60.0, "dy": dy, "dx": 0.0})
        _frame(sc, win)
        check("the speed stays in range", cam.orbit_speed == cam.ORBIT_SPEEDS[dy < 0], f"{cam.orbit_speed}")
    o("up")
    _frame(sc, win)
    o("down"); o("up")
    _frame(sc, win)
    still = np.array(cam.pos)
    _frame(sc, win)
    check("a tap on O stops it", not cam.orbit_mode and np.array_equal(cam.pos, still),
          f"orbiting {cam.orbit_mode}, moved {np.abs(np.array(cam.pos) - still).max():.1e}")
    inp.feed({"event_type": "key_down", "key": "Escape", "modifiers": ()})
    sc.camera.update(win, sc.handle_input)
    check("Escape stops the loop", win.running is False)


def test_pick():
    print("V4 picking")
    sc, win, vw = _scene(picking=True)
    _frame(sc, win, 2)
    _, ids, _ = vw.sync.ws.trace(sc.camera.pos, sc.camera.target, res=RES, t_max=1000.0)
    ys, xs = np.nonzero(ids.T == 1)
    j, i = int(np.median(ys)), int(np.median(xs))          # a pixel of the box (j up)
    inp = win.input
    x, y = i + 0.5, RES[1] - j - 0.5
    inp.feed({"event_type": "pointer_move", "x": x, "y": y})
    inp.feed({"event_type": "key_down", "key": "Control", "modifiers": ("Control",)})
    inp.feed({"event_type": "pointer_down", "x": x, "y": y, "button": 1, "modifiers": ("Control",)})
    _frame(sc, win)
    inp.feed({"event_type": "pointer_up", "x": x, "y": y, "button": 1, "modifiers": ("Control",)})
    check("Ctrl+click picks the box", sc.picked_object_id == 1 and sc.picked_object is sc.objects[1],
          f"{sc.picked_object_id}")
    _frame(sc, win, 2)
    check("the editor state carries the pick", vw.session is not None and vw.sync._pushed["editor"].highlight == 1)
    inp.feed({"event_type": "pointer_move", "x": 2.0, "y": 2.0, "modifiers": ("Control",)})
    inp.feed({"event_type": "pointer_down", "x": 2.0, "y": 2.0, "button": 1, "modifiers": ("Control",)})
    _frame(sc, win)
    check("the background clears it", sc.picked_object_id == -1 and sc.picked_object is None)
    # a pick after the camera has moved lands on what is under the cursor now
    sc.camera.cam.position(*(np.array(sc.camera.pos) + np.array([2.0, 1.0, 0.0])))
    sc.camera.cam.lookat(*sc.camera.target)
    _frame(sc, win, 2)
    _, ids, _ = vw.sync.ws.trace(sc.camera.pos, sc.camera.target, res=RES, t_max=1000.0)
    ys, xs = np.nonzero(ids.T == 1)
    j, i = int(np.median(ys)), int(np.median(xs))
    x, y = i + 0.5, RES[1] - j - 0.5
    inp.feed({"event_type": "pointer_move", "x": x, "y": y, "modifiers": ("Control",)})
    inp.feed({"event_type": "pointer_down", "x": x, "y": y, "button": 1, "modifiers": ("Control",)})
    _frame(sc, win)
    inp.feed({"event_type": "pointer_up", "x": x, "y": y, "button": 1, "modifiers": ("Control",)})
    check("after the camera moved, Ctrl+click picks the box under the cursor", sc.picked_object_id == 1,
          f"{sc.picked_object_id}")


def test_pick_baked_grid():
    print("V4b picking on a baked grid")
    spheres = [(np.array([-1.5, 0.8, 0.0]), 1.0), (np.array([1.6, 0.8, 0.0]), 1.0)]
    sc, win, vw = _scene([Sphere(center=V(*c), radius=r) for c, r in spheres], picking=True, sdf_cache=True)
    _frame(sc, win, 2)
    ws = vw.sync.ws
    depth, ids, _ = ws.trace(sc.camera.pos, sc.camera.target, res=RES, t_max=ws.reach(sc.camera.pos))
    check("the trace reports the grid's pseudo-id", ids.max() >= len(sc.objects), f"max id {ids.max()}")
    hits = np.argwhere(depth > 0)[::97]
    want, got = [], []
    for i, j in hits:
        o, d = ws.pixel_ray(sc.camera.pos, sc.camera.target, RES, i, j)
        p = o + d * float(depth[i, j])
        want.append(int(np.argmin([abs(np.linalg.norm(p - c) - r) for c, r in spheres])))
        sc.pick_object_at((i + 0.5) / RES[0], (j + 0.5) / RES[1])
        got.append(sc.picked_object_id)
    check("every pick is the sphere whose surface it hit", got == want and set(want) == {0, 1},
          f"{sum(a == b for a, b in zip(got, want))}/{len(want)} right, saw {sorted(set(want))}")


def test_bounces():
    print("V9 the Render tab's bounces")
    sc, win, vw = _scene()
    _frame(sc, win, 6)
    spp = sc._rt_frame_count
    bounces = int(sc.rt_max_bounces)
    sc.rt_max_bounces = bounces + 1
    _frame(sc, win)
    check("a new depth reaches the session", vw.session.max_bounces == bounces + 1, f"{vw.session.max_bounces}")
    check("and restarts the accumulation", sc._rt_frame_count < spp, f"{spp} -> {sc._rt_frame_count} spp")


def test_reference_image():
    print("V10 the reference image")
    import tempfile
    from PIL import Image
    sc, win, vw = _scene()
    _frame(sc, win, 6)
    base = vw.snapshot().astype(int)
    H, W = base.shape[:2]
    quad = np.zeros((4, 4, 4), np.uint8)             # red / green over blue / white, opaque
    quad[:2, :2], quad[:2, 2:], quad[2:, :2], quad[2:, 2:] = (255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255), (255, 255, 255, 255)
    path = os.path.join(tempfile.mkdtemp(), "quad.png")
    Image.fromarray(quad, "RGBA").save(path)
    sc.import_reference_image(path)
    sc.ref_image_opacity = 1.0
    x0, y0, bw, bh = sc.reference_box()
    check("the box is 35% of the height with the picture's aspect, 24 px in",
          (x0, y0) == (24.0, 24.0) and abs(bh - 0.35 * H) < 1e-3 and abs(bw - bh) < 1e-3, f"{(x0, y0, bw, bh)}")
    snap = vw.snapshot().astype(int)

    def at(img, fx, fy):                              # fx, fy: fractions of the box, y up
        return img[int(H - (y0 + fy * bh)), int(x0 + fx * bw)]
    got = [tuple(at(snap, fx, fy)) for fx, fy in ((0.25, 0.75), (0.75, 0.75), (0.25, 0.25), (0.75, 0.25))]
    check("upright: red and green on top, blue and white below",
          got == [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)], f"{got}")
    outside = np.ones((H, W), bool)
    outside[int(H - (y0 + bh)) - 1:int(H - y0) + 1, int(x0) - 1:int(x0 + bw) + 1] = False
    check("nothing changes outside the box", np.abs(snap - base).max(axis=-1)[outside].max() == 0)
    sc.ref_image_opacity = 0.5
    half = at(vw.snapshot().astype(int), 0.25, 0.75)
    want = np.floor((base[int(H - (y0 + 0.75 * bh)), int(x0 + 0.25 * bw)] / 255.0 * 0.5 + np.array([1.0, 0, 0]) * 0.5) * 255.0)
    check("half opacity blends with the picture", np.abs(half - want).max() <= 1, f"{half} vs {want}")
    sc.ref_image_opacity = 1.0
    sc.ref_image_offset = [100.0, 20.0]
    moved = vw.snapshot().astype(int)
    check("the offset pans it (y up)",
          tuple(moved[int(H - (y0 + 20 + 0.75 * bh)), int(x0 + 100 + 0.25 * bw)]) == (255, 0, 0)
          and tuple(moved[int(H - (y0 + 0.75 * bh)), int(x0 + 0.25 * bw)]) == tuple(base[int(H - (y0 + 0.75 * bh)), int(x0 + 0.25 * bw)]))
    sc.ref_image_offset = [0.0, 0.0]
    sc.show_ref_image = False
    check("hidden: the picture is untouched", np.abs(vw.snapshot().astype(int) - base).max() == 0)
    sc.show_ref_image = True
    sc.clear_reference_image()
    check("cleared: the picture is untouched", np.abs(vw.snapshot().astype(int) - base).max() == 0)


def test_resize():
    print("V5 resize")
    sc, win, vw = _scene(controls=True)
    _frame(sc, win, 2)
    win.size = (200.0, 150.0)
    _frame(sc, win)
    check("not before it settles", tuple(sc.res) == RES)
    vw._size_want = (vw._size_want[0], vw._size_want[1] - 1.0)   # as if 1 s had passed
    _frame(sc, win, 2)
    ov = sc._ui_ctx.overlay
    check("then the render, the overlay and res follow", tuple(sc.res) == (200, 150) and vw.session.res == (200, 150)
          and ov.res == (200, 150), f"{sc.res} {vw.session.res} {ov.res}")
    snap = vw.snapshot()
    check("and a frame draws at the new size", snap.shape == (150, 200, 3) and ov.bbox is not None)


def test_backend():
    print("V6 the backend")
    from fluidform import viewer
    from fluidform.fluid_system import FluidSystem
    check("headless: wgsl (Tests/test_wgsl_headless.py)", viewer.resolve_backend(None, True) == "wgsl")
    old = os.environ.get("FLUIDFORM_BACKEND")
    try:
        os.environ["FLUIDFORM_BACKEND"] = "taichi"
        check("FLUIDFORM_BACKEND=taichi is ignored", viewer.resolve_backend(None, False) == "wgsl")
        os.environ.pop("FLUIDFORM_BACKEND")
        check("default: wgsl (wgpu, rendercanvas and glfw are here)", viewer.resolve_backend(None, False) == "wgsl")
        try:
            viewer.resolve_backend("taichi", False)
            check("backend='taichi' raises", False)
        except ValueError:
            check("backend='taichi' raises", True)
        try:
            viewer.resolve_backend("metal", False)
            check("an unknown backend raises", False)
        except ValueError:
            check("an unknown backend raises", True)
    finally:
        if old is not None:
            os.environ["FLUIDFORM_BACKEND"] = old

    class _S:
        has_field = False
        objects = [Sphere(center=V(0, 0, 0), radius=1.0)]
    check("a plain scene is supported", viewer.unsupported(_S) is None)
    _S.objects = _S.objects + [FluidSystem()]
    check("a fluid is too", viewer.unsupported(_S) is None)
    from fluidform.point_cloud import PointCloud
    _S.objects = _S.objects + [PointCloud(max_points=8)]
    check("and a point cloud", viewer.unsupported(_S) is None)
    _S.has_field = True
    check("and a field (Tests/test_wgsl_field.py)", viewer.unsupported(_S) is None)


def test_cloud():
    print("V8 a point cloud in the window")
    from fluidform.point_cloud import PointCloud
    cloud = PointCloud(max_points=64, radius=0.3)
    sc, win, vw = _scene([Box(center=V(0, -0.5, 0), bounds=V(3, 0.5, 3)), cloud])
    _frame(sc, win, 2)
    p = np.array([[1.0, 1.5, -0.5]], np.float32)
    far = vw.sync.ws.evaluate(p)[0][0]
    cloud.load_from_numpy(np.array([[1.0, 1.5, -0.5], [-1.0, 1.0, 0.5]], np.float32))
    _frame(sc, win)
    near = vw.sync.ws.evaluate(p)[0][0]
    check("loaded points reach the scene", far > 0.5 and near < 0.0, f"{far:.2f} -> {near:.2f}")
    _frame(sc, win, 2)
    spp = vw.session.samples_per_pixel
    _frame(sc, win, 3)
    check("unchanged: the accumulation goes on", vw.session.samples_per_pixel > spp)


def test_render_image():
    print("V7 render_image")
    import tempfile
    from test_sdf_ir_wgsl_scene import _first_hits, _rays
    objs = [Sphere(center=V(-1.0, 0.8, 0), radius=1.0), Box(center=V(1.4, 0.6, 0), bounds=V(0.8, 0.8, 0.8)),
            Box(center=V(0, -0.6, 0), bounds=V(4, 0.2, 4))]
    sc = Scene(name="r", res=(96, 64), objects=objs, headless=True)
    cam = ((4.0, 3.0, -8.0), (0.0, 0.5, 0.0))
    a = sc.render_image(samples=64, camera=cam, backend="wgsl")
    # the pixels the objects cover, from a brute-force march of their NumPy fields: (W, H) with j up,
    # and render_image's rows run top first
    rd = _rays((96, 64), np.array(cam[0]), np.array(cam[1]))
    hit = np.isfinite(_first_hits([o.to_ir() for o in objs], np.array(cam[0]), rd, t_max=24.0, step=0.01))
    cover = hit.reshape(96, 64).T[::-1]
    # the same view with the objects moved out of it: the background alone
    empty = Scene(name="e", res=(96, 64), objects=[Sphere(center=V(0, -500, 0), radius=1.0)], headless=True)
    bg = empty.render_image(samples=64, camera=cam, backend="wgsl")
    drawn = np.abs(a - bg).max(axis=2) > 1e-6       # a background pixel is the same bits in both
    iou = lambda x, y: float((x & y).sum() / max((x | y).sum(), 1))
    check("(H, W, 3), the objects where the march puts them", a.shape == (64, 96, 3) and iou(drawn, cover) > 0.93,
          f"IoU {iou(drawn, cover):.3f}")
    check("the same way up (top row first)", iou(drawn, cover) > iou(drawn[::-1], cover) + 0.3,
          f"{iou(drawn, cover):.3f} vs flipped {iou(drawn[::-1], cover):.3f}")
    check("a seed repeats", np.array_equal(a, sc.render_image(samples=64, camera=cam, backend="wgsl")))
    c = sc.render_image(samples=16, camera=cam, res=(48, 32))
    check("another resolution", c.shape == (32, 48, 3))
    path = Path(tempfile.mkdtemp()) / "r.png"
    sc.save_image(path, samples=8, camera=cam)
    from PIL import Image
    check("save_image", Image.open(path).size == (96, 64))


if __name__ == "__main__":
    try:
        from fluidform.ir import wgsl_run
        if not wgsl_run.available():
            raise RuntimeError("no wgpu adapter")
        import rendercanvas  # noqa: F401
    except Exception as e:
        print(f"  [SKIP] wgpu unavailable ({e})")
        sys.exit(77)   # run_tests.py reports SKIP
    test_sync()
    test_frame()
    test_input()
    test_pick()
    test_resize()
    test_pick_baked_grid()
    test_bounces()
    test_reference_image()
    test_backend()
    test_render_image()
    test_cloud()
    sys.exit(finish())
