"""Studio staging for FluidForm's showcase renders: one look for every picture.

``stage(scene)`` frames the camera on the scene's box and lights it as a product shot:
the procedural studio (``Scene.set_studio_environment``) for soft fill and reflections,
a key light from the camera's upper left and a rim light behind, and the shadow catcher
under a transparent background. ``render(scene, path)`` then writes a transparent WebP or
PNG, and ``composite`` / ``backdrop`` put it on a light or dark page for sheets.

The advanced examples' ``render()`` and the wiki figures both use it, so the gallery and
the manual read as one set:

    from Renders import studio
    scene = Scene(headless=True, res=(1600, 1000), objects=[part], build_volume=None)
    studio.stage(scene, yaw=35)
    studio.render(scene, "part.webp", samples=256)

Angles are degrees. ``yaw`` turns the camera about +y from +z towards +x; ``pitch``
raises it above the horizon. The lens is the renderer's: rays through
``u * right + v * up + 1.5 * forward`` with ``v`` in [-0.5, 0.5].
"""
from __future__ import annotations

import math

import numpy as np

FOCAL = 1.5            # the renderer's focal length, in units of the frame height

# The page colours the transparent renders are composited onto for sheets.
LIGHT_PAGE = (0.945, 0.945, 0.953)
DARK_PAGE = (0.071, 0.071, 0.086)


def occupied_points(scene, cells=96, keep=20000):
    """Points inside the scene's parts: the centres of the cells inside a part on a ``cells``
    grid over the scene's box (at most ``keep`` of them, evenly picked), for framing.

    Framing on these rather than on the scene's box keeps a cutaway or an L-shaped part
    from being framed by the empty corners of its box."""
    from fluidform.scene_sampling import sample_grid
    scene._update_bounds()
    if scene.scene_aabb is None:
        raise ValueError("the scene has no objects to frame")
    lo, hi = (np.asarray(v, np.float64) for v in scene.scene_aabb)
    size = hi - lo
    step = float(size.max()) / cells
    shape = np.maximum(np.ceil(size / step).astype(int) + 1, 2)
    d = sample_grid(scene, lo, (step, step, step), shape)
    d = np.asarray(d[0] if isinstance(d, tuple) else d).reshape(tuple(shape))
    inside = np.argwhere(d < 0.5 * step)
    if len(inside) == 0:
        return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    if len(inside) > keep:
        inside = inside[np.linspace(0, len(inside) - 1, keep).astype(int)]
    return lo + inside * step


def _basis(yaw, pitch):
    """Forward, right and up for a camera looking at the origin from yaw and pitch."""
    a, e = math.radians(yaw), math.radians(pitch)
    back = np.array([math.cos(e) * math.sin(a), math.sin(e), math.cos(e) * math.cos(a)])
    fwd = -back
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return fwd, right, up


def frame(points, aspect, yaw=35.0, pitch=22.0, fill=0.72):
    """A camera (pos, target) that shows ``points`` (N, 3) from ``yaw`` and ``pitch`` filling
    ``fill`` of the frame's width or height, whichever they reach first, and centred.

    Exact for the renderer's lens: each point is projected, the distance is the least that
    keeps every point inside the frame, and the aim is moved so their projected extent is
    centred (iterated, as moving the aim changes the projection)."""
    corners = np.asarray(points, np.float64).reshape(-1, 3)
    fwd, right, up = _basis(yaw, pitch)
    target = 0.5 * (corners.min(axis=0) + corners.max(axis=0))
    half_v = 0.5 * fill / FOCAL                 # tan of the half-angle the box may fill
    half_u = 0.5 * aspect * fill / FOCAL
    def fit(target):
        rel = corners - target
        x, y, z = rel @ right, rel @ up, rel @ fwd
        # a point at depth (dist + z) in front of the camera projects to x / (dist + z)
        dist = float(np.max(np.maximum(np.abs(x) / half_u - z, np.abs(y) / half_v - z)))
        depth = dist + z
        px, py = x / depth, y / depth
        return dist, 0.5 * (px.max() + px.min()), 0.5 * (py.max() + py.min())

    for _ in range(40):
        dist, cu, cv = fit(target)
        if abs(cu) < 1e-4 * half_u and abs(cv) < 1e-4 * half_v:
            break
        # move the aim towards the projected centre (damped: the move changes the projection)
        target = target + (right * cu + up * cv) * dist * 0.7
    dist, _, _ = fit(target)
    return target - fwd * dist, target


def stage(scene, yaw=35.0, pitch=22.0, fill=0.72, preset="product", key=2.2, rim=0.0,
          studio_exposure=1.0, shadow=0.7, exposure=1.0):
    """Frame and light ``scene`` for a transparent product shot. Returns the camera.

    ``key`` and ``rim`` are the intensities of a key light from the camera's upper left and
    a rim light from behind (0 leaves one out; the studio's rim softboxes already edge the
    part, and a rim light casts a long shadow towards the camera, so it is off by default). The studio is turned with the camera so its
    key softbox stays on the same side. ``shadow`` is the shadow catcher's strength under a
    transparent background; ``exposure`` is the scene's."""
    from fluidform import Camera

    res = scene.res
    pos, target = frame(occupied_points(scene), res[0] / res[1], yaw, pitch, fill)
    scene.camera = Camera(pos=tuple(pos), target=tuple(target))
    scene.show_bbox = False
    scene.show_floor = False
    scene.render_mode = "full"
    scene.set_studio_environment(preset, rotation=yaw, exposure=studio_exposure)
    _, right, _ = _basis(yaw, pitch)
    back = -_basis(yaw, pitch)[0]
    lights = []
    if key > 0:
        # from the camera's side, up and to the left: (towards the light)
        d = 0.55 * back - 0.45 * right + np.array([0.0, 1.6, 0.0])     # high: a short shadow
        lights.append((d / np.linalg.norm(d), key, (1.0, 0.97, 0.92)))
    if rim > 0:
        d = -0.9 * back + 0.35 * right + np.array([0.0, 0.8, 0.0])
        lights.append((d / np.linalg.norm(d), rim, (0.92, 0.96, 1.0)))
    _set_lights(scene, lights)
    scene.shadow_catcher = True
    scene.shadow_catcher_height = None
    scene.shadow_catcher_strength = float(shadow)
    scene.exposure = float(exposure)
    return scene.camera


def _set_lights(scene, lights):
    """Fill the scene's light slots with directional lights, (direction to the light,
    intensity, colour); the slots left over get intensity 0 (the default scene's coloured
    point lights would tint the part)."""
    for k, slot in enumerate(scene.lights[:scene.num_lights]):
        if k < len(lights):
            d, i, c = lights[k]
            slot.pos, slot.color, slot.intensity, slot.type = tuple(float(v) for v in d), c, i, 1
        else:
            slot.intensity = 0.0
    scene._view_dirty = True


def render(scene, path, samples=256, bounces=4, denoise=None, quality=92, **kw):
    """Render ``scene`` with a transparent background to ``path`` (.webp or .png) and return
    the (H, W, 4) image. ``denoise`` defaults to on when Open Image Denoise is installed."""
    if denoise is None:
        try:
            from fluidform import denoise as dn
            dn._oidn()
            denoise = True
        except ImportError:
            denoise = False
    return scene.save_image(path, samples=samples, bounces=bounces, denoise=denoise, alpha=True,
                            quality=quality, **kw)


def composite(rgba, page=LIGHT_PAGE):
    """A transparent render (H, W, 4 floats in [0, 1], or a Pillow RGBA image) over a flat
    page colour: an (H, W, 3) float array."""
    if not isinstance(rgba, np.ndarray):
        rgba = np.asarray(rgba.convert("RGBA"), np.float32) / 255.0
    a = rgba[..., 3:4]
    return rgba[..., :3] * a + np.asarray(page, np.float32) * (1.0 - a)


def backdrop(size, page=LIGHT_PAGE, glow=0.06):
    """A page with a soft vignette lift behind the centre, (H, W, 3) floats: studio paper
    rather than a flat fill. ``glow`` is how much lighter (or, on a dark page, lighter
    still) the centre is than the edges."""
    w, h = size
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot((x - 0.5 * w) / (0.6 * w), (y - 0.42 * h) / (0.75 * h))
    lift = glow * np.clip(1.0 - r, 0.0, 1.0) ** 1.5
    return np.clip(np.asarray(page, np.float32) + lift[..., None], 0.0, 1.0)
