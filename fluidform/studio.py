"""A photographic studio as an environment map, computed rather than loaded.

``studio_environment`` paints softboxes (soft-edged rectangles of light) over a dim gradient
from ceiling to floor, as an equirectangular (H, W, 3) float image in linear light: what
``Scene.load_hdri`` would load from a studio HDRI file, for no file at all.
``Scene.set_studio_environment`` installs one. It lights the scene and shows in reflections
and through glass; with a transparent background (``render_image(alpha=True)``) the camera
never sees it directly.

Directions: ``azimuth`` is degrees about +y, 0 along +z and 90 along +x; ``elevation`` is
degrees above the horizon (y = 0). The map is laid out as the renderer samples it: row 0
straight up, column ``c`` at phi = 2 pi c / (W - 1) - pi with phi = atan2(z, x).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Softbox", "STUDIO_PRESETS", "studio_environment"]


@dataclass(frozen=True)
class Softbox:
    """A rectangular light ``width`` x ``height`` degrees across, centred at ``azimuth``,
    ``elevation`` and facing the origin, of radiance ``intensity`` (times ``color``).
    ``softness`` is the share of each half-size over which its edge fades out."""
    azimuth: float
    elevation: float
    width: float
    height: float
    intensity: float = 4.0
    color: tuple = (1.0, 1.0, 1.0)
    softness: float = 0.25


# Each preset is (softboxes, ceiling, horizon, floor): the gradient's radiance straight up,
# at the horizon and straight down.
STUDIO_PRESETS = {
    # a large key above and to the left of +z, a tall strip fill on the right, two rim
    # strips behind and a broad soft top light: even, readable, with long highlights
    "product": ((Softbox(-40.0, 35.0, 60.0, 40.0, 5.0, (1.0, 0.98, 0.95)),
                 Softbox(70.0, 15.0, 18.0, 70.0, 1.6, (0.95, 0.97, 1.0)),
                 Softbox(160.0, 20.0, 14.0, 60.0, 3.0),
                 Softbox(-150.0, 20.0, 14.0, 60.0, 2.4),
                 Softbox(0.0, 80.0, 70.0, 50.0, 1.4)),
                0.05, 0.10, 0.025),
    # one key and a rim, darker surroundings: more contrast, deeper shadows
    "dramatic": ((Softbox(-55.0, 40.0, 40.0, 30.0, 7.0, (1.0, 0.96, 0.9)),
                  Softbox(150.0, 25.0, 10.0, 60.0, 4.0, (0.9, 0.95, 1.0))),
                 0.015, 0.03, 0.008),
    # big, soft and bright from everywhere: almost shadowless, for catalogue shots
    "soft": ((Softbox(-30.0, 40.0, 90.0, 60.0, 2.5),
              Softbox(120.0, 30.0, 80.0, 60.0, 1.5),
              Softbox(0.0, 85.0, 120.0, 90.0, 1.5)),
             0.25, 0.3, 0.12),
    # a white sweep: bright surroundings behind and below, a key and a top light. For glass
    # and clear resin, which show what is behind them: in a dark studio they read as black
    "sweep": ((Softbox(-40.0, 35.0, 60.0, 40.0, 3.0, (1.0, 0.98, 0.95)),
               Softbox(0.0, 80.0, 80.0, 60.0, 1.2)),
              0.55, 0.85, 0.65),
}


def _direction(azimuth, elevation):
    a, e = np.radians(azimuth), np.radians(elevation)
    return np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])


def _smooth(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def studio_environment(preset="product", softboxes=None, ceiling=None, horizon=None, floor=None,
                       rotation=0.0, size=(1024, 512)) -> np.ndarray:
    """An equirectangular studio, (H, W, 3) float32 linear radiance, ``size`` = (W, H).

    ``preset`` picks the softboxes and gradient from :data:`STUDIO_PRESETS`; ``softboxes``,
    ``ceiling``, ``horizon`` and ``floor`` override them. ``rotation`` turns the whole studio
    about +y by that many degrees (to keep the key on the camera's side as it moves)."""
    if preset not in STUDIO_PRESETS:
        raise ValueError(f"preset must be one of {sorted(STUDIO_PRESETS)}")
    boxes0, ceil0, hor0, floor0 = STUDIO_PRESETS[preset]
    boxes = boxes0 if softboxes is None else tuple(softboxes)
    ceiling = ceil0 if ceiling is None else float(ceiling)
    horizon = hor0 if horizon is None else float(horizon)
    floor = floor0 if floor is None else float(floor)
    w, h = int(size[0]), int(size[1])
    if w < 8 or h < 4:
        raise ValueError("size must be at least (8, 4)")

    theta = np.linspace(0.0, np.pi, h)[:, None]                 # row 0 straight up
    phi = np.linspace(-np.pi, np.pi, w)[None, :]
    d = np.stack(np.broadcast_arrays(np.sin(theta) * np.cos(phi), np.cos(theta),
                                     np.sin(theta) * np.sin(phi)), axis=-1)

    # the gradient: horizon to ceiling above, horizon to floor below, eased
    y = d[..., 1:2]
    up = np.power(np.clip(y, 0.0, 1.0), 0.7)
    down = np.power(np.clip(-y, 0.0, 1.0), 0.5)
    img = horizon + (ceiling - horizon) * up + (floor - horizon) * down
    img = np.repeat(img, 3, axis=-1)

    for b in boxes:
        c = _direction(b.azimuth + rotation, b.elevation)
        # a basis on the box: right is horizontal, up completes it (any c not vertical)
        ref = np.array([0.0, 1.0, 0.0]) if abs(c[1]) < 0.999 else np.array([0.0, 0.0, 1.0])
        right = np.cross(ref, c)
        right /= np.linalg.norm(right)
        top = np.cross(c, right)
        facing = np.einsum("...k,k->...", d, c)
        front = facing > 1e-3
        safe = np.where(front, facing, 1.0)
        # gnomonic coordinates: a rectangle on the plane one unit along c
        u = np.abs(np.einsum("...k,k->...", d, right) / safe)
        v = np.abs(np.einsum("...k,k->...", d, top) / safe)
        hu = np.tan(np.radians(min(b.width, 170.0) * 0.5))
        hv = np.tan(np.radians(min(b.height, 170.0) * 0.5))
        s = max(float(b.softness), 1e-3)
        mask = (1.0 - _smooth(hu * (1.0 - s), hu, u)) * (1.0 - _smooth(hv * (1.0 - s), hv, v)) * front
        img += mask[..., None] * (float(b.intensity) * np.asarray(b.color, np.float64))
    return np.ascontiguousarray(img, dtype=np.float32)
