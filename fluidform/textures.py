"""Height maps for surface displacement (``GeometryObject.displace``).

A :class:`HeightMap` is a grey image with values from 0 to 1. ``displace``
moves the part's surface out by ``depth`` times the height (in by it, for a
negative ``depth``), so the texture is part of the shape: it renders,
combines with CSG and exports to STL.

Patterns that tile seamlessly, one tile each (``displace(size=...)`` sets a
tile's size in mm)::

    knurl()            diamond knurl: pyramids between two crossing groove sets
    ribs()             parallel ridges (triangle, round or square profile)
    hexagons(gap)      raised hexagonal tiles with grooves between them
    dimples(radius)    round bumps on a square grid (engrave with a negative depth)
    voronoi(cells)     raised irregular cells with grooves between them

and single pictures, placed once (``repeat=False``)::

    image(path)        a picture file or an array: a logo, a lithophane
    text("FluidForm")  a line of text, for embossed or engraved lettering

    from fluidform import Cylinder
    from fluidform.textures import knurl, text

    knob = Cylinder(center=(0, 0, 0), radius=12, height=20)
    knob.displace(knurl(), depth=0.6, size=3.0, mapping="cylindrical", axis="y")
"""

from __future__ import annotations

import math
import os
from typing import Optional, Tuple

import numpy as np

__all__ = ["HeightMap", "knurl", "ribs", "hexagons", "dimples", "voronoi", "image", "text", "from_spec"]

_RES = 128
_DEFAULT_FONT = os.path.join(os.path.dirname(__file__), "assets", "Fonts", "IBMPlexSans[wdth,wght].ttf")


class HeightMap:
    """Heights from 0 to 1 on a grid ``(nu, nv)``: index ``[i, j]`` is the texel at
    ``u = (i + 0.5) / nu``, ``v = (j + 0.5) / nv`` of one tile (``v`` up).

    ``repeat`` tiles it endlessly (the patterns); otherwise it is placed once and
    is zero outside (pictures and text). ``aspect`` is the tile's height over its
    width, so a scalar ``size`` gives a tile of ``size`` by ``size * aspect`` mm.
    ``spec`` names the generator and its arguments, so a scene file can store the
    map (None for an array given directly); ``blurred`` and ``inverted`` append
    themselves to its ``ops`` list, which ``from_spec`` replays in order, so a
    reloaded map is the same to the bit."""

    def __init__(self, data, repeat: bool = True, aspect: float = 1.0, spec: Optional[dict] = None):
        from .ir import grids
        a = np.clip(np.asarray(data, dtype=np.float64), 0.0, 1.0)
        if a.ndim != 2 or min(a.shape) < 2:
            raise ValueError("a height map is a 2-D array, at least 2 x 2")
        self.data = np.ascontiguousarray(a, dtype=np.float32)
        self.repeat = bool(repeat)
        self.aspect = float(aspect)
        self.spec = spec
        self.volume = grids.Volume(array=self.data[:, :, None])

    @property
    def shape(self) -> Tuple[int, int]:
        return self.data.shape

    def slope(self) -> Tuple[float, float]:
        """The largest change of height between neighbouring texels along u and
        along v: a bound on the bilinear height's slope, per texel."""
        a = self.data.astype(np.float64)
        if not self.repeat:
            a = np.pad(a, 1)
        mode = "wrap" if self.repeat else None
        du = np.abs(np.diff(np.concatenate([a, a[:1]]) if mode else a, axis=0)).max()
        dv = np.abs(np.diff(np.concatenate([a, a[:, :1]], axis=1) if mode else a, axis=1)).max()
        return float(du), float(dv)

    def blurred(self, texels: float) -> "HeightMap":
        """This map smoothed by a Gaussian of ``texels``: softer edges, a gentler
        slope, so the shape traces faster."""
        from scipy import ndimage
        if texels <= 0:
            return self
        out = ndimage.gaussian_filter(self.data.astype(np.float64), texels, mode="wrap" if self.repeat else "constant")
        return HeightMap(out, self.repeat, self.aspect, self._then(["blur", float(texels)]))

    def inverted(self) -> "HeightMap":
        """1 - height: grooves become ridges."""
        return HeightMap(1.0 - self.data, self.repeat, self.aspect, self._then(["invert"]))

    def _then(self, op):
        """``spec`` with ``op`` appended to its ``ops`` (None for an array map).
        Blurs and inversions don't commute (a picture's blur pads with zero) and
        two blurs aren't one, so the record keeps each step in order."""
        if self.spec is None:
            return None
        return {**self.spec, "ops": [*self.spec.get("ops", []), op]}

    def sample(self, u, v) -> np.ndarray:
        """Bilinear heights at tile coordinates (u, v) (1 is one tile; wrapped when
        it repeats, else zero outside)."""
        a = self.data.astype(np.float64)
        nu, nv = a.shape
        x = np.asarray(u, np.float64) * nu - 0.5
        y = np.asarray(v, np.float64) * nv - 0.5
        i0, j0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = x - i0, y - j0

        def at(i, j):
            if self.repeat:
                return a[np.mod(i, nu), np.mod(j, nv)]
            ok = (i >= 0) & (i < nu) & (j >= 0) & (j < nv)
            return np.where(ok, a[np.clip(i, 0, nu - 1), np.clip(j, 0, nv - 1)], 0.0)

        top = at(i0, j0) * (1 - fx) + at(i0 + 1, j0) * fx
        bot = at(i0, j0 + 1) * (1 - fx) + at(i0 + 1, j0 + 1) * fx
        return top * (1 - fy) + bot * fy

    def __repr__(self):
        kind = self.spec["kind"] if self.spec else "array"
        return f"HeightMap({kind}, {self.shape[0]}x{self.shape[1]}, {'tiled' if self.repeat else 'once'})"


def _grid(nu, nv=None):
    nv = nu if nv is None else nv
    u = (np.arange(nu) + 0.5) / nu
    v = (np.arange(nv) + 0.5) / nv
    return np.meshgrid(u, v, indexing="ij")


def _tri(x):
    """Triangle wave: 1 at whole numbers, 0 half way between."""
    return 1.0 - np.abs(2.0 * (x - np.floor(x + 0.5)))


def _finish(h, spec, repeat=True, aspect=1.0):
    m = HeightMap(h, repeat, aspect, spec)
    if spec.get("invert"):
        m = HeightMap(1.0 - m.data, repeat, aspect, spec)
    if spec.get("blur", 0.0) > 0:
        m = HeightMap(m.blurred(spec["blur"]).data, repeat, aspect, spec)
    return m


def knurl(resolution: int = _RES, *, invert: bool = False, blur: float = 0.0) -> HeightMap:
    """A diamond knurl, one diamond per tile: square pyramids between two sets of
    V grooves crossing at 90 degrees (on a cylinder, two opposite helices)."""
    u, v = _grid(resolution)
    h = np.minimum(_tri(u + v - 1.0), _tri(u - v))
    return _finish(h, dict(kind="knurl", resolution=resolution, invert=invert, blur=blur))


def ribs(profile: str = "triangle", duty: float = 0.5, resolution: int = _RES, *, invert: bool = False,
         blur: float = 0.0) -> HeightMap:
    """Parallel ridges along v, one per tile: ``profile`` "triangle" (a straight
    knurl), "round" (a cosine) or "square" (a ridge ``duty`` of the tile wide,
    its sides blurred over a texel)."""
    u, _ = _grid(resolution, 4)
    if profile == "triangle":
        h = _tri(u - 0.5)
    elif profile == "round":
        h = 0.5 - 0.5 * np.cos(2.0 * np.pi * u)
    elif profile == "square":
        h = (np.abs(u - 0.5) < 0.5 * float(duty)).astype(float)
        blur = max(blur, 1.0)
    else:
        raise ValueError("profile is 'triangle', 'round' or 'square'")
    return _finish(h, dict(kind="ribs", profile=profile, duty=duty, resolution=resolution, invert=invert, blur=blur))


def hexagons(gap: float = 0.12, resolution: int = _RES, *, invert: bool = False, blur: float = 1.0) -> HeightMap:
    """Raised hexagonal tiles with V grooves between them, ``gap`` of the tile
    width wide. A tile holds two hexagons and is ``sqrt(3)`` times as tall as
    it is wide (``aspect``), so it repeats seamlessly."""
    nu, nv = resolution, int(round(resolution * math.sqrt(3.0)))
    u, v = _grid(nu, nv)
    x, y = u, v * math.sqrt(3.0)
    centres = [(0.0, 0.0), (1.0, 0.0), (0.0, math.sqrt(3.0)), (1.0, math.sqrt(3.0)), (0.5, math.sqrt(3.0) / 2)]
    best = np.full(x.shape, np.inf)
    second = np.full(x.shape, np.inf)
    for cx, cy in centres:
        d = _hex_dist(x - cx, y - cy)
        second = np.minimum(second, np.maximum(best, d))
        best = np.minimum(best, d)
    # the hexagonal distance to the nearest edge between two cells
    edge = (second - best) * 0.5
    h = np.clip(edge / max(gap, 1e-6), 0.0, 1.0)
    return _finish(h, dict(kind="hexagons", gap=gap, resolution=resolution, invert=invert, blur=blur),
                   aspect=math.sqrt(3.0))


def _hex_dist(x, y):
    """Distance in the hexagonal norm whose unit ball is a pointy-sided hexagon."""
    x, y = np.abs(x), np.abs(y)
    return np.maximum(x, 0.5 * x + (math.sqrt(3.0) / 2.0) * y)


def dimples(radius: float = 0.4, resolution: int = _RES, *, invert: bool = False, blur: float = 0.0) -> HeightMap:
    """A round bump of ``radius`` (of the tile width) at the centre of each tile,
    a spherical cap; with a negative depth they are dimples, as on a grip."""
    u, v = _grid(resolution)
    r2 = ((u - 0.5) ** 2 + (v - 0.5) ** 2) / max(radius, 1e-6) ** 2
    h = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    return _finish(h, dict(kind="dimples", radius=radius, resolution=resolution, invert=invert, blur=blur))


def voronoi(cells: int = 12, gap: float = 0.06, seed: int = 0, resolution: int = 192, *, invert: bool = False,
            blur: float = 1.0) -> HeightMap:
    """Raised irregular cells, ``cells`` per tile, with grooves ``gap`` of the
    tile wide between them (the tile wraps, so the cells continue across its
    edges). ``seed`` picks the layout."""
    rng = np.random.default_rng(seed)
    pts = rng.random((int(cells), 2))
    u, v = _grid(resolution)
    best = np.full(u.shape, np.inf)
    second = np.full(u.shape, np.inf)
    for px, py in pts:
        for ox in (-1, 0, 1):
            for oy in (-1, 0, 1):
                d = np.hypot(u - px - ox, v - py - oy)
                second = np.minimum(second, np.maximum(best, d))
                best = np.minimum(best, d)
    # (second - best) / 2 is the distance to the bisector between the two
    # nearest sites, close to the distance to the cell's edge
    h = np.clip((second - best) * 0.5 / max(gap, 1e-6), 0.0, 1.0)
    return _finish(h, dict(kind="voronoi", cells=int(cells), gap=gap, seed=int(seed), resolution=resolution,
                           invert=invert, blur=blur))


def image(source, *, repeat: bool = False, invert: bool = False, blur: float = 0.5, max_size: int = 512) -> HeightMap:
    """A picture as heights: ``source`` is a file path, a PIL image or an array
    (rows from the top, as an image is stored). Light is high; ``invert`` makes
    dark high. Its aspect is kept. Larger pictures are scaled down to
    ``max_size`` texels along the longer side."""
    from PIL import Image
    path = None
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        img = Image.open(path)
    elif isinstance(source, np.ndarray):
        a = source.astype(np.float64)
        if a.ndim == 3:
            a = a[..., :3].mean(axis=2)
        if a.max() > 1.0:
            a = a / 255.0
        img = Image.fromarray(np.uint8(np.clip(a, 0, 1) * 255))
    else:
        img = source
    img = img.convert("L")
    w, h = img.size
    if max(w, h) > max_size:
        s = max_size / max(w, h)
        img = img.resize((max(int(w * s), 2), max(int(h * s), 2)), Image.LANCZOS)
        w, h = img.size
    a = np.asarray(img, np.float64) / 255.0
    data = a[::-1].T                                  # [u, v], v up
    spec = None if path is None else dict(kind="image", path=path, repeat=repeat, invert=invert, blur=blur,
                                          max_size=max_size)
    m = HeightMap(1.0 - data if invert else data, repeat, h / w, spec)
    return HeightMap(m.blurred(blur).data, repeat, h / w, spec) if blur > 0 else m


def text(string: str, *, pixels: int = 96, font: Optional[str] = None, pad: float = 0.15, blur: float = 1.0,
         invert: bool = False) -> HeightMap:
    """A line of text as heights (1 on the letters), placed once: ``displace``'s
    ``size`` is its width in mm. ``font`` is a TrueType file (default None: IBM
    Plex Sans, which FluidForm ships, found wherever FluidForm is installed, so a
    scene file names no path for it); ``pixels`` is the letter height in texels."""
    from PIL import Image, ImageDraw, ImageFont
    if font is not None and os.path.abspath(os.fspath(font)) == os.path.abspath(_DEFAULT_FONT):
        font = None
    face = ImageFont.truetype(_DEFAULT_FONT if font is None else os.fspath(font), int(pixels))
    try:
        face.set_variation_by_name("SemiBold")
    except Exception:  # noqa: BLE001  (a static font has no named instances)
        pass
    left, top, right, bottom = face.getbbox(string)
    p = int(round(pad * pixels))
    w, h = right - left + 2 * p, bottom - top + 2 * p
    img = Image.new("L", (max(w, 2), max(h, 2)), 0)
    ImageDraw.Draw(img).text((p - left, p - top), string, fill=255, font=face)
    a = np.asarray(img, np.float64) / 255.0
    data = a[::-1].T
    spec = dict(kind="text", string=string, pixels=int(pixels), font=None if font is None else os.fspath(font),
                pad=pad, blur=blur, invert=invert)
    m = HeightMap(1.0 - data if invert else data, False, h / w, spec)
    return HeightMap(m.blurred(blur).data, False, h / w, spec) if blur > 0 else m


_KINDS = {"knurl": knurl, "ribs": ribs, "hexagons": hexagons, "dimples": dimples, "voronoi": voronoi}


def from_spec(spec: dict) -> HeightMap:
    """The height map a ``spec`` (``HeightMap.spec``, as a scene file stores it)
    describes: its generator, then each ``blurred`` / ``inverted`` step in the
    order they were made."""
    spec = dict(spec)
    kind = spec.pop("kind")
    ops = spec.pop("ops", [])
    if kind in _KINDS:
        m = _KINDS[kind](**spec)
    elif kind == "image":
        m = image(spec.pop("path"), **spec)
    elif kind == "text":
        m = text(spec.pop("string"), **spec)
    else:
        raise ValueError(f"unknown height map kind {kind!r}")
    for op in ops:
        if op[0] == "blur":
            m = m.blurred(float(op[1]))
        elif op[0] == "invert":
            m = m.inverted()
        else:
            raise ValueError(f"unknown height map step {op!r}")
    return m
