"""Liquid flow through a part, and the answer drawn: on its walls, as streamlines, on slices and as a cloud.

    from fluidform.physics import flow

    result = flow.analyse(part, 3.0, along="y")      # water at 3 m/s in at the low end of y
    print(result)                                    # pressure drop, film coefficient, whether it settled
    print(flow.show_flow(part, result))              # paints the walls; the range and unit of the colours
    print(flow.show_lines(scene, result))            # streamlines, with pulses that keep the flow's pace
    print(flow.show_slice(scene, result, across="z"))          # the speed on a plane; "pressure" and "warm" too
    print(flow.show_volume(scene, result))           # the whole field, thickest where it is fastest

The solver is Streamwise, a package of its own that FluidForm doesn't install by
default: https://github.com/ondatum-xyz/Streamwise. ``analyse`` is its ``flow`` under
another name, ``show_flow`` works from the result's ``walls()`` alone and the others
from its ``near(points)``, so nothing else here knows the solver.

Experimental, as the rest of ``fluidform.physics`` is.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple, Optional

import numpy as np

from .view import clear_stress, stress_ramp

__all__ = ["FlowRange", "analyse", "show_flow", "clear_flow", "show_lines", "show_slice", "show_volume", "clear_view", "show_panel"]

# quantity -> (column of the result's walls(), its name in words, unit)
QUANTITIES = {"pressure": ("p", "wall pressure", "Pa"), "heat": ("heat", "wall heat", "W/m²K")}

# what the fluid itself can be coloured by: its name in words, unit
FIELDS = {"speed": ("speed", "m/s"), "pressure": ("pressure", "Pa"),
          "warm": ("temperature", "of the way from the inlet's temperature to the walls'")}
KEYS = {"pressure": "p"}                  # what near() calls a quantity, where that isn't its own name
ZERO = ("speed", "mach")                  # coloured from 0
SECONDS = 5.0           # on screen, for a pulse to go through at the typical line's pace


class FlowRange(NamedTuple):
    """What the colours of a flow span: blue at ``low``, red at ``high``.
    ``slower``: how many times slower than the flow the lines' pulses move (0: no pulses)."""
    low: float
    high: float
    unit: str
    quantity: str
    settled: bool = True
    words: str = ""
    slower: float = 0.0

    def __str__(self):
        return (f"{self.words or QUANTITIES[self.quantity][1]}: blue {self.low:.4g} to red {self.high:.4g} {self.unit}".rstrip()
                + (f"; pulses {float(f'{self.slower:.3g}'):,g} times slower than the flow" if self.slower > 1 else
                   f"; pulses {1 / self.slower:.3g} times faster than the flow" if self.slower else "")
                + ("" if self.settled else " (NOT settled: the flow was still changing)"))


def analyse(part, speed=None, **kw):
    """Solve a steady liquid flow through ``part``: ``streamwise.flow(part, speed, **kw)``.

    Args:
        part: A FluidForm object, a list of them, or ``f(points) -> sdf`` in mm: the metal
            or, with ``void=True``, the fluid's own shape.
        speed: Speed in, m/s, at the low end of ``along``. Give this or ``mdot`` (kg/s).
        **kw: Streamwise's own keywords, among them ``along`` ("x", "y" or "z"), ``fluid``
            (water unless given; ``fluidform.openfoam.Fluid`` will do), ``box`` (mm, the
            region to solve) and ``across`` (cells to a passage's width, 16 unless given: too few where the
            passage bends or slants; raise it until the answer stops moving).

    Returns:
        Streamwise's result as it is. ``print`` it for the pressure drop, film
        coefficient and whether the run settled; `show_flow` draws it.

    Raises:
        ImportError: Streamwise isn't installed.
    """
    try:
        import streamwise
    except ModuleNotFoundError as e:
        if e.name != "streamwise":
            raise
        raise ImportError('fluidform.physics.flow needs the Streamwise solver: https://github.com/ondatum-xyz/Streamwise') from e
    return streamwise.flow(part, speed, **kw)


def _foot(sdf, pts, step, limit):
    """The points of the part's surface nearest to ``pts``, by two Newton steps down its
    field, and which way the field climbs there."""
    q = pts.copy()
    for _ in range(2):
        d = sdf(q)
        g = np.stack([(sdf(q + e) - sdf(q - e)) / (2 * step) for e in np.eye(3) * step], axis=1)
        move = g * (d / np.maximum((g * g).sum(1), 0.05))[:, None]
        q -= move * np.minimum(1.0, limit / np.maximum(np.linalg.norm(move, axis=1), 1e-12))[:, None]
    return q, g


def _averaged(at, n, area, value, reach):
    """``value`` averaged by area over the wall faces within ``reach`` that look the same way."""
    from scipy.spatial import cKDTree
    tree, out = cKDTree(at), np.empty(len(at))
    k = min(128, len(at))
    for i in range(0, len(at), 50000):
        s = slice(i, i + 50000)
        dist, who = (a.reshape(-1, k) for a in tree.query(at[s], k=k, distance_upper_bound=reach))
        near = np.isfinite(dist)
        who = np.where(near, who, 0)
        w = area[who] * (near & (np.einsum("ijk,ik->ij", n[who], n[s]) > 0.5))
        out[s] = (value[who] * w).sum(1) / w.sum(1)
    return out


def _warn_if_coarse(sdf, at, n, diag, cells):
    """Warn when the metal behind the wetted walls is too thin for the paint's cells to
    keep the colours of its two faces apart."""
    depth = np.linspace(0.05, 1.0, 20) * 2 * diag
    metal = np.stack([sdf(at + n * s) < 0 for s in depth], axis=1)
    out = ~metal & np.maximum.accumulate(metal, axis=1)      # through the metal: in a corner a face may lie just short of it
    thin = out.any(1)
    if thin.mean() > 0.01:
        t = float(np.percentile(depth[out[thin].argmax(1)], 5))
        warnings.warn(f"the paint is too coarse for {thin.mean():.0%} of the walls (down to about {t:.2g} mm thick): colours may show "
                      f"through to their other side. Pass cells={int(cells * (2 * diag / t) ** 3):,} or more (now {cells:,})", stacklevel=3)


def show_flow(part, result, quantity: str = "pressure", vmin: Optional[float] = None, vmax: Optional[float] = None,
              cells: Optional[int] = None) -> FlowRange:
    """Colour the walls of ``part`` that the fluid touched in ``result``.

    Every other surface keeps the part's own material: the outside, and any wall beyond
    the box that was solved. A window that is already open shows the colours after
    ``scene.sync_materials()``. `clear_flow` takes them off.

    Args:
        part: The part that was solved, or one of the list that was.
        result: What `analyse` returned.
        quantity: "pressure" (Pa, above the outlet's) or "heat" (W/m²K: heat into the
            fluid for each degree between the walls and the fluid coming in). Heat is
            averaged over about a quarter of the passage's width: the solver's value for
            one wall face alone scatters by up to 30 % on slanted walls.
        vmin: Value drawn blue. Default: the 1st percentile over the walls.
        vmax: Value drawn red. Default: the 99th percentile.
        cells: Samples of paint over the wetted walls (default 262,144, 48 bytes each).
            More of them keep the colours sharp on thin walls; a warning says when.

    Returns:
        The range the colours span, with its unit. Print it: it also says when the run
        had not settled.
    """
    from scipy.spatial import cKDTree
    from ..ir import analysis, bake
    from ..ir.wgsl_scene import VolumePaint

    if quantity not in QUANTITIES:
        raise ValueError(f"unknown quantity {quantity!r}: " + " or ".join(map(repr, QUANTITIES)))
    column, words, unit = QUANTITIES[quantity]
    walls = result.walls()
    if walls.get(column) is None:
        raise ValueError(f"this result has no {words}")

    def sdf(p):
        return np.asarray(part.evaluate(p), np.float64)

    face = 1e3 * float(np.sqrt(walls["area"].max()))        # the solver's largest wall face, mm
    mine = np.abs(sdf(walls["at"])) < face
    if not mine.any():
        raise ValueError("none of the walls in this result lie on this part: was it changed or moved since it was solved?")
    at, n, area, value = (np.asarray(walls[k], np.float64)[mine] for k in ("at", "n", "area", column))
    if quantity == "heat":                                  # one face alone is up to 30 % off where a wall cuts cells at a slant
        value = _averaged(at, n, area, value, 4 * face)
    low = float(np.percentile(value, 1) if vmin is None else vmin)
    high = float(np.percentile(value, 99) if vmax is None else vmax)
    if not getattr(result, "settled", True):
        warnings.warn("this flow had not settled when it stopped: the colours are of an unfinished answer", stacklevel=2)

    # The paint covers the wetted walls and three cells round them. The renderer repeats
    # its edge beyond, so there the edge must be the part's own material.
    lo, hi = at.min(0), at.max(0)
    if bake.custom_material(part):
        box = analysis.bounds(part.to_ir())
        if box is not None:
            lo, hi = np.minimum(lo, box[0]), np.maximum(hi, box[1])
    cells = bake.PAINT_CELLS if cells is None else int(cells)
    shape = np.asarray(bake.grid_shape(lo, hi, cells))
    h = np.maximum(hi - lo, face) / (shape - 7)
    lo, hi = lo - 3 * h, lo + (shape - 4) * h
    diag = float(np.linalg.norm(h))
    some = np.linspace(0, len(at) - 1, min(len(at), 4000)).astype(int)
    metal = np.median(sdf(at[some] + n[some] * 0.02 * diag)) < 0     # else the part is the fluid's own shape
    if metal:
        _warn_if_coarse(sdf, at[some], n[some], diag, cells)

    axes = [np.linspace(lo[i], hi[i], shape[i]) for i in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    rows = bake._materials_at(part, pts)
    # A sample takes the colour of the spot of surface nearest to it, if the fluid touched
    # that spot: wall faces lie close by and look the same way (a thin wall's other side doesn't).
    near = np.flatnonzero(np.abs(sdf(pts)) <= diag)          # every corner of a cell the surface crosses
    foot, climb = _foot(sdf, pts[near], 0.02 * diag, 2 * diag)
    k = min(16, len(at))
    dist, who = (a.reshape(len(near), k) for a in cKDTree(at).query(foot, k=k))
    same = np.einsum("ijk,ik->ij", n[who], -climb if metal else climb) > 0
    w = area[who] * (same & (dist < 1.5 * face))
    wet = w.any(1)
    seen = (value[who] * w)[wet].sum(1) / w[wet].sum(1)
    on = near[wet]
    rows[on, 0, :3], rows[on, 0, 3] = stress_ramp((seen - low) / max(high - low, 1e-30)), 0.0       # colour, not metallic
    rows[on, 1] = 0.0, 0.0, 0.0, 0.55                                                               # no emission, roughness
    rows[on, 2] = 1.0, float(part.material.ior), 0.0, 0.0                                           # opaque, no coat
    part.overlay_paint = VolumePaint(tuple(map(float, lo)), tuple(map(float, hi)), rows.reshape(*shape, 3, 4))
    part.overlay_range = (low, high, quantity)
    return FlowRange(low, high, unit, quantity, bool(getattr(result, "settled", True)))


def clear_flow(part):
    """Take `show_flow`'s colours off ``part``: its own material draws it again."""
    clear_stress(part)


def fields_of(result):
    """What ``result`` can be coloured by, {quantity: (its name in words, unit)}: its own ``fields`` (a gas has a Mach number, say), else a liquid's."""
    return getattr(result, "fields", None) or FIELDS


def _field(result, quantity):
    """The name in words and the unit of ``quantity``, and ``f(points)``: its values and how far each point is from the walls."""
    fields = {"speed": FIELDS["speed"], **fields_of(result)}
    if quantity not in fields:
        raise ValueError(f"unknown quantity {quantity!r}: " + ", ".join(map(repr, fields)))
    if not hasattr(result, "near"):
        raise ValueError("this result can't say how the flow runs between the walls (it has no near()): update Streamwise")

    def read(points):
        q = result.near(points)
        return np.linalg.norm(q["v"], axis=1) if quantity == "speed" else q[KEYS.get(quantity, quantity)], q["gap"]
    return *fields[quantity], read


def _span(value, quantity, vmin, vmax):
    """The range to colour ``value`` by: what is asked for, else the 1st to 99th percentile, speed and Mach number from 0."""
    low = float((0.0 if quantity in ZERO else np.percentile(value, 1)) if vmin is None else vmin)
    return low, float(np.percentile(value, 99) if vmax is None else vmax)


def _settled(result, what):
    ok = bool(getattr(result, "settled", True))
    if not ok:
        warnings.warn(f"this flow had not settled when it stopped: {what} of an unfinished answer", stacklevel=3)
    return ok


def _cover(P, gap, h, lo, hi):
    """How much of a sample ``h`` wide at each point is fluid, 0 to 1, going by its distance to the wall. The box
    ends a hair inside the part's own outer faces: what is nearest to those isn't fluid."""
    side = np.minimum(P - lo, hi - P).min(-1)
    return np.clip(0.5 + gap / h, 0, 1) * ((gap > 0) | (side > -gap))


def _put(scene, kind, new):
    """Swap the scene's overlays of one ``kind`` for ``new``."""
    scene.overlays = [o for o in scene.overlays if not isinstance(o, kind)] + new


def _seeds(near, lo, hi, axis, count):
    """``count`` points just inside the inlet, placed so that each stands for an equal share of the flow."""
    a, b = (d for d in range(3) if d != axis)
    n = 256
    u, v = (lo[d] + (np.arange(n) + 0.5) / n * (hi - lo)[d] for d in (a, b))
    P = np.empty((n * n, 3))
    P[:, a], P[:, b] = (g.ravel() for g in np.meshgrid(u, v, indexing="ij"))
    P[:, axis] = lo[axis] + 0.002 * (hi - lo)[axis]
    q = near(P)
    into = np.where(q["gap"] > 0, np.maximum(q["v"][:, axis], 0.0), 0.0).reshape(n, n)
    if not into.any():
        raise ValueError("no flow comes in at the low end of the solved box")
    # An even scatter of the unit square (the R2 sequence), stretched so that the flow through each strip,
    # then through each piece of the strip, is what its share of the square is.
    s = (0.5 + np.arange(count)[:, None] * np.array([0.7548776662466927, 0.5698402909980532])) % 1.0
    strip = np.append(0.0, np.cumsum(into.sum(1)))
    i = np.clip(np.searchsorted(strip, s[:, 0] * strip[-1], side="right") - 1, 0, n - 1)
    piece = np.concatenate([np.zeros((count, 1)), np.cumsum(into[i], 1)], 1)
    j = np.clip((piece <= s[:, 1:] * piece[:, -1:]).sum(1) - 1, 0, n - 1)
    fa = (s[:, 0] * strip[-1] - strip[i]) / (strip[i + 1] - strip[i])
    fb = (s[:, 1] * piece[:, -1] - piece[np.arange(count), j]) / into[i, j]
    out = np.empty((count, 3))
    out[:, a], out[:, b] = lo[a] + (i + fa) / n * (hi - lo)[a], lo[b] + (j + fb) / n * (hi - lo)[b]
    out[:, axis] = P[0, axis]
    return out


def _trace(near, start, lo, hi, step, most, slow, way=1.0):
    """Lines along the flow from each row of ``start``, in equal steps of length (fourth-order Runge-Kutta),
    until each leaves the box, comes to a stop or has taken ``most`` steps. Returns the list of their points."""
    def along(P):
        v = near(P)["v"]
        s = np.linalg.norm(v, axis=1)
        return way * v / np.maximum(s, 1e-30)[:, None], s

    at, live = start.copy(), np.arange(len(start))
    seen = [[p] for p in start]
    for _ in range(most):
        p = at[live]
        k1, s = along(p)
        k2 = along(p + 0.5 * step * k1)[0]
        k3 = along(p + 0.5 * step * k2)[0]
        k4 = along(p + step * k3)[0]
        p = p + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        # The answer is in cells, so a line beside a wall can drift into it: put it back a hair off the wall.
        off, hair = near(p)["gap"], 0.02 * step
        hit = np.flatnonzero(off < hair)
        if len(hit):
            e = np.eye(3) * hair
            up = np.stack([near(p[hit] + d)["gap"] - near(p[hit] - d)["gap"] for d in e], 1)
            up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-30)
            p[hit] += up * np.minimum(hair - off[hit], step)[:, None]
        go = (s > slow) & ((p > lo) & (p < hi)).all(1)
        live, p = live[go], p[go]
        if not len(live):
            break
        at[live] = p
        for i, q in zip(live, p):
            seen[i].append(q)
    return [np.array(s) for s in seen]


def show_lines(scene, result, quantity: str = "speed", count: int = 100, vmin: Optional[float] = None, vmax: Optional[float] = None,
               start=None, radius: Optional[float] = None, behind: float = 0.12, pulses: bool = True) -> FlowRange:
    """Draw streamlines of ``result`` in ``scene``, with pulses that run along them as fast as the fluid does.

    The lines start at the inlet, spread so that each carries an equal share of the flow: where
    they crowd, the flow is fast. That also means none starts in a pocket the flow goes round;
    give ``start`` for those. A solid part hides them, so cut it with a slice plane or make it of
    glass. They show in an open window at once, and in ``scene.save_image``. A second call
    replaces the lines; `clear_view` takes them off.

    Args:
        scene: The Scene that shows the part.
        result: What `analyse` returned.
        quantity: Colour by "speed" (m/s), "pressure" (Pa, above the outlet's) or "warm" (0 at
            the inlet's temperature, 1 at the walls').
        count: How many lines.
        vmin: Value drawn blue. Default: 0 for speed, else the 1st percentile along the lines.
        vmax: Value drawn red. Default: the 99th percentile.
        start: Points (n, 3) in mm to draw lines through instead, each traced both ways.
        radius: Of the lines, mm. Default: 1/70 of the passage's width.
        behind: How much of a line shows through a solid part in front of it, 0 to 1.
        pulses: False for plain lines.

    Returns:
        The range the colours span, with its unit, and how much slower than the flow the
        pulses move.
    """
    from ..overlays import LineSet
    words, unit, read = _field(result, quantity)
    lo, hi = (np.asarray(b, np.float64) for b in result.box)
    axis, near = result.axis, result.near
    step = float(min(result.width / 12, (hi - lo)[axis] / 50))
    most, slow = int(6 * (hi - lo)[axis] / step), 1e-3 * float(result.speed)
    if start is None:
        lines = _trace(near, _seeds(near, lo, hi, axis, int(count)), lo, hi, step, most, slow)
    else:
        start = np.asarray(start, np.float64).reshape(-1, 3)
        if not ((near(start)["gap"] > 0) & ((start > lo) & (start < hi)).all(1)).all():
            raise ValueError("every start must lie in the fluid, inside the solved box")
        lines = [np.concatenate([b[:0:-1], f]) for b, f in
                 zip(*(_trace(near, start, lo, hi, step, most, slow, way) for way in (-1.0, 1.0)))]
    lines = [q for q in lines if len(q) > 1]
    if not lines:
        raise ValueError("no line gets anywhere: is there flow where they start?")
    points = np.concatenate(lines)
    starts = np.append(0, np.cumsum([len(q) for q in lines])[:-1])
    speed = np.linalg.norm(near(points)["v"], axis=1)
    value = read(points)[0]
    low, high = _span(value, quantity, vmin, vmax)

    # When the fluid passes each point, slowed so that the typical line takes SECONDS.
    taken = np.append(0.0, 1e-3 * np.linalg.norm(np.diff(points, axis=0), axis=1) * 2 / np.maximum(speed[1:] + speed[:-1], 2 * slow))
    taken[starts] = 0.0
    time = np.cumsum(taken)
    time -= np.repeat(time[starts], np.diff(np.append(starts, len(points))))
    slower = SECONDS / float(np.median(time[np.append(starts[1:], len(points)) - 1]))
    _put(scene, LineSet, [LineSet(points, starts, stress_ramp((value - low) / max(high - low, 1e-30)), time * slower if pulses else None,
                                  period=SECONDS / 3, radius=result.width / 70 if radius is None else float(radius), behind=float(behind))])
    return FlowRange(low, high, unit, quantity, _settled(result, "the lines are"), words, slower if pulses else 0.0)


def show_slice(scene, result, quantity: str = "speed", across="z", at=None, vmin: Optional[float] = None, vmax: Optional[float] = None,
               pixels: int = 90) -> FlowRange:
    """Colour the fluid on one or more flat slices through ``result``, in ``scene``.

    The metal stays as it is, so a slice shows wherever the camera can see into the passage:
    cut the part with a slice plane at or in front of it, or make it of glass. A second call
    replaces the slices; `clear_view` takes them off.

    Args:
        scene: The Scene that shows the part.
        result: What `analyse` returned.
        quantity: "speed" (m/s), "pressure" (Pa, above the outlet's) or "warm" (0 at the inlet's
            temperature, 1 at the walls').
        across: The axis the slices stand across, "x", "y" or "z", or any direction (3 numbers).
        at: Where along it, mm: a number or several. Default: the middle of the solved box.
        vmin: Value drawn blue. Default: 0 for speed, else the 1st percentile over the slices.
        vmax: Value drawn red. Default: the 99th percentile.
        pixels: Across the passage's width. The picture is no finer than the solver's cells.

    Returns:
        The range the colours span, with its unit.
    """
    from ..overlays import FieldSlice
    words, unit, read = _field(result, quantity)
    lo, hi = (np.asarray(b, np.float64) for b in result.box)
    n = np.eye(3)["xyz".index(across)] if isinstance(across, str) else np.asarray(across, np.float64)
    n = n / np.linalg.norm(n)
    u = np.cross(np.eye(3)[int(np.argmin(np.abs(n)))], n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    mid, corners = 0.5 * (lo + hi), np.stack(np.meshgrid(*zip(lo, hi), indexing="ij"), -1).reshape(-1, 3)
    spots = np.atleast_1d(np.asarray(mid @ n if at is None else at, np.float64))
    made = []
    for spot in spots:
        a, b = (np.array([(corners @ d).min(), (corners @ d).max()]) for d in (u, v))
        size = max(result.width / pixels, float(np.sqrt(np.ptp(a) * np.ptp(b) / 4e6)))
        for _ in range(2):                                   # once coarsely to find the fluid, then on the piece that holds it
            many = [max(int(np.ceil(np.ptp(d) / size)), 1) + 1 for d in (a, b)]
            if _ == 0:
                many = [min(k, 200) for k in many]
            s, t = (np.linspace(*d, k) for d, k in zip((a, b), many))
            P = spot * n + (s[None, :, None] * u + t[:, None, None] * v)
            inside = ((P >= lo - 1e-9) & (P <= hi + 1e-9)).all(-1)
            value, gap = (w.reshape(P.shape[:2]) for w in read(P.reshape(-1, 3)))
            pitch = max(s[1] - s[0], t[1] - t[0])
            wet = inside & (gap > (-0.71 * pitch if _ == 0 else 0))        # any fluid is within half a pitch of a sample, each way
            if not wet.any():
                raise ValueError(f"no fluid on the slice at {spot:g} mm")
            if _ == 0:
                i, j = np.flatnonzero(wet.any(0)), np.flatnonzero(wet.any(1))
                a, b = (np.clip([d[k[0]] - 0.5 * pitch, d[k[-1]] + 0.5 * pitch], *e) for d, k, e in ((s, i, a), (t, j, b)))
        made.append((spot * n + a[0] * u + b[0] * v, np.ptp(a) * u, np.ptp(b) * v, value, _cover(P, gap, pitch, lo, hi) * inside, value[wet]))
    low, high = _span(np.concatenate([m[5] for m in made]), quantity, vmin, vmax)
    paint = lambda q: stress_ramp((q - low) / max(high - low, 1e-30)).reshape(*q.shape, 3)
    _put(scene, FieldSlice, [FieldSlice(c, x, y, np.concatenate([paint(q), a[..., None]], -1)) for c, x, y, q, a, _ in made])
    return FlowRange(low, high, unit, quantity, _settled(result, "the slice is"), words)


def show_volume(scene, result, quantity: str = "speed", between=None, vmin: Optional[float] = None, vmax: Optional[float] = None,
                strength: float = 0.85, cells: int = 1_000_000) -> FlowRange:
    """Draw the whole field of ``result`` in ``scene`` as a cloud, coloured and thicker the higher the value.

    Low values are nearly clear, so what stands out is the fast core, the high pressure or the
    warm fluid. ``between`` draws one band of values instead and leaves the rest out: the slow
    pockets, say. The part hides it as it does the lines (see `show_lines`), and lines and
    slices are drawn over it. A second call replaces it; `clear_view` takes it off.

    Args:
        scene: The Scene that shows the part.
        result: What `analyse` returned.
        quantity: "speed" (m/s), "pressure" (Pa, above the outlet's) or "warm" (0 at the inlet's
            temperature, 1 at the walls').
        between: (low, high): draw only the fluid between these two values, all of it equally thick.
        vmin: Value drawn blue. Default: 0 for speed, else the 1st percentile over the fluid.
        vmax: Value drawn red. Default: the 99th percentile.
        strength: How much of what lies behind a passage's width of red fluid is hidden, 0 to 1.
        cells: Samples over the solved box, the metal included (8 bytes each).

    Returns:
        The range the colours span, with its unit.
    """
    from ..overlays import FieldVolume
    words, unit, read = _field(result, quantity)
    lo, hi = (np.asarray(b, np.float64) for b in result.box)
    if not 0 < strength < 1:
        raise ValueError("strength must lie between 0 and 1")
    h = max(float(((hi - lo).prod() / cells) ** (1 / 3)), result.width / 60)
    shape = np.maximum(np.ceil((hi - lo) / h).astype(int), 1) + 1
    axes = [np.linspace(a, b, k) for a, b, k in zip(lo, hi, shape)]
    P = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    value, gap = (np.concatenate(w) for w in zip(*(read(P[i:i + 500_000]) for i in range(0, len(P), 500_000))))
    wet = gap > 0
    if not wet.any():
        raise ValueError("no fluid found in the solved box: raise cells")
    low, high = _span(value[wet], quantity, vmin, vmax)
    t = np.clip((value - low) / max(high - low, 1e-30), 0, 1)
    thick = t if between is None else ((value >= between[0]) & (value <= between[1])).astype(float)
    thick = thick * _cover(P, gap, h, lo, hi) * -np.log(1 - strength) / result.width
    _put(scene, FieldVolume, [FieldVolume(tuple(lo), tuple(hi), t.reshape(shape), thick.reshape(shape), stress_ramp(np.linspace(0, 1, 33)))])
    return FlowRange(low, high, unit, quantity, _settled(result, "the cloud is"), words)


def clear_view(scene):
    """Take the lines, slices and cloud of a flow off ``scene``. (`clear_flow` takes the colours off a part's walls.)"""
    from ..overlays import FieldSlice, FieldVolume, LineSet
    _put(scene, (LineSet, FieldSlice, FieldVolume), [])


def show_panel(scene, result, lines: bool = True, slices: bool = False, volume: bool = False,
               quantity: Optional[str] = None):
    """Put a Flow tab in the controls panel, to change what is drawn of ``result`` while the window is open.

    It turns the streamlines, a slice and the cloud on and off and sets what they are coloured
    by, the colours' range, how many lines, where the slice lies (and the part's cut with it)
    and which band of values the cloud shows. The result is read once onto a fine grid first,
    so that the controls answer at once; that can take half a minute.

    Args:
        scene: The Scene that shows the part, with ``show_controls=True``.
        result: What `analyse` returned.
        lines: Start with the streamlines on.
        slices: Start with the slice on.
        volume: Start with the cloud on.
        quantity: What to colour by at first. Default: the first the result offers, speed for a liquid.

    Returns:
        The view: its attributes are what the tab sets, and its ``apply(scene)`` draws them.
    """
    from .flow_panel import FlowView
    view = scene.flow_view = FlowView(result, lines, slices, volume, quantity)
    if "Flow" not in scene.extra_tabs:
        scene.extra_tabs.append("Flow")
    view.apply(scene)
    return view
