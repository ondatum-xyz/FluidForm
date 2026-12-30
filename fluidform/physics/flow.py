"""Liquid flow through a part, and the answer drawn on its walls.

    from fluidform.physics import flow

    result = flow.analyse(part, 3.0, along="y")      # water at 3 m/s in at the low end of y
    print(result)                                    # pressure drop, film coefficient, whether it settled
    print(flow.show_flow(part, result))              # paints the walls; the range and unit of the colours

The solver is Streamwise, a package of its own that FluidForm doesn't install by
default: ``pip install "fluidform[flow]"``. ``analyse`` is its ``flow`` under
another name, and ``show_flow`` works from the result's ``walls()`` alone, so
nothing else here knows the solver.

Experimental, as the rest of ``fluidform.physics`` is.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple, Optional

import numpy as np

from .view import clear_stress, stress_ramp

__all__ = ["FlowRange", "analyse", "show_flow", "clear_flow"]

# quantity -> (column of the result's walls(), its name in words, unit)
QUANTITIES = {"pressure": ("p", "wall pressure", "Pa"), "heat": ("heat", "wall heat", "W/m²K")}


class FlowRange(NamedTuple):
    """What the colours of `show_flow` span: blue at ``low``, red at ``high``."""
    low: float
    high: float
    unit: str
    quantity: str
    settled: bool = True

    def __str__(self):
        return (f"{QUANTITIES[self.quantity][1]}: blue {self.low:.4g} to red {self.high:.4g} {self.unit}"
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
        raise ImportError('fluidform.physics.flow needs the Streamwise solver: pip install "fluidform[flow]"') from e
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
