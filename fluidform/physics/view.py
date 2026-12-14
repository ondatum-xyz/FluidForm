"""A stress overlay: an analysis drawn on the part's surface (structural optimisation, S6).

``show_stress(part, result)`` colours ``part`` by its von Mises stress (or
displacement) from an ``FEAResult``, blue (none) through green and yellow to
red at ``vmax``; ``clear_stress(part)`` puts its own material back. The
colours are a ``VolumePaint`` baked over the part's box, the same way a
``get_material`` override is drawn, so the renderer needs nothing new.

    from fluidform.physics import analyse, show_stress

    result = analyse(part, case)
    show_stress(part, result, vmax="yield")   # red at the yield stress
    scene.sync_materials()                    # if the window is already open

The Build tab's Structure section runs the analysis and toggles this overlay
for parts that have a ``load_case``.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

__all__ = ["STRESS_RAMP", "stress_ramp", "field_at", "show_stress", "clear_stress"]

# (position, colour): blue, cyan, green, yellow, red
STRESS_RAMP = [(0.0, (0.13, 0.22, 0.75)), (0.25, (0.10, 0.62, 0.90)), (0.5, (0.22, 0.78, 0.32)),
               (0.75, (0.97, 0.80, 0.15)), (1.0, (0.86, 0.12, 0.10))]

PAINT_CELLS = 96


def stress_ramp(t) -> np.ndarray:
    """Colours (N, 3) of the overlay's ramp at t in [0, 1] (clamped)."""
    t = np.clip(np.asarray(t, np.float64).reshape(-1), 0.0, 1.0)
    pos = np.array([p for p, _ in STRESS_RAMP])
    cols = np.array([c for _, c in STRESS_RAMP])
    return np.stack([np.interp(t, pos, cols[:, k]) for k in range(3)], axis=1)


def _filled(result, quantity):
    """The voxel field, with each empty voxel given its nearest solid voxel's value
    (so a point on the surface, between a solid and an empty voxel, reads the solid one)."""
    from scipy import ndimage
    cache = getattr(result, "_view_fields", None)
    if cache is None:
        cache = result._view_fields = {}
    if quantity in cache:
        return cache[quantity]
    if quantity == "von_mises":
        v = result.von_mises
    else:
        raise ValueError(f"unknown quantity {quantity!r}: 'von_mises' or 'displacement'")
    solid = np.isfinite(v)
    if not solid.any():
        out = np.zeros(v.shape)
    else:
        idx = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
        out = v[tuple(idx)]
    cache[quantity] = out
    return out


def field_at(result, points, quantity: str = "von_mises") -> np.ndarray:
    """An analysis quantity at world points (M, 3): "von_mises" (MPa, trilinear
    between voxel centres) or "displacement" (mm, its magnitude)."""
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    if quantity == "displacement":
        return np.linalg.norm(result.displacement_at(pts), axis=1)
    v = _filled(result, quantity)
    g = result.grid
    q = (pts - g.origin) / g.cell - 0.5
    n = np.array(v.shape)
    i0 = np.clip(np.floor(q).astype(int), 0, np.maximum(n - 2, 0))
    t = np.clip(q - i0, 0.0, 1.0)
    out = np.zeros(len(pts))
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                w = ((t[:, 0] if di else 1 - t[:, 0]) * (t[:, 1] if dj else 1 - t[:, 1])
                     * (t[:, 2] if dk else 1 - t[:, 2]))
                ii = np.minimum(i0 + (di, dj, dk), n - 1)
                out += w * v[ii[:, 0], ii[:, 1], ii[:, 2]]
    return out


def _vmax(result, quantity, vmax):
    if vmax is None:
        if quantity == "displacement":
            return max(result.max_displacement, 1e-12)
        return max(result.percentile_von_mises(99.0), 1e-12)
    if isinstance(vmax, str):
        if vmax != "yield" or quantity != "von_mises":
            raise ValueError("vmax is a number, None (the 99th percentile) or 'yield' (stress only)")
        return float(result.material.yield_strength)
    return float(vmax)


def show_stress(part, result, quantity: str = "von_mises", vmax: Union[None, float, str] = None,
                cells: int = PAINT_CELLS):
    """Colour ``part`` by ``result``'s ``quantity`` ("von_mises" or "displacement"),
    red at ``vmax`` (default: the 99th percentile; "yield": the material's yield
    stress). Returns the (0, vmax) range the colours span. A window that is
    already open shows it after ``scene.sync_materials()``."""
    from ..ir import analysis, bake
    from ..ir.wgsl_scene import VolumePaint
    top = _vmax(result, quantity, vmax)
    b = analysis.bounds(part.to_ir())
    if b is None:
        raise ValueError("the part has no finite box to colour over")
    lo, hi = np.asarray(b[0], np.float64), np.asarray(b[1], np.float64)
    shape = bake.grid_shape(lo, hi, cells)
    h = (hi - lo) / (np.asarray(shape) - 1 - 2).clip(1)
    lo, hi = lo - h, hi + h
    axes = [np.linspace(lo[i], hi[i], shape[i]) for i in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    col = stress_ramp(field_at(result, pts, quantity) / top)
    rows = np.zeros((len(pts), 3, 4), np.float32)
    m = part.material
    rows[:, 0, :3], rows[:, 0, 3] = col, 0.0                       # colour, not metallic
    rows[:, 1, 3] = 0.55                                           # roughness, no emission
    rows[:, 2, 0], rows[:, 2, 1] = 1.0, float(m.ior)               # opaque
    part.overlay_paint = VolumePaint(tuple(map(float, lo)), tuple(map(float, hi)), rows.reshape(*shape, 3, 4))
    part.overlay_range = (0.0, top, quantity)
    return 0.0, top


def clear_stress(part):
    """Remove the overlay from ``part``: its own material draws it again."""
    part.overlay_paint = None
    part.overlay_range = None
