"""Production limits: whether a production method can make a part, and the part
as that method would make it.

Each finish (``fluidform.finishes``) carries its method's limits: the
steepest overhang a printer builds without supports, the thinnest wall and
narrowest gap it resolves, whether it leaves powder or resin trapped in
closed voids, and for a mill the tool's radius and reach.
``obj.check_production()`` samples the part on a grid in the finish's frame
and checks it against them:

>>> part.set_finish(FDMFinish(layer_height=0.2))
>>> report = part.check_production()
>>> report.ok, [v.kind for v in report.violations]

After a check the renderer tints each violation on the part (``TINTS``) and,
for a mill, draws the part as the tool would leave it: internal corners
rounded to the tool radius, undercuts, slots narrower than the tool and
anything deeper than the tool reaches left solid. ``check_production(show=False)``
checks without changing the render; ``obj.clear_production_check()`` puts the
plain render back.

The design is never changed: ``obj.to_ir()`` and the exports keep the designed
surface. ``obj.as_made()`` returns a new object, the part as made, to export
or compare on purpose.

Accuracy is about one grid cell (``report.cell``): the grid has about three
cells across the smallest limit, up to ``max_cells`` along each side.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)

__all__ = ["ProductionReport", "Violation", "check_production", "optimise_for_production",
           "ProductionOptimisation", "Change", "TINTS"]

# The colour each kind of violation is tinted in the render
TINTS = {
    "overhang": (1.0, 0.32, 0.08),      # orange-red
    "thin_wall": (0.95, 0.12, 0.85),    # magenta
    "narrow_gap": (0.08, 0.85, 0.95),   # cyan
    "trapped": (1.0, 0.88, 0.05),       # yellow
    "undercut": (0.55, 0.25, 1.0),      # violet
    "tool_radius": (0.35, 0.55, 1.0),   # blue
    "too_deep": (0.15, 0.3, 0.9),       # dark blue
}

_DETAIL = {
    "overhang": "faces turned further down than the printer builds without supports",
    "thin_wall": "solid thinner than the minimum wall",
    "narrow_gap": "gaps narrower than the minimum gap",
    "trapped": "closed voids that keep their powder or resin",
    "undercut": "material under an overhang, out of the tool's reach from above: left solid",
    "tool_radius": "internal corners sharper than the tool and slots or holes narrower than it: left solid",
    "too_deep": "deeper than the tool reaches: left solid",
}

MIN_REGION_VOXELS = 4   # smaller groups of flagged cells are grid noise


@dataclass
class Violation:
    """One kind of violation: ``regions`` separate places, ``size`` their total
    (an area for ``overhang``, a volume otherwise, in scene units) and ``where``
    the world centre of the largest."""
    kind: str
    regions: int
    size: float
    where: tuple
    detail: str

    def __str__(self):
        unit = "area" if self.kind == "overhang" else "volume"
        at = ", ".join(f"{c:.1f}" for c in self.where)
        return (f"{self.kind}: {self.regions} region{'s' if self.regions != 1 else ''}, "
                f"{unit} {self.size:.3g}, largest at ({at}): {self.detail}")


@dataclass
class ProductionReport:
    """What ``check_production`` found. ``masks`` holds a boolean grid per kind
    of violation, on the grid of ``points()`` (indices (i, j, k) along the
    frame's ``e1``, ``e2`` and build axis)."""
    method: str
    violations: list
    cell: float
    lo: np.ndarray                  # the grid's first sample, in the frame
    n: int                          # samples per side (the grid is a cube)
    axes: np.ndarray                # rows e1, e2, a: frame = axes @ world
    masks: dict = field(default_factory=dict)
    leftover: np.ndarray | None = None   # a mill's leftover material (distance samples), or None
    design: object = None           # the IR tree checked
    finish_record: dict | None = None
    finish: object = None           # the finish checked against (its origin on the part, when the optimiser set it)
    _paint_cache: object = None
    _state: dict | None = None

    @property
    def ok(self) -> bool:
        """No violations."""
        return not self.violations

    def kinds(self) -> list:
        return [v.kind for v in self.violations]

    def summary(self) -> str:
        head = f"{self.method}: " + ("no violations" if self.ok else
                                     f"{len(self.violations)} kind{'s' if len(self.violations) != 1 else ''} of violation")
        lines = [head + f" (grid cell {self.cell:.3g})"]
        lines += ["  " + str(v) for v in self.violations]
        return "\n".join(lines)

    def print_summary(self):
        print(self.summary())

    __str__ = summary

    def points(self) -> np.ndarray:
        """The grid's samples in world coordinates, (n, n, n, 3)."""
        t = self.lo[None, :] + np.arange(self.n)[:, None] * self.cell
        f = np.stack(np.meshgrid(t[:, 0], t[:, 1], t[:, 2], indexing="ij"), axis=-1)
        return _apply(self.axes.T, f)

    # -- the part as made ------------------------------------------------------------

    def leftover_node(self):
        """A mill's leftover material as an IR node in world coordinates, or None."""
        if self.leftover is None:
            return None
        from .ir import grids, nodes as n
        side = self.cell * (self.n - 1)
        lo = tuple(float(v) for v in self.lo)
        hi = tuple(float(v + side) for v in self.lo)
        scale = ((self.n - 1) / side,) * 3
        L = self.leftover
        # outside the box the node reads the distance to the box plus this margin:
        # the smallest boundary sample keeps the field continuous and off zero there
        margin = float(min(L[[0, -1]].min(), L[:, [0, -1]].min(), L[:, :, [0, -1]].min()))
        g = n.GridSDF(lo, scale, hi, grids.Grid(array=L), 2, max(margin, 0.0))
        return n.Transform(g, (0.0, 0.0, 0.0), _quat_from_matrix(self.axes.T))

    def made(self, tree):
        """``tree`` (the designed part) as the method makes it, before its surface finish."""
        extra = self.leftover_node()
        if extra is None:
            return tree
        from .ir import nodes as n
        return n.Union(tree, extra)

    # -- the tint --------------------------------------------------------------------

    def paint(self, obj):
        """The violations tinted on ``obj``'s material, a ``wgsl_scene.VolumePaint``
        (cached), or None when there is nothing to tint."""
        if self.ok:
            return None
        key = _material_key(obj)
        if self._paint_cache is not None and self._paint_cache[0] == key:
            return self._paint_cache[1]
        from scipy import ndimage as ndi
        from .ir import bake
        from .ir.wgsl_scene import VolumePaint
        idx = np.zeros((self.n,) * 3, np.int8)
        kinds = list(TINTS)
        flagged = np.zeros_like(idx, dtype=bool)
        for v in self.violations:
            m = ndi.binary_dilation(self.masks[v.kind], iterations=2)
            idx[m] = kinds.index(v.kind) + 1
            flagged |= m
        # the world box of the flagged cells, a cell past it each side
        pts = self.points()[flagged]
        lo, hi = pts.min(axis=0) - 2 * self.cell, pts.max(axis=0) + 2 * self.cell
        shape = bake.grid_shape(lo, hi, bake.PAINT_CELLS)
        axes = [np.linspace(lo[i], hi[i], shape[i]) for i in range(3)]
        w = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        f = np.rint((_apply(self.axes, w) - self.lo) / self.cell).astype(np.int64)
        inside = ((f >= 0) & (f < self.n)).all(axis=1)
        k = np.zeros(len(w), np.int8)
        fi = f[inside]
        k[inside] = idx[fi[:, 0], fi[:, 1], fi[:, 2]]
        img = bake._materials_at(obj, w)
        tints = np.array([(0.0, 0.0, 0.0)] + [TINTS[c] for c in kinds], np.float32)
        hit = k > 0
        img[hit, 0, :3] = tints[k[hit]]
        img[hit, 0, 3] = 0.0            # not metallic, so the colour reads
        q = VolumePaint(tuple(map(float, lo)), tuple(map(float, hi)), img.reshape(*shape, 3, 4))
        self._paint_cache = (key, q)
        return q


def _apply(m, p):
    """``p @ m.T`` for (..., 3) points, written out: NumPy's matmul raises spurious
    overflow warnings on large arrays with some BLAS builds."""
    return p[..., :1] * m[:, 0] + p[..., 1:2] * m[:, 1] + p[..., 2:3] * m[:, 2]


def _material_key(obj):
    from .ir import bake
    return bake._material_key(obj.material)


def _quat_from_matrix(R):
    """(x, y, z, w) of the rotation matrix ``R``."""
    R = np.asarray(R, float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return (float(x), float(y), float(z), float(w))


def _evaluate(tree, pts):
    from .ir import numpy_eval, wgsl_run
    if wgsl_run.available():
        try:
            return np.asarray(wgsl_run.compile(tree).evaluate(pts), np.float64)
        except Exception as e:   # a tree the GPU path can't take: NumPy is exact, only slower
            log.info(f"[FluidForm] production check on NumPy ({e})")
    out = np.empty(len(pts))
    for s in range(0, len(pts), 1 << 20):
        out[s:s + (1 << 20)] = numpy_eval.evaluate(tree, pts[s:s + (1 << 20)])
    return out


def _regions(mask, kind, cell, report_pts, scale):
    """A Violation for ``mask`` (None when nothing big enough is left), and the mask
    without its specks."""
    from scipy import ndimage as ndi
    labels, count = ndi.label(mask, structure=np.ones((3, 3, 3)))
    if count == 0:
        return None, mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    keep = sizes >= MIN_REGION_VOXELS
    if not keep.any():
        return None, np.zeros_like(mask)
    mask = keep[labels]
    big = int(np.argmax(sizes))
    where = report_pts[labels == big].mean(axis=0)
    return Violation(kind, int(keep.sum()), float(sizes[keep].sum()) * scale,
                     tuple(float(c) for c in where), _DETAIL[kind]), mask


def _thin(s, size, h, corner_tolerance=0.75):
    """Cells inside (``s`` > 0, ``s`` the distance into the region) that a ball of
    diameter ``size`` can't reach: a morphological opening, as
    ``printability._thin_mask`` does, but with its core read from the exact
    distance rather than a voxel transform, which overstates thickness by half
    a cell."""
    from scipy import ndimage as ndi
    r = 0.5 * size
    core = s >= r
    if not core.any():
        return s > 0.0
    covered = ndi.distance_transform_edt(~core, sampling=h) <= r * (1.0 + corner_tolerance) + h
    return (s > 0.0) & ~covered


def check_production(obj, finish=None, cell=None, max_cells=160):
    """Check ``obj`` against ``finish``'s limits (default ``obj.finish``); a
    :class:`ProductionReport`. ``cell`` sets the grid spacing (default about a
    third of the smallest limit, at most ``max_cells`` along a side)."""
    finish = finish if finish is not None else getattr(obj, "finish", None)
    if finish is None:
        raise ValueError("no finish to check against: set one with obj.set_finish(...) or pass finish=")
    return _check_tree(obj.to_ir(), finish, cell, max_cells, name=type(obj).__name__)


def _check_tree(tree, finish, cell=None, max_cells=160, name="the part", keep=False, origin_from_part=False):
    """``check_production`` on an IR tree. ``keep`` leaves the sampled grid on the
    report (``report._state``) for the optimiser; ``origin_from_part`` puts the
    build plate under the part (the finish's ``origin`` is replaced)."""
    import dataclasses
    from scipy import ndimage as ndi
    from .finishes import MachinedFinish
    from .ir import analysis
    from .ir.numpy_eval import finish_frame

    b = analysis.bounds(tree)
    if b is None:
        raise ValueError(f"{name} has no bounds, so it can't be sampled for a production check")

    a, e1, e2 = finish_frame(finish.build_direction)
    axes = np.stack([e1, e2, a])
    lo_w, hi_w = (np.asarray(v, float) for v in b)
    corners = np.array([[(lo_w, hi_w)[(c >> i) & 1][i] for i in range(3)] for c in range(8)])
    fc = _apply(axes, corners)
    flo, fhi = fc.min(axis=0), fc.max(axis=0)

    limits = [v for v in finish.limit_sizes() if v]
    target = cell or (min(limits) / 3.0 if limits else float((fhi - flo).max()) / 64)
    mill = isinstance(finish, MachinedFinish)
    R = finish.tool_radius if mill else 0.0
    ext = float((fhi - flo).max())
    for _ in range(2):   # the padding depends on the cell, the cell on the padded side
        pad = (R + 3 * target) if mill else 3 * target
        side = ext + 2 * pad
        n = int(min(max(math.ceil(side / target) + 1, 32), max_cells))
        if cell is None:
            target = side / (n - 1)
    h = side / (n - 1)
    centre = 0.5 * (flo + fhi)
    lo = centre - 0.5 * side
    t = lo[None, :] + np.arange(n)[:, None] * h
    fpts = np.stack(np.meshgrid(t[:, 0], t[:, 1], t[:, 2], indexing="ij"), axis=-1)
    wpts = _apply(axes.T, fpts)
    d = _evaluate(tree, wpts.reshape(-1, 3)).reshape(n, n, n)
    solid = d < 0.0
    if origin_from_part and solid.any():
        ks = np.nonzero(solid.any(axis=(0, 1)))[0]
        finish = dataclasses.replace(finish, origin=float(t[ks[0], 2] - 0.5 * h))
    report = ProductionReport(finish.METHOD, [], h, lo, n, axes, design=tree, finish_record=finish.to_dict())
    report.finish = finish
    if not solid.any():
        return report
    # A CSG field is only a lower bound on the distance. Outside, max(a, -b) reads
    # the distance to a's surface across a hole cut through it, so a flush
    # pocket's opening looks closed; inside, min(a, b) of two touching parts is
    # as shallow as the shallower, so a wall built up from pieces looks thin.
    # The distance to the cells on the other side (less half a cell to the
    # surface between) knows better; the larger of the two is the distance.
    field_d = d   # the field itself, smooth: for normals
    outside = np.maximum(d, ndi.distance_transform_edt(~solid, sampling=h) - 0.5 * h)
    inside = np.minimum(d, -(ndi.distance_transform_edt(solid, sampling=h) - 0.5 * h))
    d = np.where(solid, inside, outside)
    found = {}

    if getattr(finish, "min_wall", None):
        found["thin_wall"] = _thin(-d, finish.min_wall, h)
    if getattr(finish, "min_gap", None):
        found["narrow_gap"] = _thin(d, finish.min_gap, h)
    if getattr(finish, "max_overhang", None) is not None:
        g = np.stack(np.gradient(field_d, h), axis=-1)
        nz = g[..., 2] / np.maximum(np.linalg.norm(g, axis=-1), 1e-12)
        height = t[:, 2][None, None, :]
        plate = finish.origin + max(getattr(finish, "layer_height", 0.0), 1.5 * h)
        # skin cells with empty space just beneath them: inside a union the field
        # is shallow along the faces where the parts meet, which aren't surfaces
        void_below = np.zeros_like(solid)
        void_below[:, :, 2:] = ~solid[:, :, 1:-1] | ~solid[:, :, :-2]
        surface = solid & (d > -1.5 * h) & void_below
        found["overhang"] = surface & (-nz > math.sin(math.radians(finish.max_overhang))) & (height > plate)
    if getattr(finish, "check_trapped", False):
        labels, _ = ndi.label(~solid)
        border = np.unique(np.concatenate([labels[[0, -1]].ravel(), labels[:, [0, -1]].ravel(),
                                           labels[:, :, [0, -1]].ravel()]))
        found["trapped"] = (labels > 0) & ~np.isin(labels, border)
    if mill:
        found.update(_mill(finish, d, solid, t[:, 2], h, report))

    pts = wpts
    for kind in TINTS:
        if kind not in found:
            continue
        v, mask = _regions(found[kind], kind, h, pts, h * h if kind == "overhang" else h ** 3)
        if v is not None:
            report.violations.append(v)
            report.masks[kind] = mask
    if keep:
        report._state = dict(d=d, field=field_d, solid=solid, heights=t[:, 2])
    return report


def _mill(finish, d, solid, heights, h, report):
    """A ball-end mill working down the build axis: the material it leaves
    (``report.leftover``) and the violations that material makes."""
    from scipy import ndimage as ndi
    R = finish.tool_radius
    tol = h   # the tool's centres stop a cell short, so on flats the leftover hides under the design
    free = d >= R - tol
    # a centre the tool reaches from above: free there and all the way up
    reach_any = np.flip(np.logical_and.accumulate(np.flip(free, 2), axis=2), 2)
    ks = np.nonzero(solid.any(axis=(0, 1)))[0]
    top, bottom = heights[ks[-1]], heights[ks[0]]
    ii, jj = (np.nonzero(solid.any(axis=(1, 2)))[0], np.nonzero(solid.any(axis=(0, 2)))[0])
    # the stock: the part's box in the frame
    lo = np.array([report.lo[0] + ii[0] * h, report.lo[1] + jj[0] * h, bottom])
    hi = np.array([report.lo[0] + ii[-1] * h, report.lo[1] + jj[-1] * h, top])
    t = report.lo[None, :] + np.arange(report.n)[:, None] * h
    q = [np.abs(t[:, i] - 0.5 * (lo[i] + hi[i])) - 0.5 * (hi[i] - lo[i]) for i in range(3)]
    qx, qy, qz = np.meshgrid(*q, indexing="ij")
    qm = np.stack([qx, qy, qz], axis=-1)
    stock = np.linalg.norm(np.maximum(qm, 0.0), axis=-1) + np.minimum(qm.max(axis=-1), 0.0)

    depth = finish.max_depth
    reach = reach_any & (heights[None, None, :] >= top - depth + R) if depth else reach_any

    def leftover(r):
        if not r.any():
            return stock.copy()
        return np.maximum(stock, R - ndi.distance_transform_edt(~r, sampling=h))

    left = leftover(reach)
    report.leftover = left.astype(np.float32)
    extra = (left < 0.0) & (d > tol)
    out = {}
    if depth:
        extra_any = (leftover(reach_any) < 0.0) & (d > tol)
        out["too_deep"] = extra & ~extra_any
        extra = extra & extra_any
    above = np.flip(np.logical_or.accumulate(np.flip(solid, 2), axis=2), 2)
    above = np.concatenate([above[:, :, 1:], np.zeros_like(above[:, :, :1])], axis=2)   # solid strictly above
    out["undercut"] = extra & above
    out["tool_radius"] = extra & ~above
    return out


# -- optimising a design for a method ---------------------------------------------------

@dataclass
class Change:
    """One repair ``optimise_for_production`` made: material ``added`` or
    removed, its ``volume`` and what it fixes."""
    kind: str
    added: bool
    volume: float
    detail: str

    def __str__(self):
        return f"{self.kind}: {'added' if self.added else 'removed'} {self.volume:.3g} ({self.detail})"


@dataclass
class ProductionOptimisation:
    """What ``optimise_for_production`` did: ``part`` (a new object, its finish
    set to ``finish``), the ``changes``, and the checks ``before`` (in the
    chosen orientation) and ``after``. ``orientations`` holds each build
    direction tried and its score (the material it needs added, scene units^3)."""
    part: object
    finish: object
    changes: list
    before: ProductionReport
    after: ProductionReport
    orientations: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """The optimised part passes its method's check."""
        return self.after.ok

    def summary(self) -> str:
        a = tuple(round(v, 3) for v in self.finish.build_direction)
        lines = [f"{self.finish.METHOD}: build direction {a}, {len(self.before.violations)} kind(s) of violation "
                 f"before, {len(self.after.violations)} after"]
        lines += ["  " + str(c) for c in self.changes]
        if not self.after.ok:
            lines += ["  still: " + str(v) for v in self.after.violations]
        return "\n".join(lines)

    def print_summary(self):
        print(self.summary())

    __str__ = summary


AXES = ((0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0))


def _ridge(s, mask):
    """The middle of each region of ``mask``: cells where ``s`` (the distance
    into it) is a local maximum."""
    from scipy import ndimage as ndi
    return mask & (s >= ndi.maximum_filter(s, size=3) - 1e-9)


def _exterior(solid):
    from scipy import ndimage as ndi
    labels, _ = ndi.label(~solid)
    border = np.unique(np.concatenate([labels[[0, -1]].ravel(), labels[:, [0, -1]].ravel(),
                                       labels[:, :, [0, -1]].ravel()]))
    return np.isin(labels, border[border > 0])


def _self_supporting(solid, heights, plate, h, angle):
    """Material that holds every overhang up at ``angle`` (degrees from the build
    direction): working down, each layer must reach within ``h tan(angle)`` of
    the one above, down to the plate. In a closed void (where no support could
    be taken out) this roofs the void at the angle, a teardrop."""
    from scipy import ndimage as ndi
    reach = h * math.tan(math.radians(min(angle, 89.0)))
    S = solid.copy()
    for k in range(solid.shape[2] - 2, -1, -1):
        if heights[k] < plate:
            break
        above = S[:, :, k + 1]
        if not above.any():
            continue
        need = ndi.distance_transform_edt(above, sampling=h) > reach
        S[:, :, k] |= need
    return S & ~solid


def _drains(solid, trapped, h, diameter, count):
    """Holes from each trapped void to the outside: along the ``count`` axis
    directions with the least material to drill."""
    from scipy import ndimage as ndi
    out = _exterior(solid)
    labels, nv = ndi.label(trapped)
    holes = np.zeros_like(solid)
    n = solid.shape[0]
    r = 0.5 * diameter
    idx = np.indices(solid.shape).reshape(3, -1).T
    for v in range(1, nv + 1):
        c = np.rint(np.argwhere(labels == v).mean(axis=0)).astype(int)
        runs = []
        for ax in range(3):
            for sgn in (1, -1):
                p, length = c.copy(), 0
                while 0 <= p[ax] < n and not out[tuple(p)]:
                    p[ax] += sgn
                    length += 1
                if 0 <= p[ax] < n:
                    runs.append((length, ax, sgn, p.copy()))
        runs.sort(key=lambda x: x[0])
        used = set()
        for length, ax, sgn, end in runs:
            if len(used) >= count:
                break
            if ax in used:   # a second hole on another axis, for air or powder to flow through
                continue
            used.add(ax)
            lo_k, hi_k = sorted((c[ax], end[ax] + sgn))
            other = [i for i in range(3) if i != ax]
            rad = np.hypot(*(idx[:, o] - c[o] for o in other)) * h
            along = (idx[:, ax] >= lo_k) & (idx[:, ax] <= hi_k)
            holes |= ((rad <= r) & along).reshape(solid.shape)
    return holes & solid


def _patch(mask, report, beside=None, smooth=True):
    """A boolean region of the report's grid as an IR node (a smoothed signed
    distance, placed in world coordinates). ``beside`` (the solid, for added
    material; the empty space, for removed) is taken in where it touches the
    region, so a patch a cell or two thick against the design has body and
    survives the smoothing."""
    from scipy import ndimage as ndi
    from .ir import grids, nodes as nd
    h = report.cell
    mask = mask.copy()
    if beside is not None:
        mask |= beside & ndi.binary_dilation(mask, iterations=3)
    for ax in range(3):   # keep the patch off the grid's border, so outside its box it reads as far
        sl = [slice(None)] * 3
        sl[ax] = slice(0, 3)
        mask[tuple(sl)] = False
        sl[ax] = slice(-3, None)
        mask[tuple(sl)] = False
    sd = np.where(mask, -(ndi.distance_transform_edt(mask, sampling=h) - 0.5 * h),
                  ndi.distance_transform_edt(~mask, sampling=h) - 0.5 * h)
    if smooth:   # soften the cell steps; an average of 1-Lipschitz samples stays 1-Lipschitz
        sd = ndi.uniform_filter(sd, size=3, mode="nearest")
    margin = float(min(sd[[0, -1]].min(), sd[:, [0, -1]].min(), sd[:, :, [0, -1]].min()))
    side = h * (report.n - 1)
    lo = tuple(float(v) for v in report.lo)
    g = nd.GridSDF(lo, ((report.n - 1) / side,) * 3, tuple(float(v + side) for v in report.lo),
                   grids.Grid(array=sd.astype(np.float32)), 2, max(margin, h))
    return nd.Transform(g, (0.0, 0.0, 0.0), _quat_from_matrix(report.axes.T))


def _score(report):
    """How much a method needs added in this orientation: support material for a
    printer, what a mill leaves behind (scene units^3)."""
    st = report._state
    if st is None:
        return 0.0
    h = report.cell
    if report.leftover is not None:
        return float(((report.leftover < 0) & (st["d"] > h)).sum()) * h ** 3
    fin = report.finish
    if getattr(fin, "max_overhang", None) is None:
        return float(np.ptp(st["heights"][np.nonzero(st["solid"].any(axis=(0, 1)))[0]]))   # the lowest build
    fill = _self_supporting(st["solid"], st["heights"], fin.origin, h, fin.max_overhang)
    return float(fill.sum()) * h ** 3


def optimise_for_production(obj, finish=None, orient=True, overhangs="fill", walls=True, gaps="widen",
                            drains=2, drain_diameter=None, candidates=AXES, cell=None, max_cells=160, passes=3):
    """A version of ``obj`` its production method can make; a
    :class:`ProductionOptimisation` whose ``part`` is a new object (``obj`` is
    unchanged). ``finish`` defaults to ``obj.finish``.

    orient         : try each build direction (tool axis, for a mill) in
                     ``candidates`` on a coarse grid and keep the one that
                     needs the least material added; the plate goes under the
                     part. False keeps the finish's direction and origin.
    overhangs      : "fill" adds self-supporting material under overhangs
                     steeper than ``max_overhang``, down to the plate; None
                     leaves them.
    walls          : thicken walls thinner than ``min_wall``.
    gaps           : "widen" opens gaps narrower than ``min_gap``, "fill" closes
                     them, None leaves them.
    drains         : holes from each trapped void to the outside (powder and
                     resin), up to one per axis; 0 for none.
    drain_diameter : default twice ``min_gap``, at least 2 units.
    passes         : repair, re-check and repair again, up to this many times.

    For a mill the part becomes what the tool can cut: internal corners rounded
    to the tool radius, undercuts and narrow slots filled (``as_made``), thin
    walls thickened. Each repair goes a cell past its limit, so the grid's
    rounding lands on the safe side. The repairs are grids on the check's cells
    (``after.cell``) patched onto the analytic design, which is kept everywhere
    else.
    """
    import dataclasses

    finish = finish if finish is not None else getattr(obj, "finish", None)
    if finish is None:
        raise ValueError("no finish to optimise for: set one with obj.set_finish(...) or pass finish=")
    if overhangs not in ("fill", None) or gaps not in ("widen", "fill", None):
        raise ValueError("overhangs is 'fill' or None; gaps is 'widen', 'fill' or None")
    tree = obj.to_ir()
    name = type(obj).__name__
    tried = []
    if orient:
        best = None
        for a in candidates:
            fin = dataclasses.replace(finish, build_direction=tuple(a))
            r = _check_tree(tree, fin, None, 64, name, keep=True, origin_from_part=True)
            score = _score(r)
            tried.append((tuple(float(v) for v in a), score))
            if best is None or score < best[0] - 1e-9:
                best = (score, r.finish)
        finish = best[1]
    opts = dict(overhangs=overhangs, walls=walls, gaps=gaps, drains=drains, drain_diameter=drain_diameter)
    before = report = _check_tree(tree, finish, cell, max_cells, name, keep=True, origin_from_part=orient)
    finish = before.finish
    changes: dict = {}
    for _ in range(max(1, int(passes))):
        if report.ok or report._state is None:
            break
        tree, made = _repair(tree, finish, report, **opts)
        if not made:
            break
        for c in made:
            if c.kind in changes:
                changes[c.kind].volume += c.volume
            else:
                changes[c.kind] = c
        report._state = None   # the grids are big
        report = _check_tree(tree, finish, cell, max_cells, name, keep=True)
    report._state = before._state = None
    part = (globals().get("AsMade") or __getattr__("AsMade"))(tree, obj, before, label=f"for {finish.METHOD}")
    part.set_finish(finish)
    return ProductionOptimisation(part, finish, list(changes.values()), before, report, tried)


def _repair(tree, finish, report, overhangs, walls, gaps, drains, drain_diameter):
    """One round of repairs on ``report``'s grid: the new tree and the changes."""
    from scipy import ndimage as ndi
    from .finishes import MachinedFinish
    from .ir import nodes as nd
    st = report._state
    h = report.cell
    d, solid, heights = st["d"], st["solid"], st["heights"]
    add = np.zeros_like(solid)
    remove = np.zeros_like(solid)
    changes = []

    def note(kind, mask, added, detail):
        v = float(mask.sum()) * h ** 3
        if v > 0:
            changes.append(Change(kind, added, v, detail))

    if isinstance(finish, MachinedFinish) and report.leftover is not None:
        m = (report.leftover < 0) & ~solid
        add |= m
        note("tool access", m, True, "corners rounded to the tool, undercuts and slots it can't cut filled")
    if walls and getattr(finish, "min_wall", None):
        thin = _thin(-d, finish.min_wall, h) & solid
        if thin.any():
            centres = _ridge(-d, thin)
            m = (ndi.distance_transform_edt(~centres, sampling=h) <= 0.5 * finish.min_wall + h) & ~solid & ~add
            add |= m
            note("thin wall", m, True, f"thickened to {finish.min_wall:g}")
    if gaps and getattr(finish, "min_gap", None):
        cur = solid | add
        s_void = np.where(cur, -1.0, d)
        narrow = _thin(s_void, finish.min_gap, h) & ~cur
        if narrow.any():
            if gaps == "fill":
                m = ndi.binary_dilation(narrow, iterations=1) & ~cur
                add |= m
                note("narrow gap", m, True, "closed")
            else:
                centres = _ridge(s_void, narrow)
                m = (ndi.distance_transform_edt(~centres, sampling=h) <= 0.5 * finish.min_gap + h) & cur
                remove |= m
                add &= ~m
                note("narrow gap", m, False, f"widened to {finish.min_gap:g}")
    if overhangs == "fill" and getattr(finish, "max_overhang", None) is not None:
        angle = max(finish.max_overhang - 5.0, 1.0)   # a little inside the limit
        m = _self_supporting((solid | add) & ~remove, heights, finish.origin, h, angle) & ~add & ~remove
        add |= m
        note("overhang", m, True, f"self-supporting at {finish.max_overhang:g} degrees, down to the plate")
    if drains and getattr(finish, "check_trapped", False):
        cur = (solid | add) & ~remove
        trapped = ~cur & ~_exterior(cur)
        if trapped.any():
            dia = drain_diameter or max(2.0 * (getattr(finish, "min_gap", 0.0) or 0.0), 2.0)
            m = _drains(cur, trapped, h, dia, int(drains))
            remove |= m
            add &= ~m
            note("trapped", m, False, f"drain holes {dia:g} across")
    if add.any():
        tree = nd.Union(tree, _patch(add, report, beside=solid & ~remove))
    if remove.any():
        tree = nd.Subtract(tree, _patch(remove, report, beside=~(solid | add)))
    return tree, changes

def current(obj, tree=None):
    """``obj``'s shown production report if it still matches the part and its
    finish, else None."""
    rep = obj.__dict__.get("_production")
    fin = getattr(obj, "finish", None)
    if rep is None or fin is None or fin.to_dict() != rep.finish_record:
        return None
    try:
        same = (tree if tree is not None else obj.to_ir()) == rep.design
    except Exception:
        same = False
    return rep if same else None


def _as_made_class():
    from .geometry_object import GeometryObject

    class AsMade(GeometryObject):
        """A part as its production method makes it (``GeometryObject.as_made``):
        a fixed shape in world coordinates, to export, render or measure beside
        the design."""

        def __init__(self, tree, source, report, label="as made"):
            m = source.material
            super().__init__(color=tuple(m.color), alpha=m.alpha, metallic=m.metallic, roughness=m.roughness,
                             ior=m.ior, emissivity=m.emissivity, radiance=tuple(m.radiance),
                             name=f"{source.display_name} ({label})")
            self.center = (0.0, 0.0, 0.0)
            self._made_tree = tree
            self.report = report

        def custom_ir(self):
            return self._made_tree

    return AsMade


def __getattr__(name):
    if name == "AsMade":   # defined on first use: geometry_object imports this module lazily
        cls = globals()["AsMade"] = _as_made_class()
        return cls
    raise AttributeError(name)
