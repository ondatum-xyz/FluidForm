"""Load cases on a voxel grid (structural optimisation, S1).

A ``LoadCase`` lists supports and loads, each acting on a *region*: any
FluidForm object (its SDF <= 0 picks the region, the same way geometry is
built) or a Python callable ``f(points) -> distances`` on an ``(M, 3)``
array. ``LoadCase.rasterise(grid)`` turns it into what the voxel solver
(S2) consumes: a nodal force array and a mask of fixed degrees of freedom on
the grid's nodes (voxel corners, where 8-node hex elements have their
nodes).

Loads
-----
``FixedSupport(region, dofs="xyz")``
    Fixes the nodes of the part's surface inside the region (or every node
    of the region's solid voxels with ``surface_only=False``).
``Force(region, vector)``
    A total force in N, spread over the part's surface in the region as a
    uniform traction; the nodal forces sum to ``vector`` exactly.
``Pressure(region, magnitude)``
    A pressure in MPa on the part's surface in the region, positive
    pushing into the part.
``Gravity(g=(0, -9810, 0))``
    Self-weight in mm/s², from each voxel's density.

A support or surface load selects the boundary faces whose *centres* lie in
the region, within a quarter of a cell (so the region ``x <= -10`` picks
exactly the face at x = -10, not the sides of the voxels behind it); a
whole-volume support (``surface_only=False``) selects voxels by their centres.

Surface loads act on the grid's *boundary faces* (a solid voxel face with
an empty neighbour), each with area = cell² and an axis-aligned outward
normal. On a curved surface the faces form a staircase, but the sum of
(area x normal) over them is still the true projected area, so the total
pressure force is right whatever the resolution; only its distribution is
voxel-coarse.

Units: mm, N, MPa (see ``materials``).
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np

from .materials import G_MM_S2, MechanicalMaterial

Region = Union[object, Callable[[np.ndarray], np.ndarray]]


# ═══════════════════════════════════════════════════════════════════════════
#  Grid
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class VoxelGrid:
    """A solid voxel grid: ``solid[i, j, k]`` is voxel (i, j, k), its centre
    at ``origin + (i + 0.5, j + 0.5, k + 0.5) * cell``. ``density`` (g/cm³
    per voxel) is only needed for gravity."""

    solid: np.ndarray
    origin: np.ndarray
    cell: np.ndarray
    density: Optional[np.ndarray] = None

    def __post_init__(self):
        self.solid = np.asarray(self.solid, dtype=bool)
        if self.solid.ndim != 3:
            raise ValueError("solid must be a 3D boolean array")
        self.origin = np.asarray(self.origin, dtype=np.float64).reshape(3)
        self.cell = np.broadcast_to(np.asarray(self.cell, dtype=np.float64), (3,)).copy()
        if self.density is not None:
            self.density = np.asarray(self.density, dtype=np.float64)
            if self.density.shape != self.solid.shape:
                raise ValueError("density must have the same shape as solid")

    @property
    def shape(self):
        return self.solid.shape

    @property
    def node_shape(self):
        return tuple(n + 1 for n in self.solid.shape)

    @property
    def voxel_volume(self) -> float:
        return float(np.prod(self.cell))

    def centres(self) -> np.ndarray:
        """(nx, ny, nz, 3) voxel centres."""
        idx = np.stack(np.meshgrid(*[np.arange(n) for n in self.shape], indexing="ij"), axis=-1)
        return self.origin + (idx + 0.5) * self.cell

    def nodes(self) -> np.ndarray:
        """(nx+1, ny+1, nz+1, 3) node (voxel corner) positions."""
        idx = np.stack(np.meshgrid(*[np.arange(n) for n in self.node_shape], indexing="ij"), axis=-1)
        return self.origin + idx * self.cell

    def assign_density(self, material: MechanicalMaterial):
        """One material throughout."""
        self.density = np.where(self.solid, material.density, 0.0)
        return self

    @classmethod
    def from_voxelizer(cls, vox, objects: Optional[Sequence] = None,
                       default: Optional[MechanicalMaterial] = None) -> "VoxelGrid":
        """From a ``SceneVoxelizer`` that has run ``voxelize()``. With
        ``objects`` (the scene's object list), each voxel's density comes
        from its owner's ``mechanical`` material, else ``default``."""
        if vox.solid is None:
            raise RuntimeError("Call voxelize() first")
        grid = cls(vox.solid, vox.gmin, vox.cell)
        if objects is not None or default is not None:
            dens = np.zeros(grid.shape)
            ids = np.asarray(vox.obj_ids)
            for oid in np.unique(ids[grid.solid]):
                mech = None
                if objects is not None and 0 <= oid < len(objects):
                    mech = getattr(objects[oid], "mechanical", None)
                mech = mech or default
                if mech is None:
                    raise ValueError(f"object {oid} has no mechanical material and no default was given")
                dens[(ids == oid) & grid.solid] = mech.density
            grid.density = dens
        return grid


# ═══════════════════════════════════════════════════════════════════════════
#  Regions
# ═══════════════════════════════════════════════════════════════════════════

def region_distance(region: Region, points: np.ndarray) -> np.ndarray:
    """Region SDF at each of `points` (M, 3)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros(0)
    if hasattr(region, "evaluate"):
        # Through the IR (NumPy).
        return np.asarray(region.evaluate(pts), dtype=np.float64)
    if callable(region):
        return np.asarray(region(pts), dtype=np.float64).reshape(-1)
    raise TypeError("a region is a FluidForm object or a callable f(points) -> distances")


def _boundary_faces(solid: np.ndarray):
    """Yield (axis, sign, mask): mask[i,j,k] is True where voxel (i,j,k) is
    solid and its neighbour along `sign` * `axis` is empty (or off-grid)."""
    for axis in range(3):
        for sign in (-1, 1):
            nb = np.zeros_like(solid)
            src = [slice(None)] * 3
            dst = [slice(None)] * 3
            if sign > 0:
                src[axis], dst[axis] = slice(1, None), slice(None, -1)
            else:
                src[axis], dst[axis] = slice(None, -1), slice(1, None)
            nb[tuple(dst)] = solid[tuple(src)]
            yield axis, sign, solid & ~nb


def _face_corners(axis: int, sign: int):
    """Node offsets (di, dj, dk) of a voxel face's 4 corners."""
    out = []
    for a in (0, 1):
        for b in (0, 1):
            o = [0, 0, 0]
            o[axis] = 1 if sign > 0 else 0
            others = [d for d in range(3) if d != axis]
            o[others[0]], o[others[1]] = a, b
            out.append(tuple(o))
    return out


def _scatter(nodal: np.ndarray, per_voxel: np.ndarray, offsets, share: float):
    """Add per_voxel (nx, ny, nz, ...) * share to the node at each offset."""
    nx, ny, nz = per_voxel.shape[:3]
    for di, dj, dk in offsets:
        nodal[di:di + nx, dj:dj + ny, dk:dk + nz] += per_voxel * share


_ALL_CORNERS = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]


# ═══════════════════════════════════════════════════════════════════════════
#  Supports and loads
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class FixedSupport:
    region: Region
    dofs: str = "xyz"
    surface_only: bool = True
    name: str = "support"


@dataclass
class Force:
    region: Region
    vector: Sequence[float]
    name: str = "force"


@dataclass
class Pressure:
    region: Region
    magnitude: float
    name: str = "pressure"


@dataclass
class Gravity:
    g: Sequence[float] = (0.0, -G_MM_S2, 0.0)
    name: str = "gravity"


@dataclass
class RasterisedLoads:
    """Nodal loads for the solver: ``force`` (nx+1, ny+1, nz+1, 3) in N,
    ``fixed`` the same shape, True where a displacement component is held
    at zero. ``report`` has the per-load totals."""

    force: np.ndarray
    fixed: np.ndarray
    report: List[Dict]

    @property
    def total_force(self) -> np.ndarray:
        return self.force.reshape(-1, 3).sum(axis=0)

    def solver_arrays(self):
        """(force, fixed) as contiguous float32 and int32 arrays, (nx+1, ny+1, nz+1, 3)
        each: the dtypes a GPU solver (S2) uploads."""
        return (np.ascontiguousarray(self.force, np.float32),
                np.ascontiguousarray(self.fixed, np.int32))


def _gravity_per_voxel(item: "Gravity", grid: VoxelGrid, density: np.ndarray) -> np.ndarray:
    """(nx, ny, nz, 3) self-weight per voxel in N, from ``density`` in g/cm³."""
    rho = np.where(grid.solid, density, 0.0) * 1e-9                     # t/mm³
    w = rho * grid.voxel_volume                                         # t per voxel
    return w[..., None] * np.asarray(item.g, dtype=np.float64)          # N per voxel


class ScaledLoads:
    """A load case whose self-weight follows a per-voxel density scale: a
    graded lattice's relative density, or a topology design's. Supports and
    surface loads are rasterised once; ``Gravity`` acts on each solid voxel
    as ``material.density`` times the voxel's scale."""

    def __init__(self, case: "LoadCase", grid: VoxelGrid, material: MechanicalMaterial):
        self.grid = grid
        self.gravity = [i for i in case.items if isinstance(i, Gravity)]
        self.base = LoadCase(case.name, [i for i in case.items if not isinstance(i, Gravity)]).rasterise(grid)
        self.per_voxel = None                   # N per voxel at full density
        if self.gravity:
            dens = np.where(grid.solid, float(material.density), 0.0)
            self.per_voxel = sum(_gravity_per_voxel(g, grid, dens) for g in self.gravity)

    def at(self, scale: Optional[np.ndarray] = None) -> "RasterisedLoads":
        """The loads with each voxel's self-weight times ``scale`` (nx, ny, nz)."""
        if self.per_voxel is None:
            return self.base
        per = self.per_voxel if scale is None else self.per_voxel * np.asarray(scale, float)[..., None]
        force = self.base.force.copy()
        _scatter(force, per, _ALL_CORNERS, 1.0 / 8.0)
        report = list(self.base.report)
        report.append({"name": "+".join(g.name for g in self.gravity), "kind": "gravity",
                       "total": per.reshape(-1, 3).sum(axis=0)})
        return RasterisedLoads(force, self.base.fixed, report)

    def work_gradient(self, displacement: np.ndarray) -> np.ndarray:
        """d(f . u) / d scale per voxel at fixed u: each voxel's full-density
        self-weight dotted with the mean displacement of its corners (zero
        without gravity)."""
        g = self.grid
        out = np.zeros(g.shape)
        if self.per_voxel is None:
            return out
        nx, ny, nz = g.shape
        for di, dj, dk in _ALL_CORNERS:
            out += (displacement[di:di + nx, dj:dj + ny, dk:dk + nz] * self.per_voxel).sum(axis=-1)
        return out / 8.0


@dataclass
class LoadCase:
    """Supports and loads, applied together."""

    name: str = "load case"
    items: List = field(default_factory=list)

    def add(self, *items):
        self.items.extend(items)
        return self

    def rasterise(self, grid: VoxelGrid) -> RasterisedLoads:
        force = np.zeros(grid.node_shape + (3,))
        fixed = np.zeros(grid.node_shape + (3,), dtype=bool)
        report = []
        faces = list(_boundary_faces(grid.solid))
        cell = grid.cell
        for item in self.items:
            if isinstance(item, Gravity):
                if grid.density is None:
                    raise ValueError("Gravity needs grid.density: call grid.assign_density(material) "
                                     "or build the grid with VoxelGrid.from_voxelizer(..., objects)")
                per = _gravity_per_voxel(item, grid, grid.density)             # N per voxel
                _scatter(force, per, _ALL_CORNERS, 1.0 / 8.0)
                report.append({"name": item.name, "kind": "gravity", "total": per.reshape(-1, 3).sum(axis=0)})
                continue

            if isinstance(item, FixedSupport):
                mask = np.zeros(grid.node_shape, dtype=bool)
                if item.surface_only:
                    for axis, sign, m in self._in_region(item.region, grid, faces):
                        sel = m.astype(np.float64)
                        tmp = np.zeros(grid.node_shape)
                        _scatter(tmp, sel, _face_corners(axis, sign), 1.0)
                        mask |= tmp > 0
                else:
                    inside = (region_distance(item.region, grid.centres()) <= 0.0).reshape(grid.shape)
                    tmp = np.zeros(grid.node_shape)
                    _scatter(tmp, (grid.solid & inside).astype(np.float64), _ALL_CORNERS, 1.0)
                    mask = tmp > 0
                for c, d in enumerate("xyz"):
                    if d in item.dofs:
                        fixed[..., c] |= mask
                n = int(mask.sum())
                if n == 0:
                    raise ValueError(f"{item.name}: region touches no part surface")
                report.append({"name": item.name, "kind": "support", "nodes": n, "dofs": item.dofs})
                continue

            # Surface loads: per boundary face, area and outward normal.
            sel_faces = self._in_region(item.region, grid, faces)
            area = [float(np.prod([cell[d] for d in range(3) if d != axis])) for axis, _, _ in sel_faces]
            total_area = sum(a * int(m.sum()) for a, (_, _, m) in zip(area, sel_faces))
            if total_area == 0.0:
                raise ValueError(f"{item.name}: region touches no part surface")
            total = np.zeros(3)
            for a, (axis, sign, m) in zip(area, sel_faces):
                if not m.any():
                    continue
                if isinstance(item, Force):
                    f_face = np.asarray(item.vector, dtype=np.float64) * (a / total_area)
                elif isinstance(item, Pressure):
                    n_out = np.zeros(3)
                    n_out[axis] = sign
                    f_face = -float(item.magnitude) * a * n_out
                else:
                    raise TypeError(f"unknown load {item!r}")
                per = m[..., None] * f_face
                _scatter(force, per, _face_corners(axis, sign), 0.25)
                total += f_face * int(m.sum())
            kind = "force" if isinstance(item, Force) else "pressure"
            report.append({"name": item.name, "kind": kind, "total": total, "area_mm2": total_area})
        return RasterisedLoads(force, fixed, report)

    @staticmethod
    def _in_region(region, grid: VoxelGrid, faces):
        """The boundary faces whose centres are in `region` (within a
        quarter cell), as [(axis, sign, mask)], one region query for all."""
        centres = grid.centres()
        pts, spans, start = [], [], 0
        for axis, sign, m in faces:
            c = centres[m].copy()
            c[:, axis] += 0.5 * sign * grid.cell[axis]
            spans.append((start, len(c)))
            start += len(c)
            pts.append(c)
        d = region_distance(region, np.concatenate(pts) if pts else np.zeros((0, 3)))
        tol = 0.25 * float(grid.cell.min())
        out = []
        for (axis, sign, m), (start, n) in zip(faces, spans):
            sel = np.zeros_like(m)
            sel[m] = d[start:start + n] <= tol
            out.append((axis, sign, sel))
        return out
