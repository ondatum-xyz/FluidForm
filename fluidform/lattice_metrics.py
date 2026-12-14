"""Lattice metrology (issue #311): the measures buyers of porous parts specify.

``analyse_lattice`` samples a lattice (any object, or a whole scene) on a
voxel grid over a region and reports

* **solid fraction and porosity**;
* **surface area**, as area per total volume (surface density, the wetted
  area per volume of a heat exchanger) and per solid volume (specific
  surface);
* **pore size and strut / wall thickness distributions**: the local
  thickness of the void and of the solid, the diameter of the largest
  sphere that fits inside the phase and covers each voxel
  (Hildebrand & Rüegsegger 1997);
* **interconnectivity**: the share of the void connected to the region's
  boundary, and the closed pores that trap powder or resin.

Everything is measured inside the region: put the region inside the lattice
(not round a whole part with air outside it) to measure the lattice itself.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np

# Local thickness costs one distance transform per radius step; past this
# many steps the radii are taken at quantiles instead.
_MAX_RADIUS_STEPS = 48

# Local thickness looks each band up in blocks of about this many voxels a
# side (more for bands of large balls), on this many threads.
_BLOCK = 96
_WORKERS = 4


@dataclasses.dataclass
class SizeStats:
    """A size distribution over the voxels of one phase, volume-weighted, in
    scene units (mm).

    Attributes:
        mean: Volume-weighted mean diameter.
        min: Smallest diameter found.
        p10: 10th percentile.
        median: 50th percentile.
        p90: 90th percentile.
        max: Largest diameter found.
    """
    mean: float = 0.0
    min: float = 0.0
    p10: float = 0.0
    median: float = 0.0
    p90: float = 0.0
    max: float = 0.0

    @classmethod
    def of(cls, values: np.ndarray) -> "SizeStats":
        if values.size == 0:
            return cls()
        p10, p50, p90 = np.percentile(values, [10, 50, 90])
        return cls(mean=float(values.mean()), min=float(values.min()), p10=float(p10),
                   median=float(p50), p90=float(p90), max=float(values.max()))


@dataclasses.dataclass
class LatticeReport:
    """Result of `analyse_lattice`. Lengths are in scene units (mm), areas in
    mm², and the densities in 1/mm.

    Attributes:
        region_min: Lower corner of the region measured.
        region_max: Upper corner of the region measured.
        resolution: Voxels along the region's longest axis.
        cell: Voxel edge length.
        solid_fraction: Solid volume / region volume.
        porosity: ``1 - solid_fraction``.
        surface_area: Area of the solid's surface inside the region (the
            region's own faces are not counted).
        surface_density: ``surface_area`` / region volume: the wetted area
            per unit volume.
        specific_surface: ``surface_area`` / solid volume.
        pore_size: Diameter distribution of the void (local thickness).
        strut_thickness: Thickness distribution of the solid (local thickness).
        interconnectivity: Share of the void connected to the region's
            boundary (1.0 = every pore is open).
        n_closed_pores: Pockets of void with no path to the boundary.
        closed_pore_fraction: Volume of the closed pores / region volume.
        resolution_ok: False when the median strut or pore is narrower than
            four voxels, where the sizes are no better than about a voxel.
        pore_thickness: The void's local-thickness field (diameter per voxel,
            0 in the solid), or None when not kept.
        strut_thickness_field: The solid's local-thickness field (diameter per
            voxel, 0 in the void), or None when not kept.
    """
    region_min: tuple
    region_max: tuple
    resolution: int
    cell: float
    solid_fraction: float = 0.0
    porosity: float = 0.0
    surface_area: float = 0.0
    surface_density: float = 0.0
    specific_surface: float = 0.0
    pore_size: SizeStats = dataclasses.field(default_factory=SizeStats)
    strut_thickness: SizeStats = dataclasses.field(default_factory=SizeStats)
    interconnectivity: float = 1.0
    n_closed_pores: int = 0
    closed_pore_fraction: float = 0.0
    resolution_ok: bool = True
    pore_thickness: Optional[np.ndarray] = dataclasses.field(default=None, repr=False)
    strut_thickness_field: Optional[np.ndarray] = dataclasses.field(default=None, repr=False)

    def to_dict(self) -> dict:
        """The scalar results as a plain dict (no voxel fields), e.g. for JSON."""
        d = dataclasses.asdict(self)
        d.pop("pore_thickness")
        d.pop("strut_thickness_field")
        return d

    def print_summary(self):
        """Print the report."""
        bar = "─" * 62
        p, s = self.pore_size, self.strut_thickness
        print(f"\n{bar}")
        print("  Lattice metrology")
        print(bar)
        print(f"  Voxel grid             : {self.resolution} along the longest axis, cell {self.cell:.4g}")
        if not self.resolution_ok:
            print("  ! Struts or pores under four voxels across: raise the resolution for sizes")
        print(f"  Solid fraction         : {self.solid_fraction:.3f}  (porosity {self.porosity:.3f})")
        print(f"  Surface area           : {self.surface_area:.4g}")
        print(f"  Surface density        : {self.surface_density:.4g} /mm  (area per total volume)")
        print(f"  Specific surface       : {self.specific_surface:.4g} /mm  (area per solid volume)")
        print(f"  Pore size              : mean {p.mean:.3g}, median {p.median:.3g}, "
              f"p10-p90 {p.p10:.3g}-{p.p90:.3g}, max {p.max:.3g}")
        print(f"  Strut thickness        : mean {s.mean:.3g}, median {s.median:.3g}, "
              f"p10-p90 {s.p10:.3g}-{s.p90:.3g}, max {s.max:.3g}")
        print(f"  Interconnectivity      : {self.interconnectivity * 100:.1f}% of the void is open")
        print(f"  Closed pores           : {self.n_closed_pores} "
              f"({self.closed_pore_fraction * 100:.2f}% of the volume)")
        print(bar + "\n")


def _band_blocks(shape, halo):
    """Core slices tiling ``shape`` for a band whose balls reach ``halo``
    voxels: blocks at least four halos across (so the halo costs under
    3.4 times the work) and at least `_BLOCK` voxels."""
    size = max(_BLOCK, 4 * halo)
    cuts = []
    for n in shape:
        k = max(1, int(round(n / size)))
        edges = np.linspace(0, n, k + 1).astype(int)
        cuts.append([slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])])
    return list(itertools.product(*cuts))


def _local_thickness(mask: np.ndarray, workers=None) -> np.ndarray:
    """Local thickness of ``mask`` in voxels: the radius of the largest
    inscribed ball covering each voxel (0 outside the mask).

    Every voxel of the phase is a ball centre whose radius is its distance
    to the other phase. The centres are taken in bands of radius
    (ascending); within a band each voxel looks up its nearest centre and is
    covered if it lies inside that centre's own ball, keeping the largest
    radius that covers it. Exact radii (not the band's edge) keep a strut
    from reading a band thin.

    A band's balls reach no further than its largest radius, so the lookup
    runs block by block, each with a halo of that reach, on a few threads
    (scipy's transform releases the GIL): memory follows the block, not the
    grid. A voxel's nearest centre within reach is the same one in its block
    as in the whole grid; only a voxel exactly as far from two centres may
    take the other one's radius, which is in the same band.
    """
    from scipy import ndimage as ndi

    from ._edt import distance_transform_edt

    # Unit voxels, so bitwise scipy's with or without the edt package.
    edt = distance_transform_edt(mask)
    # No ball reaches past the grid: what lies beyond wasn't sampled, and a
    # ball there would oversize the features it covers.
    for axis, n in enumerate(mask.shape):
        i = np.arange(n, dtype=np.float64)
        edt = np.minimum(edt, np.minimum(i + 1, n - i).reshape([-1 if a == axis else 1 for a in range(3)]))
    lt = np.zeros(mask.shape, np.float32)
    inside = edt[mask]
    if inside.size == 0:
        return lt
    largest = float(inside.max())
    edges = np.unique(np.floor(inside * 2.0) / 2.0)
    if len(edges) > _MAX_RADIUS_STEPS:
        edges = np.unique(np.quantile(inside, np.linspace(0.0, 1.0, _MAX_RADIUS_STEPS)))
    del inside
    edges = np.append(edges, np.inf)
    shape = np.array(mask.shape)

    def block(job):
        lo, hi, halo, core = job
        ext = tuple(slice(max(c.start - halo, 0), min(c.stop + halo, n)) for c, n in zip(core, shape))
        e = edt[ext]
        centres = (e >= lo) & (e < hi)
        own = tuple(slice(c.start - x.start, c.stop - x.start) for c, x in zip(core, ext))
        if not centres.any() or not mask[core].any():
            return
        # scipy's: edt has no nearest-voxel indices.
        dist, idx = ndi.distance_transform_edt(~centres, return_indices=True)
        idx = tuple(a[own] for a in idx)
        radius = e[idx]
        covered = mask[core] & (dist[own] <= radius)
        out = lt[core]                                 # a view: blocks write their own cores
        out[covered] = np.maximum(out[covered], radius[covered])

    workers = workers or min(_WORKERS, os.cpu_count() or 1)
    with ThreadPoolExecutor(workers) as pool:
        for lo, hi in zip(edges[:-1], edges[1:]):
            halo = int(math.ceil(min(hi, largest))) + 1
            jobs = [(lo, hi, halo, core) for core in _band_blocks(mask.shape, halo)]
            if len(jobs) == 1:
                block(jobs[0])
            else:
                list(pool.map(block, jobs))
    return lt


def _diameters(lt_voxels: np.ndarray, cell: float) -> np.ndarray:
    """Local-thickness radius in voxels -> diameter in mm.

    The distance transform runs from voxel centre to the nearest centre on
    the other side, so the diameter is quantised to the grid. Measured on
    walls, rods and spheres 1.2-2.8 mm across at random offsets to the grid
    (60 voxels over 6 mm), the diameter is within about one and a half
    voxels of the true one, and the error depends on the shape: flat walls
    read a few tenths of a voxel thick on average, round rods about 0.6 of
    a voxel thin, and spheres (solid or pore) about 0.9 of a voxel small.
    No correction is applied.
    """
    return 2.0 * lt_voxels * cell


def _clip_triangles(tri: np.ndarray, axis: int, bound: float, keep_below: bool) -> np.ndarray:
    """Clip triangles (m x 3 x 3) to one side of the plane ``x[axis] = bound``.
    A triangle with one vertex kept becomes one triangle, one with two kept
    a quad (two triangles)."""
    if len(tri) == 0:
        return tri
    s = (tri[:, :, axis] - bound) * (1.0 if keep_below else -1.0)
    keep = s <= 0.0
    k = keep.sum(axis=1)
    out = [tri[k == 3]]
    for n_keep in (1, 2):
        sel = k == n_keep
        if not sel.any():
            continue
        t, ss, kk = tri[sel], s[sel], keep[sel]
        # Roll each triangle so the odd vertex (the one kept, or the one
        # dropped) comes first.
        odd = np.argmax(kk if n_keep == 1 else ~kk, axis=1)
        idx = (odd[:, None] + np.arange(3)[None, :]) % 3
        t = np.take_along_axis(t, idx[:, :, None], axis=1)
        ss = np.take_along_axis(ss, idx, axis=1)
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        pab = a + (b - a) * (ss[:, 0] / (ss[:, 0] - ss[:, 1]))[:, None]
        pac = a + (c - a) * (ss[:, 0] / (ss[:, 0] - ss[:, 2]))[:, None]
        if n_keep == 1:
            out.append(np.stack([a, pab, pac], axis=1))
        else:
            out.append(np.stack([pab, b, c], axis=1))
            out.append(np.stack([pab, c, pac], axis=1))
    return np.concatenate(out, axis=0)


def _surface_area(sdf: np.ndarray, cell: float) -> float:
    """Area of the zero level set inside the region, from ``sdf`` sampled
    at the region's voxel centres plus one voxel beyond each face.

    Marching cubes only reaches from the first voxel centre to the last, so
    on the region's own samples it stops half a voxel short of every face
    and loses that shell of surface (2.5-7% of the area on the test
    shapes). The surface is meshed one voxel further out instead and the
    triangles are clipped exactly at the region's faces.
    """
    from skimage import measure

    if not ((sdf < 0).any() and (sdf > 0).any()):
        return 0.0
    verts, faces, _, _ = measure.marching_cubes(sdf, level=0.0, spacing=(cell,) * 3)
    # The region spans [0.5, n - 1.5] voxels in these grid coordinates.
    lo = 0.5 * cell
    hi = (np.asarray(sdf.shape) - 1.5) * cell
    tri = verts[faces].astype(np.float64)
    for axis in range(3):
        tri = _clip_triangles(tri, axis, lo, keep_below=False)
        tri = _clip_triangles(tri, axis, hi[axis], keep_below=True)
    if len(tri) == 0:
        return 0.0
    return 0.5 * float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())


def _region_and_sdf(target, region, resolution, margin=0.0):
    """(lo, hi, cell, sdf, pad): ``sdf`` sampled at voxel centres over the
    region grown by ``pad`` voxels on every side (``margin`` x the region's
    longest axis), so struts and pores cut by the region's faces are sized
    whole."""
    is_scene = hasattr(target, "objects") and hasattr(target, "scene_aabb")
    if region is None:
        if not is_scene:
            raise ValueError("region=(min_corner, max_corner) is needed for a single object: "
                             "lattices fill all space")
        from .marching_cubes import _sampling_grid
        origin, step, shape = _sampling_grid(target, resolution)
        lo = np.asarray(origin, np.float64)
        hi = lo + np.asarray(step, np.float64) * (np.asarray(shape) - 1)
    else:
        lo, hi = (np.asarray(v, np.float64).reshape(3) for v in region)
    if np.any(hi <= lo):
        raise ValueError("region's max corner must be above its min corner on every axis")
    if resolution < 8:
        raise ValueError("resolution must be at least 8")
    cell = float(np.max(hi - lo)) / resolution
    shape = np.maximum(np.round((hi - lo) / cell).astype(int), 1)
    hi = lo + shape * cell
    # At least one voxel beyond each face, for the surface area (see
    # `_surface_area`); the local thickness only looks ``margin`` past them.
    pad = max(int(math.ceil(max(float(margin), 0.0) * resolution)), 1)
    shape = shape + 2 * pad
    origin = lo + (0.5 - pad) * cell
    if is_scene:
        from .scene_sampling import sample_grid
        sdf = sample_grid(target, origin, np.full(3, cell), shape, rendered=True)
    else:
        axes = [origin[i] + np.arange(shape[i]) * cell for i in range(3)]
        pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        sdf = np.empty(len(pts), np.float64)
        for i in range(0, len(pts), 1 << 20):
            sdf[i:i + (1 << 20)] = target.evaluate(pts[i:i + (1 << 20)])
        sdf = sdf.reshape(tuple(shape))
    return lo, hi, cell, np.asarray(sdf, np.float32), pad


def analyse_lattice(target, region=None, resolution: int = 128,
                    margin: float = 0.2, keep_fields: bool = False) -> LatticeReport:
    """Measure a lattice's porosity, surface area, pore and strut sizes, and
    interconnectivity over a region.

    Args:
        target: A geometry object (anything with ``evaluate``, e.g. a
            `Gyroid`, or a lattice intersected with a body) or a `Scene`
            (its rendered field, grid edits included).
        region: ``(min_corner, max_corner)`` of the box to measure. Needed
            for a single object (a lattice fills all space); for a scene the
            default is the scene's bounds. Put it inside the lattice to
            measure the lattice and not the air round a part.
        resolution: Voxels along the region's longest axis (cubic voxels).
            Aim for at least four voxels across the thinnest strut or pore.
        margin: How far past the region to sample, as a fraction of its
            longest axis (default 0.2). Struts and pores cut by the region's
            faces are sized from the geometry beyond them; everything else is
            counted inside the region only. 0 is faster but sizes features at
            the faces as the part inside the region.
        keep_fields: Keep the per-voxel local-thickness fields on the report
            (``pore_thickness``, ``strut_thickness_field``).

    Returns:
        A `LatticeReport`.

    Notes:
        Sizes are accurate to one or two voxels: ball centres sit on voxel
        centres, so a curved pore whose centre falls between them reads up
        to about two voxels small. A strut or pore cut by the region's faces
        is sized whole when ``margin`` reaches past it. Pores are found by
        labelling the void with 6-connectivity (face neighbours only), so
        pores that touch only at an edge or a corner count as separate pores;
        the solid isn't labelled. The surface area is meshed by marching
        cubes and clipped at the region's faces (within about 0.2% of the
        gyroid minimal surface's at 32 voxels a period).

    Example:
        ```python
        from fluidform import Gyroid, analyse_lattice

        report = analyse_lattice(Gyroid(period=4.0, thickness=0.5),
                                 region=((0, 0, 0), (8, 8, 8)), resolution=128)
        report.print_summary()
        ```
    """
    from scipy import ndimage as ndi

    lo, hi, cell, sdf_all, pad = _region_and_sdf(target, region, int(resolution), margin)
    crop = tuple(slice(pad, n - pad) for n in sdf_all.shape)
    # The sizes look only ``margin`` past the region (at least one voxel is
    # always sampled beyond it, for the surface area).
    want = int(math.ceil(max(float(margin), 0.0) * int(resolution)))
    extra = pad - want
    inner = tuple(slice(extra, n - extra) for n in sdf_all.shape)
    crop_t = tuple(slice(want, n - want) for n in sdf_all[inner].shape)
    solid_t = sdf_all[inner] < 0.0
    pore_d = _diameters(_local_thickness(~solid_t), cell)[crop_t]
    strut_d = _diameters(_local_thickness(solid_t), cell)[crop_t]
    solid = (sdf_all < 0.0)[crop]
    void = ~solid
    n = solid.size
    region_volume = float(np.prod(hi - lo))
    solid_fraction = float(solid.sum()) / n
    area = _surface_area(sdf_all[tuple(slice(pad - 1, n - pad + 1) for n in sdf_all.shape)], cell)
    pore_stats = SizeStats.of(pore_d[void])
    strut_stats = SizeStats.of(strut_d[solid])

    labels, count = ndi.label(void)
    n_closed = 0
    closed_voxels = 0
    open_voxels = int(void.sum())
    if count:
        border = np.zeros(void.shape, bool)
        border[0, :, :] = border[-1, :, :] = True
        border[:, 0, :] = border[:, -1, :] = True
        border[:, :, 0] = border[:, :, -1] = True
        touching = np.unique(labels[border & void])
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        closed = np.setdiff1d(np.arange(1, count + 1), touching)
        n_closed = int(len(closed))
        closed_voxels = int(sizes[closed].sum())
        open_voxels = int(void.sum()) - closed_voxels
    n_void = int(void.sum())

    medians = [m for m, cnt in ((strut_stats.median, solid.sum()), (pore_stats.median, n_void)) if cnt]
    report = LatticeReport(
        region_min=tuple(float(v) for v in lo), region_max=tuple(float(v) for v in hi),
        resolution=int(resolution), cell=cell,
        solid_fraction=solid_fraction, porosity=1.0 - solid_fraction,
        surface_area=area, surface_density=area / region_volume,
        specific_surface=area / max(solid_fraction * region_volume, 1e-30) if solid.any() else 0.0,
        pore_size=pore_stats, strut_thickness=strut_stats,
        interconnectivity=open_voxels / n_void if n_void else 1.0,
        n_closed_pores=n_closed, closed_pore_fraction=closed_voxels / n,
        resolution_ok=all(m >= 4.0 * cell for m in medians),
    )
    if keep_fields:
        report.pore_thickness = np.where(void, pore_d, 0.0).astype(np.float32)
        report.strut_thickness_field = np.where(solid, strut_d, 0.0).astype(np.float32)
    return report
