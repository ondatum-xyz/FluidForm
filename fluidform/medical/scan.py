"""A volume thresholded into a shape: ``volume_sdf`` and ``ScanObject``."""

from __future__ import annotations

import logging
import math

import numpy as np

from ..geometry_object import GeometryObject
from ..mesh_object import MeshObject
from ..vec import Vec
from .volume import ImageVolume

log = logging.getLogger("fluidform")

#: Starting points for CT thresholds, in Hounsfield units. Scans and
#: scanners differ: check the result against the images.
THRESHOLDS = {"bone": 250.0, "skin": -500.0}


def _threshold_value(threshold, volume):
    if isinstance(threshold, str):
        if threshold not in THRESHOLDS:
            raise ValueError(f"threshold must be a number or one of {sorted(THRESHOLDS)}, got {threshold!r}")
        if volume.units != "HU":
            log.warning(f"[FluidForm] threshold {threshold!r} is in Hounsfield units, but the volume isn't CT in HU")
        return THRESHOLDS[threshold]
    return float(threshold)


def _surface_samples(f, inside, sp, h, d_in, d_out):
    """Points on the surface of ``inside`` (mm, in the padded grid's frame),
    the voxels the intensity's linear estimate holds for, and that estimate.

    The surface, sub-voxel: one Newton step to f = 0 from each voxel where
    the intensity ramps through the threshold, and the midpoint of every
    inside/outside face pair the mask changed (keep_largest, fill_holes) or
    where the intensity has no usable slope."""
    grad = np.gradient(f, *sp)
    gn2 = grad[0] ** 2 + grad[1] ** 2 + grad[2] ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        step = -f / gn2
        lin = -f / np.sqrt(gn2)
    # Only next to the final mask's boundary: a ramp deep inside a filled
    # cavity, or round a dropped piece, is not this shape's surface.
    valid = ((gn2 > 1e-12) & (np.abs(lin) < 0.75 * h) & ((f >= 0) == inside)
             & (np.where(inside, d_in, d_out) <= 2.0 * h))
    vi = np.nonzero(valid)
    pts = [np.stack([vi[a] * sp[a] + step[vi] * grad[a][vi] for a in range(3)], 1)]
    for a in range(3):
        lo_sl = [slice(None)] * 3
        hi_sl = [slice(None)] * 3
        lo_sl[a], hi_sl[a] = slice(0, -1), slice(1, None)
        edge = (inside[tuple(lo_sl)] != inside[tuple(hi_sl)]) & ~(valid[tuple(lo_sl)] | valid[tuple(hi_sl)])
        ei = np.nonzero(edge)
        pts.append(np.stack([(ei[k] + (0.5 if k == a else 0.0)) * sp[k] for k in range(3)], 1))
    return np.concatenate(pts), vi, lin


def _point_triangle_distance(p, a, b, c):
    """Distance from points ``p`` to triangles ``abc`` (broadcasting arrays,
    last axis 3): the closest point by Voronoi region (Ericson, Real-Time
    Collision Detection, 5.1.5), vectorised. NaN for a degenerate triangle."""
    dot = lambda u, v: np.einsum("...i,...i->...", u, v)
    ab, ac, ap, bp, cp = b - a, c - a, p - a, p - b, p - c
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        q = a + ab * (vb / denom)[..., None] + ac * (vc / denom)[..., None]          # inside the face
        q = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None], a + ab * (d1 / (d1 - d3))[..., None], q)
        q = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None], a + ac * (d2 / (d2 - d6))[..., None], q)
        q = np.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[..., None],
                     b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))[..., None], q)
    q = np.where(((d1 <= 0) & (d2 <= 0))[..., None], a, q)
    q = np.where(((d3 >= 0) & (d4 <= d3))[..., None], b, q)
    q = np.where(((d6 >= 0) & (d5 <= d6))[..., None], c, q)
    return np.linalg.norm(p - q, axis=-1)


def _mesh_distance(v, faces, q):
    """Exact distance from points ``q`` to the triangle mesh ``(v, faces)``:
    each point checks the triangles whose centres are nearest, more of them
    until the next centre, less the largest triangle's reach, is no closer
    than the best found (then no unchecked triangle can be closer)."""
    from scipy.spatial import cKDTree
    tri = v[faces]
    centre = tri.mean(1)
    reach = float(np.linalg.norm(tri - centre[:, None], axis=-1).max())
    tree = cKDTree(centre)
    best = np.full(len(q), np.inf)
    todo = np.arange(len(q))
    k = 16
    while len(todo):
        k = min(k, len(centre))
        dk, ik = tree.query(q[todo], k=k, workers=-1)
        dk, ik = dk.reshape(len(todo), k), ik.reshape(len(todo), k)
        step = max(1, 2 ** 20 // k)                    # bounded memory
        for lo in range(0, len(todo), step):
            sl = slice(lo, lo + step)
            t = tri[ik[sl]]
            d = _point_triangle_distance(q[todo[sl], None, :], t[:, :, 0], t[:, :, 1], t[:, :, 2])
            best[todo[sl]] = np.where(np.isnan(d), np.inf, d).min(1)   # degenerate: its neighbours cover it
        todo = todo[(dk[:, -1] - reach < best[todo]) & (k < len(centre))]
        k *= 4
    return best


def _surface_corners(sdf):
    """Voxels at a corner of a grid cell the sign changes in: the only cells
    the zero set runs through (elsewhere the trilinear value is a convex
    combination of corners of one sign)."""
    neg = sdf < 0
    m = tuple(n - 1 for n in sdf.shape)
    any_neg, all_neg = np.zeros(m, bool), np.ones(m, bool)
    for c in np.ndindex(2, 2, 2):
        sl = tuple(slice(c[a], c[a] + m[a]) for a in range(3))
        any_neg |= neg[sl]
        all_neg &= neg[sl]
    mixed = any_neg & ~all_neg
    out = np.zeros(sdf.shape, bool)
    for c in np.ndindex(2, 2, 2):
        out[tuple(slice(c[a], c[a] + m[a]) for a in range(3))] |= mixed
    return out


def _distance_to_zero_set(sdf, sp, where):
    """``sdf`` with the voxels ``where`` set to their distance to the grid's
    zero set (its marching-cubes mesh, which crosses every cell edge where the
    grid's linear interpolation does), keeping their signs, so the cells the
    zero set runs through: exact within about two voxels of it
    (`_mesh_distance`), further out a lower bound, the distance to the mesh's
    nearest vertex less the most any point of a triangle can be from one
    (cheaper; the precision matters less there)."""
    from scipy.spatial import cKDTree
    from skimage import measure
    idx = np.nonzero(where)
    if not len(idx[0]):
        return sdf
    v, faces, _, _ = measure.marching_cubes(sdf, 0.0, spacing=tuple(float(s) for s in sp))
    tri = v[faces]
    # No point of a triangle is further from its nearest corner than its
    # longest edge / sqrt(3) (the circumradius, or half that edge if obtuse).
    reach = float(np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=-1).max()) / math.sqrt(3.0)
    q = np.stack([idx[a] * sp[a] for a in range(3)], 1)
    dv, _ = cKDTree(v).query(q, workers=-1)
    dist = np.maximum(dv - reach, 0.0)
    close = dv < 2.0 * float(sp.max()) + reach
    dist[close] = _mesh_distance(v, faces, q[close])
    # Never 0: a voxel keeps its side (inside, outside), which places the zero set.
    out = sdf.copy()
    out[idx] = np.where(sdf[idx] < 0, -1.0, 1.0) * np.maximum(dist, 1e-6 * float(sp.min()))
    return out


def volume_sdf(volume: ImageVolume, threshold, upper=None, *, keep_largest=True, fill_holes=False):
    """The signed distance (mm, negative inside) on the volume's own grid, of
    the solid ``threshold <= intensity (<= upper)``, closed where the volume
    ends. Returns ``(sdf, origin)``: the grid is the volume padded by two
    voxels on every side, so its origin moves out by two voxels.

    The surface is found to sub-voxel accuracy from the intensity (one Newton
    step to the threshold from each voxel it ramps through). Within the ramp
    the distance is the linear estimate ``(threshold - I) / |grad I|``, and
    those values place the surface. Out to four voxels every value is then
    replaced by the distance to the grid's own zero set (its marching-cubes
    surface); beyond, it is the solid mask's Euclidean distance transform less
    a voxel diagonal. Every value is a lower bound on the distance to the
    surface the grid holds, as sphere tracing needs (checked exactly at the
    voxels next to the surface; the grid is scaled down if one isn't).
    ``keep_largest`` keeps the largest connected piece (6-connected)
    and ``fill_holes`` fills cavities closed off from outside.
    """
    from scipy import ndimage
    lo = _threshold_value(threshold, volume)
    hi = None if upper is None else float(upper)
    pad = 2
    data = np.pad(volume.data.astype(np.float32), pad, mode="constant",
                  constant_values=float(np.min(volume.data)) - 1.0)
    f = data - lo if hi is None else np.minimum(data - lo, hi - data)   # positive inside
    inside = f >= 0
    if keep_largest:
        labels, n = ndimage.label(inside)
        if n > 1:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            inside = labels == int(np.argmax(sizes))
    if fill_holes:
        inside = ndimage.binary_fill_holes(inside)
    if not inside.any():
        raise ValueError(f"no voxel is inside the threshold ({lo:g}"
                         + (f" to {hi:g}" if hi is not None else " and up") + ")")
    sp = np.array(volume.spacing)
    h = float(sp.max())
    diag = float(np.linalg.norm(sp))
    d_out = ndimage.distance_transform_edt(~inside, sampling=sp)
    d_in = ndimage.distance_transform_edt(inside, sampling=sp)
    sign = np.where(inside, -1.0, 1.0).astype(np.float32)
    # Far from the surface: the mask's distance transform, measured to voxel
    # centres, lowered by a voxel diagonal. The surface runs through cells
    # with an inside corner, so it is never more than a diagonal from an
    # inside voxel's centre (and likewise outside): a lower bound.
    sdf = (sign * np.maximum(np.where(inside, d_in, d_out) - diag, 0.0)).astype(np.float32)
    pts, vi, lin = _surface_samples(f, inside, sp, h, d_in, d_out)
    # Near the surface (four voxels): the distance to those points, and the
    # intensity's own linear estimate where it is valid. This fixes the
    # surface: the cells the sign changes in, so the grid's zero set.
    near = np.where(inside, d_in, d_out) < 4.0 * h
    shell = np.nonzero(near)
    from scipy.spatial import cKDTree
    q = np.stack([shell[a] * sp[a] for a in range(3)], 1)
    dist, _ = cKDTree(pts).query(q, workers=-1)
    sdf[shell] = sign[shell] * dist
    sdf[vi] = np.clip(lin[vi], -0.75 * h, 0.75 * h)
    # Those values fix the surface: the grid's zero set. But the distance to
    # the sample points over-estimates the distance to the surface between
    # them (by up to +0.5 mm at 1.25 mm voxels), and an SDF must be a lower
    # bound on the distance to its surface (sphere tracing steps that far).
    # So, out to four voxels:
    # 1. every value becomes the distance to that zero set (its marching-cubes
    #    mesh: exact within about two voxels, a lower bound beyond), keeping
    #    its sign.
    #    That moves the zero set a little (hundredths of a mm);
    sdf = _distance_to_zero_set(sdf, sp, near)
    # 2. so the voxels away from it (not a corner of a cell it runs through,
    #    whose values don't shape it) are lowered to the distance to where it
    #    is now;
    corners = _surface_corners(sdf)
    away = near & ~corners
    sdf = np.where(away, np.sign(sdf) * np.minimum(np.abs(sdf), np.abs(_distance_to_zero_set(sdf, sp, away))),
                   sdf).astype(np.float32)
    # 3. and the corners, which do shape it, are measured exactly against it;
    #    if any is above its distance, the whole grid is scaled down until
    #    none is, which leaves the zero set where it is (on the test
    #    phantoms it was needed for one in six, by under 1%).
    from skimage import measure
    v, faces, _, _ = measure.marching_cubes(sdf, 0.0, spacing=tuple(float(s) for s in sp))
    # (A voxel within 1e-4 of the finest spacing of it is left out: its value
    # is at most that.)
    ci = np.nonzero(corners & (np.abs(sdf) > 1e-4 * float(sp.min())))
    if len(ci[0]):
        d = _mesh_distance(v, faces, np.stack([ci[a] * sp[a] for a in range(3)], 1))
        scale = min(1.0, float(np.min(d / np.abs(sdf[ci]))))
        if scale < 1.0:
            sdf = sdf * np.float32(scale)
    origin = np.array(volume.origin) - pad * sp
    return sdf, origin


class ScanObject(MeshObject):
    """A medical image volume thresholded into a shape.

    Everything at or above ``threshold`` (and at or below ``upper``) is solid.
    The distance is built on the volume's grid (`volume_sdf`) and resampled to
    a distance grid of ``grid_res`` nodes per axis around the solid, the same
    representation `MeshObject` uses, so the shape renders, takes lattices and
    CSG, and exports like any other object.

    Args:
        volume: An `ImageVolume` (`read_dicom`, `read_nifti`; crop and
            resample it first to keep the work sensible).
        threshold: Intensity of the surface (HU for CT), or a name in
            `THRESHOLDS` (``"bone"``, ``"skin"``).
        upper: Optional upper limit (a band: soft tissue between two values).
        grid_res: Nodes per axis of the distance grid; at least 2.
        keep_largest: Keep only the largest connected piece (drops the table,
            loose fragments and noise).
        fill_holes: Fill cavities closed off from outside (a bone's marrow).
        up_axis: ``'z'`` (default) turns the patient's superior axis to the
            scene's +Y, anterior towards +Z; ``'y'`` keeps LPS as it is.
        place_on_floor: Centre the shape on X and Z and rest it on ``y = 0``.
        **kwargs: Material and label keywords; see `GeometryObject`.

    Attributes:
        source: How it was made (threshold, spacing, the volume's metadata).
    """

    def __init__(self, volume: ImageVolume, threshold="bone", upper=None, *, grid_res=160,
                 keep_largest=True, fill_holes=False, up_axis="z", place_on_floor=False, **kwargs):
        material = kwargs.pop("material", None)
        GeometryObject.__init__(self, **kwargs)
        self.bakeable = False                          # its own grid, as MeshObject
        if material is not None:
            self.material = material
        if grid_res < 2:
            raise ValueError(f"grid_res must be >= 2, got {grid_res}")
        if up_axis not in ("y", "z"):
            raise ValueError(f"up_axis must be 'y' or 'z', got {up_axis!r}")
        from scipy import ndimage
        sdf, origin = volume_sdf(volume, threshold, upper, keep_largest=keep_largest, fill_holes=fill_holes)
        sp = np.array(volume.spacing)
        # local (LPS) -> world: up_axis 'z' is MeshObject's -90 degrees about X.
        to_world = (lambda p: np.stack([p[..., 0], p[..., 2], -p[..., 1]], -1)) if up_axis == "z" else (lambda p: p)
        to_local = (lambda p: np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)) if up_axis == "z" else (lambda p: p)
        solid = np.argwhere(sdf <= 0)
        corners = origin + np.array([solid.min(0) - 1, solid.max(0) + 1]) * sp
        cube = np.array([[corners[i][0], corners[j][1], corners[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        w = to_world(cube)
        lo, hi = w.min(0), w.max(0)
        shift = np.zeros(3)
        if place_on_floor:
            shift = np.array([-(lo[0] + hi[0]) / 2, -lo[1], -(lo[2] + hi[2]) / 2])
        extent = hi - lo
        padding = np.maximum(np.maximum(extent * 0.05, float(extent.max()) * 0.02), 2.0 * float(sp.max()))
        gmin, gmax = lo - padding, hi + padding
        axes = [np.linspace(gmin[a], gmax[a], grid_res) for a in range(3)]
        pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
        idx = (to_local(pts) - origin) / sp
        grid = ndimage.map_coordinates(sdf, np.moveaxis(idx, -1, 0), order=1, mode="nearest")
        self.bounds_min = Vec(gmin + shift)
        self.bounds_max = Vec(gmax + shift)
        self.grid_size = self.bounds_max - self.bounds_min
        self.padding_min = float(padding.min())
        self.res = grid_res
        self.spacing = self.grid_size.to_numpy().astype(np.float64) / (grid_res - 1)
        self.mesh_sdf_grid = np.ascontiguousarray(grid, np.float32)
        self._mesh = None
        self.source = dict(threshold=_threshold_value(threshold, volume), upper=upper,
                           volume_shape=list(volume.shape), volume_spacing=list(volume.spacing),
                           modality=volume.modality, units=volume.units, keep_largest=keep_largest,
                           fill_holes=fill_holes, up_axis=up_axis, grid_res=grid_res,
                           meta={k: v for k, v in volume.meta.items() if isinstance(v, (str, int, float))})

    _SHARED = ("bounds_min", "bounds_max", "grid_size", "padding_min", "res", "spacing",
               "mesh_sdf_grid", "source")

    def copy(self, **kwargs):
        """Another ScanObject of the same scan, sharing this one's distance
        grid (not recomputed, not duplicated in memory): the shape as built,
        without any operators applied since, with its own material and label
        (``kwargs`` as for any object)."""
        new = ScanObject.__new__(ScanObject)
        GeometryObject.__init__(new, **kwargs)
        new.bakeable = False
        for k in self._SHARED:
            setattr(new, k, getattr(self, k))
        new._mesh = None
        return new

    @property
    def mesh(self):
        """The distance grid's zero surface as a trimesh mesh (marching cubes
        on the grid itself, made on first use)."""
        if self._mesh is None:
            import trimesh
            from skimage import measure
            v, f, _, _ = measure.marching_cubes(self.mesh_sdf_grid, 0.0, spacing=tuple(self.spacing))
            m = trimesh.Trimesh(v + self.bounds_min.to_numpy(), f, process=True)
            if m.volume < 0:
                m.invert()
            self._mesh = m
        return self._mesh

    @mesh.setter
    def mesh(self, value):
        self._mesh = value

    def voxelize_mesh(self):                           # the grid is made in __init__
        pass
