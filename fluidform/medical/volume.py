"""The image volume: intensities on a regular grid in the patient (LPS) frame,
and the helpers the readers use to bring a scan's grid onto the patient axes."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace

import numpy as np

log = logging.getLogger("fluidform")


# ── The volume ──────────────────────────────────────────────────────────────

@dataclass
class ImageVolume:
    """Intensities on a regular grid, axis-aligned in the patient (LPS) frame.

    Attributes:
        data: ``(nx, ny, nz)`` float32: ``data[i, j, k]`` is the voxel whose
            centre is at ``origin + (i, j, k) * spacing`` mm.
        spacing: Voxel size along x, y, z, mm.
        origin: Centre of voxel ``(0, 0, 0)``, mm.
        modality: ``"CT"``, ``"MR"`` ... when the file says.
        units: ``"HU"`` for CT read through its rescale, else ``""``.
        meta: Anything else worth keeping from the file (series UID,
            description, how it was aligned).
    """
    data: np.ndarray
    spacing: tuple
    origin: tuple = (0.0, 0.0, 0.0)
    modality: str = ""
    units: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.data = np.asarray(self.data, np.float32)
        if self.data.ndim != 3:
            raise ValueError(f"a volume is 3-D, got shape {self.data.shape}")
        self.spacing = tuple(float(s) for s in self.spacing)
        self.origin = tuple(float(o) for o in self.origin)
        if len(self.spacing) != 3 or min(self.spacing) <= 0:
            raise ValueError(f"spacing must be three positive numbers, got {self.spacing}")

    @property
    def shape(self):
        return self.data.shape

    @property
    def bounds(self):
        """``(lo, hi)``: the centres of the first and last voxels, mm."""
        lo = np.array(self.origin)
        return lo, lo + (np.array(self.shape) - 1) * np.array(self.spacing)

    def world(self, index):
        """Positions (mm) of voxel indices ``(..., 3)``."""
        return np.asarray(self.origin) + np.asarray(index, np.float64) * np.asarray(self.spacing)

    def crop(self, lo, hi):
        """The voxels whose centres lie in the box ``lo..hi`` (mm, LPS)."""
        lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        sp, o = np.array(self.spacing), np.array(self.origin)
        i0 = np.clip(np.ceil((lo - o) / sp - 1e-9).astype(int), 0, np.array(self.shape))
        i1 = np.clip(np.floor((hi - o) / sp + 1e-9).astype(int) + 1, 0, np.array(self.shape))
        if np.any(i1 <= i0):
            raise ValueError("the crop box holds no voxels")
        data = self.data[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]]
        return replace(self, data=data.copy(), origin=tuple(o + i0 * sp), meta=dict(self.meta))

    def resample(self, spacing):
        """The volume on a grid of ``spacing`` mm (one number or three), by
        trilinear interpolation over the same extent."""
        from scipy import ndimage
        new = np.broadcast_to(np.asarray(spacing, np.float64), (3,)).astype(np.float64)
        if np.any(new <= 0):
            raise ValueError("spacing must be positive")
        sp = np.array(self.spacing)
        extent = (np.array(self.shape) - 1) * sp
        n = np.maximum(np.floor(extent / new + 1e-9).astype(int) + 1, 1)
        coords = np.meshgrid(*(np.arange(k) * new[a] / sp[a] for a, k in enumerate(n)), indexing="ij")
        data = ndimage.map_coordinates(self.data, coords, order=1, mode="nearest").astype(np.float32)
        return replace(self, data=data, spacing=tuple(new), meta=dict(self.meta))

    def smooth(self, sigma):
        """Gaussian smoothing, ``sigma`` in mm (noise before a threshold)."""
        from scipy import ndimage
        s = float(sigma) / np.array(self.spacing)
        data = ndimage.gaussian_filter(self.data, s, mode="nearest").astype(np.float32)
        return replace(self, data=data, meta=dict(self.meta))

    def __repr__(self):
        return (f"ImageVolume({self.shape}, spacing {tuple(round(s, 4) for s in self.spacing)} mm, "
                f"{self.modality or 'unknown modality'}{', ' + self.units if self.units else ''})")


def _aligned(data, affine, **kw):
    """An ImageVolume from ``data`` indexed (i, j, k) and a 4x4 ``affine``
    (voxel index to LPS mm): voxel axes permuted and flipped onto the nearest
    patient axes. An oblique scan (more than 1 degree off) is aligned to the
    nearest axes all the same, with a warning: positions then drift by up to
    sin(angle) x the extent. A sheared grid (axes not at right angles: a
    gantry-tilted stack) has no such permutation: it is resampled onto an
    axis-aligned grid instead (`_resampled`), so its voxels keep their places."""
    a = np.asarray(affine, np.float64)[:3]
    cols = a[:, :3]
    spacing = np.linalg.norm(cols, axis=0)
    if np.any(spacing <= 0):
        raise ValueError("the image's affine has a zero axis")
    unit = cols / spacing
    axis = np.argmax(np.abs(unit), axis=0)           # world axis of each voxel axis
    if len(set(axis.tolist())) != 3:
        raise ValueError("the image's axes don't map onto three distinct patient axes")
    gram = np.abs(unit.T @ unit - np.eye(3))
    if gram.max() > 1e-6:                             # sheared: no permutation and flip fits
        return _resampled(data, a, axis, kw)
    worst = math.degrees(math.acos(float(np.clip(np.min(np.abs(unit[axis, [0, 1, 2]])), -1, 1))))
    meta = dict(kw.pop("meta", {}))
    if worst > 1.0:
        log.warning(f"[FluidForm] the scan is {worst:.1f} degrees oblique; aligned to the nearest axes")
    meta["oblique_deg"] = round(worst, 3)
    origin = a[:, 3].copy()
    data = np.asarray(data)
    for j in range(3):                                # flip voxel axes that run backwards
        if unit[axis[j], j] < 0:
            data = np.flip(data, axis=j)
            origin = origin + cols[:, j] * (data.shape[j] - 1)
    order = np.argsort(axis)                          # voxel axis for world x, y, z
    data = np.transpose(data, order)
    return ImageVolume(np.ascontiguousarray(data, np.float32), tuple(spacing[order]),
                       tuple(origin), meta=meta, **kw)


def _resampled(data, a, axis, kw):
    """An ImageVolume on an axis-aligned LPS grid from ``data`` on a sheared
    grid (a gantry-tilted DICOM stack, a sheared NIfTI affine ``a``, 3x4):
    trilinear, over the box holding every voxel centre, each world axis at
    the spacing its voxel axis has along it. Outside the data: the lowest
    intensity (air)."""
    from scipy import ndimage
    data = np.asarray(data, np.float32)
    m, t = a[:, :3], a[:, 3]
    shear = max(math.degrees(math.asin(min(1.0, abs(float(np.dot(m[:, i], m[:, j]))
                                                    / (np.linalg.norm(m[:, i]) * np.linalg.norm(m[:, j]))))))
                for i in range(3) for j in range(i + 1, 3))
    corners = np.array([[i, j, k] for i in (0, data.shape[0] - 1) for j in (0, data.shape[1] - 1)
                        for k in (0, data.shape[2] - 1)], np.float64) @ m.T + t
    lo, hi = corners.min(0), corners.max(0)
    sp = np.empty(3)
    for j in range(3):
        sp[axis[j]] = abs(m[axis[j], j])
    n = np.floor((hi - lo) / sp + 1e-6).astype(int) + 1
    inv = np.linalg.inv(m)
    out = np.empty(tuple(n), np.float32)
    fill = float(data.min())
    gx, gy = np.meshgrid(lo[0] + np.arange(n[0]) * sp[0], lo[1] + np.arange(n[1]) * sp[1], indexing="ij")
    for k in range(n[2]):                             # a slice at a time: the index grid stays small
        w = np.stack([gx, gy, np.full_like(gx, lo[2] + k * sp[2])], 0).reshape(3, -1) - t[:, None]
        idx = (inv[:, :, None] * w[None]).sum(1)      # inv @ w, without BLAS's spurious FP flags
        out[:, :, k] = ndimage.map_coordinates(data, idx, order=1, mode="constant",
                                               cval=fill).reshape(n[0], n[1])
    meta = dict(kw.pop("meta", {}))
    meta["sheared_deg"] = round(shear, 3)            # the axes' largest departure from square
    meta["oblique_deg"] = 0.0
    log.warning(f"[FluidForm] the image grid is sheared by {shear:.2f} degrees (a gantry tilt?): resampled onto "
                f"{tuple(int(v) for v in n)} voxels of {tuple(round(float(v), 4) for v in sp)} mm, axis-aligned")
    return ImageVolume(out, tuple(sp), tuple(lo), meta=meta, **kw)
