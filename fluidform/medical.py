"""Medical imaging volumes (CT, MRI) as signed distance fields (issue #312).

A scan comes in as an `ImageVolume`: a 3-D array of intensities (Hounsfield
units for CT) on a regular grid, with its voxel spacing and position in
millimetres, axis-aligned in the patient frame DICOM uses (LPS: +x towards
the patient's left, +y posterior, +z superior).

* `read_nifti` reads a NIfTI-1 file (``.nii``, ``.nii.gz``) with NumPy alone,
  and hands anything else (NIfTI-2) to nibabel when it is installed.
* `read_dicom` reads a DICOM series (a directory, or a list of files) with a
  built-in reader for uncompressed files, and hands a compressed series to
  pydicom when it is installed (with pylibjpeg or gdcm for the codecs).
* `ImageVolume.crop`, `.resample` and `.smooth` cut a region of interest and
  bring the grid to a sensible size before anything else.
* `ScanObject` thresholds a volume into a shape: everything at or above
  ``threshold`` (and at or below ``upper``) is solid. The distance is the
  intensity's own linear estimate within a voxel or so of the surface, so the
  surface sits between voxels where the partial-volume intensity puts it, and
  an exact Euclidean distance transform of the mask further out. The result
  is a `MeshObject`-style distance grid, so it renders, combines with lattices
  and CSG, and exports like any other object.

This is research-grade geometry. A global threshold is not a clinical
segmentation: nothing here is validated for diagnosis or for patient-specific
devices. For regulated work, segment in Mimics, 3D Slicer or similar, and
bring the result in as a mesh (`MeshObject`) or a label volume.
"""

from __future__ import annotations

import gzip
import logging
import math
import os
import struct
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .geometry_object import GeometryObject
from .mesh_object import MeshObject
from .vec import Vec

log = logging.getLogger("fluidform")


def _optional(module, what):
    """Import an optional reader (pydicom, nibabel), or raise an ImportError
    that names the extra which installs it."""
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(f"{what} needs {module}, which isn't installed: "
                          f'pip install "fluidform[medical]" (or pip install {module})') from e

#: Starting points for CT thresholds, in Hounsfield units. Scans and
#: scanners differ: check the result against the images.
THRESHOLDS = {"bone": 250.0, "skin": -500.0}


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


# ── NIfTI ───────────────────────────────────────────────────────────────────

_NIFTI_TYPES = {2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64,
                256: np.int8, 512: np.uint16, 768: np.uint32, 1024: np.int64, 1280: np.uint64}
_RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0, 1.0])


def _quatern_affine(b, c, d, qfac, pixdim, offset):
    a = math.sqrt(max(0.0, 1.0 - (b * b + c * c + d * d)))
    r = np.array([[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
                  [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)],
                  [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - c * c - b * b]])
    m = np.eye(4)
    m[:3, :3] = r * np.array([pixdim[0], pixdim[1], pixdim[2] * qfac])
    m[:3, 3] = offset
    return m


def read_nifti(path, backend="auto"):
    """A NIfTI file as an `ImageVolume` (LPS, mm).

    Args:
        path: ``.nii`` or ``.nii.gz``.
        backend: ``"auto"`` (built in, and nibabel for a file the built-in
            reader refuses, if nibabel is installed), ``"builtin"`` (NIfTI-1
            single files, NumPy only) or ``"nibabel"``.

    The orientation comes from the sform when it is set, else the qform,
    else the voxel sizes alone. A 4-D file gives its first volume.

    Raises:
        ImportError: ``backend="nibabel"`` without nibabel (``pip install
            "fluidform[medical]"``).
    """
    path = Path(path)
    if backend not in ("auto", "builtin", "nibabel"):
        raise ValueError(f"backend must be 'auto', 'builtin' or 'nibabel', got {backend!r}")
    if backend == "auto":
        try:
            return _read_nifti_builtin(path)
        except ValueError as e:
            try:
                import nibabel  # noqa: F401
            except ImportError:
                raise e from None
            backend = "nibabel"
    if backend == "builtin":
        return _read_nifti_builtin(path)
    nibabel = _optional("nibabel", "read_nifti(backend='nibabel')")
    img = nibabel.load(str(path))
    data = np.asanyarray(img.dataobj, dtype=np.float32)
    if data.ndim > 3:
        data = data[..., 0]
    unit = img.header.get_xyzt_units()[0]
    scale = {"meter": 1000.0, "micron": 1e-3}.get(unit, 1.0)
    aff = _RAS_TO_LPS @ img.affine
    aff[:3] *= scale
    return _aligned(data, aff, meta=dict(source=str(path.name), reader="nibabel"))


def _read_nifti_builtin(path):
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    if len(raw) < 348:
        raise ValueError(f"{path.name} is too short for a NIfTI header")
    for end in "<>":
        if struct.unpack(end + "i", raw[:4])[0] == 348:
            break
    else:
        raise ValueError(f"{path.name} is not NIfTI-1 (NIfTI-2 needs nibabel)")
    if raw[344:347] != b"n+1":
        raise ValueError(f"{path.name}: only single-file NIfTI-1 (.nii) is built in; install nibabel")
    u = lambda fmt, off: struct.unpack_from(end + fmt, raw, off)
    dim = u("8h", 40)
    nd = dim[0]
    shape = tuple(int(dim[i]) if i <= nd else 1 for i in (1, 2, 3))
    datatype = u("h", 70)[0]
    if datatype not in _NIFTI_TYPES:
        raise ValueError(f"{path.name}: NIfTI datatype {datatype} is not supported")
    pixdim = u("8f", 76)
    vox_offset = int(u("f", 108)[0])
    slope, inter = u("2f", 112)
    units = raw[123] & 7
    scale = {1: 1000.0, 3: 1e-3}.get(units, 1.0)
    qform_code, sform_code = u("2h", 252)
    dtype = np.dtype(_NIFTI_TYPES[datatype]).newbyteorder(end)
    n = int(np.prod(shape))
    data = np.frombuffer(raw, dtype, count=n, offset=vox_offset).reshape(shape, order="F").astype(np.float32)
    if slope != 0.0 and not math.isnan(slope) and (slope != 1.0 or inter != 0.0):
        data = data * np.float32(slope) + np.float32(inter)       # slope 0 means unscaled
    if sform_code > 0:
        aff = np.eye(4)
        aff[0], aff[1], aff[2] = u("4f", 280), u("4f", 296), u("4f", 312)
    elif qform_code > 0:
        b, c, d = u("3f", 256)
        qfac = -1.0 if pixdim[0] < 0 else 1.0
        aff = _quatern_affine(b, c, d, qfac, pixdim[1:4], u("3f", 268))
    else:                                              # no orientation: voxel axes as RAS
        aff = np.diag([abs(pixdim[1]) or 1.0, abs(pixdim[2]) or 1.0, abs(pixdim[3]) or 1.0, 1.0])
    aff = _RAS_TO_LPS @ aff
    aff[:3] *= scale
    return _aligned(data, aff, meta=dict(source=path.name, reader="builtin"))


def write_nifti(path, volume: ImageVolume):
    """Write ``volume`` as a NIfTI-1 file (float32; ``.nii`` or ``.nii.gz``),
    its sform set from the volume's origin and spacing (RAS, mm)."""
    path = Path(path)
    data = np.asarray(volume.data, "<f4")
    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    struct.pack_into("<8h", hdr, 40, 3, *data.shape, 1, 1, 1, 1)
    struct.pack_into("<2h", hdr, 70, 16, 32)
    struct.pack_into("<8f", hdr, 76, 1.0, *volume.spacing, 1.0, 1.0, 1.0, 1.0)
    struct.pack_into("<f", hdr, 108, 352.0)
    struct.pack_into("<2f", hdr, 112, 1.0, 0.0)
    hdr[123] = 2                                       # mm
    struct.pack_into("<2h", hdr, 252, 0, 2)            # sform: aligned to another file / scanner
    aff = np.eye(4)
    aff[:3, :3] = np.diag(volume.spacing)
    aff[:3, 3] = volume.origin
    aff = _RAS_TO_LPS @ aff                            # LPS -> RAS
    for row, off in zip(aff[:3], (280, 296, 312)):
        struct.pack_into("<4f", hdr, off, *row)
    desc = b"FluidForm ImageVolume"
    hdr[148:148 + len(desc)] = desc
    hdr[344:348] = b"n+1\x00"
    payload = bytes(hdr) + data.tobytes(order="F")
    path.write_bytes(gzip.compress(payload) if path.suffix == ".gz" else payload)
    return path


# ── DICOM ───────────────────────────────────────────────────────────────────

_LONG_VR = {b"OB", b"OW", b"OF", b"SQ", b"UT", b"UN", b"UC", b"UR", b"OD", b"OL", b"OV", b"SV", b"UV"}
_US = {"Rows", "Columns", "BitsAllocated", "PixelRepresentation", "SamplesPerPixel"}
_TAGS = {
    (0x0002, 0x0010): "TransferSyntaxUID", (0x0008, 0x0016): "SOPClassUID",
    (0x0008, 0x0060): "Modality", (0x0008, 0x103E): "SeriesDescription",
    (0x0018, 0x0050): "SliceThickness", (0x0020, 0x000E): "SeriesInstanceUID",
    (0x0020, 0x0013): "InstanceNumber", (0x0020, 0x0032): "ImagePositionPatient",
    (0x0020, 0x0037): "ImageOrientationPatient", (0x0028, 0x0002): "SamplesPerPixel",
    (0x0028, 0x0008): "NumberOfFrames", (0x0028, 0x0010): "Rows", (0x0028, 0x0011): "Columns",
    (0x0028, 0x0030): "PixelSpacing", (0x0028, 0x0100): "BitsAllocated",
    (0x0028, 0x0103): "PixelRepresentation", (0x0028, 0x1052): "RescaleIntercept",
    (0x0028, 0x1053): "RescaleSlope",
}
_PIXEL_DATA = (0x7FE0, 0x0010)
_IMPLICIT, _EXPLICIT, _DEFLATED = "1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.1.99"


class _Element:
    __slots__ = ("tag", "vr", "length", "value_at")

    def __init__(self, tag, vr, length, value_at):
        self.tag, self.vr, self.length, self.value_at = tag, vr, length, value_at


def _element(buf, pos, explicit):
    g, e = struct.unpack_from("<HH", buf, pos)
    if g == 0xFFFE:                                    # item and delimiters: no VR
        return _Element((g, e), None, struct.unpack_from("<I", buf, pos + 4)[0], pos + 8)
    if explicit:
        vr = bytes(buf[pos + 4:pos + 6])
        if vr in _LONG_VR:
            return _Element((g, e), vr, struct.unpack_from("<I", buf, pos + 8)[0], pos + 12)
        return _Element((g, e), vr, struct.unpack_from("<H", buf, pos + 6)[0], pos + 8)
    return _Element((g, e), None, struct.unpack_from("<I", buf, pos + 4)[0], pos + 8)


def _skip_sequence(buf, pos, explicit):
    """Past a sequence of undefined length starting at ``pos`` (its items)."""
    while pos < len(buf):
        el = _element(buf, pos, explicit)
        if el.tag == (0xFFFE, 0xE0DD):
            return el.value_at
        if el.tag != (0xFFFE, 0xE000):
            raise ValueError("malformed DICOM sequence")
        pos = _skip_item(buf, el.value_at, explicit) if el.length == 0xFFFFFFFF else el.value_at + el.length
    raise ValueError("DICOM sequence runs past the end of the file")


def _skip_item(buf, pos, explicit):
    while pos < len(buf):
        el = _element(buf, pos, explicit)
        if el.tag == (0xFFFE, 0xE00D):
            return el.value_at
        pos = _skip_sequence(buf, el.value_at, explicit) if el.length == 0xFFFFFFFF else el.value_at + el.length
    raise ValueError("DICOM item runs past the end of the file")


def _decode(name, raw):
    if name in _US:
        return struct.unpack("<H", raw[:2])[0]
    text = raw.decode("ascii", "replace").strip("\x00 ")
    if name in ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing"):
        return [float(v) for v in text.split("\\")]
    if name in ("SliceThickness", "RescaleIntercept", "RescaleSlope"):
        return float(text) if text else None
    if name in ("InstanceNumber", "NumberOfFrames"):
        return int(float(text)) if text else None
    return text


def _parse_dicom(buf, name="file"):
    """Header fields (`_TAGS`) and where the pixel data is, from one file."""
    out = {}
    if bytes(buf[128:132]) == b"DICM":
        pos = 132
        el = _element(buf, pos, True)
        if el.tag != (0x0002, 0x0000):
            raise ValueError(f"{name}: no file meta group length")
        end = el.value_at + struct.unpack_from("<I", buf, el.value_at)[0]
        pos = el.value_at + el.length
        while pos < end:
            el = _element(buf, pos, True)
            if el.tag in _TAGS:
                out[_TAGS[el.tag]] = _decode(_TAGS[el.tag], bytes(buf[el.value_at:el.value_at + el.length]))
            pos = el.value_at + el.length
        ts = out.get("TransferSyntaxUID", _EXPLICIT)
    else:
        pos, ts = 0, _IMPLICIT                         # a bare dataset: implicit VR little endian
    if ts == _DEFLATED:
        buf = buf[:pos] + zlib.decompress(bytes(buf[pos:]), -15)
        ts = _EXPLICIT
    if ts not in (_IMPLICIT, _EXPLICIT):
        raise ValueError(f"{name}: transfer syntax {ts} is compressed or big-endian; "
                         "install pydicom (with pylibjpeg or gdcm for compressed images)")
    explicit = ts == _EXPLICIT
    while pos + 8 <= len(buf):
        el = _element(buf, pos, explicit)
        if el.tag == _PIXEL_DATA:
            if el.length == 0xFFFFFFFF:
                raise ValueError(f"{name}: encapsulated (compressed) pixel data; install pydicom")
            out["_pixels"] = (buf, el.value_at, el.length)
            break
        if el.length == 0xFFFFFFFF:
            pos = _skip_sequence(buf, el.value_at, explicit)
            continue
        if el.tag in _TAGS:
            out[_TAGS[el.tag]] = _decode(_TAGS[el.tag], bytes(buf[el.value_at:el.value_at + el.length]))
        pos = el.value_at + el.length
    return out


def _pixels_builtin(h, name):
    buf, at, length = h["_pixels"]
    bits, signed = h.get("BitsAllocated", 16), h.get("PixelRepresentation", 0)
    dtype = {8: "u1", 16: "u2", 32: "u4"}[bits]
    dtype = np.dtype(("<i" if signed else "<u") + dtype[1:])
    rows, cols = h["Rows"], h["Columns"]
    if rows * cols * dtype.itemsize > length:
        raise ValueError(f"{name}: pixel data shorter than its rows x columns")
    return np.frombuffer(buf, dtype, count=rows * cols, offset=at).reshape(rows, cols)


def _read_one(path, use_pydicom):
    """``(header dict, pixels as a (rows, cols) array or None)`` for one file;
    None for a file that isn't an image."""
    if use_pydicom:
        pydicom = _optional("pydicom", "read_dicom(backend='pydicom')")
        try:
            ds = pydicom.dcmread(str(path))
        except Exception:
            return None
        if "PixelData" not in ds:
            return None
        h = {name: ds.get(name) for name in _TAGS.values() if name in ds}
        for k in ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing"):
            if h.get(k) is not None:
                h[k] = [float(v) for v in h[k]]
        for k in ("RescaleIntercept", "RescaleSlope", "SliceThickness"):
            if h.get(k) is not None:
                h[k] = float(h[k])
        h["NumberOfFrames"] = int(h.get("NumberOfFrames") or 1)
        h["Modality"] = str(h.get("Modality", ""))
        h["SeriesInstanceUID"] = str(h.get("SeriesInstanceUID", ""))
        return h, np.asarray(ds.pixel_array)
    raw = Path(path).read_bytes()
    try:
        h = _parse_dicom(memoryview(raw), Path(path).name)
    except (ValueError, struct.error) as e:
        if b"DICM" == raw[128:132]:
            raise
        log.debug(f"[FluidForm] skipped {path}: {e}")
        return None
    if "_pixels" not in h or "Rows" not in h:
        return None
    return h, None


def read_dicom(path, series=None, backend="auto"):
    """A DICOM series as an `ImageVolume` (LPS, mm; CT in Hounsfield units).

    Args:
        path: A directory (searched recursively) or a list of files.
        series: SeriesInstanceUID to read; default the series with most slices.
        backend: ``"auto"`` (built in, and pydicom for a series the
            built-in reader refuses as compressed, if pydicom is installed),
            ``"builtin"`` (uncompressed and deflated files, NumPy only) or
            ``"pydicom"``.

    Slices are ordered by their position along the slice normal. Uneven
    spacing (a gap) is resampled to the median spacing, with a warning. A
    gantry-tilted stack, whose slices step off their normal (each one shifted
    along the column direction), has a sheared grid: it is resampled onto an
    axis-aligned grid from the slices' true positions, with a warning, so
    every voxel stays where the scanner put it. Slices with different
    orientations (``ImageOrientationPatient``), or positions off one line, are
    refused. Multi-frame files are not supported: convert them with dcm2niix
    and use `read_nifti`.

    Raises:
        ImportError: ``backend="pydicom"`` without pydicom (``pip install
            "fluidform[medical]"``).
    """
    if backend not in ("auto", "builtin", "pydicom"):
        raise ValueError(f"backend must be 'auto', 'builtin' or 'pydicom', got {backend!r}")
    if backend == "auto":
        try:
            return read_dicom(path, series=series, backend="builtin")
        except ValueError as e:
            if "pydicom" not in str(e):
                raise
            try:
                import pydicom  # noqa: F401
            except ImportError:
                raise e from None
            backend = "pydicom"
    use_pydicom = backend == "pydicom"
    if isinstance(path, (str, os.PathLike)) and Path(path).is_dir():
        files = sorted(p for p in Path(path).rglob("*") if p.is_file() and not p.name.startswith("."))
    elif isinstance(path, (str, os.PathLike)):
        files = [Path(path)]
    else:
        files = [Path(p) for p in path]
    groups: dict = {}
    for f in files:
        got = _read_one(f, use_pydicom)
        if got is None:
            continue
        h, pix = got
        if (h.get("NumberOfFrames") or 1) > 1:
            raise ValueError(f"{f.name} is multi-frame; convert the series with dcm2niix and use read_nifti")
        if (h.get("SamplesPerPixel") or 1) != 1:
            continue                                   # colour (secondary capture, a report)
        groups.setdefault(h.get("SeriesInstanceUID", ""), []).append((f, h, pix))
    if not groups:
        raise FileNotFoundError(f"no DICOM images in {path}")
    if series is None:
        series = max(groups, key=lambda k: len(groups[k]))
    elif series not in groups:
        raise KeyError(f"no series {series!r}; found {sorted(groups)}")
    slices = groups[series]
    if len(slices) < 2:
        raise ValueError("a volume needs at least two slices")
    h0 = slices[0][1]
    iop = np.array(h0.get("ImageOrientationPatient") or [1, 0, 0, 0, 1, 0], np.float64)
    for f, h, _ in slices[1:]:
        other = np.array(h.get("ImageOrientationPatient") or [1, 0, 0, 0, 1, 0], np.float64)
        if np.abs(other - iop).max() > 1e-4:
            raise ValueError(f"the slices of series {series!r} have different orientations "
                             f"(ImageOrientationPatient {np.round(iop, 4).tolist()} in {slices[0][0].name}, "
                             f"{np.round(other, 4).tolist()} in {f.name}): a localiser or a reformat mixed in? "
                             "Pass the files of one stack")
    row_dir, col_dir = iop[:3], iop[3:]
    normal = np.cross(row_dir, col_dir)
    def where(h):
        p = h.get("ImagePositionPatient")
        return float(np.dot(p, normal)) if p else float(h.get("InstanceNumber") or 0) * (h.get("SliceThickness") or 1.0)
    slices.sort(key=lambda s: where(s[1]))
    z = np.array([where(s[1]) for s in slices])
    gaps = np.diff(z)
    if np.any(gaps <= 1e-6):
        raise ValueError("two slices share a position (duplicates, or more than one acquisition in the series)")
    # PixelSpacing is [row spacing, column spacing]: between rows (along the
    # column direction), then between columns (along the row direction).
    ps = slices[0][1].get("PixelSpacing") or [1.0, 1.0]
    rows, cols = h0["Rows"], h0["Columns"]
    stack = np.empty((cols, rows, len(slices)), np.float32)
    for k, (f, h, pix) in enumerate(slices):
        if (h["Rows"], h["Columns"]) != (rows, cols):
            raise ValueError(f"{f.name}: its size differs from the rest of the series")
        if pix is None:
            pix = _pixels_builtin(h, f.name)
        img = pix.astype(np.float32)
        slope, inter = h.get("RescaleSlope"), h.get("RescaleIntercept")
        if slope is not None or inter is not None:
            img = img * np.float32(slope if slope is not None else 1.0) + np.float32(inter or 0.0)
        stack[:, :, k] = img.T                         # (column, row): x runs along a row
    dz = float(np.median(gaps))
    if np.max(np.abs(gaps - dz)) > 0.01 * dz:
        log.warning(f"[FluidForm] uneven slice spacing ({gaps.min():.3f}-{gaps.max():.3f} mm); "
                    f"resampled to {dz:.3f} mm")
        zz = z[0] + np.arange(int(round((z[-1] - z[0]) / dz)) + 1) * dz
        k = np.clip(np.searchsorted(z, zz, side="right") - 1, 0, len(z) - 2)
        t = ((zz - z[k]) / (z[k + 1] - z[k])).astype(np.float32)
        stack = stack[:, :, k] * (1 - t) + stack[:, :, k + 1] * t
    # The stacking direction: the slices' positions against their distance
    # along the normal. A gantry-tilted stack steps off the normal (the table
    # moves along the patient's axis, the image plane is tilted), so each
    # slice sits further along the column direction than the last: carry that
    # step in the affine and _aligned resamples the sheared grid.
    step = normal * dz
    pos = [s[1].get("ImagePositionPatient") for s in slices]
    if all(p is not None for p in pos):
        pos = np.array(pos, np.float64)
        dzs = z - z[0]
        v = (pos - pos[0]).T @ dzs / float(dzs @ dzs)   # mm of position per mm along the normal
        off_line = np.linalg.norm(pos - pos[0] - np.outer(dzs, v), axis=1).max()
        if off_line > 0.05 * min(min(ps), dz) + 1e-3:
            raise ValueError(f"the slice positions of series {series!r} don't lie on one line "
                             f"(up to {off_line:.2f} mm off it): not a single stack")
        drift = np.linalg.norm(v - normal * float(v @ normal)) * (z[-1] - z[0])
        if drift > 0.05 * min(ps):                    # more than a twentieth of a pixel over the stack
            step = v / float(v @ normal) * dz
    aff = np.eye(4)
    aff[:3, 0] = row_dir * ps[1]
    aff[:3, 1] = col_dir * ps[0]
    aff[:3, 2] = step
    aff[:3, 3] = slices[0][1].get("ImagePositionPatient") or [0.0, 0.0, 0.0]
    modality = str(h0.get("Modality", ""))
    units = "HU" if modality == "CT" and h0.get("RescaleIntercept") is not None else ""
    meta = dict(series=series, description=h0.get("SeriesDescription", ""), slices=len(slices),
                reader="pydicom" if use_pydicom else "builtin")
    return _aligned(stack, aff, modality=modality, units=units, meta=meta)


# ── Volume to SDF ───────────────────────────────────────────────────────────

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
