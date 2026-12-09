"""Scan readers: NIfTI-1 (``read_nifti``, ``write_nifti``) and DICOM series
(``read_dicom``), built in for uncompressed files, with nibabel and pydicom
taking over when they are installed and needed."""

from __future__ import annotations

import gzip
import logging
import math
import os
import struct
import zlib
from pathlib import Path

import numpy as np

from .volume import ImageVolume, _aligned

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
