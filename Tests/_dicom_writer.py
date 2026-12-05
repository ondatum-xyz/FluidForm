"""A minimal DICOM writer for tests (issue #312): one CT slice per file,
uncompressed, explicit or implicit VR little endian, with an undefined-length
sequence before the image so a reader has to skip one."""
import struct

import numpy as np

_EXPLICIT, _IMPLICIT = "1.2.840.10008.1.2.1", "1.2.840.10008.1.2"
_CT_IMAGE = "1.2.840.10008.5.1.4.1.1.2"


def _pad(b, vr):
    if len(b) % 2:
        b += b"\x00" if vr in (b"UI", b"OB", b"OW") else b" "
    return b


def _el(g, e, vr, value, explicit):
    if isinstance(value, str):
        value = value.encode("ascii")
    value = _pad(value, vr)
    if explicit:
        if vr in (b"OB", b"OW", b"SQ", b"UN", b"UT"):
            return struct.pack("<HH2sHI", g, e, vr, 0, len(value)) + value
        return struct.pack("<HH2sH", g, e, vr, len(value)) + value
    return struct.pack("<HHI", g, e, len(value)) + value


def _undefined_sequence(g, e, explicit):
    """A sequence of undefined length holding one undefined-length item that
    itself holds a nested undefined-length sequence (a reader must skip all)."""
    head = (struct.pack("<HH2sHI", g, e, b"SQ", 0, 0xFFFFFFFF) if explicit
            else struct.pack("<HHI", g, e, 0xFFFFFFFF))
    inner_item = struct.pack("<HHI", 0xFFFE, 0xE000, 0xFFFFFFFF) + _el(0x0008, 0x0100, b"SH", "T-D0000", explicit) \
        + struct.pack("<HHI", 0xFFFE, 0xE00D, 0)
    nested = (struct.pack("<HH2sHI", 0x0040, 0xA730, b"SQ", 0, 0xFFFFFFFF) if explicit
              else struct.pack("<HHI", 0x0040, 0xA730, 0xFFFFFFFF)) + inner_item \
        + struct.pack("<HHI", 0xFFFE, 0xE0DD, 0)
    item = struct.pack("<HHI", 0xFFFE, 0xE000, 0xFFFFFFFF) + _el(0x0008, 0x0104, b"LO", "anatomy", explicit) \
        + nested + struct.pack("<HHI", 0xFFFE, 0xE00D, 0)
    return head + item + struct.pack("<HHI", 0xFFFE, 0xE0DD, 0)


def write_slice(path, pixels, position, orientation=(1, 0, 0, 0, 1, 0), spacing=(1.0, 1.0),
                slope=1.0, intercept=-1024.0, series="1.2.826.0.1.3680043.2.1125.1", instance=1,
                explicit=True, modality="CT"):
    """``pixels`` (rows, cols) stored values (int16); the HU are
    ``pixels * slope + intercept``."""
    pixels = np.asarray(pixels, "<i2")
    ts = _EXPLICIT if explicit else _IMPLICIT
    num = lambda v: f"{v:.6g}"
    meta = (_el(0x0002, 0x0001, b"OB", b"\x00\x01", True) + _el(0x0002, 0x0002, b"UI", _CT_IMAGE, True)
            + _el(0x0002, 0x0003, b"UI", f"{series}.{instance}", True) + _el(0x0002, 0x0010, b"UI", ts, True))
    meta = _el(0x0002, 0x0000, b"UL", struct.pack("<I", len(meta)), True) + meta
    ds = b"".join([
        _el(0x0008, 0x0016, b"UI", _CT_IMAGE, explicit),
        _undefined_sequence(0x0008, 0x2218, explicit),        # Anatomic Region Sequence
        _el(0x0008, 0x0060, b"CS", modality, explicit),
        _el(0x0008, 0x103E, b"LO", "phantom", explicit),
        _el(0x0018, 0x0050, b"DS", num(1.0), explicit),
        _el(0x0020, 0x000E, b"UI", series, explicit),
        _el(0x0020, 0x0013, b"IS", str(instance), explicit),
        _el(0x0020, 0x0032, b"DS", "\\".join(num(v) for v in position), explicit),
        _el(0x0020, 0x0037, b"DS", "\\".join(num(v) for v in orientation), explicit),
        _el(0x0028, 0x0002, b"US", struct.pack("<H", 1), explicit),
        _el(0x0028, 0x0004, b"CS", "MONOCHROME2", explicit),
        _el(0x0028, 0x0010, b"US", struct.pack("<H", pixels.shape[0]), explicit),
        _el(0x0028, 0x0011, b"US", struct.pack("<H", pixels.shape[1]), explicit),
        _el(0x0028, 0x0030, b"DS", "\\".join(num(v) for v in spacing), explicit),
        _el(0x0028, 0x0100, b"US", struct.pack("<H", 16), explicit),
        _el(0x0028, 0x0101, b"US", struct.pack("<H", 16), explicit),
        _el(0x0028, 0x0103, b"US", struct.pack("<H", 1), explicit),
        _el(0x0028, 0x1052, b"DS", num(intercept), explicit),
        _el(0x0028, 0x1053, b"DS", num(slope), explicit),
        _el(0x7FE0, 0x0010, b"OW", pixels.tobytes(), explicit),
    ])
    with open(path, "wb") as fh:
        fh.write(b"\x00" * 128 + b"DICM" + meta + ds)
