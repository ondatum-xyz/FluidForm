"""3MF output: meshes with units and a colour per object (issue #309).

A 3MF file is a zip of XML parts. Unlike STL it carries its unit (here
millimetres), indexed vertices (about half the size of STL's triangle soup
before compression, far less after) and, through a ``basematerials`` group,
a named colour per object that slicers read as the part's material.

3MF's build platform is the XY plane with +Z up; FluidForm is Y-up, so
`write_3mf` turns the parts a quarter turn about X (+Y becomes +Z) unless
``z_up=False``. The zip entries carry a fixed date, so the same meshes
always give the same bytes (build records can check a rebuild).

Large models (over ``_PARALLEL_ROWS`` vertices and triangles) are deflated
on a thread pool: the model text is cut into blocks, each compressed on its
own (zlib releases the GIL) with the previous block's last 32 KiB as its
dictionary, and the pieces joined into one deflate stream. The file is the
same size to within a few hundred bytes and decompresses to the same text;
only the compressed bytes differ. ``zipfile`` can't take pre-compressed
data, so that path writes the zip itself, laid out as ``zipfile`` would.
"""

from __future__ import annotations

import io
import os
import struct
import zipfile
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from xml.sax.saxutils import quoteattr

import numpy as np

_CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
    '</Types>\n')
_RELS = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
    'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
    '</Relationships>\n')
_MODEL = "3D/3dmodel.model"
_DATE = (1980, 1, 1, 0, 0, 0)
_ROWS = 200_000                                  # vertices or triangles per formatting chunk
_PARALLEL_ROWS = 1_000_000                       # vertices + triangles above which deflate is parallel
_BLOCK = 8 << 20                                 # bytes of model text per parallel deflate block
_WINDOW = 32 << 10                               # deflate's window: each block's dictionary


def _hex(color) -> str:
    rgb = np.clip(np.round(np.asarray(color, np.float64)[:3] * 255), 0, 255).astype(int)
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def _rows(fmt: str, a: np.ndarray):
    """``fmt`` applied to each row of ``a``, in chunks of text."""
    for lo in range(0, len(a), _ROWS):
        chunk = a[lo:lo + _ROWS]
        # one % over the row template repeated: the same text as a % per row, 1.3-1.9x faster
        yield (fmt * len(chunk)) % tuple(chunk.ravel().tolist())


def _model_text(parts, z_up, name):
    """The 3D model part's XML, in pieces of text."""
    yield ('<?xml version="1.0" encoding="UTF-8"?>\n'
           '<model unit="millimeter" xml:lang="en-US" '
           'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
           f'<metadata name="Title">{_text(name)}</metadata>\n'
           '<metadata name="Application">FluidForm</metadata>\n<resources>\n'
           '<basematerials id="1">\n')
    for label, _, color in parts:
        yield f'<base name={quoteattr(str(label))} displaycolor="{_hex(color)}"/>\n'
    yield '</basematerials>\n'
    for k, (label, mesh, _) in enumerate(parts):
        v = np.asarray(mesh.vertices, np.float64)
        if z_up:
            v = np.c_[v[:, 0], -v[:, 2], v[:, 1]]      # +Y -> +Z, +Z -> -Y
        f = np.asarray(mesh.faces, np.int64)
        yield (f'<object id="{k + 2}" type="model" name={quoteattr(str(label))} '
               f'pid="1" pindex="{k}">\n<mesh>\n<vertices>\n')
        yield from _rows('<vertex x="%.6f" y="%.6f" z="%.6f"/>\n', v)
        yield '</vertices>\n<triangles>\n'
        yield from _rows('<triangle v1="%d" v2="%d" v3="%d"/>\n', f)
        yield '</triangles>\n</mesh>\n</object>\n'
    yield '</resources>\n<build>\n'
    for k in range(len(parts)):
        yield f'<item objectid="{k + 2}"/>\n'
    yield '</build>\n</model>\n'


def write_3mf(path, parts, z_up=True, name="FluidForm") -> str:
    """Write meshes to a 3MF file.

    Args:
        path: Output ``.3mf`` path.
        parts: ``(name, mesh, color)`` per object: ``mesh`` has ``vertices``
            (n, 3) and ``faces`` (m, 3), outward winding; ``color`` is RGB in 0-1.
        z_up: Turn FluidForm's Y-up to 3MF's Z-up (+Y becomes +Z).
        name: The model's title, in its metadata.

    Returns:
        The path written.
    """
    text = _model_text(parts, z_up, name)
    rows = sum(len(mesh.vertices) + len(mesh.faces) for _, mesh, _ in parts)
    if rows > _PARALLEL_ROWS and (os.cpu_count() or 1) > 1 and isinstance(path, (str, os.PathLike)):
        _write_zip_parallel(path, text)
        return str(path)
    info = zipfile.ZipInfo(_MODEL, _DATE)
    info.compress_type = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(path, "w") as zf:
        for entry, small in (("[Content_Types].xml", _CONTENT_TYPES), ("_rels/.rels", _RELS)):
            zi = zipfile.ZipInfo(entry, _DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, small)
        # force_zip64: the model is streamed, so its size isn't known up
        # front, and past 2 GiB (about 28 million triangles) a plain entry fails.
        with zf.open(info, "w", force_zip64=True) as raw:
            out = io.TextIOWrapper(raw, encoding="utf-8", newline="\n")
            for piece in text:
                out.write(piece)
            out.flush()
            out.detach()
    return str(path)


# --- parallel deflate --------------------------------------------------------

def _deflate_block(data: bytes, zdict: bytes | None, last: bool) -> bytes:
    """``data`` deflated on its own. A block that isn't ``last`` ends in a
    sync flush (byte-aligned, not marked final), so the pieces join into one
    stream; ``zdict``, the text just before it, keeps one long stream's ratio."""
    c = zlib.compressobj(zlib.Z_DEFAULT_COMPRESSION, zlib.DEFLATED, -15,
                         **({"zdict": zdict} if zdict else {}))
    return c.compress(data) + c.flush(zlib.Z_FINISH if last else zlib.Z_SYNC_FLUSH)


def _blocks(pieces, size):
    """The text pieces as UTF-8 blocks of about ``size`` bytes."""
    buf, n, any_out = [], 0, False
    for piece in pieces:
        b = piece.encode("utf-8")
        buf.append(b)
        n += len(b)
        if n >= size:
            yield b"".join(buf)
            buf, n, any_out = [], 0, True
    if buf or not any_out:
        yield b"".join(buf)


def _parallel_deflate(pieces, write, workers=None):
    """Deflate the text ``pieces`` in parallel blocks, passing one raw deflate
    stream to ``write`` in order. Returns ``(crc32, size, compressed size)``
    of the whole text. A text of one block comes out as one ``zlib`` call
    would write it."""
    workers = workers or min(os.cpu_count() or 1, 16)
    crc = size = csize = 0
    pending = deque()

    def drain(keep):
        nonlocal csize
        while len(pending) > keep:
            out = pending.popleft().result()
            csize += len(out)
            write(out)

    with ThreadPoolExecutor(workers) as pool:
        held = zdict = None                        # each block waits for the next, to know if it's last
        for block in _blocks(pieces, _BLOCK):
            crc = zlib.crc32(block, crc)
            size += len(block)
            if held is not None:
                pending.append(pool.submit(_deflate_block, held, zdict, False))
                zdict = held[-_WINDOW:]
                drain(2 * workers)                 # bounded memory: a few blocks in flight
            held = block
        pending.append(pool.submit(_deflate_block, held, zdict, True))
        drain(0)
    return crc, size, csize


def _zipinfo(name):
    zi = zipfile.ZipInfo(name, _DATE)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = 0o600 << 16                 # as zipfile writes it: ?rw-------
    return zi


def _write_zip_parallel(path, text):
    """The 3MF zip with the model deflated in parallel, laid out as
    ``zipfile`` lays out `write_3mf`'s simple path (the same headers, a
    ZIP64 local header on the model, ZIP64 central records when needed)."""
    infos = []
    with open(path, "wb") as fp:
        for entry, small in (("[Content_Types].xml", _CONTENT_TYPES), ("_rels/.rels", _RELS)):
            data = small.encode("utf-8")
            c = zlib.compressobj(zlib.Z_DEFAULT_COMPRESSION, zlib.DEFLATED, -15)
            comp = c.compress(data) + c.flush()
            zi = _zipinfo(entry)
            zi.CRC, zi.file_size, zi.compress_size = zlib.crc32(data), len(data), len(comp)
            zi.header_offset = fp.tell()
            fp.write(zi.FileHeader(False))
            fp.write(comp)
            infos.append(zi)
        zi = _zipinfo(_MODEL)
        zi.CRC = zi.file_size = zi.compress_size = 0
        zi.header_offset = fp.tell()
        fp.write(zi.FileHeader(True))              # sizes unknown yet: ZIP64 keeps room for any
        zi.CRC, zi.file_size, zi.compress_size = _parallel_deflate(text, fp.write)
        end = fp.tell()
        fp.seek(zi.header_offset)
        fp.write(zi.FileHeader(True))              # the same length, now with the sizes
        fp.seek(end)
        infos.append(zi)
        _write_central_directory(fp, infos)


def _write_central_directory(fp, infos):
    """Central directory and end records, as ``zipfile.ZipFile`` writes them."""
    limit = zipfile.ZIP64_LIMIT
    start = fp.tell()
    for zi in infos:
        dt = zi.date_time
        dosdate = (dt[0] - 1980) << 9 | dt[1] << 5 | dt[2]
        dostime = dt[3] << 11 | dt[4] << 5 | (dt[5] // 2)
        extra = []
        file_size, compress_size, offset = zi.file_size, zi.compress_size, zi.header_offset
        if file_size > limit or compress_size > limit:
            extra += [file_size, compress_size]
            file_size = compress_size = 0xFFFFFFFF
        if offset > limit:
            extra.append(offset)
            offset = 0xFFFFFFFF
        extra_data, min_version = b"", 0
        if extra:
            extra_data = struct.pack("<HH" + "Q" * len(extra), 1, 8 * len(extra), *extra)
            min_version = 45
        name = zi.filename.encode("ascii")
        fp.write(struct.pack("<4s4B4HL2L5H2L", b"PK\x01\x02",
                             max(min_version, zi.create_version), zi.create_system,
                             max(min_version, zi.extract_version), zi.reserved, zi.flag_bits,
                             zi.compress_type, dostime, dosdate, zi.CRC, compress_size, file_size,
                             len(name), len(extra_data), 0, 0, zi.internal_attr, zi.external_attr,
                             offset))
        fp.write(name)
        fp.write(extra_data)
    pos = fp.tell()
    count, size, offset = len(infos), pos - start, start
    if offset > limit or size > limit:
        fp.write(struct.pack("<4sQ2H2L4Q", b"PK\x06\x06", 44, 45, 45, 0, 0, count, count, size, offset))
        fp.write(struct.pack("<4sLQL", b"PK\x06\x07", 0, pos, 1))
        size, offset = min(size, 0xFFFFFFFF), min(offset, 0xFFFFFFFF)
    fp.write(struct.pack("<4s4H2LH", b"PK\x05\x06", 0, 0, count, count, size, offset, 0))


def _text(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def read_3mf(path):
    """The objects in a 3MF file this module wrote (or any core-spec one):
    a list of ``(name, vertices, faces, displaycolor)``, in the file's own
    (Z-up) frame. For tests and checks; slicers are the real readers."""
    import xml.etree.ElementTree as ET
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read("3D/3dmodel.model"))
    colors = [b.get("displaycolor") for b in root.iterfind("m:resources/m:basematerials/m:base", ns)]
    out = []
    for obj in root.iterfind("m:resources/m:object", ns):
        verts = np.array([[float(x.get(a)) for a in "xyz"] for x in obj.iterfind("m:mesh/m:vertices/m:vertex", ns)])
        tris = np.array([[int(t.get(a)) for a in ("v1", "v2", "v3")]
                         for t in obj.iterfind("m:mesh/m:triangles/m:triangle", ns)], np.int64)
        pindex = obj.get("pindex")
        out.append((obj.get("name"), verts, tris, colors[int(pindex)] if pindex is not None else None))
    return out, root.get("unit")
