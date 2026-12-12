"""3MF output: meshes with units and a colour per object (issue #309).

A 3MF file is a zip of XML parts. Unlike STL it carries its unit (here
millimetres), indexed vertices (about half the size of STL's triangle soup
before compression, far less after) and, through a ``basematerials`` group,
a named colour per object that slicers read as the part's material.

3MF's build platform is the XY plane with +Z up; FluidForm is Y-up, so
`write_3mf` turns the parts a quarter turn about X (+Y becomes +Z) unless
``z_up=False``. The zip entries carry a fixed date, so the same meshes
always give the same bytes (build records can check a rebuild).
"""

from __future__ import annotations

import io
import zipfile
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
_DATE = (1980, 1, 1, 0, 0, 0)
_ROWS = 200_000                                  # vertices or triangles per formatting chunk


def _hex(color) -> str:
    rgb = np.clip(np.round(np.asarray(color, np.float64)[:3] * 255), 0, 255).astype(int)
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def _rows(fmt: str, a: np.ndarray):
    """``fmt`` applied to each row of ``a``, in chunks of text."""
    for lo in range(0, len(a), _ROWS):
        chunk = a[lo:lo + _ROWS]
        # one % over the row template repeated: same text, ~1.3-1.9x faster
        yield (fmt * len(chunk)) % tuple(chunk.ravel().tolist())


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
    info = zipfile.ZipInfo("3D/3dmodel.model", _DATE)
    info.compress_type = zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(path, "w") as zf:
        for entry, text in (("[Content_Types].xml", _CONTENT_TYPES), ("_rels/.rels", _RELS)):
            zi = zipfile.ZipInfo(entry, _DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, text)
        # force_zip64: the model is streamed, so its size isn't known up
        # front, and past 2 GiB (about 28 million triangles) a plain entry fails.
        with zf.open(info, "w", force_zip64=True) as raw:
            out = io.TextIOWrapper(raw, encoding="utf-8", newline="\n")
            out.write('<?xml version="1.0" encoding="UTF-8"?>\n'
                      '<model unit="millimeter" xml:lang="en-US" '
                      'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
                      f'<metadata name="Title">{_text(name)}</metadata>\n'
                      '<metadata name="Application">FluidForm</metadata>\n<resources>\n'
                      '<basematerials id="1">\n')
            for label, _, color in parts:
                out.write(f'<base name={quoteattr(str(label))} displaycolor="{_hex(color)}"/>\n')
            out.write('</basematerials>\n')
            for k, (label, mesh, _) in enumerate(parts):
                v = np.asarray(mesh.vertices, np.float64)
                if z_up:
                    v = np.c_[v[:, 0], -v[:, 2], v[:, 1]]      # +Y -> +Z, +Z -> -Y
                f = np.asarray(mesh.faces, np.int64)
                out.write(f'<object id="{k + 2}" type="model" name={quoteattr(str(label))} '
                          f'pid="1" pindex="{k}">\n<mesh>\n<vertices>\n')
                for text in _rows('<vertex x="%.6f" y="%.6f" z="%.6f"/>\n', v):
                    out.write(text)
                out.write('</vertices>\n<triangles>\n')
                for text in _rows('<triangle v1="%d" v2="%d" v3="%d"/>\n', f):
                    out.write(text)
                out.write('</triangles>\n</mesh>\n</object>\n')
            out.write('</resources>\n<build>\n')
            for k in range(len(parts)):
                out.write(f'<item objectid="{k + 2}"/>\n')
            out.write('</build>\n</model>\n')
            out.flush()
            out.detach()
    return str(path)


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
