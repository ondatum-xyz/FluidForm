#!/usr/bin/env python3
"""
test_mesh_writers.py — the fast 3MF and STL writers
===================================================
W1  3MF text: the one-% row template gives the same model text as a % per row
W2  3MF parallel deflate, one block: the same bytes as the zipfile path
W3  3MF parallel deflate, many blocks: a valid zip (testzip), the same model
    text, the same objects back, about the same size; CRC and sizes right
W4  ZIP64 records: with zipfile's ZIP64 limit lowered, the hand-written
    central directory and end records match zipfile's byte for byte
W5  STL: the same bytes as trimesh's export, over several chunks, with
    degenerate faces; export_sdf_to_stl too; other extensions still go
    through trimesh

Run:
    python Tests/run_tests.py mesh_writers
    python Tests/test_mesh_writers.py
"""

import os
import sys
import tempfile
import warnings
import zipfile
import zlib
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import trimesh  # noqa: E402

from fluidform import Box, Gyroid, MarchingCubes, Scene, Sphere  # noqa: E402
from fluidform import marching_cubes as mc  # noqa: E402
from fluidform import threemf  # noqa: E402

PASS, FAIL = "PASS", "FAIL"
_failures = []
TMP = Path(tempfile.mkdtemp(prefix="mesh_writers_"))
warnings.simplefilter("ignore", RuntimeWarning)


def _assert(cond, label, detail=""):
    if cond:
        print(f"  {PASS}  {label}" + (f"  ({detail})" if detail else ""))
    else:
        _failures.append(label)
        print(f"  {FAIL}  {label}" + (f": {detail}" if detail else ""))


class _Patched:
    """Set module attributes for a ``with`` block."""
    def __init__(self, mod, **values):
        self.mod, self.values = mod, values

    def __enter__(self):
        self.old = {k: getattr(self.mod, k) for k in self.values}
        for k, v in self.values.items():
            setattr(self.mod, k, v)

    def __exit__(self, *exc):
        for k, v in self.old.items():
            setattr(self.mod, k, v)


_MESHES = None


def _parts():
    """A gyroid lattice and a ball: two objects, about 60k triangles."""
    global _MESHES
    if _MESHES is None:
        lattice = Box(center=(0, 5, 0), bounds=(5, 5, 5)).intersection(Gyroid(period=4, thickness=0.6), k=0)
        a = MarchingCubes.mesh_scene(Scene(headless=True, objects=[lattice]), 64)
        b = MarchingCubes.mesh_scene(Scene(headless=True, objects=[Sphere(center=(14, 5, 0), radius=3)]), 32)
        _MESHES = [("Lattice <cube> & co", a, (0.2, 0.5, 0.8)), ("Ball", b, (1, 0, 0))]
    return _MESHES


def _write(name, simple=False, block=None):
    path = TMP / name
    rows = 10 ** 15 if simple else 0
    with _Patched(threemf, _PARALLEL_ROWS=rows, _BLOCK=block or threemf._BLOCK):
        threemf.write_3mf(path, _parts(), name="Writers & co")
    return path


def _model(path):
    with zipfile.ZipFile(path) as zf:
        return zf.read("3D/3dmodel.model").decode("utf-8")


def test_text():
    print("\nW1  3MF text template")
    rng = np.random.default_rng(1)
    v = rng.normal(0, 30, (1000, 3))
    f = rng.integers(0, 1000, (1500, 3))
    for fmt, a in (('<vertex x="%.6f" y="%.6f" z="%.6f"/>\n', v), ('<triangle v1="%d" v2="%d" v3="%d"/>\n', f)):
        per_row = "".join(fmt % tuple(r) for r in a.tolist())
        with _Patched(threemf, _ROWS=333):
            template = "".join(threemf._rows(fmt, a))
        _assert(template == per_row, f"the same text as a % per row ({fmt.split()[0][1:]})")


def test_one_block():
    print("\nW2  parallel deflate, one block")
    simple = _write("simple.3mf", simple=True)
    one = _write("one.3mf", block=1 << 40)
    _assert(simple.read_bytes() == one.read_bytes(), "the same bytes as the zipfile path",
            f"{simple.stat().st_size} vs {one.stat().st_size} bytes")


def test_many_blocks():
    print("\nW3  parallel deflate, many blocks")
    simple = _write("simple.3mf", simple=True)
    many = _write("many.3mf", block=64 << 10)
    with zipfile.ZipFile(many) as zf:
        _assert(zf.testzip() is None, "testzip: every CRC checks")
        names = [i.filename for i in zf.infolist()]
    with zipfile.ZipFile(simple) as zf:
        _assert(names == [i.filename for i in zf.infolist()], "the same entries, in order", str(names))
    text = _model(simple)
    _assert(_model(many) == text, "the same model text", f"{len(text):,} bytes")
    (a, unit_a), (b, unit_b) = threemf.read_3mf(simple), threemf.read_3mf(many)
    same = unit_a == unit_b and len(a) == len(b) and all(
        x[0] == y[0] and x[3] == y[3] and np.array_equal(x[1], y[1]) and np.array_equal(x[2], y[2])
        for x, y in zip(a, b))
    _assert(same, "read_3mf gives the same objects")
    ratio = many.stat().st_size / simple.stat().st_size
    _assert(abs(ratio - 1) < 0.01, "about the same size", f"{ratio:.4f}x")
    chunks = []
    pieces = [text[i:i + 10_000] for i in range(0, len(text), 10_000)]
    with _Patched(threemf, _BLOCK=50_000):
        crc, size, csize = threemf._parallel_deflate(pieces, chunks.append, workers=3)
    data = text.encode("utf-8")
    stream = b"".join(chunks)
    _assert(zlib.decompress(stream, -15) == data and crc == zlib.crc32(data) and size == len(data)
            and csize == len(stream), "the stream, CRC and sizes are right")


def test_zip64():
    print("\nW4  ZIP64 records")
    with _Patched(zipfile, ZIP64_LIMIT=700):
        simple = _write("simple64.3mf", simple=True)
        one = _write("one64.3mf", block=1 << 40)
    _assert(simple.read_bytes() == one.read_bytes(), "with ZIP64 central and end records: the same bytes as zipfile")
    with zipfile.ZipFile(one) as zf:
        _assert(zf.testzip() is None and zf.read("3D/3dmodel.model").decode() == _model(_write("s.3mf", simple=True)),
                "and zipfile reads it back")


def test_stl():
    print("\nW5  STL")
    _, mesh, _ = _parts()[0]
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.faces)
    # degenerate faces: repeated vertices, and three in a line
    line = len(v) + np.arange(3)
    v = np.vstack([v, [[0, 0, 0], [1, 1, 1], [2, 2, 2]]])
    f = np.vstack([f, [[0, 0, 1], [2, 2, 2], line]])
    m = trimesh.Trimesh(v, f, process=False)
    m.export(TMP / "ref.stl")
    with _Patched(mc, _STL_CHUNK=7_919):
        mc._write_stl(trimesh.Trimesh(v, f, process=False), TMP / "new.stl")
    _assert((TMP / "ref.stl").read_bytes() == (TMP / "new.stl").read_bytes(),
            "the same bytes as trimesh, over several chunks, with degenerate faces", f"{len(f):,} faces")
    mc._write_stl(trimesh.Trimesh(v[:3], [[0, 1, 2]], process=False), TMP / "one.stl")
    trimesh.Trimesh(v[:3], [[0, 1, 2]], process=False).export(TMP / "one_ref.stl")
    _assert((TMP / "one.stl").read_bytes() == (TMP / "one_ref.stl").read_bytes(), "and for one face")
    sc = Scene(headless=True, objects=[Sphere(center=(0, 0, 0), radius=3)])
    out = MarchingCubes.export_sdf_to_stl(sc, str(TMP / "sphere.stl"), resolution=48)
    out.export(TMP / "sphere_ref.stl")
    _assert((TMP / "sphere.stl").read_bytes() == (TMP / "sphere_ref.stl").read_bytes(),
            "export_sdf_to_stl: the same bytes as trimesh")
    MarchingCubes.export_sdf_to_stl(sc, str(TMP / "sphere.obj"), resolution=32)
    _assert((TMP / "sphere.obj").read_text().lstrip().startswith(("#", "v ", "o ")),
            "another extension is still written by trimesh, by its extension")


if __name__ == "__main__":
    for t in (test_text, test_one_block, test_many_blocks, test_zip64, test_stl):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
