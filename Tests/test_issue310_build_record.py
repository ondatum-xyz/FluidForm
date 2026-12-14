#!/usr/bin/env python3
"""
test_issue310_build_record.py — build records beside every export (issue #310)
==============================================================================
B1  STL with record=True: <file>.build.json beside it with the software,
    export settings, scene, file hash and mesh statistics; verify and
    rebuild both match
B2  A changed file fails verify (rebuild, from the scene, still matches)
B3  Multi-material STL: one record for every file; rebuild matches
B4  STEP, analytic and tessellated: rebuild matches, and the hash leaves out
    the FILE_NAME line (the same scene written to two paths hashes alike)
B5  What a record can't rebuild: a CustomSDF (scene files can't store
    one) and a grid edit are named, the record says rebuildable False, rebuild raises
B6  record=False writes nothing; record="path" writes there, and verify and
    the command line find the files from there; no absolute paths stored
B6b printed_only=True with an unprinted object: the record rebuilds the
    same file (scene files keep the printed flag)
B7  The command line: verify 0 on a match, 1 on a mismatch, 2 on bad usage
B8  geometry_sha256 follows the geometry, not the camera

Run:
    python Tests/run_tests.py issue310
    python Tests/test_issue310_build_record.py
"""

import json
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from fluidform import Box, Camera, CustomSDF, Gyroid, MarchingCubes, Scene, Sphere  # noqa: E402
from fluidform import build_record as br  # noqa: E402

PASS, FAIL = "PASS", "FAIL"
_failures = []
TMP = Path(tempfile.mkdtemp(prefix="build_record_"))


def _assert(cond, label, detail=""):
    if cond:
        print(f"  {PASS}  {label}" + (f"  ({detail})" if detail else ""))
    else:
        _failures.append(label)
        print(f"  {FAIL}  {label}" + (f": {detail}" if detail else ""))


def _scene(**kw):
    part = Box(center=(0, 5, 0), bounds=(5, 5, 5)).intersection(Gyroid(period=4, thickness=0.6), k=0)
    return Scene(headless=True, objects=[part, Sphere(center=(12, 5, 0), radius=3, color=(1, 0, 0))], **kw)


def test_stl():
    print("\nB1  STL with a record")
    path = TMP / "part.stl"
    MarchingCubes.export_sdf_to_stl(_scene(), str(path), resolution=48, record=True)
    rec_path = TMP / "part.stl.build.json"
    _assert(rec_path.exists(), "record written beside the file")
    rec = json.loads(rec_path.read_text())
    _assert(rec["format"] == br.FORMAT and rec["software"]["fluidform"], "format and FluidForm version")
    _assert(rec["export"] == {"kind": "stl", "file": "part.stl", "resolution": 48, "printed_only": False},
            "export settings", str(rec["export"]))
    f = rec["files"][0]
    _assert(f["sha256"] == br.content_sha256(path) and f["bytes"] == path.stat().st_size, "file hash and size")
    m = f["mesh"]
    _assert(m["triangles"] > 0 and m["volume"] > 0 and m["watertight"], "mesh statistics",
            f"{m['triangles']} triangles, {m['volume']:.0f} mm^3")
    _assert(rec["rebuildable"] and len(rec["scene"]["objects"]) == 2, "rebuildable, with the scene")
    _assert(br.verify(rec_path).ok, "verify matches")
    _assert(br.rebuild(rec_path).ok, "rebuild matches")


def test_tampered():
    print("\nB2  A changed file")
    path = TMP / "part.stl"
    data = bytearray(path.read_bytes())
    data[-10] ^= 0xFF
    path.write_bytes(bytes(data))
    rec_path = TMP / "part.stl.build.json"
    _assert(not br.verify(rec_path).ok, "verify fails")
    _assert(br.rebuild(rec_path).ok, "rebuild from the scene still matches the record")


def test_multi():
    print("\nB3  Multi-material STL")
    files = MarchingCubes.export_multi_material_stl(_scene(), str(TMP / "multi"), resolution=40, record=True)
    rec = json.loads((TMP / "multi.build.json").read_text())
    _assert(len(files) == 2 and [f["name"] for f in rec["files"]] == [Path(p).name for p in files],
            "one record for every file", str([f["name"] for f in rec["files"]]))
    _assert(br.rebuild(TMP / "multi.build.json").ok, "rebuild matches")


def test_step():
    print("\nB4  STEP")
    simple = Scene(headless=True, objects=[Box(center=(0, 0, 0), bounds=(1, 2, 3))])
    simple.export_step(str(TMP / "a.step"), record=True)
    _assert(br.rebuild(TMP / "a.step.build.json").ok, "analytic STEP: rebuild matches")
    _scene().export_step(str(TMP / "t.step"), resolution=32, record=True)
    _assert(br.rebuild(TMP / "t.step.build.json").ok, "tessellated STEP: rebuild matches")
    simple.export_step(str(TMP / "elsewhere.step"))
    _assert(br.content_sha256(TMP / "a.step") == br.content_sha256(TMP / "elsewhere.step"),
            "the hash leaves out FILE_NAME (time and path)")


class Ball(CustomSDF):
    WGSL = "return length(p) - k[0];"
    LIPSCHITZ = 1.0

    def __init__(self, radius, **kw):
        super().__init__(**kw)
        self.radius = radius

    def sdf_params(self):
        return (self.radius,)

    def sdf_numpy(self, p, k):
        return np.linalg.norm(p, axis=1) - k[0]

    def sdf_bounds(self):
        return (-self.radius,) * 3, (self.radius,) * 3


def test_not_rebuildable():
    print("\nB5  What a record can't rebuild")
    odd = Ball(2.0, center=(0, 0, 0), name="Odd sphere")
    scene = Scene(headless=True, objects=[Box(center=(0, 0, 0), bounds=(3, 3, 3)), odd])
    rec = br.make_record(scene, [], {"kind": "stl", "file": "x.stl", "resolution": 32})
    _assert(not rec["rebuildable"] and any("Odd sphere" in r for r in rec["not_rebuildable_because"]),
            "a CustomSDF is named", str(rec["not_rebuildable_because"]))
    try:
        br.rebuild(rec)
        _assert(False, "rebuild raises ValueError")
    except ValueError as e:
        _assert("Odd sphere" in str(e), "rebuild raises ValueError naming it")
    edited = Scene(headless=True, objects=[Box(center=(0, 0, 0), bounds=(3, 3, 3))])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        edited.offset(0.5)
    rec = br.make_record(edited, [], {"kind": "stl", "file": "x.stl", "resolution": 32})
    _assert(not rec["rebuildable"] and any("grid edits" in r for r in rec["not_rebuildable_because"]),
            "a grid edit is named", str(rec["not_rebuildable_because"]))


def test_switch():
    print("\nB6  record=False and record=path")
    MarchingCubes.export_sdf_to_stl(_scene(), str(TMP / "plain.stl"), resolution=24)
    _assert(not (TMP / "plain.stl.build.json").exists(), "record=False writes nothing")
    custom = TMP / "records" / "custom.json"
    MarchingCubes.export_sdf_to_stl(_scene(), str(TMP / "plain.stl"), resolution=24, record=str(custom))
    _assert(custom.exists(), "record=path writes there")
    rec = json.loads(custom.read_text())
    _assert(rec["files"][0]["path"] == "../plain.stl", "the file is stored relative to the record",
            rec["files"][0]["path"])
    _assert(br.verify(custom).ok, "verify finds the file from a record written elsewhere")
    run = subprocess.run([sys.executable, "-m", "fluidform.build_record", "verify", str(custom)],
                         cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT))
    _assert(run.returncode == 0, "the command line too", run.stdout[-200:])
    _assert(br.rebuild(custom).ok, "rebuild matches")
    sub = TMP / "nested"
    sub.mkdir(exist_ok=True)
    MarchingCubes.export_multi_material_stl(_scene(), str(sub / "multi"), resolution=24, record=True)
    text = (sub / "multi.build.json").read_text()
    rec = json.loads(text)
    _assert(rec["export"]["base"] == "multi" and str(TMP) not in text and str(TMP.resolve()) not in text,
            "no absolute path in the record", rec["export"]["base"])
    _assert(br.verify(sub / "multi.build.json").ok, "multi-material: verify matches")


def test_printed_only():
    print("\nB6b printed_only with an unprinted object")
    scene = _scene()
    scene.objects[1].printed = False
    path = TMP / "printed.stl"
    MarchingCubes.export_sdf_to_stl(scene, str(path), resolution=40, printed_only=True, record=True)
    rec_path = TMP / "printed.stl.build.json"
    rec = json.loads(rec_path.read_text())
    _assert(rec["rebuildable"] and rec["scene"]["objects"][1].get("printed") is False,
            "the record keeps the printed flag")
    _assert(br.verify(rec_path).ok, "verify matches")
    _assert(br.rebuild(rec_path).ok, "rebuild matches byte for byte (the sphere left out again)")


def test_cli():
    print("\nB7  The command line")
    run = lambda *a: subprocess.run([sys.executable, "-m", "fluidform.build_record", *a],  # noqa: E731
                                    cwd=ROOT, capture_output=True, text=True,
                                    env=dict(os.environ, PYTHONPATH=ROOT)).returncode
    _assert(run("verify", str(TMP / "a.step.build.json")) == 0, "verify: 0 on a match")
    _assert(run("verify", str(TMP / "part.stl.build.json")) == 1, "verify: 1 on a mismatch (B2's file)")
    _assert(run("frobnicate") == 2, "bad usage: 2")


def test_geometry_hash():
    print("\nB8  The geometry hash")
    a = br.make_record(_scene(), [], {"kind": "stl"})
    b = br.make_record(_scene(camera=Camera(pos=(50, 50, 50), target=(0, 0, 0))), [], {"kind": "stl"})
    moved = _scene()
    moved.objects[1].center = (13, 5, 0)
    c = br.make_record(moved, [], {"kind": "stl"})
    _assert(a["geometry_sha256"] == b["geometry_sha256"], "same geometry, another camera: same hash")
    _assert(a["geometry_sha256"] != c["geometry_sha256"], "a moved sphere: a different hash")


if __name__ == "__main__":
    for t in (test_stl, test_tampered, test_multi, test_step, test_not_rebuildable, test_switch,
              test_printed_only, test_cli, test_geometry_hash):
        t()
    print()
    if _failures:
        print(f"{len(_failures)} failure(s)")
        sys.exit(1)
    print("all passed")
