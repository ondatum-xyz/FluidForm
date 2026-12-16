"""Build records: what made an exported part, and a way to make it again (issue #310).

Every export path (``MarchingCubes.export_sdf_to_stl``,
``MarchingCubes.export_multi_material_stl``, ``MarchingCubes.export_3mf``,
``Scene.export_step``) takes
``record=True`` and then writes a JSON build record beside its files:

* the software: FluidForm's version and git commit (with a flag when the
  checkout had uncommitted changes), Python, the platform and the numeric
  libraries;
* the scene, in the scene-file format (`scene_io`), and a hash of its geometry;
* the export settings;
* each file's SHA-256, size and, for meshes, triangle count, volume, area,
  bounding box and whether it is watertight;
* whether the record can rebuild the part, and if not, why (an object scene
  files can't store, or grid edits, which live only in the baked grid).

`rebuild` regenerates the files from a record and compares their hashes;
`verify` checks files on disk against a record. From a shell::

    python -m fluidform.build_record rebuild part.stl.build.json
    python -m fluidform.build_record verify part.stl.build.json

A STEP file's ``FILE_NAME`` header line holds the write time and path, so
STEP hashes leave that line out.
"""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Optional

__all__ = ["make_record", "write_record", "record_export", "verify", "rebuild",
           "CheckResult", "FileCheck", "content_sha256", "software"]

FORMAT = "fluidform-build-record/1"
SUFFIX = ".build.json"


# ── Hashes ──────────────────────────────────────────────────────────────────

def content_sha256(path) -> str:
    """SHA-256 of a file's content; for STEP files without the ``FILE_NAME``
    header line, which holds the write time and path."""
    path = Path(path)
    data = path.read_bytes()
    if path.suffix.lower() in (".step", ".stp"):
        data = b"".join(line for line in data.splitlines(keepends=True)
                        if not line.lstrip().startswith(b"FILE_NAME("))
    return hashlib.sha256(data).hexdigest()


def _canonical_sha256(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ── What went into it ───────────────────────────────────────────────────────

def _git(root: Path):
    """(commit, dirty) of the checkout FluidForm runs from, or (None, None)."""
    if not (root / ".git").exists():
        return None, None
    try:
        run = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True,  # noqa: E731
                                        text=True, timeout=10, check=True).stdout.strip()
        return run("rev-parse", "HEAD"), bool(run("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError):
        return None, None


def software() -> dict:
    """FluidForm's version and commit, Python, the platform and the libraries
    an export depends on."""
    from . import __version__
    commit, dirty = _git(Path(__file__).resolve().parent.parent)
    libs = {}
    for name in ("numpy", "scipy", "skimage", "trimesh", "wgpu"):
        try:
            libs[name] = getattr(__import__(name), "__version__", "unknown")
        except ImportError:
            pass
    return {"fluidform": __version__, "git_commit": commit, "git_dirty": dirty,
            "python": platform.python_version(), "platform": platform.platform(), "libraries": libs}


def _mesh_stats(path) -> Optional[dict]:
    suffix = Path(path).suffix.lower()
    if suffix not in (".stl", ".3mf"):
        return None
    import trimesh
    if suffix == ".3mf":
        from .threemf import read_3mf
        objects, _ = read_3mf(path)
        mesh = trimesh.util.concatenate([trimesh.Trimesh(v, f, process=False) for _, v, f, _ in objects])
        mesh.merge_vertices()
    else:
        mesh = trimesh.load(str(path), force="mesh")
    lo, hi = mesh.bounds
    return {"triangles": int(len(mesh.faces)), "vertices": int(len(mesh.vertices)),
            "volume": float(mesh.volume), "area": float(mesh.area),
            "bbox_min": [float(v) for v in lo], "bbox_max": [float(v) for v in hi],
            "watertight": bool(mesh.is_watertight)}


def _not_rebuildable(scene) -> list:
    """Why the scene file can't reproduce the scene (empty if it can)."""
    from .scene_io import _unsavable_reason
    reasons = []
    for obj in scene.objects:
        why = _unsavable_reason(obj)
        if why is not None:
            name = getattr(obj, "name", None) or obj.__class__.__name__
            reasons.append(f"{name}: {why}")
    edits = list(dict.fromkeys(getattr(scene, "_grid_edits", []) or []))
    if edits:
        reasons.append(f"grid edits ({', '.join(edits)}) live only in the baked grid")
    return reasons


def _relative_path(f, record_path) -> str:
    """``f`` relative to the folder the record is written to (POSIX
    separators), or just its name when there's no record path or no
    relative path to it (another drive)."""
    if record_path is None:
        return Path(f).name
    try:
        return Path(os.path.relpath(Path(f).resolve(), Path(record_path).resolve().parent)).as_posix()
    except ValueError:
        return Path(f).name


def make_record(scene, files, export: dict, record_path=None) -> dict:
    """The build record for ``files`` just exported from ``scene`` with the
    settings in ``export`` (``kind`` plus that export's arguments).

    Each file is stored by name and, as ``path``, relative to the folder of
    ``record_path`` (where the record will be written), so `verify` finds
    the files wherever the record sits and the record holds no absolute
    paths."""
    from .scene_io import scene_to_dict
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # skipped objects are named below instead
        scene_dict = scene_to_dict(scene)
    reasons = _not_rebuildable(scene)
    geometry = {k: scene_dict.get(k) for k in ("objects", "build_volume")}
    return {
        "format": FORMAT,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "software": software(),
        "export": dict(export),
        "files": [{"name": Path(f).name, "path": _relative_path(f, record_path),
                   "bytes": Path(f).stat().st_size, "sha256": content_sha256(f),
                   "mesh": _mesh_stats(f)} for f in files],
        "rebuildable": not reasons,
        "not_rebuildable_because": reasons,
        "geometry_sha256": _canonical_sha256(geometry),
        "scene": scene_dict,
    }


def write_record(record: dict, path) -> str:
    """Write ``record`` as JSON to ``path``; returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    return str(path)


def record_export(scene, files, export: dict, record) -> Optional[str]:
    """What the export functions call: write the record for ``files`` when
    ``record`` is True (beside the first file, ``<file>.build.json``, or
    ``<base>.build.json`` in the same folder for a multi-file export, whose
    ``export["base"]`` is the base file name) or a path."""
    if not record or not files:
        return None
    if record is True:
        first = Path(files[0])
        path = (first.parent / (Path(export["base"]).name + SUFFIX)) if "base" in export else Path(str(first) + SUFFIX)
    else:
        path = Path(record)
    return write_record(make_record(scene, files, export, record_path=path), path)


# ── Checking ────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class FileCheck:
    """One file's recorded hash against the hash found."""
    name: str
    expected: str
    found: Optional[str]

    @property
    def match(self) -> bool:
        return self.found == self.expected


@dataclasses.dataclass
class CheckResult:
    """The result of `rebuild` or `verify`."""
    files: list

    @property
    def ok(self) -> bool:
        """True when every file matches its record."""
        return bool(self.files) and all(f.match for f in self.files)

    def print_summary(self):
        for f in self.files:
            print(f"  {'✓' if f.match else '✗'} {f.name}" + ("" if f.match else
                  f"  expected {f.expected[:12]}…, found {(f.found or 'missing')[:12]}…"))
        print("  all files match" if self.ok else "  MISMATCH")


def _load(record_or_path) -> tuple:
    if isinstance(record_or_path, dict):
        return record_or_path, None
    path = Path(record_or_path)
    return json.loads(path.read_text()), path.parent


def verify(record_or_path, directory=None) -> CheckResult:
    """Check the files a record names against their recorded hashes.

    The files are looked for where the record says, relative to the
    record's own folder (so a record written away from its files still
    finds them), or by name in ``directory`` when one is given."""
    record, here = _load(record_or_path)
    checks = []
    for f in record["files"]:
        if directory is not None:
            p = Path(directory) / f["name"]
        else:
            p = Path(here or ".") / f.get("path", f["name"])
        checks.append(FileCheck(f["name"], f["sha256"], content_sha256(p) if p.exists() else None))
    return CheckResult(checks)


def _export(scene, export: dict, directory: Path) -> list:
    from .mesh_simplify import grid_simplifier, stopping
    made_with = export.get("simplifier")
    if made_with:
        if grid_simplifier() != made_with:
            raise ValueError(f"this record's mesh was simplified by {made_with}; here it is "
                             f"{grid_simplifier() or 'the Python simplifier'}, which gives a different mesh")
        return _export_files(scene, export, directory)
    # Records with a tolerance from before simplify_min_fraction was kept were
    # made with 0.002, the default then.
    with stopping(export.get("simplify_min_fraction", 0.002)):
        return _export_files(scene, export, directory)


def _export_files(scene, export: dict, directory: Path) -> list:
    from .marching_cubes import MarchingCubes
    kind = export["kind"]
    mesh = {"tolerance": export.get("tolerance"), "voxel": export.get("voxel")}
    if kind == "stl":
        path = directory / export["file"]
        MarchingCubes.export_sdf_to_stl(scene, str(path), resolution=export["resolution"],
                                        printed_only=export.get("printed_only", False), **mesh)
        return [path]
    if kind == "stl-multi":
        base = directory / Path(export["base"]).name
        return [Path(p) for p in MarchingCubes.export_multi_material_stl(
            scene, str(base), resolution=export["resolution"],
            printed_only=export.get("printed_only", False), **mesh)]
    if kind == "3mf":
        path = directory / export["file"]
        MarchingCubes.export_3mf(scene, str(path), resolution=export["resolution"],
                                 printed_only=export.get("printed_only", False),
                                 z_up=export.get("z_up", True), **mesh)
        return [path]
    if kind == "step":
        path = directory / export["file"]
        scene.export_step(str(path), resolution=export["resolution"], analytic=export.get("analytic"), **mesh)
        return [path]
    raise ValueError(f"unknown export kind {kind!r}")


def rebuild(record_or_path, out_dir=None) -> CheckResult:
    """Rebuild the files from a record's scene and settings (into ``out_dir``,
    or a temporary folder) and compare them with the recorded hashes.

    Raises:
        ValueError: The record says it can't rebuild the part, and why.
    """
    from .scene_io import scene_from_dict
    record, _ = _load(record_or_path)
    if not record.get("rebuildable", False):
        raise ValueError("this record can't rebuild its part: "
                         + "; ".join(record.get("not_rebuildable_because", [])))
    scene = scene_from_dict(record["scene"], headless=True)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(out_dir) if out_dir else Path(tmp)
        directory.mkdir(parents=True, exist_ok=True)
        made = {p.name: content_sha256(p) for p in _export(scene, record["export"], directory)}
    return CheckResult([FileCheck(f["name"], f["sha256"], made.get(f["name"])) for f in record["files"]])


def _main(argv) -> int:
    if len(argv) != 2 or argv[0] not in ("rebuild", "verify"):
        print("usage: python -m fluidform.build_record (rebuild|verify) RECORD.build.json")
        return 2
    try:
        result = (rebuild if argv[0] == "rebuild" else verify)(argv[1])
    except ValueError as e:
        print(f"  {e}")
        return 1
    result.print_summary()
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
