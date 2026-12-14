#!/usr/bin/env python3
"""
test_issue99_grid_edit_export.py — Issue #99: grid edits are exported
==========================================================================
Scene.shell/offset/bool_*/filters only change the baked sdf_grid. The
exports evaluated the objects, so they wrote the part from before the
edits, and the Voxelizer's sync_objects_to_gpu() marked the grid for a
rebake that threw the edits away for rendering too.

1  A shelled 10 mm cube exports as a shell: STL with an outer and an inner
   surface (about twice the area), its volume the wall's; the edits
   survive the export
2  The Voxelizer fills from the edited grid (voxel volume ≈ the wall's)
   and leaves the edits in place (no sync, grid not dirty)
3  A growing offset refits the grid with room for it: offset(+2) exports
   the full rounded box, not one clipped at the grid's edge, with no
   warning; a second growth past the room left warns that it's clipped
4  Multi-material STL shares the edited grid out by nearest material
   group: each shelled cube comes out as its own shell
5  printed_only() with edits pending leaves the objects alone (warns, the
   grid isn't marked dirty)
6  export_step with edits pending takes the tessellated path by default
7  The renderer draws the edits whether they were made before or after its
   first frame; ray_cast and render_image see them and leave them in place

Run:
    python Tests/run_tests.py issue99_grid_edit_export
    python Tests/test_issue99_grid_edit_export.py
"""

import atexit
import contextlib
import io
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import trimesh

from fluidform.geometry_object import Material
from fluidform.vec import vec3
from fluidform.marching_cubes import MarchingCubes
from fluidform.primitives import Box
from fluidform.scene_renderer import Scene
from fluidform.voxelizer import SceneVoxelizer
import logging


# FluidForm reports through logging; route it to whatever sys.stdout is at
# emit time so the redirect_stdout captures below see it.
class _StdoutHandler(logging.StreamHandler):
    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, _):
        pass


logging.getLogger("fluidform").addHandler(_StdoutHandler())
logging.getLogger("fluidform").setLevel(logging.INFO)

PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"
_failures = 0
_TMP = tempfile.mkdtemp()
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)   # the STEP export alone is ~200 MB
RES = 64  # export samples along the longest side


def _assert(cond, label, detail=""):
    global _failures
    if cond:
        print(f"  {PASS} {label}")
    else:
        _failures += 1
        print(f"  {FAIL} {label}  {detail}")


def _close(value, want, rel):
    return abs(value - want) <= rel * want


def _cube(center=(0.0, 0.0, 0.0), color=None):
    box = Box(center=vec3(list(center)), bounds=vec3([5.0, 5.0, 5.0]))  # 10 mm cube
    if color is not None:
        box.material = Material(color=vec3(list(color)))
    return box


def _stl(scene, name):
    return MarchingCubes.export_sdf_to_stl(scene, os.path.join(_TMP, name), resolution=RES)


def _captured(fn):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn()
    sys.stdout.write(buf.getvalue())
    return result, buf.getvalue()


# A shell of wall t centred on the cube's faces: outside, the cube offset by
# t/2 (rounded edges); inside, a sharp cube of side 10 - t.
WALL = 1.0
OUTER_VOL = 10.0 ** 3 + 6 * 100.0 * 0.5 + 12 * 10.0 * np.pi * 0.25 / 4 + 4.0 / 3.0 * np.pi * 0.125
SHELL_VOL = OUTER_VOL - (10.0 - WALL) ** 3                      # ≈ 595
OUTER_AREA = 600.0 + 12 * 10.0 * (np.pi * 0.5 / 2) + 4 * np.pi * 0.25
SHELL_AREA = OUTER_AREA + 6 * (10.0 - WALL) ** 2                # ≈ 1183, solid 600

SHELLED = Scene(name="test_issue99_shell", headless=True, objects=[_cube()])


def test_shell_stl():
    print("\n1  A shelled cube exports as a shell")
    solid = _stl(SHELLED, "solid.stl")
    _assert(solid is not None and _close(solid.area, 600.0, 0.03), "before: the solid cube (area 600)",
            f"{None if solid is None else solid.area:.1f}")
    SHELLED.shell(WALL)
    mesh = _stl(SHELLED, "shell.stl")
    _assert(mesh is not None, "a mesh is written")
    if mesh is None:
        return
    _assert(_close(mesh.area, SHELL_AREA, 0.04), f"outer + inner surface, area ≈ {SHELL_AREA:.0f}",
            f"{mesh.area:.1f}")
    _assert(mesh.body_count == 2, "two surfaces: the outside and the void", f"{mesh.body_count} bodies")
    _assert(_close(abs(mesh.volume), SHELL_VOL, 0.05), f"volume is the wall's, ≈ {SHELL_VOL:.0f}",
            f"{mesh.volume:.1f}")
    _assert(SHELLED._grid_edits == ["shell"] and not SHELLED._grid_dirty, "the edit survives the export",
            f"edits={SHELLED._grid_edits} dirty={SHELLED._grid_dirty}")


def test_voxelizer():
    print("\n2  The Voxelizer fills from the edited grid")
    # 128: at 64 the 1 mm wall is under 6 voxels thick and each face's
    # voxel layers alias by ±1 (±200 mm³ over the shell's area).
    vox = SceneVoxelizer(SHELLED, resolution=128)
    res = vox.voxelize()
    volume = float(res["solid"].sum()) * float(np.prod(res["cell"]))
    _assert(_close(volume, SHELL_VOL, 0.08), f"voxel volume ≈ the wall's ({SHELL_VOL:.0f}, solid 1000)",
            f"{volume:.1f}")
    _assert(SHELLED._grid_edits == ["shell"] and not SHELLED._grid_dirty,
            "no sync: the edit is still in the grid", f"edits={SHELLED._grid_edits} dirty={SHELLED._grid_dirty}")
    _assert(int(res["obj_ids"][res["solid"]].min()) == 0, "solid voxels are owned by the cube")


GROWN = Scene(name="test_issue99_offset", headless=True, objects=[_cube()])


def test_offset_room():
    print("\n3  A growing offset gets room in the grid")
    _, out = _captured(lambda: GROWN.offset(2.0))
    lo, hi = GROWN.grid_bounds()
    _assert(np.all(lo <= -7.0) and np.all(hi >= 7.0), "the grid is refitted past the grown surface (±7)",
            f"{lo} {hi}")
    _assert("WARNING" not in out, "no clipping warning", repr(out))
    mesh = _stl(GROWN, "offset.stl")
    # Rounded box: the cube plus slabs, quarter-cylinder edges and corner spheres of radius 2.
    want = 1000.0 + 6 * 100.0 * 2 + 12 * 10.0 * np.pi * 4 / 4 + 4.0 / 3.0 * np.pi * 8
    _assert(mesh is not None and _close(abs(mesh.volume), want, 0.04),
            f"exports the whole rounded box, volume ≈ {want:.0f}",
            f"{None if mesh is None else mesh.volume:.1f}")
    _, out = _captured(lambda: GROWN.offset(3.0))
    _assert("WARNING" in out and "clipped" in out, "growing past the room left warns it's clipped", repr(out))


MULTI = Scene(name="test_issue99_multi", headless=True,
              objects=[_cube((-8.0, 0.0, 0.0), (1.0, 0.0, 0.0)), _cube((8.0, 0.0, 0.0), (0.0, 0.0, 1.0))])


def test_multi_material():
    print("\n4  Multi-material STL shares the edited grid out by material")
    MULTI.shell(WALL)
    base = os.path.join(_TMP, "multi")
    written = MarchingCubes.export_multi_material_stl(MULTI, base, resolution=RES)
    _assert(len(written) == 2, "one file per material", f"{written}")
    for path, x in zip(written, (-8.0, 8.0)):
        mesh = trimesh.load(path)
        _assert(mesh.body_count == 2 and _close(abs(mesh.volume), SHELL_VOL, 0.08)
                and abs(mesh.centroid[0] - x) < 0.5,
                f"{os.path.basename(path)}: its own cube's shell (x = {x:+.0f})",
                f"bodies={mesh.body_count} volume={mesh.volume:.1f} centroid={mesh.centroid}")


def test_printed_only():
    print("\n5  printed_only() leaves an edited scene's objects alone")
    MULTI.objects[1].printed = False
    try:
        def run():
            with MULTI.printed_only():
                return MULTI.objects[1].enabled, MULTI._grid_dirty
        (enabled, dirty), out = _captured(run)
        _assert(enabled and not MULTI._grid_dirty and not dirty, "the unprinted cube stays enabled, grid clean",
                f"enabled={enabled} dirty={dirty}/{MULTI._grid_dirty}")
        _assert("can't be left out" in out, "and it says so", repr(out))
    finally:
        MULTI.objects[1].printed = True
    _assert(MULTI._grid_edits == ["shell"], "the edit survives", f"{MULTI._grid_edits}")


def test_step_default_path():
    print("\n6  export_step with edits pending takes the tessellated path")
    _, out = _captured(lambda: SHELLED.export_step(os.path.join(_TMP, "shell.step")))
    # Tessellated since #175: faceted solids from the mesh, not the bare Box.
    _assert("tessellated solid" in out and "Wrote 1 solid(s) (Box)" not in out,
            "meshes the grid instead of writing the bare Box", repr(out[-400:]))
    _assert("not exported" not in out, "no 'edits not exported' warning on that path", repr(out[-400:]))
    _, out = _captured(lambda: SHELLED.export_step(os.path.join(_TMP, "forced.step"), analytic=True))
    _assert("grid edits (shell) are not exported" in out, "forcing analytic=True still warns", repr(out))


def test_voxelizer_unowned():
    print("\n2b A solid voxel with no owning object gets the default colour")
    cube = _cube(color=(1.0, 0.0, 0.0))
    s = Scene(name="test_issue99_unowned", headless=True, objects=[cube])
    s.sync_objects_to_gpu()
    s.shell(1.0)
    cube.enabled = False           # no sync: the edited grid is still solid
    res = SceneVoxelizer(s, resolution=32).voxelize()
    solid = res["solid"]
    _assert(solid.any() and (res["obj_ids"][solid] == -1).all(), "solid voxels, none owned")
    _assert(np.allclose(res["colors"][solid], 0.7),
            "grey, not the last object's red (a wrapped palette[-1])",
            f"{np.unique(res['colors'][solid].reshape(-1, 3), axis=0)}")


def _covered(img):
    """Fraction of an image's pixels that differ from its corner (the background)."""
    return float((np.abs(img - img[0, 0]).max(-1) > 0.02).mean())


def _ball_scene():
    from fluidform import Camera, Sphere
    return Scene(name="test_issue99_view", headless=True, res=(160, 90),
                 objects=[Sphere(center=(0, 0, 0), radius=5)],
                 camera=Camera(pos=(0, 0, -30), target=(0, 0, 0)))


def test_edits_reach_the_renderer():
    print("\n7 Grid edits are drawn, traced and kept by the renderer's own sync")
    from fluidform.ir import wgsl_run
    if not wgsl_run.available():
        print("  [SKIP] 7: no wgpu adapter (the renderer needs one)")
        return
    def frames(s):
        for _ in range(4):
            s.render()
        return _covered(s.frame_image())
    plain = frames(_ball_scene())
    s = _ball_scene()
    s.offset(3.0)                  # before the first frame: the viewer's sync kept the edits
    before = frames(s)
    _assert(s.has_grid_edits and before > 2.0 * plain, "an edit made before the first frame is drawn",
            f"covered {before:.3f} vs {plain:.3f} plain")
    s = _ball_scene()
    s.precompile()
    s.render()
    s.offset(3.0)                  # after it: the edit marks the scene changed
    after = frames(s)
    _assert(after > 2.0 * plain, "an edit made after the first frame is drawn",
            f"covered {after:.3f} vs {plain:.3f} plain")
    hit = s.ray_cast((0, 0, -30), (0, 0, 1))
    _assert(hit["hit"] and abs(hit["point"][2] + 8.0) < 0.1 and s.has_grid_edits,
            "ray_cast hits the offset surface and keeps the edits", f"z = {hit['point'][2]:.3f}")
    img = np.asarray(s.render_image(samples=2, res=(160, 90)), np.float32)
    _assert(_covered(img) > 2.0 * plain and s.has_grid_edits, "render_image draws the edits and keeps them",
            f"covered {_covered(img):.3f}")
    s.sync_objects_to_gpu()        # the user's own sync still means "the objects changed"
    back = frames(s)
    _assert(not s.has_grid_edits and abs(back - plain) < 0.02, "sync_objects_to_gpu() rebakes from the objects",
            f"covered {back:.3f}")


def main() -> int:
    test_shell_stl()
    test_voxelizer()
    test_voxelizer_unowned()
    test_offset_room()
    test_multi_material()
    test_printed_only()
    test_step_default_path()
    test_edits_reach_the_renderer()
    print(f"\n{'All passed' if _failures == 0 else f'{_failures} failed'}")
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(main())
