import logging
import contextlib
import os

import numpy as np
import trimesh
from skimage import measure

from . import scene_sampling
from .fluid_system import FluidSystem

log = logging.getLogger("fluidform")


def _array(v) -> np.ndarray:
    """A vector (a ``Vec``, tuple, array or anything with ``to_numpy()``) as float64."""
    return np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v, np.float64)


def _sampling_grid(scene, resolution):
    """Where to sample: (origin, step, shape). Cubic voxels, `resolution`
    samples along the longest axis, over the scene's geometry.

    The bounds are the scene box's (the objects' own boxes, so tight on the
    part, issue #92), clipped to the build volume when there is one (it
    bounds unbounded objects such as infills), with 5% padding: marching
    cubes needs an outside sample past the last surface voxel to place the
    surface there. Sampling the whole build volume, as the build-volume
    path used to, spent most samples on empty space; a part a third of the
    volume's width got a third of the resolution.

    With grid edits pending the bounds are the baked grid's instead: an
    edit can move the surface past the objects' boxes (offset, shell), and
    the grid is the only place it exists. The grid may extend past the
    build volume (below the plate, #174), so it isn't clipped to it.
    """
    lo = hi = None
    scene._update_bounds()  # no-op if the scene box is current
    # The scene box holds disabled objects too (printed_only() just switches them
    # off), so when some are off, bound the enabled ones instead: exporting
    # one part of a wide scene shouldn't spend the resolution on the rest.
    # Fluids and unbounded objects (lattices) fall back to the scene box.
    # Grid edits (shell, offset, booleans) have their own bounds.
    live = [o for o in scene.objects if getattr(o, "enabled", True)]
    if scene.has_grid_edits:
        lo, hi = scene.grid_bounds()
    elif 0 < len(live) < len(scene.objects) and not any(isinstance(o, FluidSystem) for o in live):
        boxes = [scene._object_leaf_aabb(o) for o in live]
        if not any(unb for _, _, unb in boxes):
            lo = np.min([np.asarray(b[0], dtype=np.float64) for b in boxes], axis=0)
            hi = np.max([np.asarray(b[1], dtype=np.float64) for b in boxes], axis=0)
    if lo is None and scene.scene_aabb is not None:
        lo, hi = (np.asarray(v, np.float64) for v in scene.scene_aabb)
    # Not with grid edits: the grid is already bounded (build volume plus
    # the room an edit needed, issue #174), and a part on the plate that
    # was shelled or offset has wall below the plate.
    if scene.build_volume and not scene.has_grid_edits:
        c = _array(scene.build_volume.center_val)
        b = _array(scene.build_volume.bounds_val)
        lo = c - b if lo is None else np.maximum(lo, c - b)
        hi = c + b if hi is None else np.minimum(hi, c + b)
    if lo is None or np.any(hi <= lo):
        lo, hi = np.full(3, -50.0), np.full(3, 50.0)
    pad = (hi - lo) * 0.05
    lo, hi = lo - pad, hi + pad
    step = float(np.max(hi - lo)) / (resolution - 1)
    shape = tuple(int(n) for n in np.maximum(np.ceil((hi - lo) / step).astype(int) + 1, 2))
    return lo.astype(np.float32), np.full(3, step, np.float32), shape


def _to_mesh(grid, origin, step):
    """Marching cubes at level 0, back in world space; None if no surface."""
    try:
        verts, faces, normals, _ = measure.marching_cubes(grid, level=0.0)
    except ValueError:
        return None
    return trimesh.Trimesh(vertices=verts * step + origin, faces=faces, vertex_normals=normals)


class MarchingCubes:
    """Meshes a scene's surface by marching cubes. Its methods are called on the class.

    Example:
        ```python
        MarchingCubes.export_sdf_to_stl(scene, "part.stl", resolution=256)
        ```
    """
    @staticmethod
    def mesh_scene(scene, resolution=128, printed_only=False):
        """The Scene's isosurface as a ``trimesh.Trimesh`` (outward normals),
        without writing a file; None if there is no surface in its bounds.
        Same sampling as export_sdf_to_stl, which writes this mesh."""
        with scene.printed_only() if printed_only else contextlib.nullcontext():
            origin, step, shape = _sampling_grid(scene, resolution)
            data = scene_sampling.sample_grid(scene, origin, step, shape, rendered=True)
        return _to_mesh(data, origin, step)

    @staticmethod
    def export_sdf_to_stl(scene, filename, resolution=128, printed_only=False, record=False):
        """Extract an isosurface from the Scene's SDF and save to STL.

        Parameters
        ----------
        scene      : Scene — FluidForm scene with a compiled SDF.
        filename   : str   — output path, e.g. ``"output.stl"``.
        resolution : int   — samples along the geometry's longest axis
                             (default 128); the voxels are cubic. Higher
                             values give finer surface detail at O(resolution³)
                             memory and time. Recommended: 64 (draft),
                             128 (standard), 256 (high), 512 (very high).
        printed_only : bool — leave out objects with ``printed = False``
                             (see ``Scene.printed_only``), e.g. fluids.
        record     : bool or str — also write a build record (``fluidform.build_record``):
                             True for ``<filename>.build.json``, or a path.

        Returns
        -------
        trimesh.Trimesh or None
            The mesh written, or None if the scene has no surface in its bounds.

        Notes
        -----
        Grid edits (``Scene.shell``, ``offset``, ``bool_*``, filters) are
        exported: while any are pending the mesh comes from the baked grid,
        as rendered, rather than the objects (issue #99).
        """
        log.info(f"[MarchingCubes] Exporting '{filename}' at resolution={resolution} …")
        mesh = MarchingCubes.mesh_scene(scene, resolution, printed_only)
        if mesh is None:
            log.warning("[MarchingCubes] Nothing exported: no isosurface found at level 0.0.")
            return None
        mesh.export(filename)
        log.info(f"[MarchingCubes] Exported {len(mesh.faces):,} triangles → {filename}")
        if record:
            from .build_record import record_export
            import os
            record_export(scene, [filename], {"kind": "stl", "file": os.path.basename(filename),
                                              "resolution": int(resolution), "printed_only": bool(printed_only)},
                          record)
        return mesh

    @staticmethod
    def export_multi_material_stl(scene, base_filename, resolution=128, printed_only=False, record=False):
        """Export one STL mesh per material in the scene.

        Each object's SDF is sampled individually and meshed separately,
        giving a per-material file suitable for multi-material 3D printing
        slicers (e.g. PrusaSlicer MMU, Bambu AMS). Objects sharing a
        colour (rounded to 2 dp) share a file.

        Parameters
        ----------
        scene         : Scene — FluidForm scene with a compiled SDF.
        base_filename : str   — base path without extension,
                                e.g. ``"output/part"``.  Files are written as
                                ``part_mat0.stl``, ``part_mat1.stl``, …
        resolution    : int   — samples along the longest axis (default 128);
                                cubic voxels.
        printed_only  : bool  — leave out objects with ``printed = False``.
        record        : bool or str — also write one build record for every
                                file (``fluidform.build_record``): True for
                                ``<base_filename>.build.json``, or a path.

        Notes
        -----
        With grid edits pending, each group gets the part of the edited grid
        nearer its objects than any other group's (the edits aren't per
        object, so they're shared out by distance).

        Returns
        -------
        list[str] — paths of written STL files.
        """
        objects = [(i, o) for i, o in enumerate(scene.objects)
                   if not printed_only or getattr(o, "printed", True)]
        if not objects:
            log.warning("[MarchingCubes] No objects to export.")
            return []

        from collections import defaultdict
        groups = defaultdict(list)
        for idx, obj in objects:
            groups[tuple(np.round(_array(obj.material.color), 2))].append(idx)

        with scene.printed_only() if printed_only else contextlib.nullcontext():
            origin, step, shape = _sampling_grid(scene, resolution)
            log.info(f"[MarchingCubes] Multi-material export: {len(groups)} material group(s), "
                  f"resolution={resolution}")
            # Each group's SDF: the union (minimum) of its objects' SDFs.
            group_sdfs = []
            for obj_indices in groups.values():
                group_sdfs.append(scene_sampling.sample_grid(scene, origin, step, shape, only=set(obj_indices)))
            edited = None
            if scene.has_grid_edits:
                edited = scene_sampling.sample_grid(scene, origin, step, shape, rendered=True)
            written = []
            for mat_idx, color_key in enumerate(groups):
                combined = group_sdfs[mat_idx]
                if edited is not None:
                    # The edited grid, where this group is the nearest:
                    # half the gap to the nearest other group's SDF is
                    # negative on its side of the bisector.
                    others = [g for n, g in enumerate(group_sdfs) if n != mat_idx]
                    combined = (np.maximum(edited, (combined - np.minimum.reduce(others)) * 0.5)
                                if others else edited)
                mesh = _to_mesh(combined, origin, step)
                if mesh is None:
                    log.info(f"  [mat {mat_idx}] no isosurface — skipping.")
                    continue
                path = f"{base_filename}_mat{mat_idx}.stl"
                mesh.export(path)
                log.info(f"  [mat {mat_idx}] colour={color_key} — {len(mesh.faces):,} triangles → {path}")
                written.append(path)

        log.info(f"[MarchingCubes] Done — {len(written)} file(s) written.")
        if record:
            from .build_record import record_export
            record_export(scene, written, {"kind": "stl-multi", "base": os.path.basename(str(base_filename)),
                                           "resolution": int(resolution), "printed_only": bool(printed_only)},
                          record)
        return written
