import taichi as ti
import numpy as np
import trimesh
from skimage import measure

class MarchingCubes:
    @staticmethod
    def export_sdf_to_stl(scene, filename, resolution=128):
        """Extract an isosurface from the Scene's SDF and save to STL.

        Parameters
        ----------
        scene      : Scene — FluidForm scene with a compiled SDF.
        filename   : str   — output path, e.g. ``"output.stl"``.
        resolution : int   — voxel grid resolution on each axis (default 128).
                             Higher values give finer surface detail but use
                             O(resolution³) memory and time.
                             Recommended values: 64 (draft), 128 (standard),
                             256 (high quality), 512 (very high quality).
        """
        print(f"[MarchingCubes] Exporting '{filename}' at resolution={resolution}³ …")

        # Determine world-space bounds
        bounds_min = np.array([-50.0, -50.0, -50.0])
        bounds_max = np.array([ 50.0,  50.0,  50.0])

        if scene.build_volume:
            c = scene.build_volume.center_val.to_numpy()
            b = scene.build_volume.bounds_val.to_numpy()
            bounds_min = c - b
            bounds_max = c + b
        else:
            # Issue #92: this used to fall back to scene.grid_bounds_min/max,
            # which only get tightened from the ±50 default as a side effect
            # of the SDF-cache bake (Scene._ensure_grid_clean) — opt-in and
            # off by default (#59). A typical scene with no build volume and
            # the cache never touched therefore sampled the full ±50 span
            # regardless of actual object size (e.g. a 10mm sphere at
            # resolution=32 landed ~3 voxels across, ~26% volume error).
            # Compute a tight bound straight from the BVH root instead,
            # matching Voxelizer._compute_bounds's already-correct approach
            # — this also avoids mutating scene.grid_bounds_* (which the SDF
            # cache / slice UI treat as persistent renderer state) as a side
            # effect of an export call.
            scene._build_bvh()  # no-op if the BVH is already current
            if scene.num_bvh_nodes > 0 and int(scene.root_idx[None]) >= 0:
                root = scene.bvh_nodes[int(scene.root_idx[None])]
                bounds_min = np.array([float(root.min.x), float(root.min.y), float(root.min.z)])
                bounds_max = np.array([float(root.max.x), float(root.max.y), float(root.max.z)])
                # 5% padding (matches Voxelizer's default) so the sampled
                # grid extends past the surface — marching_cubes needs a
                # positive (outside) neighbour past the last true-surface
                # voxel to interpolate the zero-crossing; a grid clipped
                # exactly to the geometry's own AABB can flatten or drop
                # the mesh at its own extremities.
                pad = (bounds_max - bounds_min) * 0.05
                bounds_min = bounds_min - pad
                bounds_max = bounds_max + pad

        # Sample scene SDF into a temporary Taichi field
        temp_grid = ti.field(dtype=ti.f32, shape=(resolution, resolution, resolution))

        @ti.kernel
        def sample_scene(b_min: ti.types.vector(3, ti.f32),
                         b_max: ti.types.vector(3, ti.f32)):
            for I in ti.grouped(temp_grid):
                uvw = ti.cast(I, ti.f32) / (resolution - 1.0)
                pos = b_min + uvw * (b_max - b_min)
                d, _ = scene.scene_sdf_with_id(pos, 0, 0.0)
                temp_grid[I] = d

        sample_scene(ti.Vector(bounds_min), ti.Vector(bounds_max))
        ti.sync()

        grid_data = temp_grid.to_numpy()

        try:
            verts, faces, normals, _ = measure.marching_cubes(grid_data, level=0.0)
        except ValueError:
            print("[MarchingCubes] Error: no isosurface found at level 0.0.")
            return None

        # Transform from index space back to world space
        size = bounds_max - bounds_min
        step = size / (resolution - 1)
        verts_world = verts * step + bounds_min

        mesh = trimesh.Trimesh(vertices=verts_world, faces=faces,
                               vertex_normals=normals)
        mesh.export(filename)
        n_tris = len(faces)
        print(f"[MarchingCubes] Exported {n_tris:,} triangles → {filename}")
        return mesh

    @staticmethod
    def export_multi_material_stl(scene, base_filename, resolution=128):
        """Export one STL mesh per material in the scene.

        Each object's SDF is sampled individually and meshed separately,
        giving a per-material file suitable for multi-material 3D printing
        slicers (e.g. PrusaSlicer MMU, Bambu AMS).

        Parameters
        ----------
        scene         : Scene — FluidForm scene with a compiled SDF.
        base_filename : str   — base path without extension,
                                e.g. ``"output/part"``.  Files are written as
                                ``part_mat0.stl``, ``part_mat1.stl``, …
        resolution    : int   — voxel grid resolution per axis (default 128).

        Returns
        -------
        list[str] — paths of written STL files.
        """
        if not scene.objects:
            print("[MarchingCubes] No objects in scene.")
            return []

        # Determine world-space bounds (shared across all objects)
        bounds_min = np.array([-50.0, -50.0, -50.0])
        bounds_max = np.array([ 50.0,  50.0,  50.0])
        if scene.build_volume:
            c = scene.build_volume.center_val.to_numpy()
            b = scene.build_volume.bounds_val.to_numpy()
            bounds_min = c - b
            bounds_max = c + b
        else:
            # Issue #92: unlike export_sdf_to_stl this never even attempted
            # a grid_bounds fallback — any scene with no build_volume always
            # sampled the ±50 default regardless of geometry size. Same fix
            # as export_sdf_to_stl: tight BVH-root bound + 5% padding.
            scene._build_bvh()  # no-op if the BVH is already current
            if scene.num_bvh_nodes > 0 and int(scene.root_idx[None]) >= 0:
                root = scene.bvh_nodes[int(scene.root_idx[None])]
                bounds_min = np.array([float(root.min.x), float(root.min.y), float(root.min.z)])
                bounds_max = np.array([float(root.max.x), float(root.max.y), float(root.max.z)])
                pad = (bounds_max - bounds_min) * 0.05
                bounds_min = bounds_min - pad
                bounds_max = bounds_max + pad

        # Group objects by material colour (RGB rounded to 2 dp) as a proxy
        # for material identity — objects with the same colour go into one mesh.
        from collections import defaultdict
        groups = defaultdict(list)
        for idx, obj in enumerate(scene.objects):
            col = obj.material.color.to_numpy()
            key = tuple(np.round(col, 2))
            groups[key].append(idx)

        temp_grid = ti.field(dtype=ti.f32,
                             shape=(resolution, resolution, resolution))

        @ti.kernel
        def sample_obj(obj_idx: ti.i32,
                       b_min: ti.types.vector(3, ti.f32),
                       b_max: ti.types.vector(3, ti.f32)):
            for I in ti.grouped(temp_grid):
                uvw = ti.cast(I, ti.f32) / (resolution - 1.0)
                pos = b_min + uvw * (b_max - b_min)
                d   = scene.get_object_sdf(obj_idx, pos, 0.0)
                temp_grid[I] = d

        size = bounds_max - bounds_min
        step = size / (resolution - 1)
        written = []
        print(f"[MarchingCubes] Multi-material export: {len(groups)} material group(s), "
              f"resolution={resolution}³")

        for mat_idx, (color_key, obj_indices) in enumerate(groups.items()):
            # Merge all objects in this group into one grid by taking the
            # minimum (union) SDF value at each voxel.
            combined = np.full((resolution, resolution, resolution),
                               fill_value=1e10, dtype=np.float32)

            for obj_idx in obj_indices:
                sample_obj(obj_idx,
                           ti.Vector(bounds_min), ti.Vector(bounds_max))
                ti.sync()
                combined = np.minimum(combined, temp_grid.to_numpy())

            try:
                verts, faces, normals, _ = measure.marching_cubes(
                    combined, level=0.0)
            except ValueError:
                print(f"  [mat {mat_idx}] no isosurface — skipping.")
                continue

            verts_world = verts * step + bounds_min
            mesh = trimesh.Trimesh(vertices=verts_world, faces=faces,
                                   vertex_normals=normals)
            path = f"{base_filename}_mat{mat_idx}.stl"
            mesh.export(path)
            print(f"  [mat {mat_idx}] colour={color_key} — "
                  f"{len(faces):,} triangles → {path}")
            written.append(path)

        print(f"[MarchingCubes] Done — {len(written)} file(s) written.")
        return written
