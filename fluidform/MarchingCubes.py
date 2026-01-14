import taichi as ti
import numpy as np
import trimesh
from skimage import measure

class MarchingCubes:
    @staticmethod
    def export_sdf_to_stl(scene, filename, resolution=128):
        """
        Extracts an isosurface from the Scene's SDF and saves to STL.
        """
        print(f"Starting Marching Cubes export to {filename}...")
        
        # Determine bounds
        bounds_min = np.array([-50.0, -50.0, -50.0])
        bounds_max = np.array([50.0, 50.0, 50.0])
        
        if scene.build_volume:
            c = scene.build_volume.center_val.to_numpy()
            b = scene.build_volume.bounds_val.to_numpy()
            bounds_min = c - b
            bounds_max = c + b
        elif hasattr(scene, 'grid_bounds_min'):
            bounds_min = scene.grid_bounds_min.to_numpy()
            bounds_max = scene.grid_bounds_max.to_numpy()

        # Create temp field
        temp_grid = ti.field(dtype=ti.f32, shape=(resolution, resolution, resolution))
        
        # Kernel to sample the scene
        @ti.kernel
        def sample_scene(b_min: ti.types.vector(3, ti.f32), b_max: ti.types.vector(3, ti.f32)):
            for I in ti.grouped(temp_grid):
                uvw = ti.cast(I, ti.f32) / (resolution - 1.0)
                pos = b_min + uvw * (b_max - b_min)
                # Sample scene SDF (ignoring material ID)
                d, _ = scene.scene_sdf_with_id(pos, 0)
                temp_grid[I] = d

        sample_scene(ti.Vector(bounds_min), ti.Vector(bounds_max))
        ti.sync()
        
        grid_data = temp_grid.to_numpy()
        
        # Run Marching Cubes
        try:
            verts, faces, normals, values = measure.marching_cubes(grid_data, level=0.0)
        except ValueError:
            print("Error: No isosurface found at level 0.0.")
            return

        # Transform vertices back to world space
        # verts are in index space [0, resolution-1]
        size = bounds_max - bounds_min
        step = size / (resolution - 1)
        
        verts_world = verts * step + bounds_min
        
        # Export
        mesh = trimesh.Trimesh(vertices=verts_world, faces=faces, vertex_normals=normals)
        mesh.export(filename)
        print(f"Export successful: {filename}")
