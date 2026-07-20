import taichi as ti
import numpy as np
import trimesh
from .GeometryObject import GeometryObject

@ti.data_oriented
class MeshObject(GeometryObject):
    def __init__(self, mesh_path, grid_res=64, **kwargs):
        material = kwargs.pop('material', None)
        super().__init__(**kwargs)
        # MeshObject owns its own voxel grid and bypasses evaluate_primitive
        # via the type_id=-1 fallback. Phase 2 will unify it with the
        # scene-level narrow-band grid; until then, keep on the analytic path.
        self.bakeable = False

        if material is not None:
            self.material = material

        # 1. Load vertices/indices using trimesh
        self.mesh = trimesh.load(mesh_path)
        if isinstance(self.mesh, trimesh.Scene):
            self.mesh = trimesh.util.concatenate(self.mesh.dump())
            
        self.bounds_min = ti.Vector(list(self.mesh.bounds[0]))
        self.bounds_max = ti.Vector(list(self.mesh.bounds[1]))
        
        # Add padding to grid to ensure SDF is valid around the object
        padding = (self.bounds_max - self.bounds_min) * 0.1
        self.bounds_min -= padding
        self.bounds_max += padding
        self.grid_size = self.bounds_max - self.bounds_min
        
        self.res = grid_res
        self.mesh_sdf_grid = ti.field(dtype=ti.f32, shape=(grid_res, grid_res, grid_res))
        
        # Pre-compute the SDF grid
        self.voxelize_mesh()

    def export_mesh(self, file_path):
        """
        Exports the current mesh to a file (STL, 3MF, OBJ, etc.)
        Format is inferred from the file extension.
        """
        self.mesh.export(file_path)
        print(f"[FluidForm] Mesh exported to {file_path}")

    def voxelize_mesh(self):
        # Attempt Narrow Band optimization first (requires scipy)
        try:
            import scipy.ndimage
            self._voxelize_narrow_band()
            return
        except ImportError:
            print("[FluidForm] Scipy not found. Falling back to dense voxelization (slower).")
            pass

        self._voxelize_dense()

    def _voxelize_narrow_band(self):
        import scipy.ndimage
        
        # 1. Identify Surface Voxels
        # Heuristic: Sample enough points to hit most surface voxels (3x surface area coverage)
        num_samples = int(self.res**2 * 3)
        surface_points, _ = trimesh.sample.sample_surface(self.mesh, num_samples)
        
        # Map surface points to grid indices
        # Formula: (p - min) / size * res
        grid_idx = ((surface_points - self.bounds_min.to_numpy()) / self.grid_size.to_numpy() * self.res).astype(int)
        grid_idx = np.clip(grid_idx, 0, self.res - 1)
        
        # Create a boolean mask for the band
        mask = np.zeros((self.res, self.res, self.res), dtype=bool)
        mask[grid_idx[:, 0], grid_idx[:, 1], grid_idx[:, 2]] = True
        
        # Dilate the mask to create a "thick" band around the surface (e.g., 4 voxels wide)
        # This ensures we capture the zero-crossing and immediate gradient
        mask = scipy.ndimage.binary_dilation(mask, iterations=4)
        
        # 2. Compute Exact SDF only for the Band
        band_indices = np.argwhere(mask)
        
        # Convert grid indices back to world space points (add 0.5 to sample voxel center)
        world_points = (band_indices + 0.5) / self.res * self.grid_size.to_numpy() + self.bounds_min.to_numpy()
        
        print(f"Voxelizing Narrow Band ({len(world_points)} / {self.res**3} voxels)...")
        
        # Compute SDF for band points
        sdf_band = self._compute_sdf_batch(world_points)
        
        # 3. Fill Grid
        # Initialize with a large positive value (Outside)
        # Note: This assumes deep internals are "Outside" which is incorrect for transparency,
        # but correct for surface rendering where rays stop at 0.
        full_grid = np.full((self.res, self.res, self.res), 100.0, dtype=np.float32)
        full_grid[mask] = sdf_band
        
        self.mesh_sdf_grid.from_numpy(full_grid)

    def _voxelize_dense(self):
        # Generate grid points in world space
        x = np.linspace(self.bounds_min[0], self.bounds_max[0], self.res)
        y = np.linspace(self.bounds_min[1], self.bounds_max[1], self.res)
        z = np.linspace(self.bounds_min[2], self.bounds_max[2], self.res)
        
        # Create meshgrid (indexing='ij' matches Taichi layout)
        grid_x, grid_y, grid_z = np.meshgrid(x, y, z, indexing='ij')
        points = np.stack([grid_x.flatten(), grid_y.flatten(), grid_z.flatten()], axis=1)
        
        print(f"Voxelizing Dense Mesh ({len(points)} points)...")
        sdf = self._compute_sdf_batch(points)
        
        # Reshape and upload to GPU
        sdf_reshaped = sdf.reshape((self.res, self.res, self.res))
        self.mesh_sdf_grid.from_numpy(sdf_reshaped.astype(np.float32))

    def _compute_sdf_batch(self, points):
        
        # Compute SDF using trimesh (CPU)
        # Note: trimesh returns positive for outside, negative for inside.
        # Our engine expects negative inside.
        try:
            # Batch the query to prevent Segmentation Faults on large grids
            batch_size = 2000
            sdf_parts = []
            total_points = len(points)
            for i in range(0, total_points, batch_size):
                if i % (batch_size * 20) == 0:
                    print(f"  Progress: {i / total_points * 100:.1f}%", end='\r')
                batch = points[i : i + batch_size]
                d = trimesh.proximity.signed_distance(self.mesh, batch)
                sdf_parts.append(d)
            sdf = np.concatenate(sdf_parts)
            print("  Progress: 100.0%")
            return sdf
        except Exception as e:
            if "rtree" in str(e) or isinstance(e, ImportError):
                print("\n[FluidForm Error] Missing Dependency: 'rtree'")
                print("The mesh voxelization process requires the 'rtree' library.")
                print("Please install it using: pip install rtree")
                print("Note: You may also need 'libspatialindex' (brew install spatialindex or apt-get install libspatialindex-dev)\n")
            raise e

    @ti.func
    def SDF(self, p: ti.math.vec3) -> ti.f32:
        # Map world position to grid coordinates [0, res-1]
        uvw = (p - self.bounds_min) / self.grid_size
        
        d = 0.0
        # Check if inside grid bounds
        if (uvw >= 0.0).all() and (uvw <= 1.0).all():
            grid_pos = uvw * (float(self.res) - 1.0)
            
            # Trilinear interpolation
            base = ti.floor(grid_pos)
            frac = grid_pos - base
            base_i = ti.cast(base, ti.i32)
            
            # Clamp indices to avoid OOB
            base_i = ti.math.clamp(base_i, 0, self.res - 2)
            
            c000 = self.mesh_sdf_grid[base_i]
            c100 = self.mesh_sdf_grid[base_i + ti.Vector([1, 0, 0])]
            c010 = self.mesh_sdf_grid[base_i + ti.Vector([0, 1, 0])]
            c110 = self.mesh_sdf_grid[base_i + ti.Vector([1, 1, 0])]
            c001 = self.mesh_sdf_grid[base_i + ti.Vector([0, 0, 1])]
            c101 = self.mesh_sdf_grid[base_i + ti.Vector([1, 0, 1])]
            c011 = self.mesh_sdf_grid[base_i + ti.Vector([0, 1, 1])]
            c111 = self.mesh_sdf_grid[base_i + ti.Vector([1, 1, 1])]
            
            c00 = ti.math.mix(c000, c100, frac.x)
            c10 = ti.math.mix(c010, c110, frac.x)
            c01 = ti.math.mix(c001, c101, frac.x)
            c11 = ti.math.mix(c011, c111, frac.x)
            
            c0 = ti.math.mix(c00, c10, frac.y)
            c1 = ti.math.mix(c01, c11, frac.y)
            
            d = ti.math.mix(c0, c1, frac.z)
        else:
            # Fallback: Distance to bounding box + margin
            center = (self.bounds_min + self.bounds_max) * 0.5
            extent = (self.bounds_max - self.bounds_min) * 0.5
            q = ti.abs(p - center) - extent
            d = ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0), ti.max(q.z, 0.0)]).norm() + 0.1
            
        return d
