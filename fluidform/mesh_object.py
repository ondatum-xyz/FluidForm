import logging
import math
import taichi as ti
import numpy as np
import trimesh
from .geometry_object import GeometryObject
from ._runtime import ensure_init

log = logging.getLogger("fluidform")

# Sentinel for "no triangle reached this voxel". Compared as raw f32 bits
# (see _scatter_udf), so it must stay a positive float.
_UDF_FAR = 1e30

# Half-width of the exact-distance band, in voxels. Scatter cost grows
# roughly with the cube of this, so it buys accuracy near the surface at
# real expense; 4 matches the dilation the previous CPU path used.
_BAND_VOXELS = 4.0


# Which Voronoi region of a triangle the closest point landed in. The sign
# of a query point depends on this: only a face-interior hit can use the
# face normal, and using it on an edge or vertex hit is the classic way to
# get inside/outside wrong on a fine mesh (see _scatter_sign).
_REG_VERT_A, _REG_VERT_B, _REG_VERT_C = 0, 1, 2
_REG_EDGE_AB, _REG_EDGE_BC, _REG_EDGE_CA = 3, 4, 5
_REG_FACE = 6


@ti.func
def _closest_point_on_triangle(p, a, b, c):
    """Closest point to `p` on triangle (a, b, c).

    Returns a vec4: xyz is the closest point, w is the Voronoi region code
    (`_REG_*`) that produced it, which the caller needs to pick the right
    pseudonormal for the sign test.

    Voronoi-region form from Ericson, *Real-Time Collision Detection* §5.1.5:
    test the three vertex regions and three edge regions before falling
    through to the face interior. Written with a single exit and a `done`
    flag rather than early returns -- Taichi unrolls this into predicated
    branches, and multiple `return`s in a @ti.func are not reliable here.
    """
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = ab.dot(ap)
    d2 = ac.dot(ap)

    res = a
    reg = _REG_VERT_A
    done = 0

    if d1 <= 0.0 and d2 <= 0.0:
        res = a           # vertex region A
        reg = _REG_VERT_A
        done = 1

    if done == 0:
        bp = p - b
        d3 = ab.dot(bp)
        d4 = ac.dot(bp)
        if d3 >= 0.0 and d4 <= d3:
            res = b       # vertex region B
            reg = _REG_VERT_B
            done = 1

        if done == 0:
            vc = d1 * d4 - d3 * d2
            if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
                res = a + (d1 / (d1 - d3)) * ab       # edge region AB
                reg = _REG_EDGE_AB
                done = 1

            if done == 0:
                cp = p - c
                d5 = ab.dot(cp)
                d6 = ac.dot(cp)
                if d6 >= 0.0 and d5 <= d6:
                    res = c   # vertex region C
                    reg = _REG_VERT_C
                    done = 1

                if done == 0:
                    vb = d5 * d2 - d1 * d6
                    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
                        res = a + (d2 / (d2 - d6)) * ac   # edge region CA
                        reg = _REG_EDGE_CA
                        done = 1

                    if done == 0:
                        va = d3 * d6 - d5 * d4
                        if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
                            w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
                            res = b + w * (c - b)          # edge region BC
                            reg = _REG_EDGE_BC
                            done = 1

                        if done == 0:
                            denom = va + vb + vc
                            if ti.abs(denom) < 1e-20:
                                # Degenerate (zero-area) triangle: every
                                # barycentric region test can fall through,
                                # so clamp to a vertex instead of dividing.
                                res = a
                                reg = _REG_VERT_A
                            else:
                                inv = 1.0 / denom
                                res = a + ab * (vb * inv) + ac * (vc * inv)
                                reg = _REG_FACE

    return ti.Vector([res.x, res.y, res.z, ti.cast(reg, ti.f32)])

@ti.data_oriented
class MeshObject(GeometryObject):
    def __init__(self, mesh_path, grid_res=64, up_axis='y', place_on_floor=False, **kwargs):
        ensure_init()
        material = kwargs.pop('material', None)
        super().__init__(**kwargs)
        # MeshObject owns its own voxel grid and bypasses evaluate_primitive
        # via the type_id=33 grid-backed dispatch. Phase 2 will unify it with
        # the scene-level narrow-band grid; until then, keep on the analytic
        # path.
        self.bakeable = False

        if material is not None:
            self.material = material

        # Trilinear sampling reads index+1, and the node convention below
        # divides by (grid_res - 1); both need at least two nodes per axis.
        if grid_res < 2:
            raise ValueError(f"grid_res must be >= 2, got {grid_res}")

        # 1. Load vertices/indices using trimesh
        self.mesh = trimesh.load(mesh_path)
        if isinstance(self.mesh, trimesh.Scene):
            self.mesh = trimesh.util.concatenate(self.mesh.dump())

        # Optional re-orientation / placement, applied to the triangles before
        # voxelisation so the SDF grid is baked in the final pose.
        #   up_axis='z'        — the file is Z-up (common for CAD / scans);
        #                        rotate it so its +Z becomes the scene's +Y.
        #   place_on_floor=True — centre the mesh on X/Z about the origin and
        #                        rest its lowest point on y = 0 (the build plate).
        if up_axis.lower() == 'z':
            self.mesh.apply_transform(trimesh.transformations.rotation_matrix(
                -math.pi / 2.0, [1.0, 0.0, 0.0]))
        elif up_axis.lower() != 'y':
            raise ValueError(f"up_axis must be 'y' or 'z', got {up_axis!r}")
        if place_on_floor:
            lo, hi = self.mesh.bounds
            self.mesh.apply_translation([-(lo[0] + hi[0]) * 0.5, -lo[1],
                                         -(lo[2] + hi[2]) * 0.5])

        self.bounds_min = ti.Vector(list(self.mesh.bounds[0]))
        self.bounds_max = ti.Vector(list(self.mesh.bounds[1]))
        
        # Add padding to grid to ensure SDF is valid around the object
        padding = (self.bounds_max - self.bounds_min) * 0.1
        self.bounds_min -= padding
        self.bounds_max += padding
        self.grid_size = self.bounds_max - self.bounds_min
        # Smallest gap between the mesh's own AABB and the padded grid box.
        # The out-of-grid fallback in SDF() adds this to the box distance: the
        # mesh cannot be closer than the padding, so it stays a conservative
        # under-estimate (a fixed epsilon would overshoot on small meshes).
        self.padding_min = float(min(padding[0], padding[1], padding[2]))

        self.res = grid_res
        # Node ("corner") sampling convention: grid index i along an axis is
        # the world position bounds_min + i * spacing, so index res-1 lands
        # exactly on bounds_max. _voxelize_dense (np.linspace), the GPU
        # scatter and SDF() must all agree on this -- they did not before
        # (issue #86), leaving the band a half-voxel out.
        self.spacing = self.grid_size.to_numpy().astype(np.float64) / (grid_res - 1)
        self.mesh_sdf_grid = ti.field(dtype=ti.f32, shape=(grid_res, grid_res, grid_res))
        # Unsigned-distance scratch for the GPU scatter, held as raw f32 bits
        # in an i32 field so the reduction can use integer atomic_min.
        self.udf_bits = ti.field(dtype=ti.i32,
                                 shape=(grid_res, grid_res, grid_res))
        
        # Pre-compute the SDF grid
        self.voxelize_mesh()

    def export_mesh(self, file_path):
        """
        Exports the current mesh to a file (STL, 3MF, OBJ, etc.)
        Format is inferred from the file extension.
        """
        self.mesh.export(file_path)
        log.info(f"[FluidForm] Mesh exported to {file_path}")

    def voxelize_mesh(self):
        # GPU scatter is the primary path; it needs scipy only for the
        # (cheap) connected-component sign pass. Without scipy, fall back to
        # the dense trimesh path, which is exact but orders of magnitude
        # slower -- it is also the independent cross-check the accuracy
        # tests compare the GPU backend against.
        try:
            import scipy.ndimage  # noqa: F401
        except ImportError:
            log.warning("[FluidForm] Scipy not found. Falling back to dense "
                  "CPU voxelization (much slower).")
            self._voxelize_dense()
            return

        self._voxelize_gpu()

    # ── GPU backend ───────────────────────────────────────────────────────

    @ti.kernel
    def _init_udf(self):
        for i, j, k in ti.ndrange(self.res, self.res, self.res):
            self.udf_bits[i, j, k] = ti.bit_cast(ti.cast(_UDF_FAR, ti.f32), ti.i32)

    @ti.kernel
    def _scatter_udf(self, n_faces: ti.i32, radius: ti.f32,
                     origin: ti.math.vec3, spacing: ti.math.vec3):
        """Exact unsigned distance to the mesh, for voxels within `radius`.

        Parallel over *triangles*, not voxels: each triangle visits only the
        voxels inside its own AABB dilated by `radius` and min-reduces its
        point-to-triangle distance into them. Work is therefore proportional
        to surface area rather than grid volume, which is the whole point --
        the CPU path it replaces queried every band voxel against an rtree.

        The reduction goes through `ti.atomic_min` on the raw f32 *bit
        pattern* reinterpreted as i32. For non-negative floats the IEEE-754
        bit pattern is monotonic in the value, so integer min == float min,
        and this avoids float atomics, which are not available on every
        backend Taichi targets (notably Metal).
        """
        for f in range(n_faces):
            a = self.tri_a[f]
            b = self.tri_b[f]
            c = self.tri_c[f]

            lo = ti.min(ti.min(a, b), c) - radius
            hi = ti.max(ti.max(a, b), c) + radius

            i0 = ti.cast(ti.floor((lo - origin) / spacing), ti.i32)
            i1 = ti.cast(ti.ceil((hi - origin) / spacing), ti.i32)
            i0 = ti.max(i0, 0)
            i1 = ti.min(i1, self.res - 1)

            for i in range(i0[0], i1[0] + 1):
                for j in range(i0[1], i1[1] + 1):
                    for k in range(i0[2], i1[2] + 1):
                        p = origin + ti.Vector([ti.cast(i, ti.f32),
                                                ti.cast(j, ti.f32),
                                                ti.cast(k, ti.f32)]) * spacing
                        r = _closest_point_on_triangle(p, a, b, c)
                        d = (p - ti.Vector([r.x, r.y, r.z])).norm()
                        if d <= radius:
                            ti.atomic_min(self.udf_bits[i, j, k],
                                          ti.bit_cast(d, ti.i32))

    @ti.kernel
    def _scatter_sign(self, n_faces: ti.i32, radius: ti.f32,
                      origin: ti.math.vec3, spacing: ti.math.vec3):
        """Second pass: give the band's exact distances their sign.

        Sign comes from the **angle-weighted pseudonormal** (Baerentzen &
        Aanaes 2005) of whichever feature of the winning triangle the closest
        point actually landed on -- face interior, edge, or vertex -- and
        `sign = dot(p - closest_point, pseudonormal)`.

        Using the plain face normal instead is the classic mistake and it
        does not survive this mesh: the bunny's triangles are far smaller
        than a voxel, so most closest points land on a shared edge or
        vertex, where the single face's normal says nothing about which side
        of the *surface* the point is on. The pseudonormal is exactly the
        construction that makes that dot product correct at those features.

        A voxel is claimed by any triangle whose distance matches the
        already-reduced minimum. Ties are genuine ties (equidistant
        features), and on a watertight mesh every tied feature yields the
        same sign, so the write order between them does not matter.
        """
        for f in range(n_faces):
            a = self.tri_a[f]
            b = self.tri_b[f]
            c = self.tri_c[f]

            lo = ti.min(ti.min(a, b), c) - radius
            hi = ti.max(ti.max(a, b), c) + radius

            i0 = ti.cast(ti.floor((lo - origin) / spacing), ti.i32)
            i1 = ti.cast(ti.ceil((hi - origin) / spacing), ti.i32)
            i0 = ti.max(i0, 0)
            i1 = ti.min(i1, self.res - 1)

            for i in range(i0[0], i1[0] + 1):
                for j in range(i0[1], i1[1] + 1):
                    for k in range(i0[2], i1[2] + 1):
                        p = origin + ti.Vector([ti.cast(i, ti.f32),
                                                ti.cast(j, ti.f32),
                                                ti.cast(k, ti.f32)]) * spacing
                        r = _closest_point_on_triangle(p, a, b, c)
                        q = ti.Vector([r.x, r.y, r.z])
                        d = (p - q).norm()

                        best = ti.bit_cast(self.udf_bits[i, j, k], ti.f32)
                        if d <= radius and d <= best * 1.0001 + 1e-9:
                            reg = ti.cast(r.w, ti.i32)
                            n = self.tri_n[f]
                            if reg == _REG_VERT_A:
                                n = self.tri_nv[f, 0]
                            elif reg == _REG_VERT_B:
                                n = self.tri_nv[f, 1]
                            elif reg == _REG_VERT_C:
                                n = self.tri_nv[f, 2]
                            elif reg == _REG_EDGE_AB:
                                n = self.tri_ne[f, 0]
                            elif reg == _REG_EDGE_BC:
                                n = self.tri_ne[f, 1]
                            elif reg == _REG_EDGE_CA:
                                n = self.tri_ne[f, 2]

                            s = -1.0
                            if (p - q).dot(n) >= 0.0:
                                s = 1.0
                            self.mesh_sdf_grid[i, j, k] = s * d

    def _voxelize_gpu(self):
        import scipy.ndimage

        origin = self.bounds_min.to_numpy().astype(np.float64)
        spacing = self.spacing

        # Exact band width, in world units. Matches the 4-voxel dilation the
        # CPU path used, so the region covered by exact distances is
        # unchanged -- only how it is computed.
        radius = float(spacing.max()) * _BAND_VOXELS

        tris = np.asarray(self.mesh.vertices, dtype=np.float32)[self.mesh.faces]
        n_faces = len(tris)
        fn, ne, nv = self._pseudonormals()

        self.tri_a = ti.Vector.field(3, dtype=ti.f32, shape=n_faces)
        self.tri_b = ti.Vector.field(3, dtype=ti.f32, shape=n_faces)
        self.tri_c = ti.Vector.field(3, dtype=ti.f32, shape=n_faces)
        self.tri_n = ti.Vector.field(3, dtype=ti.f32, shape=n_faces)
        self.tri_ne = ti.Vector.field(3, dtype=ti.f32, shape=(n_faces, 3))
        self.tri_nv = ti.Vector.field(3, dtype=ti.f32, shape=(n_faces, 3))
        self.tri_a.from_numpy(np.ascontiguousarray(tris[:, 0]))
        self.tri_b.from_numpy(np.ascontiguousarray(tris[:, 1]))
        self.tri_c.from_numpy(np.ascontiguousarray(tris[:, 2]))
        self.tri_n.from_numpy(fn)
        self.tri_ne.from_numpy(ne)
        self.tri_nv.from_numpy(nv)

        log.info(f"Voxelizing on GPU ({n_faces:,} triangles -> "
              f"{self.res}^3 grid, band radius {radius:.3f})...")

        o = ti.math.vec3(*origin.astype(np.float32))
        sp = ti.math.vec3(*spacing.astype(np.float32))

        self._init_udf()
        self._scatter_udf(n_faces, radius, o, sp)
        self._scatter_sign(n_faces, radius, o, sp)

        udf = self.udf_bits.to_numpy().view(np.float32)
        band = udf < radius * 0.999   # voxels a triangle actually reached

        signed = self.mesh_sdf_grid.to_numpy()
        self.mesh_sdf_grid.from_numpy(
            self._fill_beyond_band(signed, band, spacing, scipy.ndimage))

    def _pseudonormals(self):
        """Per-face, per-edge and per-vertex pseudonormals.

        Edge pseudonormal = sum of the normals of the two faces sharing the
        edge. Vertex pseudonormal = sum of incident face normals weighted by
        the angle each face subtends at that vertex -- the angle weighting is
        what makes the resulting dot-product test exact rather than
        approximate, and it is the whole content of Baerentzen & Aanaes.

        Returned unnormalised: only the sign of a dot product is ever taken.
        """
        faces = np.asarray(self.mesh.faces)
        verts = np.asarray(self.mesh.vertices, dtype=np.float64)
        fn = np.asarray(self.mesh.face_normals, dtype=np.float64)

        a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]

        def corner_angle(p, q, r):
            u = q - p
            v = r - p
            u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-20)
            v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-20)
            return np.arccos(np.clip((u * v).sum(axis=1), -1.0, 1.0))

        ang = np.stack([corner_angle(a, b, c),
                        corner_angle(b, c, a),
                        corner_angle(c, a, b)], axis=1)      # (F, 3)

        vnorm = np.zeros_like(verts)
        for corner in range(3):
            np.add.at(vnorm, faces[:, corner], fn * ang[:, corner, None])

        # Undirected edges in the order (AB, BC, CA) to match _REG_EDGE_*.
        edges = np.stack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]],
                         axis=1).reshape(-1, 2)
        edges = np.sort(edges, axis=1)
        _uniq, inv = np.unique(edges, axis=0, return_inverse=True)
        esum = np.zeros((len(_uniq), 3))
        np.add.at(esum, inv, np.repeat(fn, 3, axis=0))

        ne = esum[inv].reshape(len(faces), 3, 3)
        nv = np.stack([vnorm[faces[:, 0]], vnorm[faces[:, 1]],
                       vnorm[faces[:, 2]]], axis=1)

        return (fn.astype(np.float32),
                np.ascontiguousarray(ne, dtype=np.float32),
                np.ascontiguousarray(nv, dtype=np.float32))

    def _fill_beyond_band(self, signed, band, spacing, ndi):
        """Fill the voxels no triangle reached.

        Inside the band both magnitude and sign are already exact. Outside
        it, neither is known, and both are cheap to supply approximately:

        * magnitude -- distance to the band. The band encloses the surface,
          so this under-estimates the distance to the surface, which is the
          direction sphere tracing needs it to err in (issue #86).
        * sign -- connectivity. Beyond the band every voxel is at least
          `_BAND_VOXELS` from the surface, so "which side" is unambiguous:
          the component touching the padded border is the outside. This is
          the same flood fill as before, but it now only ever runs where it
          is reliable; near the surface the pseudonormal pass owns the sign.
        """
        res = self.res
        outside_band = ~band

        sign = np.ones((res, res, res), dtype=np.float32)
        labels, n_labels = ndi.label(outside_band)
        if n_labels > 0:
            border = np.concatenate([
                labels[0, :, :].ravel(), labels[-1, :, :].ravel(),
                labels[:, 0, :].ravel(), labels[:, -1, :].ravel(),
                labels[:, :, 0].ravel(), labels[:, :, -1].ravel(),
            ])
            exterior = set(np.unique(border).tolist()) - {0}
            inside_labels = [l for l in range(1, n_labels + 1)
                             if l not in exterior]
            if inside_labels:
                sign[np.isin(labels, inside_labels)] = -1.0

        out = signed.astype(np.float32)
        if outside_band.any():
            to_band = ndi.distance_transform_edt(outside_band,
                                                 sampling=tuple(spacing))
            out = np.where(outside_band, sign * to_band, signed).astype(np.float32)
        return out

    def _voxelize_dense(self):
        # Generate grid points in world space
        x = np.linspace(self.bounds_min[0], self.bounds_max[0], self.res)
        y = np.linspace(self.bounds_min[1], self.bounds_max[1], self.res)
        z = np.linspace(self.bounds_min[2], self.bounds_max[2], self.res)
        
        # Create meshgrid (indexing='ij' matches Taichi layout)
        grid_x, grid_y, grid_z = np.meshgrid(x, y, z, indexing='ij')
        points = np.stack([grid_x.flatten(), grid_y.flatten(), grid_z.flatten()], axis=1)
        
        log.info(f"Voxelizing Dense Mesh ({len(points)} points)...")
        sdf = self._compute_sdf_batch(points)
        
        # Reshape and upload to GPU
        sdf_reshaped = sdf.reshape((self.res, self.res, self.res))
        self.mesh_sdf_grid.from_numpy(sdf_reshaped.astype(np.float32))

    def _compute_sdf_batch(self, points):
        
        # Compute SDF using trimesh (CPU).
        # trimesh.proximity.signed_distance is POSITIVE INSIDE and negative
        # outside -- the opposite of this engine's convention -- so the result
        # is negated below. The comment here previously claimed trimesh's sign
        # already matched and no negation was applied, which inverted every
        # imported mesh (issue #86).
        try:
            # Batch the query to prevent Segmentation Faults on large grids
            batch_size = 2000
            sdf_parts = []
            total_points = len(points)
            for i in range(0, total_points, batch_size):
                if i % (batch_size * 20) == 0:
                    log.info(f"  Progress: {i / total_points * 100:.1f}%")
                batch = points[i : i + batch_size]
                d = trimesh.proximity.signed_distance(self.mesh, batch)
                sdf_parts.append(d)
            sdf = np.concatenate(sdf_parts)
            log.info("  Progress: 100.0%")
            return -sdf
        except Exception as e:
            if "rtree" in str(e) or isinstance(e, ImportError):
                log.warning("\n[FluidForm Error] Missing Dependency: 'rtree'")
                log.info("The mesh voxelization process requires the 'rtree' library.")
                log.warning("Please install it using: pip install rtree")
                log.warning("Note: You may also need 'libspatialindex' (brew install spatialindex or apt-get install libspatialindex-dev)\n")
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
            d = ti.Vector([ti.max(q.x, 0.0), ti.max(q.y, 0.0),
                           ti.max(q.z, 0.0)]).norm() + self.padding_min
            
        return d
