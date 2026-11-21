import logging
import math
import taichi as ti
import numpy as np
import trimesh
from .geometry_object import GeometryObject
from ._runtime import ensure_init

log = logging.getLogger("fluidform")

# Sentinel for "no triangle reached this voxel".
_UDF_FAR = 1e30

# Face-voxel pairs processed at once by the band voxelisation (memory bound).
_PAIR_CHUNK = 1 << 22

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


def _closest_point_on_triangle(p, a, b, c):
    """Closest point to each row of `p` on the triangle (a, b, c) of the same row.

    Returns (points (N, 3), region (N,)): the region is the Voronoi region
    code (`_REG_*`) that produced the point, which the caller needs to pick
    the right pseudonormal for the sign test.

    Voronoi-region form from Ericson, *Real-Time Collision Detection* §5.1.5:
    the three vertex regions and three edge regions are tested, in that
    order, before the face interior. float32 throughout, as the Taichi kernel
    this replaced was.
    """
    f32 = np.float32
    ab, ac, ap = b - a, c - a, p - a
    dot = lambda u, v: (u * v).sum(axis=1)
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp = p - b
    d3, d4 = dot(ab, bp), dot(ac, bp)
    cp = p - c
    d5, d6 = dot(ab, cp), dot(ac, cp)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = va + vb + vc

    c_a = (d1 <= 0.0) & (d2 <= 0.0)
    c_b = (d3 >= 0.0) & (d4 <= d3)
    c_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    c_c = (d6 >= 0.0) & (d5 <= d6)
    c_ca = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    c_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    # A zero-area triangle can fall through every region test: clamp it to a
    # vertex instead of dividing.
    degenerate = np.abs(denom) < 1e-20

    with np.errstate(divide="ignore", invalid="ignore"):
        e_ab = a + (d1 / (d1 - d3))[:, None] * ab
        e_ca = a + (d2 / (d2 - d6))[:, None] * ac
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        e_bc = b + w[:, None] * (c - b)
        inv = f32(1.0) / denom
        face = a + ab * (vb * inv)[:, None] + ac * (vc * inv)[:, None]

    conds = [c_a, c_b, c_ab, c_c, c_ca, c_bc, degenerate]
    pts = np.select([k[:, None] for k in conds], [a, b, e_ab, c, e_ca, e_bc, a], default=face)
    reg = np.select(conds, [_REG_VERT_A, _REG_VERT_B, _REG_EDGE_AB, _REG_VERT_C, _REG_EDGE_CA,
                            _REG_EDGE_BC, _REG_VERT_A], default=_REG_FACE)
    return pts.astype(f32), reg



# The same two passes on the GPU (wgpu): one thread per triangle. The min-
# reduction is an atomicMin on the f32 bit pattern as u32 (for non-negative
# floats the bit pattern is monotonic in the value).
_BAND_WGSL = """
struct Params { origin: vec4<f32>, spacing: vec4<f32>, radius: f32, res: u32, n_faces: u32, pad: u32 };
@group(0) @binding(0) var<uniform> U: Params;
@group(0) @binding(1) var<storage, read> TRI: array<vec4<f32>>;       // a, b, c per face
@group(0) @binding(2) var<storage, read> NRM: array<vec4<f32>>;       // 7 pseudonormals per face
@group(0) @binding(3) var<storage, read> BOX: array<vec4<i32>>;       // lo, hi per face
@group(0) @binding(4) var<storage, read_write> UDF: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> SGN: array<f32>;

struct Closest { p: vec3<f32>, reg: u32 };

fn closest_on_triangle(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> Closest {
    let ab = b - a; let ac = c - a; let ap = p - a;
    let d1 = dot(ab, ap); let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { return Closest(a, 0u); }
    let bp = p - b;
    let d3 = dot(ab, bp); let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { return Closest(b, 1u); }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) { return Closest(a + (d1 / (d1 - d3)) * ab, 3u); }
    let cp = p - c;
    let d5 = dot(ab, cp); let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { return Closest(c, 2u); }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) { return Closest(a + (d2 / (d2 - d6)) * ac, 5u); }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return Closest(b + w * (c - b), 4u);
    }
    let denom = va + vb + vc;
    if (abs(denom) < 1e-20) { return Closest(a, 0u); }
    let inv = 1.0 / denom;
    return Closest(a + ab * (vb * inv) + ac * (vc * inv), 6u);
}

fn voxel_pos(i: i32, j: i32, k: i32) -> vec3<f32> {
    return U.origin.xyz + vec3<f32>(f32(i), f32(j), f32(k)) * U.spacing.xyz;
}

@compute @workgroup_size(64)
fn udf_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= U.n_faces) { return; }
    let a = TRI[3u * f].xyz; let b = TRI[3u * f + 1u].xyz; let c = TRI[3u * f + 2u].xyz;
    let lo = BOX[2u * f].xyz; let hi = BOX[2u * f + 1u].xyz;
    for (var i = lo.x; i <= hi.x; i++) {
        for (var j = lo.y; j <= hi.y; j++) {
            for (var k = lo.z; k <= hi.z; k++) {
                let p = voxel_pos(i, j, k);
                let d = length(p - closest_on_triangle(p, a, b, c).p);
                if (d <= U.radius) {
                    atomicMin(&UDF[(u32(i) * U.res + u32(j)) * U.res + u32(k)], bitcast<u32>(d));
                }
            }
        }
    }
}

@compute @workgroup_size(64)
fn sign_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= U.n_faces) { return; }
    let a = TRI[3u * f].xyz; let b = TRI[3u * f + 1u].xyz; let c = TRI[3u * f + 2u].xyz;
    let lo = BOX[2u * f].xyz; let hi = BOX[2u * f + 1u].xyz;
    for (var i = lo.x; i <= hi.x; i++) {
        for (var j = lo.y; j <= hi.y; j++) {
            for (var k = lo.z; k <= hi.z; k++) {
                let p = voxel_pos(i, j, k);
                let r = closest_on_triangle(p, a, b, c);
                let d = length(p - r.p);
                let idx = (u32(i) * U.res + u32(j)) * U.res + u32(k);
                let best = bitcast<f32>(atomicLoad(&UDF[idx]));
                if (d <= U.radius && d <= best * 1.0001 + 1e-9) {
                    let n = NRM[7u * f + r.reg].xyz;
                    var s = -1.0;
                    if (dot(p - r.p, n) >= 0.0) { s = 1.0; }
                    SGN[idx] = s * d;
                }
            }
        }
    }
}
"""


# Exact squared Euclidean distance transform, one axis per dispatch (Felzenszwalb
# & Huttenlocher's lower envelope of parabolas), one thread per grid line. The
# grid holds 0 at features and 1e30 elsewhere; after the three axis passes it
# holds the squared distance to the nearest feature, in world units (`s` is the
# voxel size along the axis, so anisotropic grids work).
_EDT_MAX = 512
_EDT_WGSL = """
struct Params { res: u32, axis: u32, s: f32, pad: u32 };
@group(0) @binding(0) var<uniform> U: Params;
@group(0) @binding(1) var<storage, read_write> G: array<f32>;
var<private> fl: array<f32, 512>;
var<private> vv: array<u32, 512>;
var<private> zz: array<f32, 513>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = U.res;
    let line = gid.x;
    if (line >= n * n) { return; }
    let a = line / n; let b = line % n;
    var base = (a * n + b) * n; var stride = 1u;            // axis 2
    if (U.axis == 0u) { base = a * n + b; stride = n * n; }
    else if (U.axis == 1u) { base = a * n * n + b; stride = n; }
    let s = U.s;
    for (var q = 0u; q < n; q++) { fl[q] = G[base + q * stride]; }
    var k = -1;
    for (var q = 0u; q < n; q++) {
        if (fl[q] >= 1e29) { continue; }
        var sq = -1e30;
        loop {
            if (k < 0) { break; }
            let vq = f32(vv[k]);
            let fq = f32(q);
            sq = ((fl[q] + fq * fq * s * s) - (fl[vv[k]] + vq * vq * s * s)) / (2.0 * s * (fq - vq));
            if (sq <= zz[k]) { k = k - 1; } else { break; }
        }
        if (k < 0) { sq = -1e30; }
        k = k + 1;
        vv[k] = q; zz[k] = sq; zz[k + 1] = 1e30;
    }
    if (k < 0) { return; }                                   // no feature on this line
    var j = 0;
    for (var q = 0u; q < n; q++) {
        let x = f32(q) * s;
        loop { if (zz[j + 1] < x) { j = j + 1; } else { break; } }
        let dx = x - f32(vv[j]) * s;
        G[base + q * stride] = dx * dx + fl[vv[j]];
    }
}
"""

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
        # The band voxelisation is the primary path; it needs scipy only for the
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

        self._voxelize_band()

    # ── Band voxelisation (NumPy) ─────────────────────────────────────────

    def _face_voxel_chunks(self, lo_idx, hi_idx):
        """Yield (face, i, j, k) arrays of every face-voxel pair, in chunks of
        about `_PAIR_CHUNK`: face f pairs with the voxels i0 <= i <= i1, ... of
        its own dilated box."""
        dims = np.maximum(hi_idx - lo_idx + 1, 0).astype(np.int64)        # (F, 3)
        counts = dims[:, 0] * dims[:, 1] * dims[:, 2]
        ends = np.cumsum(counts)
        start = 0
        while start < len(counts):
            base = ends[start - 1] if start else 0
            stop = int(np.searchsorted(ends, base + _PAIR_CHUNK, side="right"))
            stop = max(stop, start + 1)
            c = counts[start:stop]
            f = np.repeat(np.arange(start, stop), c)
            local = np.arange(int(c.sum())) - np.repeat(np.cumsum(c) - c, c)
            dj, dk = dims[f, 1], dims[f, 2]
            i = lo_idx[f, 0] + local // (dj * dk)
            j = lo_idx[f, 1] + (local // dk) % dj
            k = lo_idx[f, 2] + local % dk
            yield f, i, j, k
            start = stop

    def _band_wgsl(self, tris, normals, lo_idx, hi_idx, origin, spacing, radius):
        """`_voxelize_band`'s two passes on the GPU: (udf, signed) flat float32
        arrays, or None if wgpu isn't available (the caller uses NumPy)."""
        try:
            import wgpu
            from .ir import wgsl_run
            if not wgsl_run.available():
                return None
            dev = wgsl_run._get_device()
            f32 = np.float32
            F, res = len(tris), self.res
            pad4 = lambda a: np.concatenate([a, np.zeros(a.shape[:-1] + (1,), a.dtype)], axis=-1)
            tri = np.ascontiguousarray(pad4(tris.reshape(-1, 3)))
            nrm = np.ascontiguousarray(pad4(normals.reshape(-1, 3)).astype(f32))
            box = np.ascontiguousarray(pad4(np.stack([lo_idx, hi_idx], axis=1).reshape(-1, 3).astype(np.int32)))
            params = np.zeros(12, np.float32)
            params[0:3], params[4:7], params[8] = origin, spacing, radius
            params = params.view(np.uint32).copy()
            params[9], params[10] = res, F
            S, C = wgpu.BufferUsage.STORAGE, wgpu.BufferUsage.COPY_SRC
            mk = lambda arr, usage: dev.create_buffer_with_data(data=np.ascontiguousarray(arr), usage=usage)
            far = np.full(res ** 3, _UDF_FAR, f32).view(np.uint32)
            bufs = [mk(params, wgpu.BufferUsage.UNIFORM), mk(tri, S), mk(nrm, S), mk(box, S),
                    mk(far, S | C), mk(np.zeros(res ** 3, f32), S | C)]
            module = dev.create_shader_module(code=_BAND_WGSL)
            entries = [{"binding": i, "resource": {"buffer": b, "offset": 0, "size": b.size}}
                       for i, b in enumerate(bufs)]
            used = {"udf_pass": (0, 1, 3, 4), "sign_pass": (0, 1, 2, 3, 4, 5)}   # layout="auto" keeps only these
            for entry in ("udf_pass", "sign_pass"):     # the sign pass reads the finished udf
                pipe = dev.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": entry})
                bg = dev.create_bind_group(layout=pipe.get_bind_group_layout(0),
                                           entries=[e for e in entries if e["binding"] in used[entry]])
                enc = dev.create_command_encoder()
                cp = enc.begin_compute_pass()
                cp.set_pipeline(pipe)
                cp.set_bind_group(0, bg)
                cp.dispatch_workgroups((F + 63) // 64)
                cp.end()
                dev.queue.submit([enc.finish()])
            udf = np.frombuffer(dev.queue.read_buffer(bufs[4]), np.uint32).view(f32).copy()
            signed = np.frombuffer(dev.queue.read_buffer(bufs[5]), f32).copy()
            return udf, signed
        except Exception as e:       # no adapter, a device limit: NumPy does it
            log.warning(f"[FluidForm] GPU mesh voxelisation unavailable ({type(e).__name__}); using NumPy")
            return None

    def _voxelize_band(self, use_wgsl=True):
        """Exact signed distance for the voxels within `_BAND_VOXELS` of the
        surface, then the rest filled by `_fill_beyond_band`.

        Per *triangle*, not per voxel: each triangle visits only the voxels in
        its own AABB dilated by the band radius, so the work follows surface
        area, not grid volume. Two passes over those pairs: the unsigned
        distance (a min-reduction per voxel), then the sign, for the pairs
        that match the reduced minimum.

        Sign comes from the **angle-weighted pseudonormal** (Baerentzen &
        Aanaes 2005) of whichever feature of the winning triangle the closest
        point actually landed on, `sign = dot(p - closest_point, pseudonormal)`.
        The plain face normal is the classic mistake: a mesh whose triangles
        are far smaller than a voxel has most closest points on a shared edge
        or vertex, where one face's normal says nothing about which side of
        the *surface* the point is on. A voxel is claimed by any triangle whose
        distance matches the minimum (ties are genuine, and on a watertight
        mesh every tied feature gives the same sign).
        """
        import scipy.ndimage
        f32 = np.float32
        res = self.res
        origin = self.bounds_min.to_numpy().astype(f32)
        spacing = self.spacing.astype(f32)
        # Exact band width, in world units. Matches the 4-voxel dilation the
        # CPU path used, so the region covered by exact distances is
        # unchanged -- only how it is computed.
        radius = f32(float(self.spacing.max()) * _BAND_VOXELS)

        tris = np.asarray(self.mesh.vertices, dtype=f32)[self.mesh.faces]
        n_faces = len(tris)
        fn, ne, nv = self._pseudonormals()
        # Pseudonormal per (face, region): vertices A, B, C, edges AB, BC, CA, face.
        normals = np.concatenate([nv, ne, fn[:, None, :]], axis=1)         # (F, 7, 3)

        lo = tris.min(axis=1) - radius
        hi = tris.max(axis=1) + radius
        lo_idx = np.maximum(np.floor((lo - origin) / spacing).astype(np.int64), 0)
        hi_idx = np.minimum(np.ceil((hi - origin) / spacing).astype(np.int64), res - 1)

        log.info(f"Voxelizing ({n_faces:,} triangles -> {res}^3 grid, band radius {radius:.3f})...")

        got = self._band_wgsl(tris, normals, lo_idx, hi_idx, origin, spacing, radius) if use_wgsl else None
        if got is not None:
            udf, signed = got
            udf, signed = udf.reshape(res, res, res), signed.reshape(res, res, res)
            band = udf < radius * 0.999   # voxels a triangle actually reached
            self.mesh_sdf_grid.from_numpy(self._fill_beyond_band(signed, band, self.spacing, scipy.ndimage))
            return

        def pairs():
            for f, i, j, k in self._face_voxel_chunks(lo_idx, hi_idx):
                p = origin + np.stack([i, j, k], axis=1).astype(f32) * spacing
                q, reg = _closest_point_on_triangle(p, tris[f, 0], tris[f, 1], tris[f, 2])
                d = np.linalg.norm(p - q, axis=1).astype(f32)
                yield f, (i * res + j) * res + k, p, q, reg, d

        udf = np.full(res ** 3, _UDF_FAR, f32)
        for f, flat, p, q, reg, d in pairs():
            m = d <= radius
            np.minimum.at(udf, flat[m], d[m])

        signed = np.zeros(res ** 3, f32)
        for f, flat, p, q, reg, d in pairs():
            m = (d <= radius) & (d <= udf[flat] * f32(1.0001) + f32(1e-9))
            n = normals[f[m], reg[m]]
            sign = np.where(((p[m] - q[m]) * n).sum(axis=1) >= 0.0, f32(1.0), f32(-1.0))
            signed[flat[m]] = sign * d[m]

        udf = udf.reshape(res, res, res)
        band = udf < radius * 0.999   # voxels a triangle actually reached
        self.mesh_sdf_grid.from_numpy(
            self._fill_beyond_band(signed.reshape(res, res, res), band, self.spacing, scipy.ndimage))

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

    def _distance_to_band(self, outside_band, spacing, ndi):
        """Euclidean distance (world units) from each voxel to the nearest band
        voxel: on the GPU (three exact axis passes) up to `_EDT_MAX` voxels
        per side, else scipy's."""
        res = self.res
        if res <= _EDT_MAX:
            try:
                import wgpu
                from .ir import wgsl_run
                if wgsl_run.available():
                    dev = wgsl_run._get_device()
                    grid = np.where(outside_band, np.float32(1e30), np.float32(0.0)).astype(np.float32)
                    S = wgpu.BufferUsage.STORAGE
                    gbuf = dev.create_buffer_with_data(data=grid, usage=S | wgpu.BufferUsage.COPY_SRC)
                    module = dev.create_shader_module(code=_EDT_WGSL)
                    pipe = dev.create_compute_pipeline(layout="auto", compute={"module": module, "entry_point": "main"})
                    for axis in range(3):
                        prm = np.array([res, axis, 0, 0], np.uint32)
                        prm[2] = np.float32(spacing[axis]).view(np.uint32)
                        ubuf = dev.create_buffer_with_data(data=prm, usage=wgpu.BufferUsage.UNIFORM)
                        bg = dev.create_bind_group(layout=pipe.get_bind_group_layout(0), entries=[
                            {"binding": 0, "resource": {"buffer": ubuf, "offset": 0, "size": ubuf.size}},
                            {"binding": 1, "resource": {"buffer": gbuf, "offset": 0, "size": gbuf.size}}])
                        enc = dev.create_command_encoder()
                        cp = enc.begin_compute_pass()
                        cp.set_pipeline(pipe)
                        cp.set_bind_group(0, bg)
                        cp.dispatch_workgroups((res * res + 63) // 64)
                        cp.end()
                        dev.queue.submit([enc.finish()])
                    d2 = np.frombuffer(dev.queue.read_buffer(gbuf), np.float32).reshape(res, res, res)
                    return np.sqrt(np.minimum(d2, np.float32(1e29)))
            except Exception as e:
                log.warning(f"[FluidForm] GPU distance transform unavailable ({type(e).__name__}); using scipy")
        return ndi.distance_transform_edt(outside_band, sampling=tuple(spacing))

    def _fill_beyond_band(self, signed, band, spacing, ndi):
        """Fill the voxels no triangle reached.

        Inside the band both magnitude and sign are already exact. Outside
        it, neither is known, and both are cheap to supply approximately:

        * magnitude -- distance to the band, plus the band radius less one
          voxel diagonal. Take a point p beyond the band and the segment to
          its nearest surface point: the distance falls along it at unit
          rate, so the point on it at distance `radius - diag/2` from the
          surface is `d(p) - radius + diag/2` from p, and the grid vertex
          nearest that point is within `diag/2` of it, so at most `radius`
          from the surface: a band vertex. Hence
          `to_band <= d(p) - radius + diag`, and the stored value never
          over-estimates the distance, which is the direction sphere tracing
          needs it to err in (issue #86). The distance to the band alone,
          as before, was short by most of the band radius everywhere deep,
          so an inward offset or shell of an imported mesh landed that much
          too deep, and the field stepped back up by as much where the band
          ended.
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
            to_band = self._distance_to_band(outside_band, spacing, ndi)
            radius = float(np.max(spacing)) * _BAND_VOXELS
            beyond = to_band + max(radius - float(np.linalg.norm(spacing)), 0.0)
            out = np.where(outside_band, sign * beyond, signed).astype(np.float32)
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
