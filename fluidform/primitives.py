import math
import numpy as np
from .geometry_object import GeometryObject
from dataclasses import dataclass
from typing import Optional
from .vec import Vec

class Primitives(GeometryObject):
    """Base class of the built-in shapes. Not used directly.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

class Box(Primitives):
    """A box.

    Args:
        center: Centre in world space.
        bounds: Half-extents ``(hx, hy, hz)``; the box measures twice that on each axis.
        orientation: Rotation as a unit quaternion ``(x, y, z, w)``.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    def __init__(self, center, bounds, orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.bounds = bounds
        self.orientation = orientation

    def aabb_hint(self):
        b = self.bounds
        return ((-float(b[0]), -float(b[1]), -float(b[2])),
                (float(b[0]), float(b[1]), float(b[2])))

class Sphere(Primitives):
    """A sphere.

    Args:
        center: Centre in world space.
        radius: Radius.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    def __init__(self, center, radius, **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.radius = radius

    def aabb_hint(self):
        r = float(self.radius)
        return ((-r, -r, -r), (r, r, r))

class Torus(Primitives):
    """A torus whose ring lies in the local XZ plane.

    Args:
        center: Centre in world space.
        tx: Ring radius, from the centre of the torus to the centre of the tube.
        ty: Tube radius.
        orientation: Rotation as a unit quaternion ``(x, y, z, w)``.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    def __init__(self, center, tx, ty, orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.tx = tx
        self.ty = ty
        self.orientation = orientation

    def aabb_hint(self):
        rr = float(self.tx) + float(self.ty)
        ty = float(self.ty)
        return ((-rr, -ty, -rr), (rr, ty, rr))

class Cylinder(Primitives):
    """A solid cylinder along the local Y axis.

    Args:
        radius: Radius.
        height: Full length along Y.
        center: Centre in world space.
        orientation: Rotation as a unit quaternion ``(x, y, z, w)``.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    def __init__(self, radius, height, center=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.radius = radius
        self.height = height
        self.center = center
        self.orientation = orientation

    def aabb_hint(self):
        r = float(self.radius)
        hh = float(self.height) * 0.5
        return ((-r, -hh, -r), (r, hh, r))

class Pipe(Primitives):
    """A hollow tube along the local Y axis.

    Args:
        height: Full length along Y.
        radius: Mid-wall radius; the outer radius is ``radius + thickness / 2``.
        thickness: Wall thickness.
        center: Centre in world space.
        orientation: Rotation as a unit quaternion ``(x, y, z, w)``.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    def __init__(self, height, radius, thickness, center=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.height = height
        self.radius = radius
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    def aabb_hint(self):
        r = float(self.radius) + float(self.thickness) * 0.5
        hh = float(self.height) * 0.5
        return ((-r, -hh, -r), (r, hh, r))

def Capsule(height, radius, center=(0.0, 0.0, 0.0),
            orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
    """Capsule (cylinder capped with hemispheres), along the local Y axis.

    A capsule is mathematically a RoundCone with equal end radii
    (r1 == r2 == radius) — same formula, numerically verified identical
    across the caps, the cylindrical midsection, and the endpoints. Kept as
    a thin factory under this name (rather than a duplicate SDF/type_id) so
    the ergonomic constructor stays available without the redundant
    implementation; the object it returns is a RoundCone instance.

    Parameters
    ----------
    height      : float — distance between the two hemisphere centres
    radius      : float — capsule radius
    center      : (x, y, z)
    orientation : quaternion (xyzw)
    """
    return RoundCone(center=center, r1=radius, r2=radius, height=height,
                      orientation=orientation, **kwargs)

class Cone(Primitives):
    """A truncated cone with flat ends, along the local Y axis.

    Args:
        radius_1: Radius at the bottom (``y = -height / 2``), stored as ``r1``.
        radius_2: Radius at the top, stored as ``r2``.
        height: Full length along Y, stored as ``h``.
        center: Centre in world space.
        orientation: Rotation as a unit quaternion ``(x, y, z, w)``.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    def __init__(self, radius_1, radius_2, height, center=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.r1 = radius_1
        self.r2 = radius_2
        self.h = height
        self.center = center
        self.orientation = orientation

    def aabb_hint(self):
        rr = max(float(self.r1), float(self.r2))
        hh = float(self.h) * 0.5
        return ((-rr, -hh, -rr), (rr, hh, rr))

class Helix(Primitives):
    """A coil of round wire around the local Y axis.

    Args:
        radius: Coil radius.
        height: Full length along Y.
        pitch: Rise per turn.
        thickness: Radius of the wire.
        center: Centre in world space.
        orientation: Rotation as a unit quaternion ``(x, y, z, w)``.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    def __init__(self, radius, height, pitch, thickness, center=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.radius = radius
        self.height = height
        self.pitch = pitch
        self.thickness = thickness
        self.center = center
        self.orientation = orientation

    def aabb_hint(self):
        r = float(self.radius) + float(self.thickness)
        hh = float(self.height) * 0.5
        return ((-r, -hh, -r), (r, hh, r))

class Pyramid(Primitives):
    """Square-base pyramid, exact SDF (IQ sdPyramid).

    ``base_size`` is the full side length of the square base (in local XZ);
    the base sits at y = -height/2 and the apex at y = +height/2.

    Issue #172: this used to be a plane-intersection bound whose base was
    ``2*base_size`` across, while the GPU dispatch (_sdf_pyramid, what
    renders and exports) used the exact SDF at ``base_size`` across. Both
    now use the exact one, so the rendered shape is unchanged.
    """
    def __init__(self, height, base_size, center=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.h = height
        self.base = base_size
        self.center = center
        self.orientation = orientation

    def aabb_hint(self):
        # Widest cross-section is the base (y = -h/2): a square of side
        # `base`, so half-width base/2; y ranges [-h/2, h/2].
        hb = float(self.base) * 0.5
        hh = float(self.h) * 0.5
        return ((-hb, -hh, -hb), (hb, hh, hb))

def _hull_planes(points):
    """Outward face planes (normals, offsets) of the convex hull of ``points``.

    Coplanar facets (a cube's triangulated faces) are merged into one plane.
    Returns two empty lists when there is no 3D hull (fewer than four points,
    or all of them coplanar or collinear).
    """
    from scipy.spatial import ConvexHull, QhullError

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 4:
        return [], []
    try:
        eq = ConvexHull(pts).equations   # rows (nx, ny, nz, offset); n.x + offset <= 0 inside
    except QhullError:
        return [], []
    normals, dists = [], []
    for row in eq:
        n, d = row[:3], -row[3]
        if any(np.dot(n, m) > 1.0 - 1e-6 and abs(d - e) < 1e-6 for m, e in zip(normals, dists)):
            continue
        normals.append(n)
        dists.append(d)
    return ([Vec(n) for n in normals],
            [float(d) for d in dists])


class Polyhedron(Primitives):
    """The convex hull of ``points``: its face planes, and their distance baked
    into a ``grid_res``-cubed grid (the IR samples the grid inside it and the
    planes outside)."""

    def __init__(self, points, center=(0.0, 0.0, 0.0), orientation=(0.0, 0.0, 0.0, 1.0), grid_res=32, **kwargs):
        super().__init__(**kwargs)
        self.center = center
        self.orientation = orientation
        self.grid_res = grid_res
        self.bounds = Vec(0.0, 0.0, 0.0)

        # --- 3D convex hull -> face planes ---
        planes_n, planes_d = _hull_planes(points)
        if not planes_n:
            # Fewer than 4 points, or all coplanar/collinear: no solid.
            self.num_planes = 0
            self.plane_normals = np.zeros((1, 3), np.float32)
            self.plane_dists = np.zeros(1, np.float32)
            self.grid_min = Vec(0.0, 0.0, 0.0)
            self.grid_max = Vec(0.0, 0.0, 0.0)
            self.grid_size = Vec(0.0, 0.0, 0.0)
            self.inv_grid_size = Vec(0.0, 0.0, 0.0)
            self.sdf_field = np.zeros((1, 1, 1), np.float32)
            return

        self.num_planes = len(planes_n)
        self.plane_normals = np.array(planes_n, np.float32).reshape(-1, 3)
        self.plane_dists = np.array(planes_d, np.float32)

        # --- Voxel Grid Setup for SDF Baking ---
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        min_b, max_b = pts.min(axis=0), pts.max(axis=0)

        # Half-extent of the points about the origin
        self.bounds = Vec(np.maximum(np.abs(min_b), np.abs(max_b)))

        padding = 1.0
        self.grid_min = Vec(min_b - padding)
        self.grid_max = Vec(max_b + padding)
        self.grid_size = self.grid_max - self.grid_min
        self.inv_grid_size = Vec([1.0 / s if s > 1e-6 else 0.0 for s in self.grid_size])
        self.bake_sdf()

    def bake_sdf(self):
        """Fill ``sdf_field``: the max of the plane distances at each cell centre."""
        res = self.grid_res
        c = (np.arange(res, dtype=np.float32) + 0.5) / res
        n = self.plane_normals
        gmin = np.asarray(self.grid_min, np.float32)
        gsize = np.asarray(self.grid_size, np.float32)
        x, y, z = (gmin[k] + c * gsize[k] for k in range(3))
        d = np.full((res, res, res), -1e10, np.float32)
        for i in range(self.num_planes):
            np.maximum(d, (x[:, None, None] * n[i, 0] + y[None, :, None] * n[i, 1]
                           + z[None, None, :] * n[i, 2]) - self.plane_dists[i], out=d)
        self.sdf_field = d
def _cross3(a, b):
    """3-vector cross product; np.cross's per-call overhead dominated
    Spline's frame loop."""
    a0, a1, a2 = a
    b0, b1, b2 = b
    return np.array([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0])


def _median_bvh(obj, seg_min, seg_max):
    """Median-split BVH over segment boxes ``seg_min``/``seg_max`` (n, 3) into
    ``obj.bvh_min``/``bvh_max`` (float32) and ``bvh_left``/``bvh_right``/``bvh_seg``
    (int32, -1 where none).

    Each node splits its segments at the median along its box's longest axis
    (y on a tie with x only when strictly longest, likewise z) after a stable
    sort by box centre; nodes are laid out in preorder (node, left subtree,
    right subtree), root 0. Built a level at a time in NumPy: a recursive
    Python build took ~6 s on a 200k-segment wireframe.
    """
    seg_min = np.asarray(seg_min, np.float64).reshape(-1, 3)
    seg_max = np.asarray(seg_max, np.float64).reshape(-1, 3)
    n = len(seg_min)
    total = max(2 * n - 1, 0)
    bmin = np.zeros((total, 3))
    bmax = np.zeros((total, 3))
    left = np.full(total, -1, np.int32)
    right = np.full(total, -1, np.int32)
    seg = np.full(total, -1, np.int32)
    centres = (seg_min + seg_max) * 0.5
    perm = np.arange(n)
    s = np.zeros(1 if n else 0, np.int64)
    e = np.full(len(s), n, np.int64)
    ix = np.zeros(len(s), np.int64)
    while len(s):
        # Ranges in order, so reduceat's in-between spans (e_i, s_i+1) are empty.
        o = np.argsort(s, kind="stable")
        s, e, ix = s[o], e[o], ix[o]
        bounds = np.ravel(np.column_stack([s, e]))
        # (3, n + 1) rows: reduceat along a contiguous axis (axis 0 of (n, 3) is ~50x slower).
        pad_min = np.ascontiguousarray(np.vstack([seg_min[perm], seg_min[:1]]).T)
        pad_max = np.ascontiguousarray(np.vstack([seg_max[perm], seg_max[:1]]).T)
        mn = np.minimum.reduceat(pad_min, bounds, axis=1)[:, ::2].T
        mx = np.maximum.reduceat(pad_max, bounds, axis=1)[:, ::2].T
        bmin[ix], bmax[ix] = mn, mx
        m = e - s
        leaf = m == 1
        seg[ix[leaf]] = perm[s[leaf]]
        s, e, ix, m, mn, mx = s[~leaf], e[~leaf], ix[~leaf], m[~leaf], mn[~leaf], mx[~leaf]
        if not len(s):
            break
        ex, ey, ez = (mx - mn).T
        axis = np.where((ey > ex) & (ey > ez), 1, 0)
        axis = np.where((ez > ex) & (ez > ey), 2, axis)
        # Stable sort of each node's segments by centre along its axis.
        node = np.repeat(np.arange(len(s)), m)
        pos = np.repeat(s, m) + np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m)
        items = perm[pos]
        order = np.lexsort((centres[items, axis[node]], node))
        perm[pos] = items[order]
        half = m // 2
        mid = s + half
        li, ri = ix + 1, ix + 2 * half      # left subtree has 2*half - 1 nodes
        left[ix], right[ix] = li, ri
        s, e, ix = np.concatenate([s, mid]), np.concatenate([mid, e]), np.concatenate([li, ri])
    obj.bvh_min = bmin.astype(np.float32)
    obj.bvh_max = bmax.astype(np.float32)
    obj.bvh_left, obj.bvh_right, obj.bvh_seg = left, right, seg


def _bvh_dicts(obj, wrap=lambda v: v):
    """``obj``'s BVH as a list of node dicts (``min``, ``max``, ``left``,
    ``right``, ``seg``), the shape it had before #178, for anything inspecting it."""
    return [{'min': wrap(mn.astype(np.float64)), 'max': wrap(mx.astype(np.float64)),
             'left': int(l), 'right': int(r), 'seg': int(sg)}
            for mn, mx, l, r, sg in zip(obj.bvh_min, obj.bvh_max, obj.bvh_left, obj.bvh_right, obj.bvh_seg)]


def _capsule_dist(seg_a, seg_b, r_a, r_b):
    """``dist(p, s)``: from points ``p`` (M, 3) to the tapered capsules ``s`` (M,),
    radius ``r_a`` at ``seg_a`` running to ``r_b`` at ``seg_b``."""
    a, b = np.asarray(seg_a, np.float64), np.asarray(seg_b, np.float64)
    ra, rb = np.asarray(r_a, np.float64), np.asarray(r_b, np.float64)
    ba = b - a
    bb = np.einsum("ij,ij->i", ba, ba)
    inv_bb = np.where(bb > 0.0, 1.0 / np.where(bb > 0.0, bb, 1.0), 0.0)   # a zero-length segment is its point

    def dist(p, s):
        pa = p - a[s]
        h = np.clip(np.einsum("ij,ij->i", pa, ba[s]) * inv_bb[s], 0.0, 1.0)
        return np.linalg.norm(pa - ba[s] * h[:, None], axis=1) - (ra[s] * (1.0 - h) + rb[s] * h)
    return dist


def _bake_segments(grid_min, grid_size, res, seg_a, seg_b, dist, lo_off, hi_off, gpu=None):
    """The exact segment bake (``segment_bake.bake``): on the GPU when ``gpu``
    is given and there is one, else coarse-to-fine in NumPy."""
    from . import segment_bake
    return segment_bake.bake(grid_min, grid_size, res, seg_a, seg_b, dist, lo_off, hi_off, gpu)


def _gpu_capsules(obj, r_a, r_b):
    """A zero-argument GPU bake of ``obj``'s segments as tapered capsules over its BVH."""
    def run():
        from . import segment_bake
        segs = np.zeros((len(obj.seg_a), 2, 4), np.float32)
        segs[:, 0, :3], segs[:, 0, 3] = obj.seg_a, r_a
        segs[:, 1, :3], segs[:, 1, 3] = obj.seg_b, r_b
        reach = float(max(np.max(r_a), np.max(r_b))) if len(segs) else 0.0
        return segment_bake.bake_gpu(obj.grid_min, obj.grid_size, obj.grid_res, segs, obj.bvh_min,
                                     obj.bvh_max, obj.bvh_left, obj.bvh_right, obj.bvh_seg, reach)
    return run

class Spline(Primitives):
    """A round tube along a Catmull-Rom curve through ``points``.

    The tube is converted to a distance grid at construction.

    Args:
        points: Control points, world space.
        radius: Tube radius.
        radii: One tube radius per point; overrides ``radius``.
        closed: Close the curve. None closes it when the first and last
            points coincide.
        subdivisions: Straight pieces per span.
        grid_res: Cells per axis of the distance grid.
        adaptive: Subdivide each span to ``tolerance`` instead.
        tolerance: Largest deviation from the curve when ``adaptive``.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    def __init__(self, points, radius=0.1, radii=None, closed=None, subdivisions=40, grid_res=64, adaptive=False, tolerance=0.01, **kwargs):
        super().__init__(**kwargs)
        
        # Construction maths is NumPy float64 (issue #178); before that, an
        # 80-point spline at subdivisions=40 took ~22 s.
        # Tests/test_issue178_spline_numpy.py pins the results.
        ctrl_points = [np.asarray(p, dtype=np.float64).reshape(3) for p in points]

        if closed is None:
            if len(ctrl_points) > 2 and np.linalg.norm(ctrl_points[0] - ctrl_points[-1]) < 1e-4:
                closed = True
                ctrl_points.pop()
                if radii is not None and isinstance(radii, list) and len(radii) == len(ctrl_points) + 1:
                    radii = radii[:-1]
            else:
                closed = False

        ctrl_radii = radii if radii is not None else [radius] * len(ctrl_points)

        # Determine max radius for conservative bounds/pruning
        # Ensure we don't shrink the radius if a larger one was passed (e.g. by Sweep)
        self.radius = max(radius, max(ctrl_radii) if len(ctrl_radii) else 0.0)

        n = len(ctrl_points)
        P = np.array(ctrl_points, dtype=np.float64).reshape(n, 3)
        R = np.array([float(r) for r in ctrl_radii[:n]], dtype=np.float64)
        num_spans = n if closed else n - 1

        # Catmull-Rom control indices per span; open ends duplicate the end
        # control point.
        i1 = np.arange(max(num_spans, 0))
        i0, i2, i3 = (i1 - 1) % max(n, 1), (i1 + 1) % max(n, 1), (i1 + 2) % max(n, 1)
        if not closed and num_spans > 0:
            i0[0] = i1[0]
            i3[n - 2] = i2[n - 2]

        if adaptive:
            pts_chunks, rad_chunks = [], []
            for s in range(num_spans):
                p0, p1, p2, p3 = P[i0[s]], P[i1[s]], P[i2[s]], P[i3[s]]
                r0, r1, r2, r3 = R[i0[s]], R[i1[s]], R[i2[s]], R[i3[s]]
                sp = [self.catmull_rom(p0, p1, p2, p3, 0.0)]
                sr = [self.catmull_rom(r0, r1, r2, r3, 0.0)]
                self.recursive_subdivide(p0, p1, p2, p3, r0, r1, r2, r3, 0.0, 1.0, sp, sr, tolerance, 0)
                pts_chunks.append(np.array(sp).reshape(-1, 3))
                rad_chunks.append(np.array(sr, dtype=np.float64).reshape(-1))
            spine = np.concatenate(pts_chunks) if pts_chunks else np.zeros((0, 3))
            spine_r = np.concatenate(rad_chunks) if rad_chunks else np.zeros(0)
        else:
            # Every span x every sample in one batch. t values (and their
            # powers) are Python floats, as the old per-point loop used.
            ts = [0.0] + [(j + 1) / subdivisions for j in range(subdivisions - 1)]
            spine = self._catmull_rom_batch(P[i0], P[i1], P[i2], P[i3], ts).reshape(-1, 3)
            spine_r = self._catmull_rom_batch(R[i0], R[i1], R[i2], R[i3], ts).reshape(-1)

        if closed:
            spine = np.vstack([spine, spine[:1]])
            spine_r = np.append(spine_r, spine_r[0])
        else:
            spine = np.vstack([spine, P[-1:]])
            spine_r = np.append(spine_r, float(ctrl_radii[-1]))

        num_spine = len(spine)
        self.num_segments = num_spine - 1

        # --- Parallel Transport Frames ---
        # Calculate frames for all points (useful for Sweep and twisting)
        with np.errstate(divide='ignore', invalid='ignore'):
            tangents = self._normalized(np.roll(spine, -1, axis=0) - np.roll(spine, 1, axis=0))
            if not closed:
                tangents[0] = self._normalized(spine[1] - spine[0])
                tangents[-1] = self._normalized(spine[-1] - spine[-2])
            frames_n, frames_b = self._transport_frames(tangents)

        # --- Store Segments (float32, as the GPU reads them) ---
        f32 = np.float32
        self.seg_a, self.seg_b = spine[:-1].astype(f32), spine[1:].astype(f32)
        self.seg_n_a, self.seg_n_b = frames_n[:-1].astype(f32), frames_n[1:].astype(f32)
        self.seg_b_a, self.seg_b_b = frames_b[:-1].astype(f32), frames_b[1:].astype(f32)
        self.seg_r_a, self.seg_r_b = spine_r[:-1].astype(f32), spine_r[1:].astype(f32)

        # --- BVH over the segments ---
        self._build_bvh(spine)

        # --- Voxel Grid Setup ---
        # 1. Bounding Box of the spine points
        min_b = Vec(spine.min(axis=0))
        max_b = Vec(spine.max(axis=0))

        # Add padding for the radius + some margin for the SDF field
        padding = self.radius * 2.0 + 2.0
        self.grid_min = min_b - padding
        self.grid_max = max_b + padding
        self.grid_size = self.grid_max - self.grid_min
        self.inv_grid_size = Vec(1.0 / self.grid_size)
        self.grid_res = grid_res
        # 2. Bake the SDF
        self.bake_sdf()

    @staticmethod
    def _normalized(v):
        """v / |v| along the last axis: 1/|v| times v, NaN for zero-length
        (no epsilon)."""
        v = np.asarray(v, dtype=np.float64)
        return (1.0 / np.sqrt(np.sum(v * v, axis=-1, keepdims=True))) * v

    @staticmethod
    def _catmull_rom_batch(p0, p1, p2, p3, ts):
        """catmull_rom() for every span (leading axis) x every t in ``ts``.
        Returns shape (spans, len(ts)) + p.shape[1:]."""
        extra = (1,) * (np.ndim(p0) - 1)
        t1 = np.array(ts, dtype=np.float64).reshape((1, -1) + extra)
        t2 = np.array([t ** 2 for t in ts], dtype=np.float64).reshape(t1.shape)
        t3 = np.array([t ** 3 for t in ts], dtype=np.float64).reshape(t1.shape)
        p0, p1, p2, p3 = (np.asarray(p, dtype=np.float64)[:, None] for p in (p0, p1, p2, p3))
        return 0.5 * (
            (2.0 * p1) +
            (-p0 + p2) * t1 +
            (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 +
            (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )

    def _transport_frames(self, tangents):
        """Parallel-transport normal/binormal along ``tangents`` (N, 3).
        Sequential by nature."""
        num_spine = len(tangents)
        frames_n = np.empty((num_spine, 3))
        frames_b = np.empty((num_spine, 3))

        # Initial Frame
        t0 = tangents[0]
        up = np.array([0.0, 1.0, 0.0])
        if abs(t0.dot(up)) > 0.9: up = np.array([0.0, 0.0, 1.0])
        n0 = self._normalized(_cross3(t0, up))
        frames_n[0] = n0
        frames_b[0] = self._normalized(_cross3(t0, n0))

        n_prev = n0
        for i in range(1, num_spine):
            t_prev = tangents[i - 1]
            t_curr = tangents[i]

            axis = _cross3(t_prev, t_curr)
            if math.sqrt(axis.dot(axis)) < 1e-6:
                n_curr = n_prev
            else:
                k = self._normalized(axis)
                angle = math.acos(max(-1.0, min(1.0, t_prev.dot(t_curr))))
                c = math.cos(angle)
                s = math.sin(angle)
                n_curr = n_prev * c + _cross3(k, n_prev) * s + k * k.dot(n_prev) * (1 - c)
                n_curr = self._normalized(n_curr)

            frames_n[i] = n_curr
            frames_b[i] = self._normalized(_cross3(t_curr, n_curr))
            n_prev = n_curr
        return frames_n, frames_b

    def _build_bvh(self, spine_points):
        """Median-split BVH over the segment AABBs (``_median_bvh``)."""
        P = np.asarray(spine_points, dtype=np.float64)
        _median_bvh(self, np.minimum(P[:-1], P[1:]), np.maximum(P[:-1], P[1:]))

    @property
    def bvh_nodes(self):
        """The BVH as node dicts (built on demand from the flat arrays)."""
        return _bvh_dicts(self)

    def bake_sdf(self):
        """Fill ``sdf_field`` with the distance to the tapered tube at each cell
        centre (the nearest segment's capsule, its radius interpolated along it)."""
        ra, rb = self.seg_r_a.astype(np.float64), self.seg_r_b.astype(np.float64)
        self.sdf_field = _bake_segments(self.grid_min, self.grid_size, self.grid_res, self.seg_a, self.seg_b,
                                        _capsule_dist(self.seg_a, self.seg_b, ra, rb),
                                        np.minimum(ra, rb), np.maximum(ra, rb), _gpu_capsules(self, ra, rb))
    def catmull_rom(self, p0, p1, p2, p3, t):
        return 0.5 * (
            (2.0 * p1) +
            (-p0 + p2) * t +
            (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t**2 +
            (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t**3
        )

    def catmull_rom_tangent(self, p0, p1, p2, p3, t):
        return 0.5 * (
            (-p0 + p2) +
            2.0 * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t +
            3.0 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t**2
        )

    def recursive_subdivide(self, p0, p1, p2, p3, r0, r1, r2, r3, t1, t2, points, radii, tol, level):
        if level > 10: return
        
        t_mid = (t1 + t2) * 0.5
        v_mid = self.catmull_rom(p0, p1, p2, p3, t_mid)
        r_mid = self.catmull_rom(r0, r1, r2, r3, t_mid)
        
        # Position Error Check
        v1 = self.catmull_rom(p0, p1, p2, p3, t1)
        v2 = self.catmull_rom(p0, p1, p2, p3, t2)
        v_linear = (v1 + v2) * 0.5
        d = v_mid - v_linear
        dist_err = math.sqrt(d.dot(d))

        # Tangent/Angle Error Check
        tan1 = self.catmull_rom_tangent(p0, p1, p2, p3, t1)
        tan2 = self.catmull_rom_tangent(p0, p1, p2, p3, t2)
        tan_mid = self.catmull_rom_tangent(p0, p1, p2, p3, t_mid)
        
        def get_angle_err(v1, v2):
            n1, n2 = math.sqrt(v1.dot(v1)), math.sqrt(v2.dot(v2))
            if n1 > 1e-6 and n2 > 1e-6:
                return 1.0 - max(-1.0, min(1.0, v1.dot(v2) / (n1 * n2)))
            return 0.0

        angle_err = max(get_angle_err(tan1, tan_mid), get_angle_err(tan_mid, tan2))

        # Dynamic angle tolerance: tighter for larger radius to keep surface smooth
        # Clamp between ~5 deg (0.004) and ~30 deg (0.15)
        angle_tol = max(0.004, min(0.15, 4.0 * tol / max(self.radius, 1e-4)))

        if dist_err > tol or angle_err > angle_tol:
            self.recursive_subdivide(p0, p1, p2, p3, r0, r1, r2, r3, t1, t_mid, points, radii, tol, level + 1)
            points.append(v_mid)
            radii.append(r_mid)
            self.recursive_subdivide(p0, p1, p2, p3, r0, r1, r2, r3, t_mid, t2, points, radii, tol, level + 1)


class Sweep(Spline):
    """A cross-section swept along a Catmull-Rom curve.

    The section is the slice of ``primitive`` through its local XY plane, so
    place the primitive at the origin.

    Args:
        path_points: Control points of the path, world space.
        primitive: The shape whose XY slice is swept.
        radii: One scale factor per point.
        closed: Close the path. None closes it when the first and last
            points coincide.
        subdivisions: Straight pieces per span.
        grid_res: Cells per axis of the distance grid.
        adaptive: Subdivide each span to ``tolerance``.
        tolerance: Largest deviation from the path when ``adaptive``.
        **kwargs: Material and label keywords; see `GeometryObject`.
    """
    def __init__(self, path_points, primitive, radii=None, closed=None, subdivisions=40, grid_res=64, adaptive=True, tolerance=0.05, **kwargs):
        self.primitive = primitive
        
        # --- Adaptive Radius Calculation ---
        # Determine the maximum extent of the primitive from its local origin.
        # This is crucial for the Spline's adaptive subdivision to work correctly.
        # If the radius is underestimated, sharp corners won't be subdivided enough, causing artifacts.
        max_r = 1.0
        
        # 1. Try explicit radius/thickness (e.g., Sphere, Cylinder, Tube)
        if hasattr(primitive, 'radius'):
            max_r = primitive.radius
            if hasattr(primitive, 'thickness'):
                max_r += primitive.thickness
        
        # 2. Try Bounds (e.g., Box)
        elif hasattr(primitive, 'bounds'):
            max_r = float(np.linalg.norm(np.asarray(primitive.bounds, dtype=float)))
            
        # 3. Try Torus specific (Major + Minor radius)
        elif hasattr(primitive, 'tx') and hasattr(primitive, 'ty'):
            max_r = primitive.tx + primitive.ty
            
        # 4. Try Cone specific
        elif hasattr(primitive, 'r1') and hasattr(primitive, 'r2'):
            max_r = max(primitive.r1, primitive.r2)
            
        # 5. Try Pyramid/Base
        elif hasattr(primitive, 'base'):
            # Assuming base is distance from center to side, diagonal is larger.
            max_r = primitive.base * 1.5 

        # 6. Account for Center Offset
        # If the primitive is offset from (0,0,0), the sweep radius increases.
        if hasattr(primitive, 'center'):
            max_r += float(np.linalg.norm(np.asarray(primitive.center, dtype=float)))
            
        # Fallback safety
        if max_r < 1e-4: max_r = 1.0

        # Apply scaling from radii if provided
        max_scale = 1.0
        if radii is not None:
            max_scale = max(radii)

        # Initialize Spline with the calculated radius
        super().__init__(points=path_points, radius=max_r * max_scale, radii=radii, closed=closed, subdivisions=subdivisions, grid_res=grid_res, adaptive=adaptive, tolerance=tolerance, **kwargs)

    def bake_sdf(self):
        """Fill ``sdf_field``: at each cell centre, the nearest segment's swept
        cross-section -- the primitive's SDF in the segment's (normal, binormal)
        plane, scaled by the segment radius, capped at the segment ends."""
        prim = self.primitive.to_ir()
        from .ir.numpy_eval import evaluate
        a, b = self.seg_a.astype(np.float64), self.seg_b.astype(np.float64)
        n_a, n_b = self.seg_n_a.astype(np.float64), self.seg_n_b.astype(np.float64)
        b_a, b_b = self.seg_b_a.astype(np.float64), self.seg_b_b.astype(np.float64)
        r_a, r_b = self.seg_r_a.astype(np.float64), self.seg_r_b.astype(np.float64)

        def dist(p, s):
            ba = b[s] - a[s]
            pa = p - a[s]
            ba_len_sq = np.einsum("ij,ij->i", ba, ba)
            ba_len = np.sqrt(ba_len_sq)
            with np.errstate(divide="ignore", invalid="ignore"):
                dot_val = np.einsum("ij,ij->i", pa, ba) / ba_len
                h = np.where(ba_len_sq > 1e-8, np.clip(dot_val / ba_len, 0.0, 1.0), 0.0)
            z_signed = np.maximum(-dot_val, dot_val - ba_len)
            scale = np.maximum(1e-4, r_a[s] * (1.0 - h) + r_b[s] * h)
            hh = h[:, None]
            nv = n_a[s] * (1.0 - hh) + n_b[s] * hh
            bv = b_a[s] * (1.0 - hh) + b_b[s] * hh
            nv /= np.linalg.norm(nv, axis=1, keepdims=True)
            bv /= np.linalg.norm(bv, axis=1, keepdims=True)
            vec = pa - ba * hh
            uv0 = np.stack([np.einsum("ij,ij->i", vec, nv), np.einsum("ij,ij->i", vec, bv),
                            np.zeros(len(s))], axis=1)
            d2d = np.asarray(evaluate(prim, uv0 / scale[:, None]), np.float64) * scale
            inside = np.minimum(np.maximum(d2d, z_signed), 0.0)
            outside = np.hypot(np.maximum(d2d, 0.0), np.maximum(z_signed, 0.0))
            return inside + outside

        reach = float(self.radius)   # the cross-section lies within it of the centre line

        def gpu():
            from . import segment_bake
            segs = np.zeros((len(a), 6, 4), np.float32)
            segs[:, 0, :3], segs[:, 0, 3] = a, r_a
            segs[:, 1, :3], segs[:, 1, 3] = b, r_b
            segs[:, 2, :3], segs[:, 3, :3] = n_a, n_b
            segs[:, 4, :3], segs[:, 5, :3] = b_a, b_b
            return segment_bake.bake_gpu(self.grid_min, self.grid_size, self.grid_res, segs, self.bvh_min,
                                         self.bvh_max, self.bvh_left, self.bvh_right, self.bvh_seg,
                                         reach, section=prim)
        self.sdf_field = _bake_segments(self.grid_min, self.grid_size, self.grid_res,
                                        self.seg_a, self.seg_b, dist, -reach, reach, gpu)
class LineSegments(Primitives):
    """Line segments ``vertices[indices[i, 0]] -> vertices[indices[i, 1]]`` as
    round tubes of radius ``thickness``, baked into a ``grid_res``-cubed distance
    grid (unlit and flat-shaded by default)."""

    def __init__(self, vertices, indices, thickness=0.02, grid_res=128, **kwargs):
        if 'diffusivity' not in kwargs: kwargs['diffusivity'] = 0.0
        if 'emissivity' not in kwargs: kwargs['emissivity'] = 1.0
        if 'roughness' not in kwargs: kwargs['roughness'] = 1.0
        if 'metallic' not in kwargs: kwargs['metallic'] = 0.0
        color = kwargs.get('color', (1.0, 1.0, 1.0))
        if 'radiance' not in kwargs: kwargs['radiance'] = color

        super().__init__(**kwargs)
        self.thickness = thickness

        verts_np = np.array(vertices, dtype=np.float32).reshape(-1, 3)
        inds_np = np.array(indices, dtype=np.int32).reshape(-1, 2)
        self.num_segments = len(inds_np)
        self.seg_a = verts_np[inds_np[:, 0]]
        self.seg_b = verts_np[inds_np[:, 1]]

        self._setup_grid(self.seg_a, self.seg_b, grid_res)
        self._build_bvh(self.seg_a, self.seg_b)
        self.bake_sdf()

    def _build_bvh(self, seg_a, seg_b):
        """Median-split BVH over the segment AABBs (``_median_bvh``): the flat
        ``bvh_min``/``bvh_max``/``bvh_left``/``bvh_right``/``bvh_seg`` arrays."""
        _median_bvh(self, np.minimum(seg_a, seg_b), np.maximum(seg_a, seg_b))

    @property
    def bvh_nodes(self):
        """The BVH as node dicts (built on demand from the flat arrays)."""
        return _bvh_dicts(self, Vec)

    def _setup_grid(self, seg_a, seg_b, res):
        min_b = np.min(np.minimum(seg_a, seg_b), axis=0).astype(np.float64)
        max_b = np.max(np.maximum(seg_a, seg_b), axis=0).astype(np.float64)

        padding = self.thickness * 2.0 + 2.0
        self.grid_min = Vec(min_b - padding)
        self.grid_max = Vec(max_b + padding)
        self.grid_size = self.grid_max - self.grid_min
        self.inv_grid_size = Vec(1.0 / self.grid_size)
        self.grid_res = res

    def bake_sdf(self):
        """Fill ``sdf_field`` with the distance to the nearest tube at each cell centre."""
        t = float(self.thickness)
        r = np.full(self.num_segments, t)
        self.sdf_field = _bake_segments(self.grid_min, self.grid_size, self.grid_res, self.seg_a, self.seg_b,
                                        _capsule_dist(self.seg_a, self.seg_b, r, r), t, t,
                                        _gpu_capsules(self, r, r))
# ---------------------------------------------------------------------------
# RevolutionSolid — sweep a 2D (r, z) profile around the Y axis
# ---------------------------------------------------------------------------

class RevolutionSolid(Primitives):
    """
    Solid of revolution: sweeps a closed 2D polygon [(r, z)] around the Y axis.

    The profile is defined in the r-z half-plane (r ≥ 0).
    Internally baked to a 3D SDF grid for fast GPU evaluation.

    Coordinate mapping
    ------------------
    The axial axis of the profile maps to the world Y axis by default
    (or overridden by `orientation`).  The profile z-coordinate becomes Y,
    and r maps to the XZ plane radius.

    Parameters
    ----------
    profile : list of (r, z) tuples
        Closed polygon in the r-z half-plane.  The first and last points
        are automatically connected.  Units: metres (scene units).
    center : Vec([x, y, z])
        World-space origin for the solid (maps to z=0 in the profile).
    grid_res : int
        Resolution of the baked SDF grid on the longest axis. Default 64.
    orientation : Vec([qx, qy, qz, qw])
        Quaternion orientation of the revolution axis (default identity = Y axis).

    Examples
    --------
    >>> profile = [(r, z) for r, z in nozzle.full_profile()]
    >>> wall = RevolutionSolid(profile=profile,
    ...                        center=Vec([0, 0, 0]),
    ...                        grid_res=96)
    >>> wall.material = mat.stainless_steel
    """

    def __init__(self,
                 profile: list,
                 center=None,
                 grid_res: int = 64,
                 orientation=None,
                 **kwargs):
        super().__init__(**kwargs)

        if center is None:
            center = Vec([0.0, 0.0, 0.0])
        if orientation is None:
            orientation = Vec([0.0, 0.0, 0.0, 1.0])

        self.center = center
        self.orientation = orientation
        self.grid_res = grid_res

        # Bake the SDF grid (NumPy)
        self._bake(profile, grid_res)

    # --- Python-side baking --------------------------------------------------

    def _bake(self, profile: list, grid_res: int):
        """Pre-compute 3D SDF grid by revolving the 2D profile."""
        rs = np.array([p[0] for p in profile], dtype=np.float32)
        zs = np.array([p[1] for p in profile], dtype=np.float32)

        # Bounding box in 3D (symmetric in X/Z, bounded in Y by z-range),
        # padded on every side so the shape sits well inside the grid. Outside
        # the grid SDF() returns box distance + this padding, which is a true
        # lower bound (every shape point is at least `pad` inside the box).
        r_raw = float(rs.max())
        z_lo, z_hi = float(zs.min()), float(zs.max())
        pad = 0.1 * max(r_raw, z_hi - z_lo)
        self.grid_margin = pad
        r_max = r_raw + pad
        z_min = z_lo - pad
        z_max = z_hi + pad

        self.grid_min = Vec([-r_max, z_min, -r_max])
        self.grid_max = Vec([ r_max, z_max,  r_max])

        dx = (2.0 * r_max) / grid_res
        dy = (z_max - z_min) / grid_res
        dz = (2.0 * r_max) / grid_res
        self.grid_size = Vec([dx, dy, dz])
        self.inv_grid_size = Vec([1.0 / dx, 1.0 / dy, 1.0 / dz])

        # Compute SDF values at each grid vertex
        nx = grid_res + 1
        ny = grid_res + 1
        nz = grid_res + 1
        sdf_np = np.zeros((nx, ny, nz), dtype=np.float32)

        # The distance depends only on the radius and the height: work out each pair once.
        wx, wz = -r_max + np.arange(nx) * dx, -r_max + np.arange(nz) * dz
        radii, which = np.unique(np.sqrt(wx[:, None] ** 2 + wz[None, :] ** 2), return_inverse=True)
        section = _poly2d_sdf_grid(radii, z_min + np.arange(ny) * dy, rs, zs)
        sdf_np[:] = section[which.reshape(nx, nz)].transpose(0, 2, 1)

        self.sdf_field = sdf_np   # (nx, ny, nz) vertex samples, float32
        self.valid = True
def _poly2d_sdf_grid(r, z, rs, zs):
    """`_poly2d_sdf` at every pair of the radii ``r`` and heights ``z``: (len(r), len(z))."""
    r, z = np.asarray(r, np.float64)[:, None], np.asarray(z, np.float64)[None, :]
    rs, zs = np.asarray(rs, np.float64), np.asarray(zs, np.float64)
    best = np.full((r.shape[0], z.shape[1]), np.inf)
    inside = np.zeros(best.shape, bool)
    for r0, z0, r1, z1 in zip(rs, zs, np.roll(rs, -1), np.roll(zs, -1)):
        dr, dz = r1 - r0, z1 - z0
        long = dr * dr + dz * dz
        t = np.clip(((r - r0) * dr + (z - z0) * dz) / long, 0.0, 1.0) if long >= 1e-20 else 0.0
        np.minimum(best, (r - r0 - t * dr) ** 2 + (z - z0 - t * dz) ** 2, out=best)
        up = ((z0 <= z) & (z < z1)) | ((z1 <= z) & (z < z0))
        if up.any():
            inside ^= up & (r < r0 + (z - z0) / (z1 - z0) * dr)
    return np.where(inside, -1.0, 1.0) * np.sqrt(best)


def _poly2d_sdf(r: float, z: float, rs: np.ndarray, zs: np.ndarray) -> float:
    """
    Signed distance from point (r, z) to a closed 2D polygon in the r-z plane.

    Sign convention: negative inside the polygon, positive outside.
    Uses winding number for the sign and closest-segment for distance.
    """
    n = len(rs)
    min_dist_sq = float("inf")
    inside = False

    for i in range(n):
        j = (i + 1) % n
        r0, z0 = rs[i], zs[i]
        r1, z1 = rs[j], zs[j]

        # Closest point on segment
        dr, dz = r1 - r0, z1 - z0
        seg_len_sq = dr * dr + dz * dz
        if seg_len_sq < 1e-20:
            dist_sq = (r - r0) ** 2 + (z - z0) ** 2
        else:
            t = max(0.0, min(1.0, ((r - r0) * dr + (z - z0) * dz) / seg_len_sq))
            pr = r0 + t * dr
            pz = z0 + t * dz
            dist_sq = (r - pr) ** 2 + (z - pz) ** 2

        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq

        # Ray casting for winding number (horizontal ray to the right)
        if z0 <= z < z1 or z1 <= z < z0:
            t_cross = (z - z0) / (z1 - z0 + 1e-30)
            r_cross = r0 + t_cross * (r1 - r0)
            if r < r_cross:
                inside = not inside

    dist = math.sqrt(min_dist_sq)
    return -dist if inside else dist

# ═══════════════════════════════════════════════════════════════════════════════
#  Thread  —  comprehensive threaded interface primitive
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class _ThreadSpec:
    """Internal record for a single thread standard entry."""
    nominal_dia_mm: float    # Major diameter at gauge point (mm)
    pitch_mm: float          # Axial advance per full turn (mm)
    thread_angle_deg: float  # Full included angle: 60° (ISO/UN/NPT) or 55° (BSP/Whitworth)
    taper_rate: float        # Radial taper per unit axial length (dimensionless).
                             # 0 for straight, ~0.03125 for NPT/BSPT (1:32 on radius).
    description: str = ""


def _iso60_depth(pitch: float) -> float:
    """Thread depth for a 60° ISO/UN thread: 5/8 · (√3/2 · p)."""
    return (5.0 / 8.0) * (math.sqrt(3.0) / 2.0) * pitch


def _whitworth55_depth(pitch: float) -> float:
    """Thread depth for a 55° Whitworth/BSP thread: H = 0.9605p; depth = 2H/3."""
    return (2.0 / 3.0) * 0.9605 * pitch


def _tpi(tpi: float) -> float:
    """Convert threads-per-inch to pitch in mm."""
    return 25.4 / tpi


# ── Thread database ────────────────────────────────────────────────────────────
#
# Key format:
#   Metric coarse   "M<dia>"          e.g. "M6", "M10"
#   Metric fine     "M<dia>x<pitch>"  e.g. "M8x1", "M12x1.5"
#   Unified coarse  "#<N>-<TPI>"      e.g. "#6-32", "#10-24"
#   Unified coarse  "<frac>-<TPI>"    e.g. "1/4-20", "3/8-16"
#   Unified fine    "<size> UNF"      e.g. "1/4-28 UNF", "3/8-24 UNF"
#   NPT             "<NPS> NPT"       e.g. "1/4 NPT", "1/2 NPT"
#   BSP parallel    "G<NPS> BSP"      e.g. "G1/4 BSP", "G1/2 BSP"
#   BSP tapered     "R<NPS> BSPT"     e.g. "R1/4 BSPT", "R1/2 BSPT"
#   AN aerospace    "AN<dash>"        e.g. "AN4", "AN8" (UNF series)
#
# All diameters in millimetres; all pitches in mm/turn.
# ──────────────────────────────────────────────────────────────────────────────

THREAD_DB: dict = {

    # ── Metric coarse (ISO 261 / ISO 965) ──────────────────────────────────────
    "M1":      _ThreadSpec(1.0,    0.25,  60, 0.0, "M1 coarse"),
    "M1.2":    _ThreadSpec(1.2,    0.25,  60, 0.0, "M1.2 coarse"),
    "M1.4":    _ThreadSpec(1.4,    0.3,   60, 0.0, "M1.4 coarse"),
    "M1.6":    _ThreadSpec(1.6,    0.35,  60, 0.0, "M1.6 coarse"),
    "M2":      _ThreadSpec(2.0,    0.4,   60, 0.0, "M2 coarse"),
    "M2.5":    _ThreadSpec(2.5,    0.45,  60, 0.0, "M2.5 coarse"),
    "M3":      _ThreadSpec(3.0,    0.5,   60, 0.0, "M3 coarse"),
    "M3.5":    _ThreadSpec(3.5,    0.6,   60, 0.0, "M3.5 coarse"),
    "M4":      _ThreadSpec(4.0,    0.7,   60, 0.0, "M4 coarse"),
    "M5":      _ThreadSpec(5.0,    0.8,   60, 0.0, "M5 coarse"),
    "M6":      _ThreadSpec(6.0,    1.0,   60, 0.0, "M6 coarse"),
    "M8":      _ThreadSpec(8.0,    1.25,  60, 0.0, "M8 coarse"),
    "M10":     _ThreadSpec(10.0,   1.5,   60, 0.0, "M10 coarse"),
    "M12":     _ThreadSpec(12.0,   1.75,  60, 0.0, "M12 coarse"),
    "M14":     _ThreadSpec(14.0,   2.0,   60, 0.0, "M14 coarse"),
    "M16":     _ThreadSpec(16.0,   2.0,   60, 0.0, "M16 coarse"),
    "M18":     _ThreadSpec(18.0,   2.5,   60, 0.0, "M18 coarse"),
    "M20":     _ThreadSpec(20.0,   2.5,   60, 0.0, "M20 coarse"),
    "M22":     _ThreadSpec(22.0,   2.5,   60, 0.0, "M22 coarse"),
    "M24":     _ThreadSpec(24.0,   3.0,   60, 0.0, "M24 coarse"),
    "M27":     _ThreadSpec(27.0,   3.0,   60, 0.0, "M27 coarse"),
    "M30":     _ThreadSpec(30.0,   3.5,   60, 0.0, "M30 coarse"),
    "M33":     _ThreadSpec(33.0,   3.5,   60, 0.0, "M33 coarse"),
    "M36":     _ThreadSpec(36.0,   4.0,   60, 0.0, "M36 coarse"),
    "M42":     _ThreadSpec(42.0,   4.5,   60, 0.0, "M42 coarse"),
    "M48":     _ThreadSpec(48.0,   5.0,   60, 0.0, "M48 coarse"),

    # ── Metric fine (ISO 261) ───────────────────────────────────────────────────
    "M3x0.35":   _ThreadSpec(3.0,   0.35,  60, 0.0, "M3 fine"),
    "M4x0.5":    _ThreadSpec(4.0,   0.5,   60, 0.0, "M4 fine"),
    "M5x0.5":    _ThreadSpec(5.0,   0.5,   60, 0.0, "M5 fine"),
    "M6x0.75":   _ThreadSpec(6.0,   0.75,  60, 0.0, "M6 fine"),
    "M8x1":      _ThreadSpec(8.0,   1.0,   60, 0.0, "M8 fine"),
    "M10x1":     _ThreadSpec(10.0,  1.0,   60, 0.0, "M10 extra-fine"),
    "M10x1.25":  _ThreadSpec(10.0,  1.25,  60, 0.0, "M10 fine"),
    "M12x1.25":  _ThreadSpec(12.0,  1.25,  60, 0.0, "M12 fine"),
    "M12x1.5":   _ThreadSpec(12.0,  1.5,   60, 0.0, "M12 fine 1.5p"),
    "M14x1.5":   _ThreadSpec(14.0,  1.5,   60, 0.0, "M14 fine"),
    "M16x1.5":   _ThreadSpec(16.0,  1.5,   60, 0.0, "M16 fine"),
    "M18x1.5":   _ThreadSpec(18.0,  1.5,   60, 0.0, "M18 fine"),
    "M20x1.5":   _ThreadSpec(20.0,  1.5,   60, 0.0, "M20 fine"),
    "M22x1.5":   _ThreadSpec(22.0,  1.5,   60, 0.0, "M22 fine"),
    "M24x2":     _ThreadSpec(24.0,  2.0,   60, 0.0, "M24 fine"),
    "M30x2":     _ThreadSpec(30.0,  2.0,   60, 0.0, "M30 fine"),
    "M36x3":     _ThreadSpec(36.0,  3.0,   60, 0.0, "M36 fine"),

    # ── UNC — Unified National Coarse (ASME B1.1) ──────────────────────────────
    "#0-80":    _ThreadSpec(1.524,  _tpi(80),  60, 0.0, "#0-80 UNC (also UNF)"),
    "#1-64":    _ThreadSpec(1.854,  _tpi(64),  60, 0.0, "#1-64 UNC"),
    "#2-56":    _ThreadSpec(2.184,  _tpi(56),  60, 0.0, "#2-56 UNC"),
    "#3-48":    _ThreadSpec(2.515,  _tpi(48),  60, 0.0, "#3-48 UNC"),
    "#4-40":    _ThreadSpec(2.845,  _tpi(40),  60, 0.0, "#4-40 UNC"),
    "#5-40":    _ThreadSpec(3.175,  _tpi(40),  60, 0.0, "#5-40 UNC"),
    "#6-32":    _ThreadSpec(3.505,  _tpi(32),  60, 0.0, "#6-32 UNC"),
    "#8-32":    _ThreadSpec(4.166,  _tpi(32),  60, 0.0, "#8-32 UNC"),
    "#10-24":   _ThreadSpec(4.826,  _tpi(24),  60, 0.0, "#10-24 UNC"),
    "#12-24":   _ThreadSpec(5.486,  _tpi(24),  60, 0.0, "#12-24 UNC"),
    "1/4-20":   _ThreadSpec(6.35,   _tpi(20),  60, 0.0, "1/4-20 UNC"),
    "5/16-18":  _ThreadSpec(7.938,  _tpi(18),  60, 0.0, "5/16-18 UNC"),
    "3/8-16":   _ThreadSpec(9.525,  _tpi(16),  60, 0.0, "3/8-16 UNC"),
    "7/16-14":  _ThreadSpec(11.112, _tpi(14),  60, 0.0, "7/16-14 UNC"),
    "1/2-13":   _ThreadSpec(12.7,   _tpi(13),  60, 0.0, "1/2-13 UNC"),
    "9/16-12":  _ThreadSpec(14.288, _tpi(12),  60, 0.0, "9/16-12 UNC"),
    "5/8-11":   _ThreadSpec(15.875, _tpi(11),  60, 0.0, "5/8-11 UNC"),
    "3/4-10":   _ThreadSpec(19.05,  _tpi(10),  60, 0.0, "3/4-10 UNC"),
    "7/8-9":    _ThreadSpec(22.225, _tpi(9),   60, 0.0, "7/8-9 UNC"),
    "1-8":      _ThreadSpec(25.4,   _tpi(8),   60, 0.0, "1-8 UNC"),
    "1 1/4-7":  _ThreadSpec(31.75,  _tpi(7),   60, 0.0, "1 1/4-7 UNC"),
    "1 1/2-6":  _ThreadSpec(38.1,   _tpi(6),   60, 0.0, "1 1/2-6 UNC"),

    # ── UNF — Unified National Fine (ASME B1.1) ────────────────────────────────
    "#1-72 UNF":    _ThreadSpec(1.854,  _tpi(72),  60, 0.0, "#1-72 UNF"),
    "#2-64 UNF":    _ThreadSpec(2.184,  _tpi(64),  60, 0.0, "#2-64 UNF"),
    "#3-56 UNF":    _ThreadSpec(2.515,  _tpi(56),  60, 0.0, "#3-56 UNF"),
    "#4-48 UNF":    _ThreadSpec(2.845,  _tpi(48),  60, 0.0, "#4-48 UNF"),
    "#5-44 UNF":    _ThreadSpec(3.175,  _tpi(44),  60, 0.0, "#5-44 UNF"),
    "#6-40 UNF":    _ThreadSpec(3.505,  _tpi(40),  60, 0.0, "#6-40 UNF"),
    "#8-36 UNF":    _ThreadSpec(4.166,  _tpi(36),  60, 0.0, "#8-36 UNF"),
    "#10-32 UNF":   _ThreadSpec(4.826,  _tpi(32),  60, 0.0, "#10-32 UNF"),
    "#12-28 UNF":   _ThreadSpec(5.486,  _tpi(28),  60, 0.0, "#12-28 UNF"),
    "1/4-28 UNF":   _ThreadSpec(6.35,   _tpi(28),  60, 0.0, "1/4-28 UNF"),
    "5/16-24 UNF":  _ThreadSpec(7.938,  _tpi(24),  60, 0.0, "5/16-24 UNF"),
    "3/8-24 UNF":   _ThreadSpec(9.525,  _tpi(24),  60, 0.0, "3/8-24 UNF"),
    "7/16-20 UNF":  _ThreadSpec(11.112, _tpi(20),  60, 0.0, "7/16-20 UNF"),
    "1/2-20 UNF":   _ThreadSpec(12.7,   _tpi(20),  60, 0.0, "1/2-20 UNF"),
    "9/16-18 UNF":  _ThreadSpec(14.288, _tpi(18),  60, 0.0, "9/16-18 UNF"),
    "5/8-18 UNF":   _ThreadSpec(15.875, _tpi(18),  60, 0.0, "5/8-18 UNF"),
    "3/4-16 UNF":   _ThreadSpec(19.05,  _tpi(16),  60, 0.0, "3/4-16 UNF"),
    "7/8-14 UNF":   _ThreadSpec(22.225, _tpi(14),  60, 0.0, "7/8-14 UNF"),
    "1-12 UNF":     _ThreadSpec(25.4,   _tpi(12),  60, 0.0, "1-12 UNF"),
    "1-14 UNF":     _ThreadSpec(25.4,   _tpi(14),  60, 0.0, "1-14 UNF"),

    # ── NPT — National Pipe Taper (ASME B1.20.1) ──────────────────────────────
    # Major diameter = OD at the gauge point.
    # Taper: 3/4 in/ft on diameter = 1/32 in/in on radius = 0.03125 (dimensionless).
    "1/16 NPT":  _ThreadSpec(6.502,   _tpi(27),   60, 0.03125, "1/16 NPT"),
    "1/8 NPT":   _ThreadSpec(10.287,  _tpi(27),   60, 0.03125, "1/8 NPT"),
    "1/4 NPT":   _ThreadSpec(13.716,  _tpi(18),   60, 0.03125, "1/4 NPT"),
    "3/8 NPT":   _ThreadSpec(17.145,  _tpi(18),   60, 0.03125, "3/8 NPT"),
    "1/2 NPT":   _ThreadSpec(21.336,  _tpi(14),   60, 0.03125, "1/2 NPT"),
    "3/4 NPT":   _ThreadSpec(26.670,  _tpi(14),   60, 0.03125, "3/4 NPT"),
    "1 NPT":     _ThreadSpec(33.401,  _tpi(11.5), 60, 0.03125, "1 NPT"),
    "1 1/4 NPT": _ThreadSpec(42.164,  _tpi(11.5), 60, 0.03125, "1 1/4 NPT"),
    "1 1/2 NPT": _ThreadSpec(48.260,  _tpi(11.5), 60, 0.03125, "1 1/2 NPT"),
    "2 NPT":     _ThreadSpec(60.325,  _tpi(11.5), 60, 0.03125, "2 NPT"),
    "2 1/2 NPT": _ThreadSpec(73.025,  _tpi(8),    60, 0.03125, "2 1/2 NPT"),
    "3 NPT":     _ThreadSpec(88.900,  _tpi(8),    60, 0.03125, "3 NPT"),

    # ── BSPP — British Standard Pipe Parallel  G-series (ISO 228 / BS 2779) ────
    # 55° Whitworth thread form; straight (parallel).
    "G1/8 BSP":    _ThreadSpec(9.728,   _tpi(28), 55, 0.0,     "G1/8 BSPP"),
    "G1/4 BSP":    _ThreadSpec(13.157,  _tpi(19), 55, 0.0,     "G1/4 BSPP"),
    "G3/8 BSP":    _ThreadSpec(16.662,  _tpi(19), 55, 0.0,     "G3/8 BSPP"),
    "G1/2 BSP":    _ThreadSpec(20.955,  _tpi(14), 55, 0.0,     "G1/2 BSPP"),
    "G5/8 BSP":    _ThreadSpec(22.911,  _tpi(14), 55, 0.0,     "G5/8 BSPP"),
    "G3/4 BSP":    _ThreadSpec(26.441,  _tpi(14), 55, 0.0,     "G3/4 BSPP"),
    "G1 BSP":      _ThreadSpec(33.249,  _tpi(11), 55, 0.0,     "G1 BSPP"),
    "G1 1/4 BSP":  _ThreadSpec(41.910,  _tpi(11), 55, 0.0,     "G1 1/4 BSPP"),
    "G1 1/2 BSP":  _ThreadSpec(47.803,  _tpi(11), 55, 0.0,     "G1 1/2 BSPP"),
    "G2 BSP":      _ThreadSpec(59.614,  _tpi(11), 55, 0.0,     "G2 BSPP"),

    # ── BSPT — British Standard Pipe Taper  R-series (ISO 7 / BS 21) ──────────
    # 55° Whitworth thread form; taper 1:16 on diameter = 1/32 on radius = 0.03125.
    "R1/8 BSPT":   _ThreadSpec(9.728,   _tpi(28), 55, 0.03125, "R1/8 BSPT"),
    "R1/4 BSPT":   _ThreadSpec(13.157,  _tpi(19), 55, 0.03125, "R1/4 BSPT"),
    "R3/8 BSPT":   _ThreadSpec(16.662,  _tpi(19), 55, 0.03125, "R3/8 BSPT"),
    "R1/2 BSPT":   _ThreadSpec(20.955,  _tpi(14), 55, 0.03125, "R1/2 BSPT"),
    "R3/4 BSPT":   _ThreadSpec(26.441,  _tpi(14), 55, 0.03125, "R3/4 BSPT"),
    "R1 BSPT":     _ThreadSpec(33.249,  _tpi(11), 55, 0.03125, "R1 BSPT"),
    "R1 1/4 BSPT": _ThreadSpec(41.910,  _tpi(11), 55, 0.03125, "R1 1/4 BSPT"),
    "R1 1/2 BSPT": _ThreadSpec(47.803,  _tpi(11), 55, 0.03125, "R1 1/2 BSPT"),
    "R2 BSPT":     _ThreadSpec(59.614,  _tpi(11), 55, 0.03125, "R2 BSPT"),

    # ── AN / MS Aerospace (MIL-DTL-5685 / AS4536) ─────────────────────────────
    # AN fittings use standard UNF threads; dash number encodes tube OD.
    # Thread call-out: AN3 = #10-32 UNF, AN4 = 1/4-28 UNF, etc.
    "AN3":  _ThreadSpec(4.826,  _tpi(32), 60, 0.0, "AN3 (#10-32 UNF)"),
    "AN4":  _ThreadSpec(6.35,   _tpi(28), 60, 0.0, "AN4 (1/4-28 UNF)"),
    "AN5":  _ThreadSpec(7.938,  _tpi(24), 60, 0.0, "AN5 (5/16-24 UNF)"),
    "AN6":  _ThreadSpec(9.525,  _tpi(24), 60, 0.0, "AN6 (3/8-24 UNF)"),
    "AN8":  _ThreadSpec(12.7,   _tpi(20), 60, 0.0, "AN8 (1/2-20 UNF)"),
    "AN10": _ThreadSpec(15.875, _tpi(18), 60, 0.0, "AN10 (5/8-18 UNF)"),
    "AN12": _ThreadSpec(19.05,  _tpi(16), 60, 0.0, "AN12 (3/4-16 UNF)"),
    "AN16": _ThreadSpec(25.4,   _tpi(12), 60, 0.0, "AN16 (1-12 UNF)"),
    "AN20": _ThreadSpec(31.75,  _tpi(12), 60, 0.0, "AN20 (1 1/4-12 UNF)"),
    "AN24": _ThreadSpec(38.1,   _tpi(12), 60, 0.0, "AN24 (1 1/2-12 UNF)"),
    "AN32": _ThreadSpec(50.8,   _tpi(12), 60, 0.0, "AN32 (2-12 UNF)"),
}


def lookup_thread(designation: str) -> _ThreadSpec:
    """
    Return the ``_ThreadSpec`` for *designation*.

    Raises ``KeyError`` with a helpful message listing close matches.
    """
    if designation in THREAD_DB:
        return THREAD_DB[designation]
    # Suggest similar keys
    low = designation.lower()
    close = [k for k in THREAD_DB if low in k.lower() or k.lower() in low]
    hint  = f"  Did you mean: {close[:5]}" if close else ""
    raise KeyError(
        f"Thread designation {designation!r} not found in THREAD_DB.{hint}\n"
        f"Call list_threads() for a full list."
    )


def list_threads(pattern: str = "") -> list:
    """
    Return a sorted list of all thread designations, optionally filtered.

    Example::

        list_threads("NPT")    # all NPT entries
        list_threads("M")      # all metric entries
        list_threads("AN")     # all AN aerospace entries
    """
    keys = sorted(THREAD_DB.keys())
    if pattern:
        keys = [k for k in keys if pattern.upper() in k.upper()]
    return keys


# ── Thread SDF primitive ───────────────────────────────────────────────────────

class Thread(Primitives):
    """
    Analytically-defined threaded interface geometry.

    Generates an SDF-based helical thread profile suitable for visualisation,
    CSG boolean operations (tapping holes in bosses), and BVH-accelerated
    ray-marching.

    Supports every standard in ``THREAD_DB``: ISO metric coarse/fine, UNC,
    UNF, NPT, BSPP (G-series), BSPT (R-series), and AN/MS aerospace.

    The thread axis is the **local Y axis** (world Y by default).  Use
    ``orientation`` to re-orient.

    Parameters
    ----------
    designation : str
        Thread standard key, e.g. ``"M8"``, ``"1/4-28 UNF"``, ``"AN6"``,
        ``"1/4 NPT"``, ``"G1/4 BSP"``.  Call ``list_threads()`` for all keys.
    length : float, optional
        Axial engagement length in scene units (mm).  Defaults to 5 full turns.
    external : bool
        ``True`` (default) for an external thread (boss / male fitting).
        ``False`` for the internal (nut) form: the field is negated, so the
        solid is the thread's *complement*, everything outside the bore out to
        unbounded radius over the axial length.  Use it by intersecting a boss
        with it (see below), never by subtracting it, which would remove the
        whole slab and keep only the threaded plug.  To tap a hole by
        subtracting, subtract an ordinary external ``Thread`` instead: its
        negative is the tapped hole.
    center : (x, y, z), optional
    orientation : (qx, qy, qz, qw), optional

    Examples
    --------
    External M10 thread boss on an injector port::

        thread = Thread("M10", length=12.0)
        thread.material = mat.stainless_steel

    Tapped M10 hole (cut into a flange): subtract the external thread, longer
    than the flange so the hole breaks through both faces::

        flange = Cylinder(radius=20, height=25, center=(0, 0, 0))
        flange.subtraction(Thread("M10", length=29.0))

    The same hole from the internal form, by intersection::

        nut = Thread("M10", length=29.0, external=False)
        flange.intersection(nut)

    AN-6 (3/8-24 UNF) fuel-line boss::

        boss = Thread("AN6", length=20.0, center=(0, 80, 0))
        boss.material = mat.aluminum

    1/4 NPT pressure transducer port (tapered, external)::

        npt_port = Thread("1/4 NPT", length=15.0)
    """

    def __init__(self,
                 designation: str,
                 length: Optional[float] = None,
                 external: bool = True,
                 center=None,
                 orientation=None,
                 **kwargs):
        super().__init__(**kwargs)

        spec = lookup_thread(designation)

        # ── Core geometry parameters (Python floats, baked into SDF at JIT) ──
        self.major_r      = spec.nominal_dia_mm / 2.0
        self.pitch        = spec.pitch_mm                          # mm/turn
        self.taper_r      = spec.taper_rate                        # dimensionless
        self.external     = external
        self.designation  = designation
        self.description  = spec.description

        # Thread depth (major_r → minor_r)
        if spec.thread_angle_deg == 55:
            depth = _whitworth55_depth(spec.pitch_mm)
        else:
            depth = _iso60_depth(spec.pitch_mm)
        self.thread_depth = depth
        self.minor_r      = self.major_r - depth

        # Default length = 5 full turns
        if length is None:
            length = spec.pitch_mm * 5.0
        self.half_len = length / 2.0
        self.length   = length

        # Centre and orientation
        self.center      = center      if center      is not None else Vec([0.0, 0.0, 0.0])
        self.orientation = orientation if orientation is not None else Vec([0.0, 0.0, 0.0, 1.0])

        # BVH half-extents (cylinder that bounds the thread, used by _build_bvh)
        self.bounds = Vec([self.major_r, self.half_len, self.major_r])

    def aabb_hint(self):
        b = self.bounds
        return ((-float(b[0]), -float(b[1]), -float(b[2])),
                (float(b[0]), float(b[1]), float(b[2])))

    # ── SDF ───────────────────────────────────────────────────────────────────

    # ── Helpers ───────────────────────────────────────────────────────────────

    def print_spec(self):
        """Print a concise engineering summary of this thread."""
        bar = "─" * 50
        print(f"\n{bar}")
        print(f"  Thread: {self.designation}  ({self.description})")
        print(bar)
        print(f"  Major diameter : {self.major_r*2:.3f} mm")
        print(f"  Minor diameter : {self.minor_r*2:.3f} mm")
        print(f"  Pitch          : {self.pitch:.4f} mm  "
              f"({25.4/self.pitch:.2f} TPI)")
        print(f"  Thread depth   : {self.thread_depth:.4f} mm")
        taper_str = (f"{self.taper_r:.5f} rad/unit  (tapered)"
                     if self.taper_r > 0 else "straight")
        print(f"  Taper          : {taper_str}")
        print(f"  Engagement len : {self.length:.2f} mm  "
              f"({self.length/self.pitch:.1f} turns)")
        print(f"  Type           : {'External (boss)' if self.external else 'Internal (tapped hole)'}")
        print(bar + "\n")


# ===========================================================================
# IQ-inspired SDF primitives  (iquilezles.org/articles/distfunctions)
# ===========================================================================

class RoundedBox(Primitives):
    """Box with uniformly rounded edges and corners.

    Parameters
    ----------
    center : (x, y, z)
    bounds : (hx, hy, hz)  — half-extents (before rounding)
    radius : float                     — edge/corner rounding radius
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, bounds, radius=1.0,
                 orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.bounds      = bounds
        self.radius      = float(radius)
        self.orientation = orientation

    def aabb_hint(self):
        b = self.bounds
        return ((-float(b[0]), -float(b[1]), -float(b[2])),
                (float(b[0]), float(b[1]), float(b[2])))


class Ellipsoid(Primitives):
    """Ellipsoid (approximate exact SDF — IQ sdEllipsoid).

    Parameters
    ----------
    center : (x, y, z)
    radii  : (rx, ry, rz)  — per-axis radii, along the local axes
             before `orientation` is applied
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, radii,
                 orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.radii       = radii
        self.orientation = orientation

    def aabb_hint(self):
        r = self.radii
        return ((-float(r[0]), -float(r[1]), -float(r[2])),
                (float(r[0]), float(r[1]), float(r[2])))


class HexPrism(Primitives):
    """Regular hexagonal prism standing upright along Y (IQ sdHexPrism).

    Parameters
    ----------
    center : (x, y, z)
    radius : float  — inradius (centre to the middle of a flat, i.e. half
                      the across-flats width); the vertices sit at
                      ``radius * 2 / sqrt(3)`` along X
    height : float  — total height along Y
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, radius, height,
                 orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.radius      = float(radius)
        self.height      = float(height)
        self.orientation = orientation

    def aabb_hint(self):
        # `radius` is the inradius: flats at z = +-r, vertices at
        # x = +-2r/sqrt(3).
        r = float(self.radius)
        rx = r * 2.0 / math.sqrt(3.0)
        hh = float(self.height) * 0.5
        return ((-rx, -hh, -r), (rx, hh, r))


class Octahedron(Primitives):
    """Regular octahedron (exact SDF — IQ sdOctahedron).

    Parameters
    ----------
    center : (x, y, z)
    size   : float  — half-extent along each axis (vertex distance from centre)
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, size,
                 orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.size        = float(size)
        self.orientation = orientation

    def aabb_hint(self):
        s = float(self.size)
        return ((-s, -s, -s), (s, s, s))


class RoundedCylinder(Primitives):
    """Cylinder with rounded top/bottom edges.

    Parameters
    ----------
    center      : (x, y, z)
    radius      : float  — cylinder radius (outer, including the rounding)
    rounding    : float  — edge rounding radius (<= radius and <= height/2)
    height      : float  — total height (including the rounding)
    orientation : quaternion (xyzw)

    Notes
    -----
    Issue #171: this used IQ's sdRoundedCylinder verbatim, whose outer
    radius is ``2*ra`` and whose height grows by ``2*rb`` -- a part came out
    twice as wide and ``2*rounding`` taller than documented. The rounding is
    now inset so ``radius`` and ``height`` are the outer dimensions.
    """
    def __init__(self, center, radius, rounding, height,
                 orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.radius      = float(radius)
        self.rounding    = float(rounding)
        self.height      = float(height)
        self.orientation = orientation

    def aabb_hint(self):
        rr = float(self.radius)
        hh = float(self.height) * 0.5
        return ((-rr, -hh, -rr), (rr, hh, rr))


class Link(Primitives):
    """Chain link — a torus bent into a U shape (IQ sdLink).

    Parameters
    ----------
    center      : (x, y, z)
    length      : float  — half-length of the straight section
    ring_radius : float  — radius of the torus ring centreline
    tube_radius : float  — radius of the tube cross-section
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, length, ring_radius, tube_radius,
                 orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.length      = float(length)
        self.ring_r      = float(ring_radius)
        self.tube_r      = float(tube_radius)
        self.orientation = orientation

    def aabb_hint(self):
        xy = float(self.ring_r) + float(self.tube_r)
        yy = float(self.length) + float(self.ring_r) + float(self.tube_r)
        z = float(self.tube_r)
        return ((-xy, -yy, -z), (xy, yy, z))


class TriangularPrism(Primitives):
    """Equilateral triangular prism along Z axis (IQ sdTriPrism).

    Parameters
    ----------
    center      : (x, y, z)
    base_radius : float  — circumradius of the equilateral triangle cross-section
    height      : float  — total length along Z
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, base_radius, height,
                 orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.base_radius = float(base_radius)
        self.height      = float(height)
        self.orientation = orientation

    def aabb_hint(self):
        # Interior constraints (q.x*0.866025 + y*0.5 <= hx*0.5, y >= -hx*0.5)
        # give y in [-hx/2, hx] and |x| up to hx*sqrt(3)/2 ~= 0.866*hx; use
        # the full hx as the x bound for a simple, safely conservative box.
        hx = float(self.base_radius)
        hy = float(self.height) * 0.5
        return ((-hx, -0.5 * hx, -hy), (hx, hx, hy))


class CutSphere(Primitives):
    """Sphere with a flat planar cap (IQ sdCutSphere).

    The cut plane is horizontal at y = cut_height (in local space).
    cut_height = 0 gives a hemisphere; cut_height > 0 gives a small cap;
    cut_height < 0 gives more than a hemisphere.
    Requires abs(cut_height) < radius.

    Parameters
    ----------
    center     : (x, y, z)
    radius     : float  — sphere radius
    cut_height : float  — y-coordinate of the cut plane (|cut_height| < radius)
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, radius, cut_height,
                 orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.radius      = float(radius)
        self.cut_height  = float(cut_height)
        self.orientation = orientation

    def aabb_hint(self):
        r = float(self.radius)
        return ((-r, -r, -r), (r, r, r))


class CutHollowSphere(Primitives):
    """Hollow spherical shell with a top opening (IQ sdCutHollowSphere).

    Parameters
    ----------
    center     : (x, y, z)
    radius     : float  — sphere radius
    cut_height : float  — height of the cut plane (cut_height > -radius)
    thickness  : float  — half the shell wall thickness (the wall spans
                          radius - thickness to radius + thickness)
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, radius, cut_height, thickness,
                 orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.radius      = float(radius)
        self.cut_height  = float(cut_height)
        self.thickness   = float(thickness)
        self.orientation = orientation

    def aabb_hint(self):
        # The `else` branch's outer-wall zero-crossing is at radius r+t
        # (sqrt(qx^2+qy^2) == r+t), not just r — the shell thickness bulges
        # outward past the nominal sphere radius.
        rr = float(self.radius) + float(self.thickness)
        return ((-rr, -rr, -rr), (rr, rr, rr))


class SolidAngle(Primitives):
    """Cone-capped sphere sector — a pac-man wedge from a sphere (IQ sdSolidAngle).

    Parameters
    ----------
    center     : (x, y, z)
    radius     : float  — sphere radius
    half_angle : float  — half opening angle in radians (e.g. math.pi/4 for 45°)
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, radius, half_angle,
                 orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.radius      = float(radius)
        self.half_angle  = float(half_angle)
        self.orientation = orientation

    def aabb_hint(self):
        r = float(self.radius)
        return ((-r, -r, -r), (r, r, r))


# ── IQ Set 3 ──────────────────────────────────────────────────────────────────

class RoundCone(Primitives):
    """Tapered round cone — a capsule with different end radii (IQ sdRoundCone).

    The axis runs along +Y.  The base sphere (radius ``r1``) is centred at
    y = -height/2 and the apex sphere (radius ``r2``) at y = +height/2, so the
    solid spans y = -height/2 - r1 to +height/2 + r2.  When ``r2 == 0``
    it is a pointed cone; when ``r1 == r2`` it becomes a capsule.

    Parameters
    ----------
    center      : (x, y, z)
    r1          : float — base radius (bottom, y = -height/2)
    r2          : float — apex radius (top,  y = +height/2)
    height      : float — distance between the two sphere centres
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, r1, r2, height,
                 orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.r1          = float(r1)
        self.r2          = float(r2)
        self.height      = float(height)
        self.orientation = orientation

    def aabb_hint(self):
        rr = max(float(self.r1), float(self.r2))
        hh = float(self.height) * 0.5
        return ((-rr, -hh - float(self.r1), -rr), (rr, hh + float(self.r2), rr))


class DeathStar(Primitives):
    """Sphere with a spherical hollow carved from one side (IQ sdDeathStar).

    The main sphere has radius ``ra`` centred at the origin.  A second sphere of
    radius ``rb`` is positioned at (``d``, 0, 0) and subtracted from it, leaving
    a circular crater.  The classic Star-Wars silhouette effect.

    Parameters
    ----------
    center      : (x, y, z)
    ra          : float — outer sphere radius
    rb          : float — cutting sphere radius  (must be < ra + d)
    d           : float — distance from centre to cutting sphere centre
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, ra, rb, d,
                 orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.ra          = float(ra)
        self.rb          = float(rb)
        self.d           = float(d)
        self.orientation = orientation

    def aabb_hint(self):
        # Subtracting the second sphere only removes material, so the
        # result is always a subset of the outer sphere of radius `ra`.
        ra = float(self.ra)
        return ((-ra, -ra, -ra), (ra, ra, ra))


class Vesica(Primitives):
    """Vesica piscis — lens shape formed by the intersection of two offset spheres
    (IQ sdVesica), rotationally symmetric about the Y axis.

    Parameters
    ----------
    center      : (x, y, z)
    r           : float — radius of each constituent sphere
    d           : float — half-distance between sphere centres (d < r required)
    orientation : quaternion (xyzw)
    """
    def __init__(self, center, r, d,
                 orientation=(0.0, 0.0, 0.0, 1.0), **kwargs):
        super().__init__(**kwargs)
        self.center      = center
        self.r           = float(r)
        self.d           = float(d)
        self.orientation = orientation

    def aabb_hint(self):
        # The lens is r - d wide across x/z and its tips sit at
        # y = +-sqrt(r^2 - d^2).
        r = float(self.r)
        d = float(self.d)
        w = max(r - d, 0.0)
        yy = math.sqrt(max(r * r - d * d, 0.0))
        return ((-w, -yy, -w), (w, yy, w))
