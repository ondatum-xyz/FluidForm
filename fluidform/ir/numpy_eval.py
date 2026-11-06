"""Reference CPU evaluator for the SDF IR.

Vectorised NumPy, float64, no Taichi. Every backend is checked against
this, so the formulas here mirror the existing Taichi ones exactly
(``primitives.Box.SDF``, ``infills.Lattice.SDF``,
``GeometryObject.twist`` / ``smooth_*``) rather than improving on them.
"""
from __future__ import annotations

import numpy as np

from . import nodes as n


def evaluate(node: n.Node, points) -> np.ndarray:
    """Signed distance of ``node`` at each row of ``points`` (shape (N, 3))."""
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {p.shape}")
    with np.errstate(invalid="ignore", divide="ignore"):
        return _EVAL[type(node)](node, p)


def _rotate(v, q):
    """GeometryObject.rotate_vector for a batch of vectors."""
    qv = np.asarray(q[:3])
    uv = np.cross(qv, v)
    uuv = np.cross(qv, uv)
    return v + 2.0 * (q[3] * uv + uuv)


def _sphere(node, p):
    return np.linalg.norm(p, axis=1) - node.radius


def _box(node, p):
    d = np.abs(p) - np.asarray(node.half)
    return (np.linalg.norm(np.maximum(d, 0.0), axis=1)
            + np.minimum(d.max(axis=1), 0.0))


def _ls_gyroid(x, y, z):
    return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)


def _ls_schwarz_p(x, y, z):
    return np.cos(x) + np.cos(y) + np.cos(z)


def _ls_schwarz_d(x, y, z):
    sx, sy, sz, cx, cy, cz = np.sin(x), np.sin(y), np.sin(z), np.cos(x), np.cos(y), np.cos(z)
    return sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz


def _ls_lidinoid(x, y, z):
    sx, sy, sz, cx, cy, cz = np.sin(x), np.sin(y), np.sin(z), np.cos(x), np.cos(y), np.cos(z)
    c2x, c2y, c2z = np.cos(2.0 * x), np.cos(2.0 * y), np.cos(2.0 * z)
    return (0.5 * (sx * cy * cz + cx * sy * cz + cx * cy * sz)
            - 0.5 * (c2x * c2y + c2y * c2z + c2z * c2x))


def _ls_neovius(x, y, z):
    cx, cy, cz = np.cos(x), np.cos(y), np.cos(z)
    return 3.0 * (cx + cy + cz) + 4.0 * cx * cy * cz


def _ls_fischer_koch(x, y, z):
    sx, sy, sz, cx, cy, cz = np.sin(x), np.sin(y), np.sin(z), np.cos(x), np.cos(y), np.cos(z)
    c2x, c2y, c2z = np.cos(2.0 * x), np.cos(2.0 * y), np.cos(2.0 * z)
    return c2x * sy * cz + cx * c2y * sz + sx * cy * c2z


def _ls_split_p(x, y, z):
    sx, sy, sz, cx, cy, cz = np.sin(x), np.sin(y), np.sin(z), np.cos(x), np.cos(y), np.cos(z)
    c2x, c2y, c2z = np.cos(2.0 * x), np.cos(2.0 * y), np.cos(2.0 * z)
    return (1.1 * (np.sin(2.0 * x) * sz * cy + np.sin(2.0 * y) * sx * cz + np.sin(2.0 * z) * sy * cx)
            - 0.2 * (c2x * c2y + c2y * c2z + c2z * c2x)
            - 0.4 * (c2x + c2y + c2z))


#: node type -> level set of the TPMS lattices (one rule, :func:`_tpms`)
LEVEL_SETS = {
    n.Gyroid: _ls_gyroid, n.GyroidShell: _ls_gyroid, n.SchwarzP: _ls_schwarz_p, n.SchwarzD: _ls_schwarz_d,
    n.Lidinoid: _ls_lidinoid, n.Neovius: _ls_neovius,
    n.FischerKoch: _ls_fischer_koch, n.SplitP: _ls_split_p,
}


def _map_coords(p, coords):
    """Lattice.apply_coords (and, for the TPMS family, _coord_safety_factor)."""
    if coords == 0:
        return p, 1.0
    x, y, z = p.T
    if coords == 1:
        pm = np.stack([np.hypot(x, z), np.arctan2(z, x), y], axis=1)
    else:
        r = np.sqrt(x * x + y * y + z * z)
        pm = np.stack([r, np.arctan2(z, x), np.arccos(np.clip(y / (r + 1e-6), -1.0, 1.0))], axis=1)
    return pm, np.maximum(1.0, 1.0 / np.maximum(pm[:, 0], 1e-3))


def _tpms(node, p):
    freq = 2.0 * np.pi / node.period
    pm, safety = _map_coords(p, node.coords)
    x, y, z = (pm * freq).T
    val = LEVEL_SETS[type(node)](x, y, z)
    if type(node) is n.GyroidShell:
        d = np.abs(val) - node.thickness * 0.5
    else:
        if node.invert:
            val = -val
        d = val - node.thickness if node.sheet else np.abs(val) - node.thickness
    return node.NORM * d / (freq * safety)


def _gyroid_abc(a, b, c):
    sa, ca, sb, cb, sc, cc = np.sin(a), np.cos(a), np.sin(b), np.cos(b), np.sin(c), np.cos(c)
    return (sa * cb + sb * cc + sc * ca, ca * cb - sc * sa, cb * cc - sa * sb, cc * ca - sb * sc)


def _curvilinear(node, p):
    f = 2.0 * np.pi / node.period
    x, y, z = p.T
    fg = np.zeros((2, len(p)))
    if node.mask & 1:
        q = _gyroid_abc(x * f, y * f, z * f)
        fg += node.w_planar * np.stack([q[0], f * np.sqrt(q[1] ** 2 + q[2] ** 2 + q[3] ** 2)])
    if node.mask & 2:
        r, theta = np.hypot(x, z), np.arctan2(z, x)
        q = _gyroid_abc(r * f, node.n_theta * theta, y * f)
        gt = node.n_theta / np.maximum(r, node.axis_floor)
        fg += node.w_cyl * np.stack([q[0], np.sqrt((q[1] * f) ** 2 + (q[2] * gt) ** 2 + (q[3] * f) ** 2)])
    if node.mask & 4:
        rho = np.sqrt(x * x + y * y + z * z) + 1e-6
        d_axis, theta = np.hypot(x, z), np.arctan2(z, x)
        phi = np.arctan2(d_axis, y)
        q = _gyroid_abc(rho * f, node.n_theta * theta, node.m_phi * phi)
        gt, gp = node.n_theta / np.maximum(d_axis, node.axis_floor), node.m_phi / rho
        fg += node.w_sph * np.stack([q[0], np.sqrt((q[1] * f) ** 2 + (q[2] * gt) ** 2 + (q[3] * gp) ** 2)])
    val = -fg[0] if node.invert else fg[0]
    d = val - node.thickness if node.sheet else np.abs(val) - node.thickness
    return node.TRUST * d / np.maximum(fg[1], 0.5 * f)


def _grid_lattice(node, p):
    per = node.period
    p, _ = _map_coords(p, node.coords)
    q = (p / per + 0.5)
    qa = np.abs((q - np.floor(q) - 0.5) * per)
    dist = np.full(len(p), 1e10)
    if node.kind in (0, 2):
        dist = np.minimum(dist, np.minimum(np.hypot(qa[:, 1], qa[:, 2]),
                                           np.minimum(np.hypot(qa[:, 0], qa[:, 2]),
                                                      np.hypot(qa[:, 0], qa[:, 1]))))
    if node.kind in (1, 2):
        corner = np.full(3, 0.5 * per)
        h = np.clip((qa * corner).sum(axis=1) / (corner @ corner), 0.0, 1.0)
        dist = np.minimum(dist, np.linalg.norm(qa - h[:, None] * corner, axis=1))
    return dist - node.thickness


# --- Closed-form primitives: the formulas of ``fluidform.primitives``, with
# ``np.where`` for their branches (both sides are evaluated, so negative
# square roots in the unused side are silenced) ---

def _cyl_sdf(dx, dy):
    """The 2D box distance both cylinder-like solids share."""
    return np.minimum(np.maximum(dx, dy), 0.0) + np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))


def _torus(node, p):
    return np.hypot(np.hypot(p[:, 0], p[:, 2]) - node.major, p[:, 1]) - node.minor


def _cylinder(node, p):
    return _cyl_sdf(np.hypot(p[:, 0], p[:, 2]) - node.radius, np.abs(p[:, 1]) - node.height * 0.5)


def _pipe(node, p):
    return _cyl_sdf(np.abs(np.hypot(p[:, 0], p[:, 2]) - node.radius) - node.thickness * 0.5,
                    np.abs(p[:, 1]) - node.height * 0.5)


def _rounded_box(node, p):
    q = np.abs(p) - np.asarray(node.half) + node.radius
    return (np.linalg.norm(np.maximum(q, 0.0), axis=1)
            + np.minimum(q.max(axis=1), 0.0) - node.radius)


def _ellipsoid(node, p):
    r = np.asarray(node.radii)
    k0 = np.linalg.norm(p / r, axis=1)
    k1 = np.linalg.norm(p / (r * r), axis=1)
    return k0 * (k0 - 1.0) / k1


def _helix(node, p):
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    angle = np.arctan2(z, x)
    val = y / node.pitch - angle / (2.0 * np.pi)
    k = np.floor(val + 0.5)
    y_dist = y - (angle + k * 2.0 * np.pi) * node.pitch / (2.0 * np.pi)
    d_helix = np.hypot(np.hypot(x, z) - node.radius, y_dist) - node.thickness
    return np.maximum(d_helix, np.abs(y) - node.height * 0.5)


def _thread(node, p):
    x, h, z = p[:, 0], p[:, 1], p[:, 2]
    r = np.hypot(x, z)
    phi = np.arctan2(z, x) - (2.0 * np.pi / node.pitch) * h
    phi = phi - 2.0 * np.pi * np.floor(phi / (2.0 * np.pi) + 0.5)
    r_surf = node.major_r + node.taper * h - node.depth * (np.abs(phi) / np.pi)
    d_radial = (r - r_surf) if node.external else (r_surf - r)
    return np.maximum(d_radial, np.abs(h) - node.half_len)


def _trilinear(arr, base, frac):
    hi = np.array(arr.shape) - 2
    b = np.clip(base, 0, hi)
    x, y, z = b[:, 0], b[:, 1], b[:, 2]
    fx, fy, fz = frac[:, 0], frac[:, 1], frac[:, 2]
    c = lambda i, j, k: arr[x + i, y + j, z + k].astype(np.float64)
    c00 = c(0, 0, 0) + (c(1, 0, 0) - c(0, 0, 0)) * fx
    c10 = c(0, 1, 0) + (c(1, 1, 0) - c(0, 1, 0)) * fx
    c01 = c(0, 0, 1) + (c(1, 0, 1) - c(0, 0, 1)) * fx
    c11 = c(0, 1, 1) + (c(1, 1, 1) - c(0, 1, 1)) * fx
    c0 = c00 + (c10 - c00) * fy
    c1 = c01 + (c11 - c01) * fy
    return c0 + (c1 - c0) * fz


def _grid_sdf(node, p):
    arr = node.grid.array()
    dims = np.array(arr.shape)
    gmin, gscale, gmax = (np.asarray(v, dtype=np.float64) for v in (node.gmin, node.gscale, node.gmax))
    if node.mode == 2:
        inside = ((p >= gmin) & (p <= gmax)).all(axis=1)
        frac = (p - gmin) * gscale
        base = np.floor(frac).astype(np.int64)
        d = _trilinear(arr, base, frac - base)
    else:
        pg = (p - gmin) * gscale
        inside = ((pg >= 0.5) & (pg < dims - 1.5)).all(axis=1)
        base = np.floor(pg - 0.5).astype(np.int64)
        d = _trilinear(arr, base, pg - 0.5 - base)
    if node.mode == 1:
        pl = node.grid.planes.astype(np.float64)
        out = (p[:, None, :] * pl[None, :, :3]).sum(axis=2) - pl[None, :, 3]
        outside = out.max(axis=1)
    else:
        q = np.abs(p - (gmin + gmax) * 0.5) - (gmax - gmin) * 0.5
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1) + node.margin
    return np.where(inside, d, outside)


def _rounded_cylinder(node, p):
    rb = node.rounding
    return (_cyl_sdf(np.hypot(p[:, 0], p[:, 2]) - node.radius + rb,
                     np.abs(p[:, 1]) - node.height * 0.5 + rb) - rb)


def _link(node, p):
    qy = np.maximum(np.abs(p[:, 1]) - node.length, 0.0)
    return np.hypot(np.hypot(p[:, 0], qy) - node.ring_radius, p[:, 2]) - node.tube_radius


def _round_cone(node, p):
    r1, r2, h = node.r1, node.r2, node.height
    py = p[:, 1] + h * 0.5
    b = (r1 - r2) / h
    a = np.sqrt(max(1.0 - b * b, 0.0))
    qx = np.hypot(p[:, 0], p[:, 2])
    k = qx * (-b) + py * a
    return np.where(k < 0.0, np.hypot(qx, py) - r1,
                    np.where(k > a * h, np.hypot(qx, py - h) - r2, qx * a + py * b - r1))


def _cone(node, p):
    r1, r2, h = node.r1, node.r2, node.height * 0.5
    qx, qy = np.hypot(p[:, 0], p[:, 2]), p[:, 1]
    k1 = np.array([r2, h])
    k2 = np.array([r2 - r1, 2.0 * h])
    cax = qx - np.minimum(qx, np.where(qy < 0.0, r1, r2))
    cay = np.abs(qy) - h
    t = np.clip(((k1[0] - qx) * k2[0] + (k1[1] - qy) * k2[1]) / (k2 @ k2), 0.0, 1.0)
    cbx = qx - k1[0] + k2[0] * t
    cby = qy - k1[1] + k2[1] * t
    s = np.where((cbx < 0.0) & (cay < 0.0), -1.0, 1.0)
    return s * np.sqrt(np.minimum(cax * cax + cay * cay, cbx * cbx + cby * cby))


def _pyramid(node, p):
    h = node.height
    b = max(node.base, 1e-6)
    inv_b = 1.0 / b
    h_n = h * inv_b
    px = np.abs(p[:, 0] * inv_b)
    py = (p[:, 1] + h * 0.5) * inv_b
    pz = np.abs(p[:, 2] * inv_b)
    m2 = h_n * h_n + 0.25
    swap = pz > px
    px, pz = np.where(swap, pz, px), np.where(swap, px, pz)
    px = px - 0.5
    pz = pz - 0.5
    qx = pz
    qy = h_n * py - 0.5 * px
    qz = h_n * px + 0.5 * py
    s = np.maximum(-qx, 0.0)
    t = np.clip((qy - 0.5 * pz) / (m2 + 0.25), 0.0, 1.0)
    a = m2 * (qx + s) ** 2 + qy * qy
    bv = m2 * (qx + 0.5 * t) ** 2 + (qy - m2 * t) ** 2
    d2 = np.where(np.minimum(qy, -qx * m2 - qy * 0.5) <= 0.0, np.minimum(a, bv), 0.0)
    sign = np.where(np.maximum(qz, -py) < 0.0, -1.0, 1.0)
    d = np.sqrt((d2 + qz * qz) / m2) * sign
    d = np.where(py < 0.0,
                 np.sqrt(np.maximum(px, 0.0) ** 2 + np.maximum(pz, 0.0) ** 2 + py * py),
                 np.where(d < 0.0, np.maximum(d, -py), d))
    return d * b


def _hex_prism(node, p):
    kx, ky, kz = -0.8660254, 0.5, 0.57735027
    qx, qz = np.abs(p[:, 0]), np.abs(p[:, 2])
    dot_val = np.minimum(kx * qx + ky * qz, 0.0)
    qx = qx - 2.0 * dot_val * kx
    qz = qz - 2.0 * dot_val * ky
    r = node.radius
    dx = np.hypot(qx - np.clip(qx, -kz * r, kz * r), qz - r) * np.where(qz - r > 0.0, 1.0, -1.0)
    return _cyl_sdf(dx, np.abs(p[:, 1]) - node.height * 0.5)


def _octahedron(node, p):
    q = np.abs(p)
    s = node.size
    m = q.sum(axis=1) - s

    def edge(a, b, c):
        k = np.clip(0.5 * (c - b + s), 0.0, s)
        return np.sqrt(a * a + (b - s + k) ** 2 + (c - k) ** 2)

    return np.where(3.0 * q[:, 0] < m, edge(q[:, 0], q[:, 1], q[:, 2]),
                    np.where(3.0 * q[:, 1] < m, edge(q[:, 1], q[:, 2], q[:, 0]),
                             np.where(3.0 * q[:, 2] < m, edge(q[:, 2], q[:, 0], q[:, 1]),
                                      m * 0.57735027)))


def _triangular_prism(node, p):
    hx, hy = node.base_radius, node.height * 0.5
    q = np.abs(p)
    return np.maximum(q[:, 2] - hy, np.maximum(q[:, 0] * 0.866025 + p[:, 1] * 0.5, -p[:, 1]) - hx * 0.5)


def _cut_sphere(node, p):
    r, h = node.radius, node.cut_height
    w = np.sqrt(r * r - h * h)
    qx, qy = np.hypot(p[:, 0], p[:, 2]), p[:, 1]
    s = (h - r) * qx * qx + w * w * (h + r - 2.0 * qy)
    return np.where(s < 0.0, np.hypot(qx, qy) - r,
                    np.where(qx < w, h - qy, np.hypot(qx - w, qy - h)))


def _cut_hollow_sphere(node, p):
    r, h, t = node.radius, node.cut_height, node.thickness
    w = np.sqrt(r * r - h * h)
    qx, qy = np.hypot(p[:, 0], p[:, 2]), p[:, 1]
    return np.where(h * qx < w * qy, np.hypot(qx - w, qy - h) - t,
                    np.abs(np.hypot(qx, qy) - r) - t)


def _solid_angle(node, p):
    ra = node.radius
    cx, cy = np.sin(node.half_angle), np.cos(node.half_angle)
    qx, qy = np.hypot(p[:, 0], p[:, 2]), p[:, 1]
    l = np.hypot(qx, qy) - ra
    dot_qc = np.clip(qx * cx + qy * cy, 0.0, ra)
    m = np.hypot(qx - cx * dot_qc, qy - cy * dot_qc)
    sgn = np.where(cy * qx - cx * qy > 0.0, 1.0, -1.0)
    return np.maximum(l, m * sgn)


def _death_star(node, p):
    ra, rb, d = node.ra, node.rb, node.d
    a = (ra * ra - rb * rb + d * d) / (2.0 * d)
    b = np.sqrt(max(ra * ra - a * a, 0.0))
    px, py = p[:, 0], np.hypot(p[:, 1], p[:, 2])
    carved = np.maximum(np.hypot(px, py) - ra, -(np.hypot(px - d, py) - rb))
    return np.where(px * b - py * a > d * np.maximum(b - py, 0.0),
                    np.hypot(px - a, py - b), carved)


def _vesica(node, p):
    r, d = node.r, node.d
    b = np.sqrt(max(r * r - d * d, 0.0))
    qx, qy = np.hypot(p[:, 0], p[:, 2]), p[:, 1]
    return np.where((qy - b) * d > qx * b, np.hypot(qx, qy - b), np.hypot(qx + d, qy) - r)


def _transform(node, p):
    q = node.quat
    q_inv = (-q[0], -q[1], -q[2], q[3])
    return evaluate(node.child, _rotate(p - np.asarray(node.center), q_inv))


def twist_points(p, k, axis):
    """GeometryObject.twist for a batch of points."""
    a = k * p[:, axis]
    c, s = np.cos(a), np.sin(a)
    q = p.copy()
    if axis == 0:
        q[:, 1], q[:, 2] = c * p[:, 1] - s * p[:, 2], s * p[:, 1] + c * p[:, 2]
    elif axis == 1:
        q[:, 0], q[:, 2] = c * p[:, 0] - s * p[:, 2], s * p[:, 0] + c * p[:, 2]
    else:
        q[:, 0], q[:, 1] = c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]
    return q


def _twist(node, p):
    c = np.asarray(node.pivot)
    return evaluate(node.child, twist_points(p - c, node.k, node.axis) + c)


def _shear(node, p):
    c = np.asarray(node.pivot)
    return evaluate(node.child, (p - c) @ np.asarray(node.matrix()).T + c)


def _shell(node, p):
    return np.abs(evaluate(node.child, p)) - node.half


def _native(node, p):
    raise NotImplementedError(
        f"{node!r} is an opaque Taichi function; only the Taichi backend runs it")


def _mix(x, y, h):
    return x * (1.0 - h) + y * h


def _union(node, p):
    d1, d2, k = evaluate(node.a, p), evaluate(node.b, p), node.k
    if k <= 0.0:
        return np.minimum(d1, d2)
    h = np.clip(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0)
    return _mix(d2, d1, h) - k * h * (1.0 - h)


def _subtract(node, p):
    d1, d2, k = evaluate(node.a, p), evaluate(node.b, p), node.k
    if k <= 0.0:
        return np.maximum(d1, -d2)
    h = np.clip(0.5 - 0.5 * (d1 + d2) / k, 0.0, 1.0)
    return _mix(d1, -d2, h) + k * h * (1.0 - h)


def _intersect(node, p):
    d1, d2, k = evaluate(node.a, p), evaluate(node.b, p), node.k
    if k <= 0.0:
        return np.maximum(d1, d2)
    h = np.clip(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0)
    return _mix(d2, d1, h) + k * h * (1.0 - h)


_EVAL = {
    n.Sphere: _sphere, n.Box: _box, n.GridLattice: _grid_lattice,
    n.Transform: _transform, n.Twist: _twist, n.Shear: _shear,
    n.Shell: _shell, n.Native: _native,
    n.Union: _union, n.Subtract: _subtract, n.Intersect: _intersect,
    n.Torus: _torus, n.Cylinder: _cylinder, n.Pipe: _pipe,
    n.RoundedBox: _rounded_box, n.Ellipsoid: _ellipsoid,
    n.Helix: _helix, n.Thread: _thread,
    n.RoundedCylinder: _rounded_cylinder, n.Link: _link,
    n.RoundCone: _round_cone, n.Cone: _cone, n.Pyramid: _pyramid,
    n.HexPrism: _hex_prism, n.Octahedron: _octahedron,
    n.TriangularPrism: _triangular_prism, n.CutSphere: _cut_sphere,
    n.CutHollowSphere: _cut_hollow_sphere, n.SolidAngle: _solid_angle,
    n.DeathStar: _death_star, n.Vesica: _vesica,
}
_EVAL.update({t: _tpms for t in LEVEL_SETS})
_EVAL[n.CurvilinearGyroid] = _curvilinear
_EVAL[n.GridSDF] = _grid_sdf
