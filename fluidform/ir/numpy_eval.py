"""Reference CPU evaluator for the SDF IR.

Vectorised NumPy, float64. Every backend is checked against this. The
formulas mirror the Taichi ones they replaced exactly (the primitives, the
lattices, ``GeometryObject.twist`` / ``smooth_*``) rather than improving on
them.
"""
from __future__ import annotations

import math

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


def _field_value(node, p):
    """``strength`` times the field at ``p`` (0 with no field)."""
    if node.field is None:
        return np.zeros(len(p))
    from .grids import sample_volume
    return node.strength * sample_volume(node.field.array(), node.lo, node.hi, p)


def _field_local(node, p):
    q = np.asarray(node.quat)
    return _rotate(p - np.asarray(node.center), (-q[0], -q[1], -q[2], q[3]))


def _field_thickness(node, p):
    c = node.child
    q = _field_local(node, p)
    d = evaluate(c, q)
    if node.field is None:
        return d
    m = np.clip(_field_value(node, p), 0.1, 2.0)
    if isinstance(c, n.GridLattice):
        return d - (m - 1.0) * c.thickness
    freq = 2.0 * np.pi / c.period
    _, safety = _map_coords(q, c.coords)
    return d - (m - 1.0) * n.field_scale(c) * c.thickness / (freq * safety)


def _field_blend(node, p):
    q = _field_local(node, p)
    if node.field is None:
        return evaluate(node.sheet if node.base else node.skeletal, q)
    t = np.clip(_field_value(node, p), 0.0, 1.0)
    a, b = evaluate(node.skeletal, q), evaluate(node.sheet, q)
    return a + (b - a) * t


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


def _rnd(x):
    """C round(): halves away from zero (the GPU backends' rounding)."""
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def bend_points(q, k):
    """GeometryObject.bend and bend_lipschitz for a batch of points relative
    to the pivot: (straight-space points, distance rescale)."""
    q = np.asarray(q, dtype=float)
    if abs(k) <= 1e-6:
        return q, np.ones(len(q))
    s = 1.0 if k > 0 else -1.0
    vy = q[:, 1] - 1.0 / k
    r = np.sqrt(q[:, 0] ** 2 + vy ** 2)
    out = np.stack([np.arctan2(q[:, 0], -s * vy) / abs(k), 1.0 / k - s * r, q[:, 2]], axis=1)
    return out, np.clip(r * abs(k), 0.25, 1.0)


def _hash13(i):
    """GeometryObject.hash13 (Hoskins' sine-free hash) for a batch of lattice points."""
    p3 = i * 0.1031
    p3 = p3 - np.floor(p3)
    p3 = p3 + (p3 * (p3[:, [1, 2, 0]] + 33.33)).sum(axis=1, keepdims=True)
    t = (p3[:, 0] + p3[:, 1]) * p3[:, 2]
    return t - np.floor(t)


def noise_points(p):
    """GeometryObject.noise: smoothstep-blended value noise in [0, 1]."""
    i = np.floor(p)
    f = p - i
    f = f * f * (3.0 - 2.0 * f)
    c = {(a, b, d): _hash13(i + np.array([a, b, d], dtype=float)) for a in (0, 1) for b in (0, 1) for d in (0, 1)}

    def mix(x, y, t):
        return x * (1.0 - t) + y * t

    x00 = mix(c[0, 0, 0], c[1, 0, 0], f[:, 0])
    x10 = mix(c[0, 1, 0], c[1, 1, 0], f[:, 0])
    x01 = mix(c[0, 0, 1], c[1, 0, 1], f[:, 0])
    x11 = mix(c[0, 1, 1], c[1, 1, 1], f[:, 0])
    return mix(mix(x00, x10, f[:, 1]), mix(x01, x11, f[:, 1]), f[:, 2])


def _roughen(node, p):
    d = evaluate(node.child, p)
    val, amp, freq = np.zeros(len(p)), 1.0, 1.0
    for _ in range(max(int(round(node.octaves)), 0)):
        val = val + amp * noise_points(p * node.scale * freq)
        freq *= 2.0
        amp *= 0.5
    return d + val * node.magnitude


def finish_frame(axis):
    """(a, e1, e2): the unit build axis and two unit vectors across it, as the WGSL ``Finish`` builds them."""
    a = np.asarray(axis, float)
    a = a / max(np.linalg.norm(a), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    e1 = np.cross(a, ref)
    e1 /= np.linalg.norm(e1)
    return a, e1, np.cross(a, e1)


_TETRA = np.array([[1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, 1.0]])
FINISH_FLOOR = 0.5   # a finish's normal is g / max(|g|, FINISH_FLOOR)


def finish_scale(node):
    """The factor ``Finish`` puts on its child: 1 / its Lipschitz bound, so the
    child it works with is 1-Lipschitz."""
    return 1.0 / max(float(node.child_lip), 1.0)


def finish_tap(node):
    """The tetrahedron's size for a ``Finish`` normal: wide, so the normal (and the
    weights it sets) turns slowly at edges: |grad n| <= 2 sqrt(3) / tap."""
    if node.method == "cnc":
        return abs(node.width)
    return 2.0 * max(node.layer, 1.0 / max(abs(node.rough_scale), 1e-6))


def _finish_normal(child, p, tap):
    """sum k child(p + tap k) / (4 tap), over max(|g|, FINISH_FLOOR): a unit normal
    where the child is a distance, shorter where it is not, and Lipschitz."""
    g = sum(k * child(p + tap * k)[:, None] for k in _TETRA) / (4.0 * tap)
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), FINISH_FLOOR)


def _ramp(x):
    return np.clip(x, 0.0, 1.0)


def _finish_ridges(node, child, q, hq, cq, fd, f0, fu, a, e1, e2):
    """The FDM skin ridges near the layer plane closest to each point: the top skin
    of the layer below it (where the section above is empty) and the bottom skin of
    the layer above (where the section below is empty). Every switch is a ramp to
    zero, so the term is continuous: across the planes halfway between layer
    lines, at the band's edge, at the skin's edge and from loops to raster."""
    L, Wd, R = node.layer, node.width, node.ridge
    m = np.floor(hq / L + 0.5)
    dh = hq - m * L
    below = dh < 0.0                     # then the point's layer is m - 1
    above_f = np.where(below, fu, f0)    # the section of layer m (above the plane)
    below_f = np.where(below, f0, fd)    # the section of layer m - 1
    w = _ramp(2.0 - 4.0 * np.abs(dh) / L) * _ramp((1.5 * L - np.abs(cq)) / (0.75 * L))
    band = node.perimeters * Wd

    def skin(layer, hs):
        fp = child(q - a * (hq - hs)[:, None])
        ang = node.angle + np.where(np.mod(layer, 2.0) == 0.0, 0.0, 0.5 * np.pi)
        sr = (q * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)).sum(axis=1)
        prof = lambda x: R * 0.5 * (1.0 - np.cos(2.0 * np.pi * x / Wd))
        rp, rr = prof(np.maximum(-fp, 0.0)), prof(sr)
        return rp + (rr - rp) * _ramp((-fp - band) / Wd)

    # The loops follow the outline of a section deeper in the part (below a top
    # skin, above a bottom one), at least band + width + L from the skin's face:
    # at the skin's own mid-plane the distance is capped by that face, half a
    # layer away, and the raster would never fully take over from the loops.
    top = _ramp(above_f / (0.5 * L)) * skin(m - 1.0, (m - 1.5) * L - band - Wd)
    bot = _ramp(below_f / (0.5 * L)) * skin(m, (m + 1.5) * L + band + Wd)
    return w * np.maximum(top, bot)


def _finish(node, p):
    """``nodes.Finish``: the layered extrusion, layer-line groove, skin ridges,
    powder grain or scallops (the WGSL emitter's ``Finish`` branch for branch).

    With the child ``c`` scaled to be 1-Lipschitz, the layered field is the
    distance to the union of the layers (each the child's section at its
    mid-plane, extruded through the layer) outside, capped at L, and inside the
    distance to the own layer's outline and to the uncovered parts of its top and
    bottom faces, capped at -L; past ``|c| = 1.5 L`` it is ``c -+ L/2``. The caps
    make it continuous where the three layers it looks at change (at layer planes
    the layer dropped and the layer added are both a layer away) and where the
    band ends, so it is 1-Lipschitz."""
    a, e1, e2 = finish_frame(node.axis)
    sc = finish_scale(node)
    child = lambda q: sc * evaluate(node.child, q)
    c = child(p)
    h = (p * a).sum(axis=1) - node.origin
    m, L = node.method, node.layer
    if m == "cnc":
        base = c.copy()
        B = 4.0 * node.width
        near = np.abs(c) < B
        if near.any():
            q = p[near]
            ang = node.angle
            u = (q * (np.cos(ang) * e1 + np.sin(ang) * e2)).sum(axis=1)
            s, r = node.width, node.ridge
            u = (u / s - np.floor(u / s + 0.5)) * s
            o = r - np.sqrt(np.maximum(r * r - u * u, 0.0))
            up = (_finish_normal(child, q, finish_tap(node)) * a).sum(axis=1)
            w = _ramp((up - 0.6) / 0.3)
            fade = _ramp((B - np.abs(c[near])) / (0.5 * B))
            base[near] = c[near] - o * (w * w * (3.0 - 2.0 * w)) * fade
        return base
    if L <= 0.0:
        base = c.copy()
    else:
        base = np.where(c > 0.0, c - 0.5 * L, c + 0.5 * L)
        near = np.abs(c) < 1.5 * L
        if near.any():
            q, hq, cq = p[near], h[near], c[near]
            k = np.floor(hq / L)
            ext = np.full(len(q), np.inf)
            fs = {}
            for j in (-1, 0, 1):
                hc = (k + j + 0.5) * L
                f = child(q - a * (hq - hc)[:, None])
                g = np.abs(hq - hc) - 0.5 * L
                ext = np.minimum(ext, np.where((f > 0.0) & (g > 0.0), np.sqrt(f * f + g * g), np.maximum(f, g)))
                fs[j] = f
            dt, db = (k + 1.0) * L - hq, hq - k * L
            top = -np.sqrt(dt * dt + np.maximum(-fs[1], 0.0) ** 2)
            bot = -np.sqrt(db * db + np.maximum(-fs[-1], 0.0) ** 2)
            inner = np.maximum(np.maximum(np.maximum(fs[0], top), bot), -L)
            best = np.where(ext > 0.0, np.maximum(cq - 0.5 * L, np.minimum(ext, L)),
                            np.minimum(cq + 0.5 * L, inner))
            if m == "fdm" and node.ridge > 0.0 and node.width > 0.0:
                best = best + _finish_ridges(node, child, q, hq, cq, fs[-1], fs[0], fs[1], a, e1, e2)
            base[near] = best
        t = h / L - np.floor(h / L) - 0.5
        base = base + node.seam * 4.0 * t * t
    if m == "powder" and node.rough > 0.0:
        B = L + 4.0 * node.rough * (1.0 + node.downskin)
        near = np.abs(c) < B
        if near.any():
            q = p[near]
            val, amp, freq = np.zeros(len(q)), 1.0, 1.0
            for _ in range(3):
                val = val + amp * noise_points(q * (node.rough_scale * freq))
                freq *= 2.0
                amp *= 0.5
            down = np.maximum(-(_finish_normal(child, q, finish_tap(node)) * a).sum(axis=1), 0.0)
            fade = _ramp((B - np.abs(c[near])) / (0.5 * B))
            base[near] = base[near] + node.rough * val * (1.0 + node.downskin * down) * fade
    return base


def _displace(node, p):
    from . import displace
    return displace.evaluate(node, p, lambda q: evaluate(node.child, q))


def _bend(node, p):
    c = np.asarray(node.pivot)
    q, f = bend_points(p - c, node.k)
    return evaluate(node.child, q + c) * f


def _tile(node, p):
    q = np.array(p, dtype=float)
    for i in range(3):
        per, half = node.period[i], node.half[i]
        if per > 0.0:
            if half >= 0.0:
                r = p[:, i] / per
                r = r - np.clip(_rnd(r), np.floor(-half), np.floor(half))
            else:
                r = p[:, i] / per + 0.5
                r = (r - np.floor(r)) - 0.5
            q[:, i] = r * per
    return evaluate(node.child, q)


def _pattern_linear(node, p):
    d = np.asarray(node.direction)
    d = d / np.linalg.norm(d)
    c = node.count
    idx = np.clip(_rnd((p @ d) / node.spacing), np.floor(-(c - 1.0) / 2.0), np.floor((c - 1.0) / 2.0))
    return evaluate(node.child, p - d * (idx * node.spacing)[:, None])


def _pattern_grid(node, p):
    sp, lim = np.asarray(node.spacing), (np.asarray(node.count) - 1.0) / 2.0
    idx = np.clip(_rnd(p / sp), np.floor(-lim), np.floor(lim))     # whole copies for an even count too
    return evaluate(node.child, p - sp * idx)


def _pattern_circular(node, p):
    r = np.hypot(p[:, 0], p[:, 2])
    sector = 2.0 * math.pi / node.count
    a = np.arctan2(p[:, 2], p[:, 0])
    a = a - np.floor(a / sector + 0.5) * sector
    return evaluate(node.child, np.stack([r * np.cos(a), p[:, 1], r * np.sin(a)], axis=1))


def _shell(node, p):
    return np.abs(evaluate(node.child, p)) - node.half


def _custom(node, p):
    ins = tuple((lambda q, c=c: evaluate(c, np.asarray(q, dtype=np.float64).reshape(-1, 3))) for c in node.inputs)
    d = np.asarray(node.fn(p, node.params, *ins), dtype=np.float64)
    if d.shape != (len(p),):
        raise ValueError(f"{node!r}: fn returned shape {d.shape}, expected ({len(p)},)")
    return d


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
    n.FieldThickness: _field_thickness, n.FieldBlend: _field_blend,
    n.Bend: _bend, n.Finish: _finish, n.Roughen: _roughen, n.Displace: _displace, n.Tile: _tile, n.PatternLinear: _pattern_linear,
    n.PatternGrid: _pattern_grid, n.PatternCircular: _pattern_circular,
    n.Shell: _shell, n.Custom: _custom,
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


def _section_solid(node, p):
    from . import sections
    return sections.eval_numpy(node.spec, p)


_EVAL[n.SectionSolid] = _section_solid


def _fractal_segment(p, b, r):
    b = np.asarray(b, dtype=np.float64)
    # Written out, not `p @ b`: numpy 2's Accelerate matmul raises spurious
    # overflow flags on this (the #184 family).
    h = np.clip((p[:, 0] * b[0] + p[:, 1] * b[1] + p[:, 2] * b[2]) / (b @ b), 0.0, 1.0)
    return np.linalg.norm(p - h[:, None] * b, axis=1) - r


def _fractal_smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * h * k / 6.0


def _fractal_soft_abs(x, e):
    a = np.abs(x)
    return np.where(a < e, 0.5 * (x * x / e + e), a)


def _fractal_tree(node, q):
    u = q.copy()
    if node.mirror:
        u[:, 1] = np.abs(u[:, 1])
    y_abs = u[:, 1].copy()
    u[:, 1] -= node.root_y
    d = _fractal_segment(u, (0.0, node.stem_len, 0.0), node.stem_r)
    for k in range(node.levels):
        r = node.radii[k]
        e = node.blend * r
        axis = 0 if k % 2 == 0 else 2
        u[:, axis] = _fractal_soft_abs(u[:, axis], e) if e > 0.0 else np.abs(u[:, axis])
        step = np.asarray(node.steps[k], dtype=np.float64)
        branch = _fractal_segment(u, step, r)
        d = _fractal_smin(d, branch, e) if e > 0.0 else np.minimum(d, branch)
        u = u - step
    tube = _fractal_segment(u, (0.0, -(node.leaf_y + node.tube_r), 0.0), node.tube_r)
    d = _fractal_smin(d, tube, node.blend * node.tube_r) if node.blend > 0.0 else np.minimum(d, tube)
    d = np.maximum(d, y_abs - node.end_y)
    if not node.mirror:
        d = np.maximum(d, -q[:, 1])
    return d


_EVAL[n.FractalTree] = _fractal_tree


def _point_set(node, p):
    pts = node.cloud.array()
    k = node.radius * 0.5
    if len(pts) == 0:
        return np.full(len(p), np.inf)
    out = np.empty(len(p))
    for a in range(0, len(p), 2048):  # chunked: (chunk, count) distances at a time
        d = np.linalg.norm(p[a:a + 2048, None, :] - pts[None], axis=2) - node.radius
        out[a:a + 2048] = -k * np.log(np.exp(-d / k).sum(axis=1))
    return out


_EVAL[n.PointSet] = _point_set


def _fluid_set(node, p):
    fl = node.particles
    pts = fl.array()
    k = n.FLUID_K
    res = np.asarray(fl.res)
    gp = (p - fl.origin) / fl.spacing
    base = np.floor(gp).astype(np.int64)
    # No particle outside the searched block is nearer than its boundary.
    margin = np.minimum(gp - (base - 1), (base + 2) - gp).min(axis=1)
    d = np.minimum(n.FLUID_BACKGROUND, margin * fl.spacing - node.radius)
    if len(pts) == 0:
        return d
    cell = fl.cells(pts)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = base + (dx, dy, dz)
                ok = ((c >= 0) & (c < res)).all(axis=1)
                want = np.where(ok, c[:, 0] + res[0] * (c[:, 1] + res[1] * c[:, 2]), -1)
                for j in range(len(pts)):  # the fold is order dependent: one particle at a time
                    m = want == cell[j]
                    if not m.any():
                        continue
                    dist = np.linalg.norm(p[m] - pts[j], axis=1) - node.radius
                    h = np.clip(0.5 + 0.5 * (dist - d[m]) / k, 0.0, 1.0)
                    d[m] = (dist + (d[m] - dist) * h) - k * h * (1.0 - h)
    return d


_EVAL[n.FluidSet] = _fluid_set


def _slab(node, p):
    return np.abs(p[:, 1]) - node.half


_EVAL[n.Slab] = _slab


def _gizmo_arrow(p, axis, base, h, r):
    """``Gizmo.sd_arrow``: distance to the cone's side and base in (radial, axial)."""
    a = axis
    radial = np.hypot(p[:, (a + 1) % 3], p[:, (a + 2) % 3])
    qy = p[:, a] - base
    k = np.array([-r, h])
    wx = radial - r
    t = np.clip((wx * k[0] + qy * k[1]) / (k @ k), 0.0, 1.0)
    d = np.hypot(radial - (r + k[0] * t), qy - k[1] * t)
    cap = np.where(radial < r, -qy, np.hypot(radial - r, qy))
    return np.where(qy < 0.0, cap, d)


def _gizmo(node, p):
    t, size = node.thickness, node.size
    d = np.linalg.norm(p, axis=1) - 2.0 * t
    for a in range(3):
        along = np.zeros_like(p)
        along[:, a] = np.clip(p[:, a], 0.0, size)
        line = np.linalg.norm(p - along, axis=1) - t
        arrow = _gizmo_arrow(p, a, size, 10.0 * t, 2.5 * t)
        d = np.minimum(d, np.minimum(line, arrow))
    return d


_EVAL[n.GizmoAxes] = _gizmo
