"""The SDF formulas written once (see :mod:`fluidform.ir.formula`).

Each function below is both the NumPy evaluator (float64) and, traced, the
WGSL function the emitter calls (``ir_sd_torus`` ...). Arguments follow the
node's ``PARAMS`` order; their names become the WGSL argument names. The
formulas are those of ``fluidform.primitives`` (Inigo Quilez's distance
functions), written in the order of operations the hand-written NumPy used,
so the reference values are unchanged.
"""
from __future__ import annotations

from . import nodes as n
from .formula import (abs, acos, atan2, blend, clamp, cos, cross, dot, floor, fract, helper, ir_round, leaf,
                      length, map_scale, max, min, mix, normalize, point_map, select, sin, sqrt, unary, vec2,
                      vec3, vec4)

TWO_PI = 6.283185307179586
PI = 3.141592653589793


# --- shared pieces ------------------------------------------------------------

@helper("ir_box2")
def box2(dx, dy):
    """The 2D box distance the cylinder-like solids share."""
    return min(max(dx, dy), 0.0) + length(vec2(max(dx, 0.0), max(dy, 0.0)))


@helper("ir_rotate")
def rotate(v, q):
    """``v`` rotated by the unit quaternion ``q`` (x, y, z, w): GeometryObject.rotate_vector."""
    uv = cross(q.xyz, v)
    uuv = cross(q.xyz, uv)
    return v + 2.0 * (q.w * uv + uuv)


# --- primitives -----------------------------------------------------------------

@leaf(n.Sphere, "ir_sd_sphere")
def sphere(p, radius):
    return length(p) - radius


@leaf(n.Box, "ir_sd_box")
def box(p, half):
    q = abs(p) - half
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0)


@leaf(n.Slab, "ir_sd_slab")
def slab(p, half):
    return abs(p.y) - half


@leaf(n.RoundCone, "ir_sd_round_cone")
def round_cone(p, r1, r2, h):
    qy = p.y + h * 0.5
    b = (r1 - r2) / h
    a = sqrt(max(1.0 - b * b, 0.0))
    qx = length(p.xz)
    k = qx * (-b) + qy * a
    return select(select(qx * a + qy * b - r1, length(vec2(qx, qy - h)) - r2, k > a * h),
                  length(vec2(qx, qy)) - r1, k < 0.0)


@leaf(n.Cone, "ir_sd_cone")
def cone(p, r1, r2, height):
    h = height * 0.5
    qx = length(p.xz)
    qy = p.y
    k2x = r2 - r1
    k2y = 2.0 * h
    cax = qx - min(qx, select(r2, r1, qy < 0.0))
    cay = abs(qy) - h
    t = clamp(((r2 - qx) * k2x + (h - qy) * k2y) / (k2x * k2x + k2y * k2y), 0.0, 1.0)
    cbx = qx - r2 + k2x * t
    cby = qy - h + k2y * t
    s = select(1.0, -1.0, (cbx < 0.0) & (cay < 0.0))
    return s * sqrt(min(cax * cax + cay * cay, cbx * cbx + cby * cby))


@leaf(n.Pyramid, "ir_sd_pyramid")
def pyramid(p, h, base):
    b = max(base, 1e-6)
    inv_b = 1.0 / b
    h_n = h * inv_b
    ax = abs(p.x * inv_b)
    py = (p.y + h * 0.5) * inv_b
    az = abs(p.z * inv_b)
    m2 = h_n * h_n + 0.25
    swap = az > ax
    px = select(ax, az, swap) - 0.5
    pz = select(az, ax, swap) - 0.5
    qx = pz
    qy = h_n * py - 0.5 * px
    qz = h_n * px + 0.5 * py
    s = max(-qx, 0.0)
    t = clamp((qy - 0.5 * pz) / (m2 + 0.25), 0.0, 1.0)
    u = qx + s
    v = qx + 0.5 * t
    w = qy - m2 * t
    a = m2 * (u * u) + qy * qy
    bv = m2 * (v * v) + w * w
    d2 = select(0.0, min(a, bv), min(qy, -qx * m2 - qy * 0.5) <= 0.0)
    sgn = select(1.0, -1.0, max(qz, -py) < 0.0)
    d = sqrt((d2 + qz * qz) / m2) * sgn
    mx = max(px, 0.0)
    mz = max(pz, 0.0)
    return select(select(d, max(d, -py), d < 0.0), sqrt(mx * mx + mz * mz + py * py), py < 0.0) * b


@leaf(n.HexPrism, "ir_sd_hex_prism")
def hex_prism(p, r, height):
    kx = -0.8660254
    ky = 0.5
    kz = 0.57735027
    ax = abs(p.x)
    az = abs(p.z)
    dot_val = min(kx * ax + ky * az, 0.0)
    qx = ax - 2.0 * dot_val * kx
    qz = az - 2.0 * dot_val * ky
    dx = length(vec2(qx - clamp(qx, -kz * r, kz * r), qz - r)) * select(-1.0, 1.0, qz - r > 0.0)
    return box2(dx, abs(p.y) - height * 0.5)


@helper("ir_oct_edge")
def oct_edge(a, b, c, s):
    """Distance to the octahedron's edge in the region where ``a`` is the small axis."""
    k = clamp(0.5 * (c - b + s), 0.0, s)
    return length(vec3(a, b - s + k, c - k))


@leaf(n.Octahedron, "ir_sd_octahedron")
def octahedron(p, s):
    q = abs(p)
    m = q.x + q.y + q.z - s
    return select(select(select(m * 0.57735027, oct_edge(q.z, q.x, q.y, s), 3.0 * q.z < m),
                         oct_edge(q.y, q.z, q.x, s), 3.0 * q.y < m),
                  oct_edge(q.x, q.y, q.z, s), 3.0 * q.x < m)


@leaf(n.CutSphere, "ir_sd_cut_sphere")
def cut_sphere(p, r, h):
    w = sqrt(r * r - h * h)
    qx = length(p.xz)
    qy = p.y
    s = (h - r) * qx * qx + w * w * (h + r - 2.0 * qy)
    return select(select(length(vec2(qx - w, qy - h)), h - qy, qx < w), length(vec2(qx, qy)) - r, s < 0.0)


@leaf(n.Torus, "ir_sd_torus")
def torus(p, major, minor):
    return length(vec2(length(p.xz) - major, p.y)) - minor


@leaf(n.Cylinder, "ir_sd_cylinder")
def cylinder(p, radius, height):
    return box2(length(p.xz) - radius, abs(p.y) - height * 0.5)


@leaf(n.Pipe, "ir_sd_pipe")
def pipe(p, height, radius, thickness):
    return box2(abs(length(p.xz) - radius) - thickness * 0.5, abs(p.y) - height * 0.5)


@leaf(n.RoundedBox, "ir_sd_rounded_box")
def rounded_box(p, half, radius):
    q = abs(p) - half + radius
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - radius


@leaf(n.Ellipsoid, "ir_sd_ellipsoid")
def ellipsoid(p, r):
    k0 = length(p / r)
    k1 = length(p / (r * r))
    return k0 * (k0 - 1.0) / k1


@leaf(n.RoundedCylinder, "ir_sd_rounded_cylinder")
def rounded_cylinder(p, ra, rb, height):
    return box2(length(p.xz) - ra + rb, abs(p.y) - height * 0.5 + rb) - rb


@leaf(n.Link, "ir_sd_link")
def link(p, le, ring, tube):
    qy = max(abs(p.y) - le, 0.0)
    return length(vec2(length(vec2(p.x, qy)) - ring, p.z)) - tube


@leaf(n.TriangularPrism, "ir_sd_triangular_prism")
def triangular_prism(p, hx, height):
    # abs(p.x), abs(p.z) rather than abs(p): q.y is never used, and in NumPy that is a third less work
    return max(abs(p.z) - height * 0.5, max(abs(p.x) * 0.866025 + p.y * 0.5, -p.y) - hx * 0.5)


@leaf(n.Helix, "ir_sd_helix")
def helix(p, radius, height, pitch, thickness):
    angle = atan2(p.z, p.x)
    k = floor(p.y / pitch - angle / TWO_PI + 0.5)
    y_dist = p.y - (angle + k * TWO_PI) * pitch / TWO_PI
    d_helix = length(vec2(length(p.xz) - radius, y_dist)) - thickness
    return max(d_helix, abs(p.y) - height * 0.5)


@leaf(n.SolidAngle, "ir_sd_solid_angle")
def solid_angle(p, ra, ang):
    cx = sin(ang)
    cy = cos(ang)
    qx = length(p.xz)
    qy = p.y
    l = length(vec2(qx, qy)) - ra
    dot_qc = clamp(qx * cx + qy * cy, 0.0, ra)
    m = length(vec2(qx - cx * dot_qc, qy - cy * dot_qc))
    sgn = select(-1.0, 1.0, cy * qx - cx * qy > 0.0)
    return max(l, m * sgn)


@leaf(n.CutHollowSphere, "ir_sd_cut_hollow_sphere")
def cut_hollow_sphere(p, r, h, t):
    w = sqrt(r * r - h * h)
    qx = length(p.xz)
    qy = p.y
    return select(abs(length(vec2(qx, qy)) - r) - t,
                  length(vec2(qx - w, qy - h)) - t,
                  h * qx < w * qy)


@leaf(n.DeathStar, "ir_sd_death_star")
def death_star(p, ra, rb, d):
    a = (ra * ra - rb * rb + d * d) / (2.0 * d)
    b = sqrt(max(ra * ra - a * a, 0.0))
    px = p.x
    py = length(p.yz)
    carved = max(length(vec2(px, py)) - ra, -(length(vec2(px - d, py)) - rb))
    return select(carved, length(vec2(px - a, py - b)), px * b - py * a > d * max(b - py, 0.0))


@leaf(n.Vesica, "ir_sd_vesica")
def vesica(p, r, d):
    b = sqrt(max(r * r - d * d, 0.0))
    qx = length(p.xz)
    qy = p.y
    return select(length(vec2(qx + d, qy)) - r, length(vec2(qx, qy - b)), (qy - b) * d > qx * b)


# --- booleans: hard when k <= 0, Quilez's polynomial blend over k otherwise -----------

@blend(n.Union, "ir_union")
def union(d1, d2, k):
    def smooth():
        h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0)
        return mix(d2, d1, h) - k * h * (1.0 - h)
    return select(lambda: min(d1, d2), smooth, k > 0.0)


@blend(n.Subtract, "ir_subtract")
def subtract(d1, d2, k):
    def smooth():
        h = clamp(0.5 - 0.5 * (d1 + d2) / k, 0.0, 1.0)
        return mix(d1, -d2, h) + k * h * (1.0 - h)
    return select(lambda: max(d1, -d2), smooth, k > 0.0)


@blend(n.Intersect, "ir_intersect")
def intersect(d1, d2, k):
    def smooth():
        h = clamp(0.5 - 0.5 * (d2 - d1) / k, 0.0, 1.0)
        return mix(d2, d1, h) + k * h * (1.0 - h)
    return select(lambda: max(d1, d2), smooth, k > 0.0)


# --- domain operators -----------------------------------------------------------

@point_map(n.Transform, "ir_transform")
def transform(p, center, quat):
    """Into the child's frame: the inverse rotation about ``center``."""
    return rotate(p - center, vec4(-quat.xyz, quat.w))


@point_map(n.Shear, "ir_shear")
def shear(p, k, pivot):
    """GeometryObject.apply_shear: axis a moves by k_ab times coordinate b, about ``pivot``.
    ``k`` is (k_xy, k_xz, k_yx, k_yz, k_zx, k_zy)."""
    r = p - pivot
    return vec3(r.x + r.y * k[0] + r.z * k[1],
                r.y + r.x * k[2] + r.z * k[3],
                r.z + r.x * k[4] + r.y * k[5]) + pivot


@map_scale(n.Bend, "ir_bend")
def bend(p, k, pivot):
    """GeometryObject.bend and bend_lipschitz: the straight-space point and the
    distance rescale ``clamp(r * |k|, 0.25, 1)``. A branch per side, so NumPy
    never divides by ``k = 0``."""
    q = p - pivot
    on = abs(k) > 1e-6

    def radius():
        vy = q.y - 1.0 / k
        return sqrt(q.x * q.x + vy * vy)

    def bent():
        s = select(-1.0, 1.0, k > 0.0)
        return vec3(atan2(q.x, -s * (q.y - 1.0 / k)) / abs(k), 1.0 / k - s * radius(), q.z)
    return select(q, bent, on) + pivot, select(1.0, lambda: clamp(radius() * abs(k), 0.25, 1.0), on)


def _tile_axis(x, per, half):
    """One axis of Tile: ``x`` folded into its cell (``half`` copies each side, or all if < 0)."""
    def finite():
        t = x / per
        return t - clamp(ir_round(t), floor(-half), floor(half))

    def infinite():
        t = x / per + 0.5
        return (t - floor(t)) - 0.5
    return select(x, lambda: select(infinite, finite, half >= 0.0) * per, per > 0.0)


@point_map(n.Tile, "ir_tile")
def tile(p, period, half):
    """GeometryObject.tile: domain repetition per axis (``period`` 0 leaves the axis alone)."""
    return vec3(_tile_axis(p.x, period.x, half.x), _tile_axis(p.y, period.y, half.y),
                _tile_axis(p.z, period.z, half.z))


@point_map(n.PatternLinear, "ir_pattern_linear")
def pattern_linear(p, direction, spacing, count):
    """``count`` copies ``spacing`` apart along ``direction``: the point in the nearest copy."""
    d = normalize(direction)
    lim = (count - 1.0) / 2.0
    idx = clamp(ir_round(dot(p, d) / spacing), floor(-lim), floor(lim))
    return p - d * (idx * spacing)


@point_map(n.PatternGrid, "ir_pattern_grid")
def pattern_grid(p, spacing, count):
    """A finite rectangular grid of copies (whole copies for an even count too)."""
    lim = (count - 1.0) / 2.0
    idx = clamp(ir_round(p / spacing), floor(-lim), floor(lim))
    return p - spacing * idx


@point_map(n.PatternCircular, "ir_pattern_circular")
def pattern_circular(p, count):
    """``count`` copies around the Y axis: the point turned into the first sector."""
    r = length(p.xz)
    sector = TWO_PI / count
    a = atan2(p.z, p.x)
    a = a - floor(a / sector + 0.5) * sector
    return vec3(r * cos(a), p.y, r * sin(a))


@unary(n.Shell, "ir_shell")
def shell(d, half):
    """``|d| - half``: as_surface (half = 0) and thicken (half = t / 2)."""
    return abs(d) - half


# --- static mode: traced per node, the STATIC fields baked in as Python values --------

@point_map(n.Twist, "ir_twist")
def twist(p, k, pivot, axis):
    """GeometryObject.apply_twist: the plane normal to ``axis`` (static) turned
    by ``k`` radians per unit along it, about ``pivot``."""
    r = p - pivot
    q = [r.x, r.y, r.z]
    i, j = [c for c in range(3) if c != axis]
    a = k * q[axis]
    cs, sn = cos(a), sin(a)
    q[i], q[j] = cs * q[i] - sn * q[j], sn * q[i] + cs * q[j]
    return vec3(*q) + pivot

@leaf(n.Thread, "ir_sd_thread")
def thread(p, major_r, half_len, pitch, taper, depth, external):
    """The radial term flips sign for an internal thread (``external`` is static)."""
    r = length(p.xz)
    a = atan2(p.z, p.x) - (TWO_PI / pitch) * p.y
    phi = a - TWO_PI * floor(a / TWO_PI + 0.5)       # wrapped to [-pi, pi]
    r_surf = major_r + taper * p.y - depth * (abs(phi) / PI)
    d_radial = r - r_surf if external else r_surf - r
    return max(d_radial, abs(p.y) - half_len)


# --- lattices (static mode: sheet / invert / coords / kind / mask are Python values) ---

@helper("ir_map_cyl", "vec3")
def map_cyl(p):
    """Cylindrical lattice coordinates (r, theta, y): Lattice.apply_coords."""
    return vec3(length(p.xz), atan2(p.z, p.x), p.y)


@helper("ir_map_polar", "vec3")
def map_polar(p):
    """Spherical lattice coordinates (r, theta, phi)."""
    r = length(p)
    return vec3(r, atan2(p.z, p.x), acos(clamp(p.y / (r + 1e-6), -1.0, 1.0)))


def map_coords(p, coords):
    """``(point in the lattice's coordinates, safety)``: Lattice.apply_coords and,
    for the TPMS family, _coord_safety_factor (the distance is divided by it,
    since angles stretch near the axis). ``coords`` is static."""
    if coords == 0:
        return p, 1.0
    pm = map_cyl(p) if coords == 1 else map_polar(p)
    return pm, max(1.0, 1.0 / max(pm.x, 1e-3))


@helper("ir_ls_gyroid", "vec3")
def ls_gyroid(sp):
    return sin(sp.x) * cos(sp.y) + sin(sp.y) * cos(sp.z) + sin(sp.z) * cos(sp.x)


@helper("ir_ls_schwarz_p", "vec3")
def ls_schwarz_p(sp):
    return cos(sp.x) + cos(sp.y) + cos(sp.z)


@helper("ir_ls_schwarz_d", "vec3")
def ls_schwarz_d(sp):
    sx, sy, sz, cx, cy, cz = sin(sp.x), sin(sp.y), sin(sp.z), cos(sp.x), cos(sp.y), cos(sp.z)
    return sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz


@helper("ir_ls_lidinoid", "vec3")
def ls_lidinoid(sp):
    sx, sy, sz, cx, cy, cz = sin(sp.x), sin(sp.y), sin(sp.z), cos(sp.x), cos(sp.y), cos(sp.z)
    c2x, c2y, c2z = cos(2.0 * sp.x), cos(2.0 * sp.y), cos(2.0 * sp.z)
    return (0.5 * (sx * cy * cz + cx * sy * cz + cx * cy * sz)
            - 0.5 * (c2x * c2y + c2y * c2z + c2z * c2x))


@helper("ir_ls_neovius", "vec3")
def ls_neovius(sp):
    cx, cy, cz = cos(sp.x), cos(sp.y), cos(sp.z)
    return 3.0 * (cx + cy + cz) + 4.0 * cx * cy * cz


@helper("ir_ls_fischer_koch", "vec3")
def ls_fischer_koch(sp):
    sx, sy, sz, cx, cy, cz = sin(sp.x), sin(sp.y), sin(sp.z), cos(sp.x), cos(sp.y), cos(sp.z)
    c2x, c2y, c2z = cos(2.0 * sp.x), cos(2.0 * sp.y), cos(2.0 * sp.z)
    return c2x * sy * cz + cx * c2y * sz + sx * cy * c2z


@helper("ir_ls_split_p", "vec3")
def ls_split_p(sp):
    sx, sy, sz, cx, cy, cz = sin(sp.x), sin(sp.y), sin(sp.z), cos(sp.x), cos(sp.y), cos(sp.z)
    c2x, c2y, c2z = cos(2.0 * sp.x), cos(2.0 * sp.y), cos(2.0 * sp.z)
    return (1.1 * (sin(2.0 * sp.x) * sz * cy + sin(2.0 * sp.y) * sx * cz + sin(2.0 * sp.z) * sy * cx)
            - 0.2 * (c2x * c2y + c2y * c2z + c2z * c2x)
            - 0.4 * (c2x + c2y + c2z))


#: node type -> the unit-frequency level set of each TPMS lattice
LEVEL_SETS = {
    n.Gyroid: ls_gyroid, n.GyroidShell: ls_gyroid, n.SchwarzP: ls_schwarz_p, n.SchwarzD: ls_schwarz_d,
    n.Lidinoid: ls_lidinoid, n.Neovius: ls_neovius, n.FischerKoch: ls_fischer_koch, n.SplitP: ls_split_p,
}


def _tpms(node_cls, wgsl_name):
    """One rule for the family (see ``nodes._Tpms``): the class's level set at
    ``p * freq`` in the lattice's coordinates, as a wall of ``thickness``."""
    level_set, norm, shell = LEVEL_SETS[node_cls], node_cls.NORM, node_cls is n.GyroidShell

    @leaf(node_cls, wgsl_name)
    def tpms(p, period, thickness, sheet, invert, coords):
        freq = TWO_PI / period
        pm, safety = map_coords(p, coords)
        val = level_set(pm * freq)
        if shell:
            d = abs(val) - thickness * 0.5
        else:
            if invert:
                val = -val
            d = val - thickness if sheet else abs(val) - thickness
        return norm * d / (freq * safety)
    return tpms


TPMS = {cls: _tpms(cls, name) for cls, name in (
    (n.Gyroid, "ir_sd_gyroid"), (n.GyroidShell, "ir_sd_gyroid_shell"), (n.SchwarzP, "ir_sd_schwarz_p"),
    (n.SchwarzD, "ir_sd_schwarz_d"), (n.Lidinoid, "ir_sd_lidinoid"), (n.Neovius, "ir_sd_neovius"),
    (n.FischerKoch, "ir_sd_fischer_koch"), (n.SplitP, "ir_sd_split_p"))}


@leaf(n.GridLattice, "ir_sd_grid_lattice")
def grid_lattice(p, period, thickness, kind, coords):
    """Struts along the cell axes (``kind`` 0), the cell diagonals (1) or both (2)."""
    pm, _ = map_coords(p, coords)
    qa = abs((fract(pm / period + 0.5) - 0.5) * period)
    dist = 1e10
    if kind in (0, 2):
        dist = min(dist, min(length(qa.yz), min(length(qa.xz), length(qa.xy))))
    if kind in (1, 2):
        c = 0.5 * period
        corner = vec3(c, c, c)
        h = clamp(dot(qa, corner) / dot(corner, corner), 0.0, 1.0)
        dist = min(dist, length(qa - corner * h))
    return dist - thickness


@helper("ir_gyroid_abc", "f32", "f32", "f32")
def gyroid_abc(a, b, c):
    """The gyroid of three phases and its partial derivatives: (value, d/da, d/db, d/dc)."""
    sa, ca, sb, cb, sc, cc = sin(a), cos(a), sin(b), cos(b), sin(c), cos(c)
    return vec4(sa * cb + sb * cc + sc * ca, ca * cb - sc * sa, cb * cc - sa * sb, cc * ca - sb * sc)


@helper("ir_gyroid_planar", "vec3", "f32")
def gyroid_planar(p, f):
    """(field, |gradient|) of the Cartesian gyroid of frequency ``f``."""
    q = gyroid_abc(p.x * f, p.y * f, p.z * f)
    return vec2(q.x, f * sqrt(q.y * q.y + q.z * q.z + q.w * q.w))


@helper("ir_gyroid_cylindrical", "vec3", "f32", "f32", "f32")
def gyroid_cylindrical(p, f, n_theta, axis_floor):
    r = length(p.xz)
    q = gyroid_abc(r * f, n_theta * atan2(p.z, p.x), p.y * f)
    gt = n_theta / max(r, axis_floor)
    return vec2(q.x, length(vec3(q.y * f, q.z * gt, q.w * f)))


@helper("ir_gyroid_spherical", "vec3", "f32", "f32", "f32", "f32")
def gyroid_spherical(p, f, n_theta, m_phi, axis_floor):
    rho = length(p) + 1e-6
    d_axis = length(p.xz)
    q = gyroid_abc(rho * f, n_theta * atan2(p.z, p.x), m_phi * atan2(d_axis, p.y))
    gt = n_theta / max(d_axis, axis_floor)
    gp = m_phi / rho
    return vec2(q.x, length(vec3(q.y * f, q.z * gt, q.w * gp)))


@leaf(n.CurvilinearGyroid, "ir_sd_curvilinear_gyroid")
def curvilinear_gyroid(p, period, thickness, n_theta, m_phi, axis_floor, w_planar, w_cyl, w_sph,
                       mask, sheet, invert):
    """A weighted sum of the planar, cylindrical and spherical gyroid fields
    (``mask`` says which are evaluated), as a first-order distance:
    ``TRUST * d / max(|grad|, freq / 2)``."""
    f = TWO_PI / period
    fields = []
    if mask & 1:
        fields.append(w_planar * gyroid_planar(p, f))
    if mask & 2:
        fields.append(w_cyl * gyroid_cylindrical(p, f, n_theta, axis_floor))
    if mask & 4:
        fields.append(w_sph * gyroid_spherical(p, f, n_theta, m_phi, axis_floor))
    field, grad = 0.0, 0.0
    for fg in fields:
        field, grad = field + fg.x, grad + fg.y
    val = -field if invert else field
    d = val - thickness if sheet else abs(val) - thickness
    return n.CurvilinearGyroid.TRUST * d / max(grad, 0.5 * f)


# --- value noise (GeometryObject.noise): Roughen and Finish loop over it ---------------

@helper("ir_hash13", "vec3")
def hash13(p):
    """Hoskins' sine-free hash of a lattice point, in [0, 1)."""
    p3 = fract(p * 0.1031)
    p3 = p3 + dot(p3, p3.yzx + 33.33)
    return fract((p3.x + p3.y) * p3.z)


@helper("ir_noise", "vec3")
def noise(p):
    """Smoothstep-blended value noise in [0, 1]."""
    i = floor(p)
    f = p - i
    f = f * f * (3.0 - 2.0 * f)
    c = {(a, b, d): hash13(i + vec3(float(a), float(b), float(d))) for a in (0, 1) for b in (0, 1) for d in (0, 1)}
    x00 = mix(c[0, 0, 0], c[1, 0, 0], f.x)
    x10 = mix(c[0, 1, 0], c[1, 1, 0], f.x)
    x01 = mix(c[0, 0, 1], c[1, 0, 1], f.x)
    x11 = mix(c[0, 1, 1], c[1, 1, 1], f.x)
    return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z)


# --- the gizmo and the fractal manifold --------------------------------------------------

@helper("ir_gizmo_arrow", "f32", "f32", "f32", "f32")
def gizmo_arrow(radial, axial, h, r):
    """``Gizmo.sd_arrow``: distance in (radial, axial) to the head's side and base
    disc (never negative; it jumps at the base plane, as in the library)."""
    t = clamp(((radial - r) * -r + axial * h) / (r * r + h * h), 0.0, 1.0)
    side = length(vec2(radial - (r + -r * t), axial - h * t))
    cap = select(length(vec2(radial - r, axial)), -axial, radial < r)
    return select(side, cap, axial < 0.0)


@leaf(n.GizmoAxes, "ir_sd_gizmo")
def gizmo(p, size, thickness):
    """An origin sphere, then per axis a line of radius ``thickness`` and an arrow head."""
    d = length(p) - 2.0 * thickness
    q = [p.x, p.y, p.z]
    for a in range(3):
        rest = list(q)
        rest[a] = q[a] - clamp(q[a], 0.0, size)
        line = length(vec3(*rest)) - thickness
        arrow = gizmo_arrow(length(vec2(q[(a + 1) % 3], q[(a + 2) % 3])), q[a] - size,
                            10.0 * thickness, 2.5 * thickness)
        d = min(d, min(line, arrow))
    return d


@helper("ir_segment", "vec3", "vec3", "f32")
def segment(p, b, r):
    """A capsule of radius ``r`` from the origin to ``b``."""
    h = clamp(dot(p, b) / dot(b, b), 0.0, 1.0)
    return length(p - b * h) - r


@helper("ir_smin", "f32", "f32", "f32")
def smin(a, b, k):
    """Cubic smooth minimum (a fillet over about ``k``)."""
    h = max(k - abs(a - b), 0.0) / k
    return min(a, b) - h * h * h * k / 6.0


def _fold(x, e):
    """``|x|``, its corner rounded by a parabola over ``|x| < e`` when ``e > 0`` (static)."""
    a = abs(x)
    return select(a, 0.5 * (x * x / e + e), a < e) if e > 0.0 else a


@leaf(n.FractalTree, "ir_sd_fractal_tree")
def fractal_tree(p, levels, mirror, root_y, end_y, leaf_y, stem_r, tube_r, stem_len, blend, steps, radii, box):
    """``FractalManifold.channel``: a stem, ``levels`` forks and a tube bank,
    folded across each fork's mirror plane. Every field is static, so the level
    loop unrolls."""
    def join(d, part, e):
        return smin(d, part, e) if e > 0.0 else min(d, part)

    u = [p.x, abs(p.y) if mirror else p.y, p.z]
    y_abs = u[1]
    u[1] = u[1] - root_y
    d = segment(vec3(*u), vec3(0.0, stem_len, 0.0), stem_r)
    for k in range(levels):
        r = radii[k]
        e = blend * r
        axis = 0 if k % 2 == 0 else 2
        u[axis] = _fold(u[axis], e)
        step = [float(c) for c in steps[k]]
        d = join(d, segment(vec3(*u), vec3(*step), r), e)
        u = [c - sc for c, sc in zip(u, step)]
    tube = segment(vec3(*u), vec3(0.0, -(leaf_y + tube_r), 0.0), tube_r)
    d = join(d, tube, blend * tube_r if blend > 0.0 else 0.0)
    d = max(d, y_abs - end_y)
    if not mirror:
        d = max(d, -p.y)
    return d
