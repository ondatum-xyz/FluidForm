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
from .formula import (abs, atan2, blend, clamp, cos, cross, floor, helper, leaf, length, max, min, mix,
                      point_map, select, sin, sqrt, vec2, vec4)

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


# --- static mode: traced per node, the STATIC fields baked in as Python values --------

@leaf(n.Thread, "ir_sd_thread")
def thread(p, major_r, half_len, pitch, taper, depth, external):
    """The radial term flips sign for an internal thread (``external`` is static)."""
    r = length(p.xz)
    a = atan2(p.z, p.x) - (TWO_PI / pitch) * p.y
    phi = a - TWO_PI * floor(a / TWO_PI + 0.5)       # wrapped to [-pi, pi]
    r_surf = major_r + taper * p.y - depth * (abs(phi) / PI)
    d_radial = r - r_surf if external else r_surf - r
    return max(d_radial, abs(p.y) - half_len)
